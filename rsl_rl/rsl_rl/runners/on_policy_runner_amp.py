# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import statistics
import time
import torch
import warnings
from collections import deque

import rsl_rl
from rsl_rl.algorithms import AMPPPO, AMPROAPPO, CommandConditionedAMPPPO
from rsl_rl.env import VecEnv
from rsl_rl.modules import (
    ActorCritic, ActorCriticRecurrent, ActorCriticROA, CommandAmpVelocityActorCritic, Discriminator,
    resolve_rnd_config, resolve_symmetry_config,
)
from rsl_rl.modules.actor_critic_command_amp import command_amp_actor_name
from rsl_rl.utils import resolve_obs_groups, store_code_state, AMPLoader, CommandConditionedAMPLoader, Normalizer


class OnPolicyRunnerAmp:
    """On-policy runner for training and evaluation of actor-critic methods."""

    _save_iteration_as_next = True

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        # query observations from environment for algorithm construction
        obs = self.env.get_observations()
        default_sets = ["critic", "amp"]

        self.cfg["obs_groups"] = resolve_obs_groups(obs, self.cfg["obs_groups"], default_sets)

        # create the algorithm
        self.alg = self._construct_algorithm(obs)

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0

        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        self._prepare_logging_writer()

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # start learning
        obs = self.env.get_observations().to(self.device)

        amp_obs = None
        if hasattr(self.alg, "discriminator"):
            amp_obs = obs["amp"].to(self.device)
            if len(amp_obs.shape) == 3:
                amp_obs = amp_obs.view(amp_obs.shape[0], -1)

        self.train_mode()  # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        log_command_rewards = self.writer is not None and isinstance(self.alg, CommandConditionedAMPPPO)
        if log_command_rewards:
            command_episode_returns = deque(maxlen=rewbuffer.maxlen)
            command_return_sums = cur_reward_sum.new_zeros((self.env.num_envs, 2))
            weighted_style_sum, mixed_reward_sum = command_return_sums.unbind(dim=1)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # 记录上一帧的 AMP 观测
        current_amp_obs = amp_obs.clone() if amp_obs is not None else None

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(obs, amp_obs=amp_obs)
                    # Step the environment
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))

                    # 1. 获取下一帧 AMP 观测
                    next_amp_obs = obs["amp"].to(self.device)
                    if len(next_amp_obs.shape) == 3:
                        next_amp_obs = next_amp_obs.view(next_amp_obs.shape[0], -1)
                        
                    # 2. 处理 Terminal States (关键：防止重置干扰判别器)
                    # 我们需要构建一个用于判别器训练的 "next_amp_obs"，其中重置的环境使用其重置前的最后一帧
                    next_amp_obs_with_term = next_amp_obs.clone()
                    done_mask = dones.bool().reshape(-1)
                    amp_transition_valid = ~done_mask
                    # 通过 dones 找到哪些环境刚重置了
                    reset_env_ids = done_mask.nonzero(as_tuple=False).flatten()

                    if len(reset_env_ids) > 0:
                        # 安全获取 observations 字典，如果没有则返回空字典
                        obs_extras = extras.get("observations", {})
                        
                        # 从 observations 字典里安全获取 terminal_obs
                        terminal_obs_dict = obs_extras.get("terminal_obs")
                        
                        # 有些 Isaac Lab 版本/Wrapper 会把 terminal_obs 直接放在 extras 顶层
                        if terminal_obs_dict is None:
                            terminal_obs_dict = extras.get("terminal_obs")
                        # -----------------------------------
                        if terminal_obs_dict is not None and "amp" in terminal_obs_dict:
                            term_amp = terminal_obs_dict["amp"].to(self.device).flatten(1)
                            if term_amp.shape[0] == self.env.num_envs:
                                term_amp = term_amp[reset_env_ids]
                            if term_amp.shape != (len(reset_env_ids), next_amp_obs.shape[1]):
                                raise ValueError("Expected a terminal AMP window per reset environment.")
                            next_amp_obs_with_term[reset_env_ids] = term_amp
                            amp_transition_valid[reset_env_ids] = True
                        else:
                            # 上一有效窗口只用于终止步的保守 AMP reward，
                            # 不作为伪造的 (old, old) transition 写入 replay。
                            next_amp_obs_with_term[reset_env_ids] = current_amp_obs[reset_env_ids]

                    # 3. 调用算法处理 (传入 amp_obs)
                    # 在 AMPPPO.process_env_step 内部已经封装好了奖励计算逻辑
                    mixed_rewards = self.alg.process_env_step(
                        obs,
                        rewards,
                        dones,
                        extras,
                        next_amp_obs_with_term,
                        amp_transition_valid=amp_transition_valid,
                    )
                        
                    # 4. 更新当前帧
                    amp_obs = next_amp_obs
                    current_amp_obs = next_amp_obs.clone() 

                    # book keeping
                    if self.log_dir is not None:
                        if "episode" in extras:
                            ep_infos.append(extras["episode"])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])

                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        if log_command_rewards:
                            weighted_style_sum += mixed_rewards - self.alg.discriminator.task_reward_lerp * rewards
                            mixed_reward_sum += mixed_rewards
                        if len(reset_env_ids) > 0:
                            rewbuffer.extend(cur_reward_sum[reset_env_ids].tolist())
                            lenbuffer.extend(cur_episode_length[reset_env_ids].tolist())
                            cur_reward_sum[reset_env_ids] = 0
                            cur_episode_length[reset_env_ids] = 0
                            if log_command_rewards:
                                command_episode_returns.extend(command_return_sums[reset_env_ids].tolist())
                                command_return_sums[reset_env_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # compute returns
                self.alg.compute_returns(obs)

            # update policy
            loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            # Store the next iteration to execute so resume does not repeat the
            # rollout/update that has just completed.
            self.current_learning_iteration = it + 1
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if self.log_dir is not None and it == start_iter and not self.disable_logs:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        # Compute the collection size
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # -- Episode info
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # -- Losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])

        # -- Policy
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])

        # -- Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # -- Training
        if len(locs["rewbuffer"]) > 0:
            mean_task_reward = statistics.mean(locs["rewbuffer"])
            self.writer.add_scalar("Train/mean_reward", mean_task_reward, locs["it"])
            reward_summary = f"{'Mean reward:':>{pad}} {mean_task_reward:.2f}\n"
            if locs.get("command_episode_returns"):
                weighted_style_returns, mixed_returns = zip(*locs["command_episode_returns"])
                reward_summary = ""
                for name, value in (
                    ("task", mean_task_reward),
                    ("weighted_style", statistics.mean(weighted_style_returns)),
                    ("mixed", statistics.mean(mixed_returns)),
                ):
                    self.writer.add_scalar(f"Train/mean_{name}_reward", value, locs["it"])
                    label = f"Mean {name.replace('_', ' ')} reward:"
                    reward_summary += f"{label:>{pad}} {value:.4f}\n"
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar("Train/mean_reward/time", mean_task_reward, self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # -- Rewards
            log_string += reward_summary
            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime(
                "%H:%M:%S",
                time.gmtime(
                    self.tot_time / (locs['it'] - locs['start_iter'] + 1)
                    * (locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])
                )
            )}\n"""
        )
        print(log_string)

    def save(self, path: str, infos=None):
        # 先创建基础字典
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "iteration_is_next": getattr(self, "_save_iteration_as_next", False),
            "infos": infos,
        }
        # AMP判别器和归一化器状态
        if hasattr(self.alg, "discriminator"):
            saved_dict["discriminator_state_dict"] = self.alg.discriminator.state_dict()
            saved_dict["amp_normalizer"] = self.alg.amp_normalizer
        if isinstance(self.alg, CommandConditionedAMPPPO):
            saved_dict["amp_conditioning"] = self.amp_conditioning
        if hasattr(self.alg, "amp_optimizer"):
            saved_dict["amp_optimizer_state_dict"] = self.alg.amp_optimizer.state_dict()
        if getattr(self.alg, "hist_encoder_optimizer", None) is not None:
            saved_dict["hist_encoder_optimizer_state_dict"] = self.alg.hist_encoder_optimizer.state_dict()
        if hasattr(self.alg, "counter"):
            saved_dict["algorithm_counter"] = self.alg.counter
        torch.save(saved_dict, path)

        # upload model to external logging service
        if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def _command_amp_history_layout(self, obs):
        """Record the groups and frame features used by each time-first MLP input."""
        manager = getattr(getattr(self.env, "unwrapped", self.env), "observation_manager", None)
        layout = {}
        for role in ("policy", "critic"):
            groups = self.cfg["obs_groups"][role]
            if obs[groups[0]].ndim == 3:
                entry = {
                    "order": "time_first",
                    "groups": [(group, tuple(obs[group].shape[1:])) for group in groups],
                }
                if manager is not None:
                    entry["terms"] = [
                        (group, name, tuple(dims))
                        for group in groups
                        for name, dims in zip(manager.active_terms[group], manager.group_obs_term_dim[group], strict=True)
                    ]
                layout[role] = entry
        return layout

    def _legacy_history_permutations(self, saved_condition):
        current = self.amp_conditioning["actor_critic_history"]
        # Checkpoints predating time-first support stored Isaac Lab's flat term histories.
        previous = saved_condition.get("actor_critic_history", {})
        if previous == current:
            return {}
        if previous != {}:
            raise ValueError("Checkpoint actor/critic history layout differs from this task.")

        permutations = {}
        for role, entry in current.items():
            history = entry["groups"][0][1][0]
            if history == 1:
                continue
            term_shapes = [shape for _, _, shape in entry.get("terms", ())]
            frame_width = sum(shape[-1] for _, shape in entry["groups"])
            if (
                not term_shapes
                or any(len(shape) != 2 or shape[0] != history for shape in term_shapes)
                or sum(shape[1] for shape in term_shapes) != frame_width
            ):
                raise ValueError(f"Cannot migrate legacy {role} weights without matching per-term history dimensions.")
            time_first = torch.arange(history * frame_width, device=self.device).reshape(history, frame_width)
            term_blocks = time_first.split([shape[1] for shape in term_shapes], dim=1)
            # For each new column, find the corresponding column in the legacy network.
            permutations[role] = torch.cat([block.reshape(-1) for block in term_blocks]).argsort()
        return permutations

    @torch.no_grad()
    def _permute_loaded_history(self, permutations, *, optimizer_loaded):
        for role, columns in permutations.items():
            network = "actor" if role == "policy" else "critic"
            weight = getattr(self.alg.policy, network)[0].weight
            normalizer = getattr(self.alg.policy, f"{network}_obs_normalizer")
            tensors = [weight]
            tensors.extend(buf for buf in normalizer.buffers() if buf.ndim and buf.shape[-1] == columns.numel())
            if optimizer_loaded:
                # Adam keys its restored state by parameter; only the first weight's moments change.
                moments = self.alg.optimizer.state.get(weight, {})
                tensors.extend(v for v in moments.values() if isinstance(v, torch.Tensor) and v.shape == weight.shape)
            for tensor in tensors:
                tensor.copy_(tensor.index_select(-1, columns.to(tensor.device)))
        print("[CommandAMP] Reordered legacy actor and critic input columns to time-first history.")

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        saved_condition = loaded_dict.get("amp_conditioning")
        history_permutations = {}
        if isinstance(self.alg, CommandConditionedAMPPPO):
            expected = self.amp_conditioning
            contract = ("command_axes", "command_scale", "history_length", "frame_dim", "step_dt")
            if saved_condition is None or any(saved_condition.get(k) != expected[k] for k in contract):
                saved_dim = (saved_condition or {}).get("frame_dim")
                raise ValueError(
                    "Checkpoint AMP command or observation layout differs from this task "
                    f"(checkpoint frame_dim={saved_dim}, task frame_dim={expected['frame_dim']})."
                )
            saved_target = saved_condition.get("velocity_estimation_target")
            current_target = expected.get("velocity_estimation_target")
            if saved_target != current_target:
                required = str(saved_target is not None).lower()
                raise ValueError(
                    f"Checkpoint velocity target {saved_target!r} (agent.use_velocity_estimation={required}) "
                    f"differs from the configured target {current_target!r}."
                )
            history_permutations = self._legacy_history_permutations(saved_condition)
            if saved_condition.get("dataset_sha256") != expected["dataset_sha256"]:
                warnings.warn("Command-conditioned AMP expert files differ from those in the checkpoint.")
            saved_threshold = saved_condition.get("stand_threshold", 0.0)
            if saved_threshold != expected["stand_threshold"]:
                warnings.warn(
                    f"Checkpoint AMP standing command threshold was {saved_threshold}, "
                    f"the current task uses {expected['stand_threshold']}."
                )
            saved_sampling = saved_condition.get("phase_balanced_sampling", False)
            if saved_sampling != expected["phase_balanced_sampling"]:
                warnings.warn(
                    f"Checkpoint AMP phase-balanced sampling was {saved_sampling}, "
                    f"the current task uses {expected['phase_balanced_sampling']}."
                )
        elif saved_condition is not None:
            raise ValueError("This checkpoint requires the command-conditioned AMP runner configuration.")
        self._loaded_checkpoint_metadata = {
            "iteration_is_next": bool(loaded_dict.get("iteration_is_next", False)),
            "algorithm_counter_present": "algorithm_counter" in loaded_dict,
        }
        # -- Load model
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
         # 加载 AMP 状态
        if "discriminator_state_dict" in loaded_dict:
            self.alg.discriminator.load_state_dict(loaded_dict["discriminator_state_dict"])
        else:
            print("[Warning] 'discriminator_state_dict' not found in checkpoint. Skipping.")
                
        if "amp_normalizer" in loaded_dict:
            self.alg.amp_normalizer = loaded_dict["amp_normalizer"]
        else:
            print("[Warning] 'amp_normalizer' not found in checkpoint. Skipping.")
        # -- load optimizer if used
        if load_optimizer and resumed_training:
            # -- algorithm optimizer
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
            if hasattr(self.alg, "amp_optimizer"):
                if "amp_optimizer_state_dict" in loaded_dict:
                    self.alg.amp_optimizer.load_state_dict(loaded_dict["amp_optimizer_state_dict"])
                else:
                    print("[Warning] 'amp_optimizer_state_dict' not found in checkpoint. Using a fresh optimizer.")
            if getattr(self.alg, "hist_encoder_optimizer", None) is not None:
                if "hist_encoder_optimizer_state_dict" in loaded_dict:
                    self.alg.hist_encoder_optimizer.load_state_dict(
                        loaded_dict["hist_encoder_optimizer_state_dict"]
                    )
                else:
                    print(
                        "[Warning] 'hist_encoder_optimizer_state_dict' not found in checkpoint. "
                        "Using a fresh optimizer."
                    )
        if history_permutations:
            self._permute_loaded_history(history_permutations, optimizer_loaded=load_optimizer and resumed_training)
        self.migrated_term_first_history = bool(history_permutations)
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
            if hasattr(self.alg, "counter"):
                if "algorithm_counter" in loaded_dict:
                    self.alg.counter = int(loaded_dict["algorithm_counter"])
                else:
                    # Backward compatibility: old AMP-ROA checkpoints did not save
                    # the regularization schedule counter.
                    self.alg.counter = int(loaded_dict["iter"])
                    print(
                        "[Warning] 'algorithm_counter' not found in checkpoint. "
                        f"Falling back to iter={self.alg.counter}."
                    )
            if not self._loaded_checkpoint_metadata["iteration_is_next"]:
                legacy_iteration = self.current_learning_iteration
                self.current_learning_iteration = legacy_iteration + 1
                if hasattr(self.alg, "counter") and not self._loaded_checkpoint_metadata["algorithm_counter_present"]:
                    self.alg.counter = self.current_learning_iteration
                print(
                    "[AMP Resume] Migrated legacy checkpoint iteration "
                    f"from {legacy_iteration} to {self.current_learning_iteration}."
                )
        return loaded_dict.get("infos")

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        return self.alg.policy.act_inference

    def train_mode(self):
        # -- PPO
        self.alg.policy.train()
        self.alg.discriminator.train()

    def eval_mode(self):
        # -- PPO
        self.alg.policy.eval()
        # 切换 Discriminator 模式
        self.alg.discriminator.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)

    """
    Helper functions.
    """

    def _configure_multi_gpu(self):
        """Configure multi-gpu training."""
        # check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # if not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # rank of the main process
            "local_rank": self.gpu_local_rank,  # rank of the current process
            "world_size": self.gpu_world_size,  # total number of processes
        }

        # check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # initialize torch distributed
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        # set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)

    def _construct_algorithm(self, obs) -> AMPPPO:
        """Construct the actor-critic algorithm."""
        
        # resolve RND config
        self.alg_cfg = resolve_rnd_config(self.alg_cfg, obs, self.cfg["obs_groups"], self.env)

        # resolve symmetry config
        self.alg_cfg = resolve_symmetry_config(self.alg_cfg, self.env)

        # resolve deprecated normalization config
        if self.cfg.get("empirical_normalization") is not None:
            warnings.warn(
                "The `empirical_normalization` parameter is deprecated. Please set `actor_obs_normalization` and "
                "`critic_obs_normalization` as part of the `policy` configuration instead.",
                DeprecationWarning,
            )
            if self.policy_cfg.get("actor_obs_normalization") is None:
                self.policy_cfg["actor_obs_normalization"] = self.cfg["empirical_normalization"]
            if self.policy_cfg.get("critic_obs_normalization") is None:
                self.policy_cfg["critic_obs_normalization"] = self.cfg["empirical_normalization"]

        # initialize the actor-critic
        actor_name = self.policy_cfg.pop("class_name")
        if "use_velocity_estimation" in self.cfg:
            actor_name = command_amp_actor_name(actor_name, self.cfg["use_velocity_estimation"])
        actor_critic_class = eval(actor_name)
        actor_critic: ActorCritic = actor_critic_class(
            obs, self.cfg["obs_groups"], self.env.num_actions, **self.policy_cfg
        ).to(self.device)

        # initialize the algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        try:
            if hasattr(self.env, "step_dt"):
                # 如果环境对象已经有了计算好的 step_dt
                step_dt = self.env.step_dt
            elif hasattr(self.env, "unwrapped") and hasattr(self.env.unwrapped, "step_dt"):
                # 尝试从原始环境中获取
                step_dt = self.env.unwrapped.step_dt
            else:
                # 如果没有，根据配置手动计算
                physics_dt = self.env.cfg.sim.dt
                # 尝试获取 decimation，如果找不到则默认为 1 (即 RL 频率 = 物理频率)
                decimation = getattr(self.env.cfg, "decimation", 1)
                step_dt = physics_dt * decimation
        except Exception as e:
            print(f"[Warning] Could not automatically determine step_dt, using default 0.02s. Error: {e}")
            step_dt = 0.02
        print(f"[AMP] Time between frames (step_dt) set to: {step_dt}s")
        loader_args = {
            "device": self.device,
            "time_between_frames": step_dt,
            "motion_files": self.cfg["amp_motion_files"],
            "history_length": self.cfg.get("amp_history_length", 1),
        }
        use_history_window = self.cfg.get("amp_discriminator_history_window", False)
        command_scale = None
        if issubclass(alg_class, CommandConditionedAMPPPO):
            if not use_history_window:
                raise ValueError("Command-conditioned AMP requires a post-step discriminator history window.")
            amp_data = CommandConditionedAMPLoader(
                **loader_args,
                stand_threshold=self.cfg.get("amp_stand_threshold", 0.0),
                frame_dim=obs["amp"].shape[-1],
                phase_balanced_sampling=self.cfg.get("amp_phase_balanced_sampling", False),
            )
            command_scale = amp_data.command_scale
            self.amp_conditioning = {
                "command_axes": ("vx", "wz"),
                "actor_critic_history": self._command_amp_history_layout(obs),
                "command_scale": command_scale,
                "stand_threshold": amp_data.stand_threshold,
                "phase_balanced_sampling": amp_data.phase_balanced_sampling,
                "frame_dim": amp_data.frame_dim,
                "history_length": amp_data.history_length,
                "step_dt": step_dt,
                "dataset_version": self.cfg.get("amp_dataset_version"),
                "dataset_sha256": amp_data.dataset_sha256,
            }
        else:
            amp_data = AMPLoader(
                preload_transitions=True, num_preload_transitions=self.cfg["amp_num_preload_transitions"], **loader_args
            )
        print(f"AMP Observation Dim: {amp_data.observation_dim}")
        print(f"AMP Frame Dim for Normalizer: {amp_data.frame_dim}")
        amp_normalizer = Normalizer(amp_data.frame_dim)
        discriminator_input_dim = amp_data.observation_dim if use_history_window else amp_data.observation_dim * 2
        if command_scale is not None:
            discriminator_input_dim += len(command_scale)
        discriminator = Discriminator(
            discriminator_input_dim,
            self.cfg["amp_reward_coef"],
            self.cfg["amp_discr_hidden_dims"],
            self.device,
            self.cfg["amp_task_reward_lerp"],
            dt=step_dt,
            use_history_window=use_history_window,
            command_scale=command_scale,
        ).to(self.device)
        min_std = torch.zeros(len(self.cfg["min_normalized_std"]), device=self.device, requires_grad=False)

        alg = alg_class(
            actor_critic,
            discriminator=discriminator,
            amp_data=amp_data,
            amp_normalizer=amp_normalizer,
            min_std=min_std,
            # 确保这些 key 在你的 config 文件中存在，或者在这里给默认值
            amp_replay_buffer_size=self.cfg.get("amp_replay_buffer_size", 100000), 
            amp_reward_coef=self.cfg.get("amp_reward_coef", 2.0),
            amp_task_reward_lerp=self.cfg.get("amp_task_reward_lerp", 0.3),
            disc_learning_rate=self.cfg.get("disc_learning_rate", 1e-4),
            device=self.device,
            **self.alg_cfg,
            multi_gpu_cfg=self.multi_gpu_cfg,
        )

        if isinstance(actor_critic, CommandAmpVelocityActorCritic):
            if not isinstance(alg, CommandConditionedAMPPPO):
                raise ValueError("CommandAmpVelocityActorCritic requires CommandConditionedAMPPPO.")
            alg.configure_velocity_supervision(obs, self.amp_conditioning["actor_critic_history"])
            self.amp_conditioning["velocity_estimation_target"] = "critic.base_lin_vel_heading"

        # initialize the storage
        alg.init_storage(
            "rl",
            self.env.num_envs,
            self.num_steps_per_env,
            obs,
            [self.env.num_actions],
        )

        return alg

    def _prepare_logging_writer(self):
        """Prepares the logging writers."""
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")
