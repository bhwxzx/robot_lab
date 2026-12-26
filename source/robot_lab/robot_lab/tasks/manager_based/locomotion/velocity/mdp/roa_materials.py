# SPDX-License-Identifier: BSD-3-Clause
"""Read LW materials in public articulation order or right, left support order."""

import re

import torch
import warp as wp
from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def _ordered_rows(requested, resolved):
    """A native binding may reorder both environment and link rows."""
    by_path = {path: row for row, path in enumerate(resolved)}
    if len(requested) != len(resolved) or len(by_path) != len(requested) or set(requested) != set(resolved):
        raise ValueError("LW material view did not resolve exactly one row per requested link")
    return torch.tensor([by_path[path] for path in requested], dtype=torch.long)


def _ov_materials(asset, manager, names):
    from isaaclab_ov.sim.views import OvPhysxView
    from isaaclab_ov.tensor_types import RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION

    # Replicated environments can lack USD prims. Use the articulation's actual instance paths.
    roots = asset.root_view.prim_paths
    if len(roots) != asset.num_instances:
        raise ValueError("LW articulation paths do not match the environment count")
    paths = []
    for root in roots:
        match = re.match(asset.cfg.prim_path + r"(?=/|$)", root)
        if match is None:
            raise ValueError(f"Unexpected LW articulation root {root}")
        paths.extend(f"{match.group()}/{name}" for name in names)
    view = OvPhysxView(manager.get_physx_instance(), prim_paths=paths, device=asset.device)
    attr = RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION
    rows = _ordered_rows(paths, view.binding_for(attr).prim_paths)
    values = wp.to_torch(view.get_attribute(attr))
    if tuple(values.shape) != (len(paths), 1, 3):
        raise ValueError(f"Expected one collision shape per LW link, got {values.shape}")
    return values[rows, 0].reshape(asset.num_instances, -1).to(asset.device)


def _newton_materials(asset, manager, body_ids):
    from isaaclab_newton.envs.mdp.events import rigid_body_material_bindings

    model = manager.backend.model
    friction, restitution, indices = rigid_body_material_bindings(asset, body_ids, model)
    backend_ids = asset.map_body_ids_to_backend(body_ids)
    if any(len(asset.root_view.body_shapes[i]) != 1 for i in backend_ids) or indices.unique().numel() != len(body_ids):
        raise ValueError("Expected one distinct Newton collision shape per LW link")
    ids = indices.to(asset.device)
    mu = wp.to_torch(friction)[:, ids]
    bounce = wp.to_torch(restitution)[:, ids]
    # MJWarp has a single friction parameter. Both friction channels observe that same value.
    return torch.stack((mu, mu, bounce), dim=-1).flatten(1)


def _read_links(env, asset, body_ids):
    manager = env.sim.backend_manager
    if hasattr(manager, "get_physx_instance"):
        return _ov_materials(asset, manager, [asset.body_names[i] for i in body_ids])
    # A full slice would give Newton backend order instead of the public link order.
    return _newton_materials(asset, manager, body_ids)


def read_materials(env, asset_cfg):
    asset = env.scene[asset_cfg.name]
    names = [asset.body_names[i] for i in asset_cfg.body_ids]
    if names not in (["right_foot_link", "left_foot_link"], ["right_wheel_link", "left_wheel_link"]):
        raise ValueError(f"Expected right and left LW support links in order, got {names}")
    return _read_links(env, asset, asset_cfg.body_ids)


class RobotMaterials(ManagerTermBase):
    """Read all LW shapes once after startup. The initial dimension probe runs before randomization."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._values = None

    def _read(self, env, asset_cfg):
        from robot_lab.assets.LW import LW_BODY_NAMES

        asset = env.scene[asset_cfg.name]
        if tuple(asset.body_names) != LW_BODY_NAMES:
            raise ValueError(f"Unexpected LW link order {asset.body_names}")
        return _read_links(env, asset, list(range(len(asset.body_names))))

    def __call__(self, env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        if self._values is None:
            values = self._read(env, asset_cfg)
            if getattr(env, "observation_manager", None) is None:
                return values
            if env.event_manager.get_term_cfg("randomize_rigid_body_material").mode != "startup":
                raise ValueError("LW requires startup-only material randomization")
            self._values = values
        return self._values.clone()


class RoaMaterials(RobotMaterials):
    """ROA uses only the right and left support links."""

    def _read(self, env, asset_cfg):
        return read_materials(env, asset_cfg)
