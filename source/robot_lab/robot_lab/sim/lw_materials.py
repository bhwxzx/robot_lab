# SPDX-License-Identifier: Apache-2.0
"""Newton physics material selection for LW links with optional visual meshes."""

import torch
import warp as wp
from isaaclab.envs.mdp.events import randomize_rigid_body_material


def collision_indices(asset, model, body_ids):
    """Select view-local shape columns in the same order as the headless material binding."""
    from newton import ShapeFlags

    view = asset.root_view
    # Global model indices do not index a view. The view has one LW articulation per world.
    flags = wp.to_torch(view.get_attribute("shape_flags", model))
    if flags.ndim != 3 or flags.shape[1] != 1 or flags.shape[0] != asset.num_instances:
        raise ValueError(f"Unexpected Newton LW shape flag layout: {flags.shape}")
    collides = (flags[:, 0] & int(ShapeFlags.COLLIDE_SHAPES)) != 0
    if not torch.equal(collides[:1].expand_as(collides), collides):
        raise ValueError("LW collision shape layout differs between environments")
    mask = collides[0].tolist()
    all_shapes = body_ids == slice(None)
    if isinstance(body_ids, slice):
        body_ids = list(range(len(view.body_shapes)))[body_ids]
    backend_ids = asset.map_body_ids_to_backend(body_ids)
    selected = []
    for body in backend_ids:
        shapes = [i for i in view.body_shapes[body] if mask[i]]
        if len(shapes) != 1:
            raise ValueError(f"Expected one Newton collision shape for LW body {body}, found {shapes}")
        selected.append(shapes[0])
    if len(set(selected)) != len(body_ids):
        raise ValueError("Expected distinct Newton collision shapes for LW links")
    # Isaac Lab binds a full slice in shape order. Explicit body lists instead follow
    # public link order (including right/left pairs). Retain both contracts for RNG and observations.
    if all_shapes:
        selected.sort()
    return torch.tensor(selected, dtype=torch.long)


class RandomizeLWMaterial(randomize_rigid_body_material):
    """Reuse the native sampler, restricting Newton writes to physical shapes at startup."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from isaaclab_newton.envs.mdp.events import randomize_rigid_body_material as NewtonMaterial

        if isinstance(self._impl, NewtonMaterial):
            # The 3.1 backend binds columns once, before any sampling. Override only this
            # event's selection, never the shared view or the model's shape table.
            model = env.sim.backend_manager.backend.model
            self._impl._shape_indices = collision_indices(self.asset, model, self.asset_cfg.body_ids)
