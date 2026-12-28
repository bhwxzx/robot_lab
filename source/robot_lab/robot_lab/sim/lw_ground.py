# SPDX-License-Identifier: Apache-2.0
"""Neutral LW ground and viewer background, independent of lighting and physics."""

from isaaclab import sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

# Linear surface albedo and display RGB are in different color spaces.
GROUND_COLOR = (0.05, 0.05, 0.05)
BACKGROUND_COLOR = (0.60, 0.60, 0.60)


def ground_material() -> sim_utils.PreviewSurfaceCfg:
    return sim_utils.PreviewSurfaceCfg(diffuse_color=GROUND_COLOR, roughness=0.95, metallic=0.0)


def _apply_ground_look(prim_path, cfg, translation=None, orientation=None):
    """Run after the parent TerrainImporter, before viewer and physics replication."""
    from pxr import Gf, UsdGeom, UsdShade

    stage = sim_utils.get_current_stage()
    ground = stage.GetPrimAtPath(prim_path)
    if not ground:
        raise ValueError(f"Expected an existing LW terrain at {prim_path}")
    # Isaac Lab 3.1's grid has a textured OmniPBR shader and a separate collision plane.
    shader = stage.GetPrimAtPath(f"{prim_path}/Looks/theGrid/Shader")
    if shader:
        UsdShade.Shader(shader).GetInput("diffuse_tint").Set(Gf.Vec3f(*GROUND_COLOR))
    else:
        mesh = stage.GetPrimAtPath(f"{prim_path}/mesh")
        if not mesh or not mesh.IsA(UsdGeom.Mesh):
            raise ValueError(f"Expected an LW grid or generated terrain mesh at {prim_path}")
        material = ground_material()
        path = f"{prim_path}/LWGroundMaterial"
        material.func(path, material)
        sim_utils.bind_visual_material(str(mesh.GetPath()), path, stage=stage)
    return ground


def configure_lw_visuals(scene, sim: sim_utils.SimulationCfg) -> None:
    """Preserve the terrain config and the scene's lighting, including HDR reflections."""
    viewers = sim.visualizer_cfgs
    for viewer in viewers if isinstance(viewers, list) else [viewers]:
        if viewer.background_color is None:
            viewer.background_color = BACKGROUND_COLOR

    # Declare the appearance after the terrain so its geometry and collision material already exist.
    scene.lw_ground_look = AssetBaseCfg(
        prim_path=f"{scene.terrain.prim_path}/terrain",
        cloning_contexts=(),
        spawn=SpawnerCfg(func=_apply_ground_look),
    )
