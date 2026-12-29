# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validate an MJCF model or convert it to USD with the standalone Isaac Lab importer."""

import os
import xml.etree.ElementTree as ET

if __package__:
    from .convert_urdf import conversion_parser, run_conversion
else:
    from convert_urdf import conversion_parser, run_conversion


def configure_mjcf(source, args):
    if ET.parse(source).getroot().tag != "mujoco":
        raise ValueError("Expected an MJCF <mujoco> root")

    import mujoco
    from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg

    # Compile the source with its relative includes and assets, without stepping physics.
    model = mujoco.MjModel.from_xml_path(str(source))
    print(f"MJCF bodies (including world)={model.nbody}, joints={model.njnt}, meshes={model.nmesh}")
    cfg = MjcfConverterCfg(
        asset_path=str(source),
        fix_base=args.fix_base,
        merge_mesh=args.merge_mesh,
        collision_from_visuals=args.collision_from_visuals,
        self_collision=args.self_collision,
        import_physics_scene=args.import_physics_scene,
    )
    return cfg, MjcfConverter


def main(argv=None):
    parser = conversion_parser(__doc__)
    parser.add_argument("--merge-mesh", action="store_true", help="Merge meshes where possible")
    parser.add_argument("--collision-from-visuals", action="store_true", help="Generate collision geometry from visuals")
    parser.add_argument("--self-collision", action="store_true", help="Enable self-collisions between links")
    parser.add_argument("--import-physics-scene", action="store_true", help="Import MJCF physics scene settings")
    parser.add_argument("--import-sites", action="store_true", help="Unsupported in Isaac Lab 3.1")
    parser.add_argument("--make-instanceable", action="store_true", help="Unsupported in Isaac Lab 3.1")
    args = parser.parse_args(argv)
    if args.import_sites or args.make_instanceable:
        parser.error("Isaac Lab 3.1 MJCF conversion does not support --import-sites or --make-instanceable")
    return run_conversion(parser, args, "mjcf", configure_mjcf)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    main()
