# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validate a URDF or convert it to USD with the standalone Isaac Lab importer."""

import argparse
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

ROBOT_ASSETS = Path(__file__).resolve().parents[2] / "source/robot_lab/data/Robots"


def conversion_parser(description):
    """Common command-line options for the two standalone asset converters."""
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("input", type=Path, help="Local model file")
    parser.add_argument("--output_dir", "--output-dir", type=Path, help="New directory for all generated USD layers")
    parser.add_argument("--validate-only", action="store_true", help="Check the input and configuration without writing")
    parser.add_argument("--fix-base", action="store_true", help="Attach the root to the world")
    return parser


def check_output(path):
    """Each conversion owns its directory, including config.yaml and .asset_hash."""
    path = path.expanduser().absolute()
    if ".." in path.parts or path != path.resolve():
        raise ValueError("--output_dir must not contain symlinks or parent traversal")
    if path.is_relative_to(ROBOT_ASSETS):
        raise ValueError("--output_dir must be outside the project's robot assets")
    if path.exists() or path.suffix.lower() in {".usd", ".usda", ".usdc", ".usdz"}:
        raise ValueError("--output_dir must be a new directory, not an existing path or USD filename")
    return path


def require_importer(kind):
    """Check the standalone namespace and its dependencies before creating any output."""
    from importlib import import_module

    from isaaclab.utils.version import has_kit, standalone_importers_available

    if has_kit():
        raise RuntimeError("Run this converter in a standalone Python process outside Kit")
    if not standalone_importers_available():
        raise RuntimeError(
            "The standalone Isaac Lab importers (isaacsim-asset-isolated) are unavailable. "
            "Use an isolated environment with the importers extra or run --validate-only."
        )
    try:
        import_module(f"isaacsim.asset.importer.{kind}")
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"Cannot load the standalone {kind.upper()} importer: {exc}") from exc


def run_conversion(parser, args, kind, configure):
    """Validate before loading the importer and check the path returned by Isaac Lab."""
    if not args.validate_only and args.output_dir is None:
        parser.error("conversion requires --output_dir pointing to a new directory")
    try:
        output = check_output(args.output_dir) if args.output_dir is not None else None
        source = args.input.expanduser().resolve(strict=True)
        if not source.is_file():
            raise ValueError(f"Expected a local model file: {source}")

        cfg, converter = configure(source, args)
        from isaaclab.utils import to_dict, validate
        from isaaclab.utils.dict import print_dict

        cfg.usd_dir = str(output) if output is not None else None
        validate(cfg)
        settings = to_dict(cfg)
        if kind == "mjcf":
            # The inherited setting is ignored by the native MJCF importer.
            settings.pop("make_instanceable", None)
        print_dict(settings, nesting=0)
        if args.validate_only:
            print(f"Validated input and converter configuration for {source}. No USD written.")
            return

        require_importer(kind)
        output.mkdir(parents=True, exist_ok=False)
        result = Path(converter(cfg).usd_path)
        if result != result.resolve() or not result.is_relative_to(output):
            raise ValueError(f"Unexpected USD output path: {result}")
        if result.suffix.lower() not in {".usd", ".usda", ".usdc"} or not result.is_file() or not result.stat().st_size:
            raise ValueError(f"Expected a nonempty USD file: {result}")
        print(f"Generated USD file: {result}")
        return result
    except (ImportError, OSError, RuntimeError, ValueError, ET.ParseError) as exc:
        parser.error(str(exc))


def validate_urdf(source):
    """Check link and joint identities, joint endpoints and local mesh references."""
    root = ET.parse(source).getroot()
    if root.tag != "robot":
        raise ValueError("Expected a URDF <robot> root")
    links = [link.get("name") for link in root.findall("link")]
    link_names = set(links)
    joints = root.findall("joint")
    names = [joint.get("name") for joint in joints]
    if not links or not all(links) or len(link_names) != len(links):
        raise ValueError("Expected uniquely named URDF links")
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Expected uniquely named URDF joints")
    children = {name: [] for name in links}
    roots = link_names.copy()
    for joint in joints:
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or parent.get("link") not in link_names:
            raise ValueError(f"Invalid parent link for joint {joint.get('name')}")
        if child is None or child.get("link") not in roots:
            raise ValueError(f"Invalid or repeated child link for joint {joint.get('name')}")
        roots.remove(child.get("link"))
        children[parent.get("link")].append(child.get("link"))
    if len(roots) != 1:
        raise ValueError("Expected one URDF root link")
    pending = list(roots)
    while pending:
        link = pending.pop()
        pending.extend(children.pop(link))
    if children:
        raise ValueError("Disconnected URDF joint cycle")
    meshes = {mesh.get("filename") for mesh in root.iter("mesh")}
    for name in meshes:
        if not name or not (source.parent / name).is_file():
            raise ValueError(f"Missing local URDF mesh: {name}")
    print(f"URDF links={len(links)}, joints={len(joints)}, meshes={len(meshes)}")


def configure_urdf(source, args):
    if not all(math.isfinite(x) and x >= 0 for x in (args.joint_stiffness, args.joint_damping)):
        raise ValueError("Joint stiffness and damping must be finite and nonnegative")
    validate_urdf(source)
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    drive = UrdfConverterCfg.JointDriveCfg
    cfg = UrdfConverterCfg(
        asset_path=str(source),
        fix_base=args.fix_base,
        merge_fixed_joints=args.merge_joints,
        joint_drive=drive(
            gains=drive.PDGainsCfg(stiffness=args.joint_stiffness, damping=args.joint_damping),
            target_type=args.joint_target_type,
        ),
    )
    return cfg, UrdfConverter


def main(argv=None):
    parser = conversion_parser(__doc__)
    parser.add_argument("--merge-joints", action="store_true", help="Merge links connected by fixed joints")
    parser.add_argument("--joint-stiffness", type=float, default=100.0, help="Joint drive stiffness (default 100)")
    parser.add_argument("--joint-damping", type=float, default=1.0, help="Joint drive damping (default 1)")
    parser.add_argument("--joint-target-type", choices=["position", "velocity", "none"], default="position")
    return run_conversion(parser, parser.parse_args(argv), "urdf", configure_urdf)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    main()
