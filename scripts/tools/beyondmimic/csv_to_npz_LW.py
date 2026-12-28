# SPDX-License-Identifier: Apache-2.0
"""Convert one LW reference CSV to a checked 50 Hz NPZ in a fresh directory."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_file", type=Path, required=True)
    parser.add_argument("--input_fps", type=int, default=60)
    parser.add_argument("--frame_range", type=int, nargs=2, metavar=("START", "END"),
                        help="1-based inclusive source frames")
    parser.add_argument("--output_name", type=Path, required=True, help="new-folder/name.npz")
    parser.add_argument("--output_fps", type=int, choices=[50], default=50)
    parser.add_argument("--robot", choices=["LW_Leg", "LW_Wheel"], required=True)
    parser.add_argument("--physics", choices=["ovphysx", "newton_mjwarp"], default="ovphysx")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action="store_true", help="accepted for compatibility, conversion is headless")
    args = parser.parse_args(argv)

    if __package__:
        from . import lw_motion_io as motion, lw_motion_native as native
    else:
        import lw_motion_io as motion
        import lw_motion_native as native

    path = motion.check_destination(args.output_name)
    samples, source = motion.read_csv(args.input_file, args.input_fps, args.frame_range, args.output_fps)
    assets = motion.asset_hashes()
    states = native.run(samples, args.robot, args.physics, args.device)
    manifest = motion.publish(path, states, source, args.robot, args.physics, assets)
    print(f"[LW] verified {path} ({len(samples)} frames, sha256={manifest['output']['sha256']})")
    return states


if __name__ == "__main__":
    main()
