# SPDX-License-Identifier: Apache-2.0
"""Replay a verified LW reference from frame zero without stepping physics."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion_file", type=Path, required=True)
    parser.add_argument("--robot", choices=["LW_Leg", "LW_Wheel"], required=True)
    parser.add_argument("--physics", choices=["ovphysx", "newton_mjwarp"], default="ovphysx")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--frames", type=int, help="frames per pass, starting at frame zero")
    parser.add_argument("--loops", type=int, default=1, help="number of passes")
    parser.add_argument("--viz", choices=["none", "newton_gl"], default="none")
    parser.add_argument("--capture_dir", type=Path, help="new directory for headless GL keyframes")
    parser.add_argument("--headless", action="store_true", help="disable interactive display")
    args = parser.parse_args(argv)
    if args.headless and args.viz != "none" and not args.capture_dir:
        parser.error("headless visualization requires --capture_dir")

    if __package__:
        from . import lw_motion_io as motion, lw_motion_native as native
    else:
        import lw_motion_io as motion
        import lw_motion_native as native

    reference = motion.read_motion(args.motion_file, args.robot)
    states = native.run(motion.Samples.from_motion(reference), args.robot, args.physics, args.device,
                        frames=args.frames, loops=args.loops, viz=args.viz, capture_dir=args.capture_dir)
    print(f"[LW] replayed {len(states['joint_pos'])} frames x {args.loops}, sha256={reference.sha256}")
    return states


if __name__ == "__main__":
    main()
