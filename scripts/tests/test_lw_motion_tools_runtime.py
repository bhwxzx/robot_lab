# SPDX-License-Identifier: Apache-2.0
"""Bounded Native CLI acceptance for two LW motions, two backends and four cases."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

REFERENCES = {
    "LW_Leg": "leg_to_wheel/2026-10-08/leg_to_wheel_transform_50hz.npz",
    "LW_Wheel": "wheel_to_leg/2026-10-23/wheel_to_leg_transform_50hz.npz",
}
LIMITS = dict(joint_pos=2e-6, joint_vel=6e-5, body_pos_w=2e-4, body_quat_w=2e-4,
              body_lin_vel_w=2e-3, body_ang_vel_w=2e-3, root_position=1e-6, quaternion_norm=1e-5)


def compare(observed, reference):
    """Euclidean vector errors and sign-invariant geodesic angles in radians."""
    if set(observed) != set(reference) or set(observed) != set(LIMITS) - {"root_position", "quaternion_norm"}:
        raise ValueError("missing LW states")
    def norm(x):
        return np.linalg.norm(x, axis=-1)

    errors = {}
    for field, value in observed.items():
        expected = reference[field]
        if (value.shape != expected.shape or value.dtype != np.float32 or not np.isfinite(value).all()
                or not np.isfinite(expected).all()):
            raise ValueError(f"invalid {field}")
        a, b = value.astype(np.float64), expected.astype(np.float64)
        if field == "body_quat_w":
            errors["quaternion_norm"] = np.maximum(abs(norm(a) - 1), abs(norm(b) - 1))
            if (norm(a) == 0).any() or (norm(b) == 0).any():
                raise ValueError("zero quaternion")
            a /= norm(a)[..., None]
            b /= norm(b)[..., None]
            chord = np.minimum(norm(a - b), norm(a + b))
            errors[field] = 4 * np.arcsin(np.clip(chord / 2, 0, 1))
        else:
            errors[field] = abs(a - b) if field.startswith("joint_") else norm(a - b)
    errors["root_position"] = errors["body_pos_w"][:, :1]
    result = {}
    for name, values in errors.items():
        frame, channel = np.unravel_index(values.argmax(), values.shape)
        result[name] = dict(max=float(values.max()), rms=float(np.sqrt(np.mean(np.square(values)))),
                            frame=int(frame), channel=int(channel), limit=LIMITS[name],
                            passed=bool(values.max() <= LIMITS[name]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["convert", "original", "same", "cross"], required=True)
    parser.add_argument("--robot", choices=REFERENCES, required=True)
    parser.add_argument("--physics", choices=["ovphysx", "newton_mjwarp"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    if (not __debug__ or bool(args.generated) != (args.case in ("same", "cross"))
            or (args.capture and args.case != "original")):
        parser.error("invalid migration case")
    out = args.output.resolve()
    if out.parent.parent != Path("logs/isaac_migration").resolve() or not out.parent.name.startswith("phase8-4-"):
        parser.error("expected an independent phase 8.4 evidence folder")
    if subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"],
                               text=True).strip():
        raise RuntimeError("GPU is busy")

    from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES
    from scripts.tools.beyondmimic import csv_to_npz_LW as convert, replay_npz_LW as replay

    def load(path):
        motion = replay.read_motion(path, args.robot)
        assert motion.time_step_total == 170 and motion.fps == 50
        return {k: getattr(motion, k).numpy() for k in replay.SHAPES}

    def identity(path):
        return dict(path=str(path.resolve()), sha256=convert.digest(path))

    root = Path("source/robot_lab/robot_lab/datasets/LW/motion_beyondmimic/se3_trajopt")
    reference = root / REFERENCES[args.robot]
    csv = reference.with_name(reference.name.replace("_50hz.npz", "_60hz.csv"))
    expected = load(reference)
    path = args.generated or reference
    if args.case == "convert":
        path = out / "product" / reference.name
    elif args.generated:
        manifest = json.loads(path.with_name("conversion_manifest.json").read_bytes())
        assert path.resolve().is_relative_to(out.parent) and manifest["robot"] == args.robot
        assert manifest["physics"] in replay.BACKENDS and (manifest["physics"] == args.physics) == (args.case == "same")
        assert manifest["input"]["sha256"] == convert.digest(csv) and manifest["input"]["frame_range"] == [1, 204]
        assert manifest["robot_usd_files_sha256"] == convert.asset_hashes()
    out.mkdir()
    cli = ["--robot", args.robot, "--physics", args.physics, "--device", "cuda:0", "--headless"]
    if args.case == "convert":
        cli += ["--input_file", str(csv), "--output_name", str(path)]
        states = convert.main(cli)
    else:
        cli += ["--motion_file", str(path)]
        if args.capture:
            cli += ["--viz", "newton_gl", "--capture_dir", str(out / "images")]
        states = replay.main(cli)
    with (out / "states.npz").open("xb") as stream:
        np.savez(stream, **states)
    actual = load(path)
    if args.case == "convert":
        assert all(np.array_equal(states[k], actual[k]) for k in actual)
    assert not any(k == "omni.kit" or k.startswith("omni.kit.") for k in sys.modules)
    comparisons = dict(original=compare(states, expected), product=compare(states, actual))
    # Keep the historical comparison visible even for cross-replay of a NEW product.
    # The playback target for those cases is the input file, not the old asset.
    target = "original" if args.case in ("convert", "original") else "product"
    passed = all(entry["passed"] for entry in comparisons[target].values())
    images = [identity(p) for p in sorted((out / "images").glob("frame-*.png"))]
    assert len(images) == (5 if args.capture else 0)
    report = dict(case=args.case, robot=args.robot, physics=args.physics, cli=cli, frames=170, physics_steps=0,
                  joint_names=list(LW_JOINT_NAMES), body_names=list(LW_BODY_NAMES), csv=identity(csv),
                  reference=identity(reference), motion=identity(path), manifest=identity(path.with_name("conversion_manifest.json")),
                  assets=convert.asset_hashes(), states=identity(out / "states.npz"), images=images,
                  comparisons=comparisons, target=target, passed=passed,
                  historical_match=all(v["passed"] for v in comparisons["original"].values()))
    with (out / "result.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not passed:
        raise ValueError({(target, k): v for k, v in comparisons[target].items() if not v["passed"]})
    print(f"[PASS] {args.robot} {args.physics} {args.case}, frames 0..169")


if __name__ == "__main__":
    main()
