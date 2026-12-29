#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python -B "$script_dir/tools/convert_urdf.py" \
  "$script_dir/../source/robot_lab/data/Robots/LW/LW_description/LW.urdf" \
  --joint-stiffness 0.0 \
  --joint-damping 0.0 \
  --joint-target-type position \
  "$@"
