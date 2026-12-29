#!/usr/bin/env bash
# Run with the active Isaac Lab 3.1 Python environment.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python -B "$script_dir/tools/terrain/export_terrain.py" "$@"
