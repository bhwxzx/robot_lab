#!/usr/bin/env bash
# 在 CPU 上导出 LW 的 4×4 粗糙地形，生成 16 位 PNG 高度图和 MuJoCo 地形参数文件。
#
# 示例（仓库根目录，isaaclab-3.1 环境）
#   bash scripts/export_terrain.sh --output_dir logs/terrain/lw_rough_001
#   bash scripts/export_terrain.sh --output_dir logs/terrain/lw_rough_002 --resolution 0.04 --seed 7
#
# 必填参数
#   --output_dir DIR          指定尚不存在的新目录，路径不能经过符号链接或包含 ..
# 可选参数
#   --resolution METERS       最大采样间距（米），正数，默认 0.02。间距越小，高度图越大。
#   --seed N                  地形种子，0～4294967295 的整数，默认 42
#   -h, --help                显示帮助并退出

# Run with the active Isaac Lab 3.1 Python environment.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python -B "$script_dir/tools/terrain/export_terrain.py" "$@"
