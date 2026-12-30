#!/usr/bin/env bash
# 验证或转换项目内置的 LW.urdf。实际转换需要独立的 URDF 导入器。
#
# 示例（仓库根目录，isaaclab-3.1 环境）
#   bash scripts/urdf_to_usd.sh --validate-only
#   bash scripts/urdf_to_usd.sh --output_dir logs/asset_conversion/lw_001
#
# 运行方式
#   --validate-only           只检查输入和配置，不生成 USD
#   --output_dir DIR          转换时必填，也可写 --output-dir。使用机器人资产目录外的新目录，
#                             路径不能经过符号链接或包含 ..，不要传 USD 文件名。
# 可选参数（以下为本脚本的默认值）
#   --joint-stiffness K       关节刚度，非负数，默认 0.0
#   --joint-damping D         关节阻尼，非负数，默认 0.0
#   --joint-target-type TYPE  position（默认）、velocity 或 none
#   --fix-base                固定基座，默认不固定
#   --merge-joints            合并固定关节连接的连杆，默认不合并
#   -h, --help                显示底层转换工具的帮助

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python -B "$script_dir/tools/convert_urdf.py" \
  "$script_dir/../source/robot_lab/data/Robots/LW/LW_description/LW.urdf" \
  --joint-stiffness 0.0 \
  --joint-damping 0.0 \
  --joint-target-type position \
  "$@"
