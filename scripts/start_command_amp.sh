#!/usr/bin/env bash
set -euo pipefail

# Native RSI is pending. Use --rsi-probability 0 explicitly for zero-RSI runs.
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/start_amp.sh" --command-amp "$@"
