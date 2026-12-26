#!/usr/bin/env bash
set -euo pipefail

# Match the current velocity on reference resets. Use --rsi-probability 0 to disable RSI.
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/start_amp.sh" --command-amp "$@"
