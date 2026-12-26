# SPDX-License-Identifier: BSD-3-Clause
"""Run the native AMP checks with command conditioning and optional reference resets."""

if __name__ == "__main__":
    if __package__:
        from .test_lw_amp_runtime import main
    else:
        from test_lw_amp_runtime import main

    main(command=True)
