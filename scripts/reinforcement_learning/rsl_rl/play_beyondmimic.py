# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for the two native LW BeyondMimic tasks."""

import argparse
import sys

from robot_lab.rl.rsl_rl_runtime import check_rsl_rl_cli

if __package__:
    from . import cli_args
else:
    import cli_args


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--task", default="")
    args, _ = parser.parse_known_args(argv)
    if not cli_args.is_lw_motion(args.task) and not {"-h", "--help"}.intersection(argv):
        parser.error("Specify the registered LW BeyondMimic leg or wheel --task")
    check_rsl_rl_cli()
    if __package__:
        from . import play
    else:
        import play

    play.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
