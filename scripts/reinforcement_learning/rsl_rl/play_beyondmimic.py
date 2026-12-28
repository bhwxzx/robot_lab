# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for the two native LW BeyondMimic tasks."""

import argparse
import sys

if __package__:
    from . import cli_args, play
else:
    import cli_args
    import play


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--task", default="")
    args, _ = parser.parse_known_args(argv)
    if not cli_args.is_lw_motion(args.task) and not {"-h", "--help"}.intersection(argv):
        parser.error("Specify the registered LW BeyondMimic leg or wheel --task")
    play.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
