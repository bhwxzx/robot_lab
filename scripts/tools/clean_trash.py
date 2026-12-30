# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Preview RSL-RL run directories that contain only TensorBoard event files."""

import argparse
import os
import re
import stat
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUN_NAME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}(?:_.+)?")
EVENT_NAME = re.compile(r"events\.out\.tfevents\.[0-9]+\.[a-zA-Z0-9_.-]+\.[0-9]+\.[0-9]+")


@dataclass(frozen=True)
class Candidate:
    experiment: str
    run: str
    directory: tuple[int, ...]
    events: tuple[tuple[str, tuple[int, ...]], ...]

    @property
    def path(self) -> Path:
        return REPO / "logs" / "rsl_rl" / self.experiment / self.run


@contextmanager
def _open_logs(*parts: str):
    """Open each component separately so no ancestor can redirect a scan or removal."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = os.open(REPO, flags)
        stack.callback(os.close, parent)
        folders = []
        for name in ("logs", "rsl_rl", *parts):
            if name in ("", ".", "..") or "/" in name:
                raise ValueError(f"Invalid log directory name {name!r}")
            parent = os.open(name, flags, dir_fd=parent)
            stack.callback(os.close, parent)
            folders.append(parent)
        yield folders


def _protected(folders: list[int]) -> bool:
    # A manifest protects the entire subtree, even if the manifest itself is a broken link.
    for fd in folders:
        try:
            os.stat("SHA256SUMS", dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        return True
    return False


def _subdirectories(*parts: str) -> list[str]:
    with _open_logs(*parts) as folders:
        if _protected(folders):
            return []
        with os.scandir(folders[-1]) as entries:
            return sorted(entry.name for entry in entries if entry.is_dir(follow_symlinks=False))


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _event_stamp(fd: int, name: str) -> tuple[int, ...] | None:
    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return None
    return _stamp(info)


def _snapshot(experiment: str, run: str, folders: list[int]) -> Candidate | None:
    if _protected(folders):
        return None
    fd = folders[-1]
    directory = _stamp(os.fstat(fd))
    names = sorted(os.listdir(fd))
    # Reject the whole run on any other entry, including params, exports, models and unknown files.
    if not names or not all(EVENT_NAME.fullmatch(name) for name in names):
        return None
    events = []
    for name in names:
        stamp = _event_stamp(fd, name)
        if stamp is None:
            return None
        events.append((name, stamp))
    if _stamp(os.fstat(fd)) != directory:
        return None
    return Candidate(experiment, run, directory, tuple(events))


def find_candidates() -> list[Candidate]:
    try:
        experiments = _subdirectories()
    except FileNotFoundError:
        return []  # A fresh checkout has no logs yet.
    candidates = []
    for experiment in experiments:
        for run in _subdirectories(experiment):
            if not RUN_NAME.fullmatch(run):
                continue
            with _open_logs(experiment, run) as folders:
                candidate = _snapshot(experiment, run, folders)
            if candidate is not None:
                candidates.append(candidate)
    return candidates


def _remove_if_unchanged(candidate: Candidate) -> bool:
    with _open_logs(candidate.experiment, candidate.run) as folders:
        parent, fd = folders[-2:]
        if _snapshot(candidate.experiment, candidate.run, folders) != candidate:
            return False
        # Never remove recursively. Stop if another writer adds files between removals.
        remaining = {name for name, _ in candidate.events}
        for name, stamp in candidate.events:
            if set(os.listdir(fd)) != remaining or _protected(folders) or _event_stamp(fd, name) != stamp:
                return False
            os.unlink(name, dir_fd=fd)
            remaining.remove(name)
        current = os.stat(candidate.run, dir_fd=parent, follow_symlinks=False)
        if not os.path.samestat(current, os.fstat(fd)):
            return False
        os.rmdir(candidate.run, dir_fd=parent)
        return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--apply", action="store_true", help="Ask for confirmation before removing the listed runs.")
    args = parser.parse_args(argv)
    try:
        candidates = find_candidates()
    except OSError as error:
        print(f"Cannot safely scan RSL-RL logs. {error}", file=sys.stderr)
        return 1

    count = len(candidates)
    print(f"Found {count} event-only {'run' if count == 1 else 'runs'} under {REPO / 'logs' / 'rsl_rl'}.")
    for candidate in candidates:
        size = len(candidate.events)
        print(f"  {str(candidate.path)!r} ({size} event {'file' if size == 1 else 'files'})")
    if not args.apply or not candidates:
        print("No files changed.")
        return 0

    if not sys.stdin.isatty():
        print("Confirmation requires an interactive terminal.", file=sys.stderr)
        return 1
    try:
        answer = input("Stop any writers first. Type DELETE to remove all listed runs: ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer != "DELETE":
        print("Cancelled. No files changed.")
        return 0

    status = 0
    for candidate in candidates:
        try:
            if _remove_if_unchanged(candidate):
                print(f"Removed {str(candidate.path)!r}.")
            else:
                print(f"Contents changed. Stopped cleanup of {str(candidate.path)!r}.", file=sys.stderr)
                status = 1
        except OSError as error:
            print(f"Could not finish cleanup of {str(candidate.path)!r}. {error}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
