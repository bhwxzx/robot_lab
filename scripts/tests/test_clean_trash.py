# SPDX-License-Identifier: Apache-2.0
"""Test cleanup with an in-memory log tree and mocked removal calls."""

import io
import os
import stat
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts.tools import clean_trash

REPO = Path("/checkout")
LOGS = REPO / "logs"
ROOT = LOGS / "rsl_rl"
EXPERIMENT = ROOT / "LW_wheel_flat_roa"
RUN = EXPERIMENT / "2026-12-14_12-57-49_trial"
EVENT = "events.out.tfevents.1798079905.host.736948.0"


class CleanupTests(unittest.TestCase):
    def setUp(self):
        # Paths stand in for open directory descriptors. No operation reaches the host filesystem.
        self.nodes = {}
        for folder in (REPO, LOGS, ROOT, EXPERIMENT, RUN):
            self.add(folder, stat.S_IFDIR)
        self.add(RUN / EVENT)
        self.enterContext(patch.object(clean_trash, "REPO", REPO))
        self.fs = self.enterContext(patch.object(clean_trash, "os", spec=os))
        self.fs.O_RDONLY = os.O_RDONLY
        self.fs.O_DIRECTORY = os.O_DIRECTORY
        self.fs.O_NOFOLLOW = os.O_NOFOLLOW
        self.fs.path = os.path
        self.fs.open.side_effect = self.open_directory
        self.fs.fstat.side_effect = self.nodes.__getitem__
        self.fs.stat.side_effect = self.lookup
        self.fs.listdir.side_effect = lambda fd: [p.name for p in self.nodes if p.parent == fd]
        self.fs.scandir.side_effect = self.scan
        self.fs.unlink.side_effect = lambda name, *, dir_fd: self.nodes.pop(dir_fd / name)
        self.prompt = self.enterContext(patch("builtins.input", return_value="DELETE"))
        self.tty = self.enterContext(patch.object(clean_trash.sys.stdin, "isatty", return_value=True))

    def add(self, path, mode=stat.S_IFREG):
        self.nodes[path] = SimpleNamespace(
            st_mode=mode, st_dev=1, st_ino=len(self.nodes), st_nlink=1, st_size=40, st_mtime_ns=1, st_ctime_ns=1
        )

    def lookup(self, name, *, dir_fd, follow_symlinks):
        self.assertFalse(follow_symlinks)
        path = dir_fd / name
        if path not in self.nodes:
            raise FileNotFoundError(path)
        return self.nodes[path]

    def open_directory(self, name, flags, *, dir_fd=None):
        self.assertTrue(flags & os.O_NOFOLLOW)
        self.assertTrue(flags & os.O_DIRECTORY)
        path = name if dir_fd is None else dir_fd / name
        if path not in self.nodes:
            raise FileNotFoundError(path)
        if not stat.S_ISDIR(self.nodes[path].st_mode):
            raise NotADirectoryError(path)
        return path

    def scan(self, fd):
        entries = []
        for path, info in self.nodes.items():
            if path.parent == fd:
                is_dir = Mock(return_value=stat.S_ISDIR(info.st_mode))
                entries.append(SimpleNamespace(name=path.name, is_dir=is_dir))
        return nullcontext(entries)

    def cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            status = clean_trash.main(list(args))
        return status, out.getvalue()

    def assert_no_removal(self):
        self.fs.unlink.assert_not_called()
        self.fs.rmdir.assert_not_called()

    def test_preview_only_lists_runs_under_repository_rsl_rl(self):
        for other in (LOGS / "isaac_migration", LOGS / "asset_conversion", EXPERIMENT / "backup", RUN / "extra"):
            self.add(other, stat.S_IFDIR)
            self.add(other / EVENT)
        # A subdirectory disqualifies the run, including one containing only events.
        self.assertEqual(clean_trash.find_candidates(), [])
        del self.nodes[RUN / "extra" / EVENT], self.nodes[RUN / "extra"]
        status, output = self.cli()
        self.assertEqual(status, 0)
        self.assertIn(str(RUN), output)
        self.assertIn("Found 1 ", output)
        self.prompt.assert_not_called()
        self.assert_no_removal()

    def test_fresh_checkout_and_empty_runs(self):
        del self.nodes[RUN / EVENT]
        self.assertEqual(self.cli("--apply")[0], 0)
        del self.nodes[LOGS]
        self.assertEqual(self.cli("--apply")[0], 0)
        self.prompt.assert_not_called()
        self.assert_no_removal()

    def test_single_checkpoint_snapshots_exports_and_unknown_entries_protect_whole_run(self):
        for name in ("model_0.pt", "policy.onnx", "run.json", "SHA256SUMS", "notes", "events.out.tmp", EVENT + ".pt"):
            with self.subTest(name=name):
                self.add(RUN / name)
                self.assertEqual(clean_trash.find_candidates(), [])
                del self.nodes[RUN / name]
        for name in ("params", "exported", "git", "rank_1"):
            with self.subTest(name=name):
                self.add(RUN / name, stat.S_IFDIR)
                self.assertEqual(clean_trash.find_candidates(), [])
                del self.nodes[RUN / name]

    def test_ancestor_manifest_protects_all_descendants(self):
        for parent in (LOGS, ROOT, EXPERIMENT):
            with self.subTest(parent=parent):
                self.add(parent / "SHA256SUMS")
                self.assertEqual(clean_trash.find_candidates(), [])
                del self.nodes[parent / "SHA256SUMS"]

    def test_links_and_special_entries_are_never_candidates(self):
        for path in (LOGS, ROOT, EXPERIMENT, RUN, RUN / EVENT):
            with self.subTest(path=path):
                old = self.nodes[path]
                self.add(path, stat.S_IFLNK)
                self.assertEqual(self.cli("--apply")[0], 1 if path in (LOGS, ROOT) else 0)
                self.nodes[path] = old
        for mode in (stat.S_IFIFO, stat.S_IFDIR):
            self.add(RUN / EVENT, mode)
            self.assertEqual(clean_trash.find_candidates(), [])
        self.add(RUN / EVENT)
        self.nodes[RUN / EVENT].st_nlink = 2
        self.assertEqual(clean_trash.find_candidates(), [])
        self.prompt.assert_not_called()
        self.assert_no_removal()

    def test_reject_other_roots_path_traversal_and_abbreviated_apply(self):
        for arg in ("../logs", "/tmp", "--app", "--apply=yes"):
            with self.subTest(arg=arg), self.assertRaises(SystemExit) as error:
                self.cli(arg)
            self.assertEqual(error.exception.code, 2)
        for part in ("", ".", "..", "../other", "/outside"):
            with self.subTest(part=part), self.assertRaises(ValueError):
                clean_trash._subdirectories(part)
        self.prompt.assert_not_called()
        self.assert_no_removal()

    def test_apply_requires_explicit_interactive_confirmation(self):
        self.tty.return_value = False
        self.assertEqual(self.cli("--apply")[0], 1)
        self.prompt.assert_not_called()
        self.tty.return_value = True
        self.prompt.side_effect = ["", "y", EOFError(), KeyboardInterrupt()]
        for _ in range(4):
            self.assertEqual(self.cli("--apply")[0], 0)
        self.assert_no_removal()

    def test_changes_during_confirmation_block_removal(self):
        def change(path, mode):
            self.add(path, mode)
            return "DELETE"

        for path, mode in (
            (RUN / "model_1.pt", stat.S_IFREG),
            (EXPERIMENT / "SHA256SUMS", stat.S_IFREG),
            (RUN / EVENT, stat.S_IFLNK),
            (RUN, stat.S_IFLNK),
            (EXPERIMENT, stat.S_IFLNK),
            (RUN / EVENT, stat.S_IFREG),
            (RUN, stat.S_IFDIR),
        ):
            with self.subTest(path=path, mode=mode), patch.dict(self.nodes):
                self.prompt.side_effect = lambda _, p=path, m=mode: change(p, m)
                self.assertEqual(self.cli("--apply")[0], 1)
        self.assert_no_removal()

    def test_event_modified_in_place_during_confirmation(self):
        def append_event(_):
            self.nodes[RUN / EVENT].st_mtime_ns += 1
            return "DELETE"

        self.prompt.side_effect = append_event
        self.assertEqual(self.cli("--apply")[0], 1)
        self.assert_no_removal()

    def test_confirmed_removal_only_targets_previewed_event_names_and_empty_run(self):
        second = EVENT[:-1] + "1"
        self.add(RUN / second)
        self.assertEqual(self.cli("--apply")[0], 0)
        self.prompt.assert_called_once()
        self.assertEqual(self.fs.unlink.call_args_list, [call(EVENT, dir_fd=RUN), call(second, dir_fd=RUN)])
        self.fs.rmdir.assert_called_once_with(RUN.name, dir_fd=EXPERIMENT)

    def test_new_checkpoint_stops_cleanup_before_second_event(self):
        second = EVENT[:-1] + "1"
        self.add(RUN / second)

        def concurrent_write(name, *, dir_fd):
            self.nodes.pop(dir_fd / name)
            self.add(RUN / "model_0.pt")

        self.fs.unlink.side_effect = concurrent_write
        self.assertEqual(self.cli("--apply")[0], 1)
        self.fs.unlink.assert_called_once_with(EVENT, dir_fd=RUN)
        self.fs.rmdir.assert_not_called()
        self.assertIn(RUN / second, self.nodes)
        self.assertIn(RUN / "model_0.pt", self.nodes)

    def test_late_arrival_prevents_rmdir_without_recursive_fallback(self):
        self.fs.rmdir.side_effect = OSError("Directory not empty")
        self.assertEqual(self.cli("--apply")[0], 1)
        self.fs.unlink.assert_called_once_with(EVENT, dir_fd=RUN)
        self.fs.rmdir.assert_called_once_with(RUN.name, dir_fd=EXPERIMENT)


if __name__ == "__main__":
    unittest.main()
