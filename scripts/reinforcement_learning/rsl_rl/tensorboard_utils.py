# SPDX-License-Identifier: Apache-2.0
"""Optional loopback TensorBoard worker. Its parent owns the write end of stdin."""

import argparse
import contextlib
import http.client
import json
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

HOST = "127.0.0.1"


def add_dashboard_args(parser):
    parser.add_argument("--tensorboard", action="store_true", help="Serve this experiment on localhost")
    parser.add_argument("--open-tensorboard", action="store_true", help="Also open the dashboard on a desktop")
    parser.add_argument("--tb-port", type=int, help="TensorBoard port (default 6006)")


def dashboard_enabled(parser, options):
    enabled = options.tensorboard or options.open_tensorboard
    if options.tb_port is not None:
        if not enabled:
            parser.error("--tb-port requires --tensorboard or --open-tensorboard")
        if not 1 <= options.tb_port <= 65535:
            parser.error("--tb-port must be between 1 and 65535")
    return enabled and os.environ.get("RANK", "0") == "0"


def experiment_dir(argv):
    """Mirror the native training log root after the project's AMP options are resolved."""
    from isaaclab_rl.entrypoints.backends import train_rsl_rl
    from isaaclab_tasks.utils import resolve_task_config

    import robot_lab.tasks  # noqa: F401

    # Only the native training launcher should invoke an external callback.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--external_callback")
    _, probe = parser.parse_known_args(argv)
    original = sys.argv
    try:
        args = train_rsl_rl._parse_args(probe)
        _, agent = resolve_task_config(args.task, args.agent)
        name = agent.experiment_name if args.experiment_name is None else args.experiment_name
        return (Path("logs/rsl_rl") / name).resolve()
    finally:
        sys.argv = original


def warn(message):
    print(f"[TensorBoard] {message}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def training_dashboard(enabled, options, argv):
    """Run outside the simulator process. EOF also releases the worker on parent exit."""
    worker = None
    if enabled:
        try:
            directory = experiment_dir(argv)
            flag = "--open-tensorboard" if options.open_tensorboard else "--tensorboard"
            worker = subprocess.Popen(
                [sys.executable, "-B", __file__, flag, "--tb-port", str(options.tb_port or 6006), str(directory)],
                stdin=subprocess.PIPE,
                start_new_session=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
        except (Exception, SystemExit) as error:
            warn(f"Dashboard unavailable ({error}). Continuing training.")
    try:
        yield
    finally:
        if worker is not None:
            worker.stdin.close()
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


def existing_logdir(port):
    """Distinguish a free port from a matching dashboard or another service."""
    connection = http.client.HTTPConnection(HOST, port, timeout=1)
    try:
        connection.request("GET", "/data/logdir")
        response = connection.getresponse()
        if response.status == 200:
            return json.loads(response.read(16384))["logdir"]
    except ConnectionRefusedError:
        return None
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
        pass
    finally:
        connection.close()
    return ""


def open_browser(url):
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        warn("No desktop detected. Open the URL manually or use SSH port forwarding.")
        return
    try:
        if not webbrowser.open_new_tab(url):
            warn("Unable to open a browser. Open the URL manually.")
    except Exception as error:
        warn(f"Could not open browser ({error}).")


def serve(directories, port, open_page):
    """Run in a dedicated CPU process. No server is started on an occupied port."""
    paths = [str(Path(directory).resolve()) for directory in directories]
    if len(paths) == 1:
        flag, logdir = "--logdir", paths[0]
    else:
        flag, logdir = "--logdir_spec", f"teacher:{paths[0]},student:{paths[1]}"
    url = f"http://{HOST}:{port}/"
    existing = existing_logdir(port)
    if existing is None:
        from tensorboard import program

        server = program.TensorBoard()
        server.configure(argv=["tensorboard", flag, logdir, "--host", HOST, "--port", str(port), "--load_fast=false"])
        server.launch()  # Daemon thread exits with this worker. No external data server.
        if existing_logdir(port) != logdir:
            raise RuntimeError(f"Could not verify the server on port {port}")
        warn(f"Serving {logdir} at {url}")
    elif existing == logdir:
        warn(f"Reusing {url} for {logdir}")
    else:
        warn(f"Port {port} is in use for another service or log directory. Choose a different --tb-port.")
        return
    if open_page:
        threading.Thread(target=open_browser, args=(url,), daemon=True).start()
    sys.stdin.buffer.read(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_dashboard_args(parser)
    parser.add_argument("directories", nargs="+")
    options = parser.parse_args()
    if len(options.directories) > 2:
        parser.error("Expected one experiment or a teacher and student pair")
    if dashboard_enabled(parser, options):
        try:
            serve(options.directories, options.tb_port or 6006, options.open_tensorboard)
        except (Exception, SystemExit) as error:
            warn(f"Dashboard unavailable ({error}). Continuing training.")
