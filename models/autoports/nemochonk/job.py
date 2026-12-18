"""Run a committed module on an idle QB2 with timeout and hang diagnostics."""

import argparse
import datetime
import fcntl
import hashlib
import os
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = HERE / ".work"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def idle():
    nodes = sorted(Path("/dev/tenstorrent").glob("[0-9]"))
    assert len(nodes) == 4
    status = sp.run(["lsof", "-w", *nodes], capture_output=True, text=True)
    if status.returncode != 1 or status.stdout or status.stderr:
        raise RuntimeError(f"Cannot confirm idle devices {status.stdout} {status.stderr}")


@contextmanager
def sources():
    """Stable include path for the JIT, fresh exclusive export for every job."""
    tag = hashlib.sha256(os.fsencode(ROOT)).hexdigest()[:16]
    directory = Path(tempfile.gettempdir()) / f"nemochonk-{tag}"
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        # Leave a stale directory or another process's files untouched.
        with tempfile.TemporaryDirectory(prefix="nemochonk-") as other:
            yield Path(other)
        return
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


def inspect_output(path):
    tail = ""
    unclean = False
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("Server exit -") or any(
                term in line
                for term in ("TT_FATAL", "TT_THROW", "TT_ASSERT", "force killing remaining process EngineCore")
            ):
                unclean = True
            tail = (tail + line)[-2400:]
    print(tail)
    return unclean


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--stall", type=int, default=180)
    p.add_argument("module")
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    os.chdir(ROOT)
    WORK.mkdir(exist_ok=True)
    lock = (WORK / "job.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    idle()
    rev = sp.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    name = f"{int(time.time())}-{rev[:10]}"
    snapshot = WORK / name
    snapshot.mkdir()
    # Separate transient sources from persistent logs so cleanup cannot race
    # repository-wide static analysis on the next commit.
    plugin = ROOT.parent / "vllm-tt-plugin"
    if (plugin / ".git").exists():
        (snapshot / "plugin_commit.txt").write_text(
            sp.check_output(["git", "-C", plugin, "rev-parse", "HEAD"], text=True)
        )
    with sources() as source:
        return execute(a, rev, name, snapshot, source)


@contextmanager
def stop_requests():
    """Defer terminal signals while the supervisor owns the device session."""
    signals = (signal.SIGINT, signal.SIGTERM)
    requested = False
    sent = None

    def request(signum, frame):
        nonlocal requested
        requested = True

    def expired(proc):
        nonlocal sent
        if requested and sent is None:
            # Match check_server. Only the application parent initiates
            # shutdown so its engine can finish outstanding work.
            sent = time.monotonic()
            proc.send_signal(signal.SIGINT)
        return sent is not None and time.monotonic() - sent >= 90

    previous = {s: signal.signal(s, request) for s in signals}
    try:
        yield expired
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def execute(a, rev, name, snapshot, source):
    archive = sp.check_output(["git", "archive", rev, HERE.relative_to(ROOT)])
    sp.run(["tar", "-xf", "-"], cwd=source, input=archive, check=True)
    env = dict(os.environ, TT_METAL_HOME=str(ROOT), PYTHONPATH=f"{source}:{ROOT}", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-m", "models.autoports.nemochonk." + a.module, *a.args]
    log = snapshot / "output.log"
    with stop_requests() as stop_expired, (WORK / "jobs.log").open("a", buffering=1) as jobs, log.open("w") as out:
        print(now(), rev, name, cmd, file=jobs)
        print(log, flush=True)
        proc = sp.Popen(cmd, cwd=snapshot, env=env, stdout=out, stderr=sp.STDOUT, start_new_session=True)
        start = time.monotonic()
        try:
            while proc.poll() is None:
                if (
                    stop_expired(proc)
                    or time.monotonic() - start > a.timeout
                    or time.time() - log.stat().st_mtime > a.stall
                ):
                    print(now(), "watchdog", file=jobs)
                    try:
                        diag = sp.Popen([sys.executable, "tools/tt-triage.py"], stdout=out, stderr=sp.STDOUT, env=env)
                        diag.wait(timeout=30)
                    except sp.TimeoutExpired:
                        print("triage timed out", file=jobs)
                        # A power-state ioctl can block until the holder exits.
                        diag.kill()
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        diag.wait(timeout=30)
                    break
                time.sleep(1)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            print(now(), name, proc.returncode, file=jobs)
            idle()
        unclean = inspect_output(log)
        if proc.returncode < 0 or unclean:
            print(now(), "unclean exit, resetting QB2", file=jobs)
            sp.run([Path.home() / ".tenstorrent-venv/bin/tt-smi", "-r"], timeout=120, check=True)
            time.sleep(60)
            idle()
        return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
