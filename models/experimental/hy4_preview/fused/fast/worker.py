# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The WINDOW process of the fast server: the only one that has the device open.

Started by ``window.sh`` (which holds the Galaxy lock on an inherited descriptor) with the number of a socket to the
dispatcher. It opens the device at the first request, keeps every cell's inputs and references resident, serves
requests one after the other and closes the device when told to (``{"op": "close"}``), on ONE SIGTERM (after the
request it is in) or when the dispatcher goes away. JSON lines both ways.

    dispatcher -> worker   {"op": "run", "id", "cell", "root", "mode", "opts"}   |   {"op": "close"}
    worker -> dispatcher   {"event": "hello"} (Python is up, the lock is ours), {"event": "opened", "profile", "s"},
                           {"event": "reply", "id", ...the result...}, {"event": "closed"}

A candidate cannot take the process down by an exception: whatever its Python or its kernels' build raises becomes
the reply's ``error``. A device TIMEOUT ends the window: the reply says ``hang``, no further request is taken, the
process tries the ordinary close and exits with status 3 (the dispatcher writes the BOARD DOWN marker).
"""

from __future__ import annotations

import json
import os
import select
import signal
import socket
import sys
import time
import traceback

T_START = time.time()
TERM = {"flag": False}


def _on_term(signum, frame):
    TERM["flag"] = True


class Channel:
    def __init__(self, fd: int):
        self.sock = socket.socket(fileno=fd)
        self.buf = b""
        self.eof = False

    def send(self, obj: dict):
        try:
            self.sock.sendall((json.dumps(obj) + "\n").encode())
        except OSError:
            self.eof = True

    def recv(self, timeout: float):
        """One message, None when nothing came in ``timeout`` s; sets ``eof`` when the dispatcher is gone."""
        while b"\n" not in self.buf:
            r, _, _ = select.select([self.sock], [], [], timeout)
            if not r:
                return None
            try:
                data = self.sock.recv(1 << 16)
            except OSError:
                data = b""
            if not data:
                self.eof = True
                return None
            self.buf += data
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)


class Session:
    """The open device and what is resident on it."""

    def __init__(self, chan: Channel):
        self.chan = chan
        self.profile = None
        self.device = None
        self.cells = {}
        self.home = os.getcwd()
        self.content = {}  # (cell, root) -> the bundle hash this process last built that root's kernels from
        self.active = {}  # "cwd" cells: cell -> (root, hash) the cached program was built from
        self.served = 0
        self.dead = None

    # -------------------------------------------------------------------------------------------- device
    def ensure(self, profile: str):
        if self.profile == profile:
            return 0.0
        self.close()
        import ttnn

        t0 = time.perf_counter()
        if profile == "chip":
            from tt_py_test_utils_common.device_params import get_updated_device_params

            params = get_updated_device_params({"trace_region_size": 32 << 20})
            self.device = ttnn.CreateDevice(device_id=0, **params)
            self.default_before = ttnn.GetDefaultDevice()
            ttnn.SetDefaultDevice(self.device)  # (as the ``device`` fixture of the cold cells does)
        elif profile == "mesh":
            # the 32 chips exactly as conftest.py's ``mesh_device`` fixture opens them for the cold tests
            # (``dict(pb.device_params(), trace_region_size=64 MB)`` on pb.MESH): its own helpers
            import conftest
            from tt_py_test_utils_common.device_params import get_updated_device_params

            from models.experimental.hy4_preview.tt import prefill_bridge as pb

            params = get_updated_device_params(dict(pb.device_params(), trace_region_size=64 << 20))
            params.pop("require_exact_physical_num_devices", False)
            self.fabric_config = params.pop("fabric_config", None)
            tensix, reliability = params.pop("fabric_tensix_config", None), params.pop("reliability_mode", None)
            manager, router = params.pop("fabric_manager", None), params.pop("fabric_router_config", None)
            conftest.set_fabric(self.fabric_config, reliability, tensix, manager, router)
            self.device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*pb.MESH), **params)
        else:
            raise ValueError(f"profile {profile!r}")
        self.profile = profile
        seconds = time.perf_counter() - t0
        self.chan.send({"event": "opened", "profile": profile, "s": round(seconds, 3)})
        return seconds

    def close(self):
        if self.device is None:
            return
        import ttnn

        from . import core

        for cell in self.cells.values():
            try:
                cell.teardown()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        self.cells.clear()
        core.Candidate.forget_modules()
        core.collect()
        device, profile = self.device, self.profile
        self.device = self.profile = None
        self.content.clear()
        self.active.clear()
        if profile == "mesh":
            import conftest

            for submesh in device.get_submeshes():
                ttnn.close_mesh_device(submesh)
            ttnn.close_mesh_device(device)
            conftest.reset_fabric(self.fabric_config)
        else:
            ttnn.SetDefaultDevice(self.default_before)
            ttnn.close_device(device)
        self.chan.send({"event": "closed"})

    def programs(self) -> int:
        count = getattr(self.device, "num_program_cache_entries", None)
        return int(count()) if count is not None else -1

    # -------------------------------------------------------------------------------------------- caches
    def admit(self, cell, candidate) -> dict:
        """Make the process's caches fit the candidate: what was cleared, and why."""
        import ttnn

        from . import core

        slot = (cell.name, candidate.patterns)  # (a cell whose bundle depends on the request: one entry a bundle)
        key = slot + (candidate.root,)
        known = self.content.get(key)
        changed = known is not None and known != candidate.sha  # (this root's files were edited in place)
        other = cell.kind == "cwd" and self.active.get(slot) not in (None, (candidate.root, candidate.sha))
        out = dict(program_cache_cleared=False, kernel_cache_cleared=False)
        if changed or other:
            self.device.clear_program_cache()
            self.active.clear()  # (every root's programs are gone: made again from the ELFs on disk when asked for)
            out["program_cache_cleared"] = True
            out["why"] = "the root's files changed" if changed else "the cached program was built from another root"
        if changed:
            ttnn.device.ClearKernelCache()
            core.Candidate.forget_modules()
            out["kernel_cache_cleared"] = True
        self.content[key] = candidate.sha
        if cell.kind == "cwd":
            self.active[slot] = (candidate.root, candidate.sha)
        return out

    # -------------------------------------------------------------------------------------------- a request
    def run(self, req: dict) -> dict:
        import ttnn

        from . import core
        from .cells import registry

        t_in = time.perf_counter()
        reply = {"event": "reply", "id": req.get("id"), "cell": req.get("cell"), "mode": req.get("mode")}
        scope = None
        try:
            cells = registry()
            assert req.get("cell") in cells, f"cell {req.get('cell')!r}: not one of {sorted(cells)}"
            cls = cells[req["cell"]]
            mode = req.get("mode", "check")
            assert mode in ("check", "perf", "both"), f"mode {mode!r}"
            opts = cls.parse(req.get("opts") or {})
            candidate = core.Candidate(req["root"], cls.bundle_for(opts) if hasattr(cls, "bundle_for") else cls.bundle)
            reply.update(root=candidate.root, bundle=candidate.sha[:16], files=len(candidate.files))
            reply["open_s"] = round(self.ensure(cls.profile), 3)
            cell = self.cells.get(cls.name)
            if cell is None:
                cell = self.cells[cls.name] = cls()
            t0 = time.perf_counter()
            cell.setup(self, opts)
            reply["setup_s"] = round(time.perf_counter() - t0, 3)
            ttnn.synchronize_device(self.device)
            before = core.memory_state(self.device)
            programs = self.programs()
            reply["caches"] = self.admit(cell, candidate)
            scope = core.Scope(self.device)
            result = core.Result()
            t0 = time.perf_counter()
            os.chdir(candidate.root)
            try:
                cell.run(self, candidate, mode, opts, scope, result)
            finally:
                os.chdir(self.home)
                reply["run_s"] = round(time.perf_counter() - t0, 3)
                reply["lines"] = result.lines
                reply["checks"] = [c for c in result.checks if not c["equal"]][:20]
                reply["comparisons"] = len(result.checks)
                reply["differing"] = sum(1 for c in result.checks if not c["equal"])
                reply["build_s"] = {k: round(v, 3) for k, v in result.build_s.items()}
                if result.times:
                    reply["us"] = result.times
                if result.extra:
                    reply["extra"] = result.extra
            if core.MOCK:
                reply.update(status="mock", equal=None)
            else:
                assert result.checks, "the cell compared nothing"
                reply["equal"] = reply["differing"] == 0
                reply["status"] = "ok" if reply["equal"] else "differ"
            reply["programs"] = [programs, self.programs()]
        except BaseException as e:  # noqa: BLE001 (a candidate's SystemExit must not end the window either)
            text = f"{type(e).__name__}: {e}"
            reply["status"] = "hang" if core.is_hang(text) else "error"
            reply["equal"] = None if reply["status"] == "hang" else False
            # (a tt-metal exception ends in a C++ backtrace: the message is what stands before it)
            reply["error"] = dict(
                type=type(e).__name__,
                message=text.split("\nbacktrace:")[0][-6000:],
                where=traceback.format_exc().split("\nbacktrace:")[0][-3000:],
            )
            traceback.print_exc()
            if reply["status"] == "hang":
                self.dead = text[-400:]
            del e
        if self.dead:
            reply["wall_s"] = round(time.perf_counter() - t_in, 3)
            return reply  # (nothing more is asked of a device that timed out)
        # everything the request allocated goes; then the allocator must be where it was
        try:
            problems = scope.close() if scope is not None else []
            core.collect()
            if "caches" in reply and self.device is not None:
                ttnn.synchronize_device(self.device)
                after = core.memory_state(self.device)
                restored = after == before
                reply["baseline"] = dict(restored=restored, allocated={k: v[0] for k, v in after.items()})
                if not restored:
                    reply["baseline"]["before"] = before
                    reply["baseline"]["after"] = after
                    reply["window_end"] = "the allocator did not return to its state before the request"
            if problems:
                reply["cleanup"] = problems
        except BaseException as e:  # noqa: BLE001
            text = f"{type(e).__name__}: {e}"
            if core.is_hang(text):
                reply["status"], self.dead = "hang", text[-400:]
            reply["cleanup_error"] = text[-2000:]
            reply["window_end"] = "the cleanup after the request failed"
            traceback.print_exc()
        self.served += 1
        reply["wall_s"] = round(time.perf_counter() - t_in, 3)
        reply["served"] = self.served
        return reply


def main() -> int:
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    sys.dont_write_bytecode = True  # (a candidate's root gets no __pycache__ from us)
    chan = Channel(int(sys.argv[1]))
    chan.send({"event": "hello", "pid": os.getpid(), "mock": bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))})
    t0 = time.perf_counter()
    import torch  # noqa: F401

    import ttnn  # noqa: F401

    chan.send({"event": "imported", "s": round(time.perf_counter() - t0, 3)})
    session = Session(chan)
    status = 0
    while not TERM["flag"] and not chan.eof:
        msg = chan.recv(0.25)
        if msg is None:
            continue
        if msg.get("op") == "close":
            break
        if msg.get("op") != "run":
            chan.send({"event": "reply", "id": msg.get("id"), "status": "error", "error": {"message": "unknown op"}})
            continue
        reply = session.run(msg)
        chan.send(reply)
        print(
            f"[fast] request {msg.get('id')}: {json.dumps({k: v for k, v in reply.items() if k != 'lines'})}",
            flush=True,
        )
        for line in reply.get("lines", []):
            print(f"[fast]   {line}", flush=True)
        if session.dead:
            status = 3
            break
    why = "SIGTERM" if TERM["flag"] else "the dispatcher went away" if chan.eof else "close" if not status else "hang"
    print(f"[fast] window ends ({why}) after {session.served} requests, {time.time() - T_START:.1f} s", flush=True)
    try:
        session.close()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        status = status or 4
    print(f"[fast] device closed, exit {status}", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
