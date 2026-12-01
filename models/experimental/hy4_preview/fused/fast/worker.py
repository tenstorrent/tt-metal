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
        self.cwd_snap = None  # the snapshot the cached STOCK programs of "cwd" cells were built under
        self.served = 0
        self.dead = None
        self.floor = None  # the allocator's state with the resident tensors only (an EMPTY program cache)
        self.floor_of = None  # what was resident when it was taken

    # -------------------------------------------------------------------------------------------- device
    def ensure(self, profile: str, cls=None):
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
        elif profile.startswith("mesh"):
            # the 32 chips exactly as conftest.py's ``mesh_device`` fixture opens them for the cold tests
            # (``dict(pb.device_params(), trace_region_size=64 MB)`` on pb.MESH): its own helpers
            import conftest
            from tt_py_test_utils_common.device_params import get_updated_device_params

            from models.experimental.hy4_preview.tt import prefill_bridge as pb

            # (a cell with a profile "mesh:<name>" gives its test's own device parameters: ``mesh_params()``)
            own = (
                cls.mesh_params()
                if hasattr(cls, "mesh_params")
                else dict(pb.device_params(), trace_region_size=64 << 20)
            )
            params = get_updated_device_params(own)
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

        if self.floor is not None:
            # the window's last word on what its requests left behind: an empty program cache against the floor
            try:
                final = self.at_floor()
            except Exception as e:  # noqa: BLE001
                final = dict(restored=None, error=str(e)[:300])
            print(f"[fast] at the window's close, program cache cleared: allocator at its floor: {final}", flush=True)
            self.chan.send({"event": "final", "baseline": final, "served": self.served})
            self.floor = self.floor_of = None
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
        self.cwd_snap = None
        if profile.startswith("mesh"):
            import conftest

            for submesh in device.get_submeshes():
                ttnn.close_mesh_device(submesh)
            ttnn.close_mesh_device(device)
            conftest.reset_fabric(self.fabric_config)
        else:
            ttnn.SetDefaultDevice(self.default_before)
            ttnn.close_device(device)
        self.chan.send({"event": "closed"})

    def resident(self):
        """What is resident now, as a value: per cell its sizes (and whether its weights are up)."""
        return tuple(
            (
                name,
                tuple(sorted(str(k) for k in getattr(cell, "sizes", {}))),
                getattr(cell, "weights", None) is not None,
                cell.resident_sig() if hasattr(cell, "resident_sig") else None,
            )
            for name, cell in sorted(self.cells.items())
        )

    def take_floor(self):
        """A cached program owns DRAM (its kernels' binaries), so "nothing left behind" is only decidable with an empty
        program cache: the floor is the allocator's state with the resident tensors and no cached program."""
        import ttnn

        from . import core

        self.device.clear_program_cache()
        self.cwd_snap = None
        core.collect()
        ttnn.synchronize_device(self.device)
        self.floor, self.floor_of = core.memory_state(self.device), self.resident()

    def at_floor(self) -> dict:
        """Clear the program cache and compare the allocator with the floor."""
        import ttnn

        from . import core

        self.device.clear_program_cache()
        self.cwd_snap = None
        core.collect()
        ttnn.synchronize_device(self.device)
        now = core.memory_state(self.device)
        out = dict(restored=now == self.floor, allocated={k: v[0] for k, v in now.items()})
        if not out["restored"]:
            out.update(floor=self.floor, now=now)
        return out

    def programs(self) -> int:
        count = getattr(self.device, "num_program_cache_entries", None)
        return int(count()) if count is not None else -1

    # -------------------------------------------------------------------------------------------- caches
    def admit(self, cell, candidate) -> dict:
        """Make the program cache fit the candidate. A "path" cell's programs name their kernels by absolute paths
        inside the candidate's snapshot: nothing to do, ever. A "cwd" cell's stock ops name theirs relative to the
        working directory, and the op's program-cache key does not contain it: the cache is cleared whenever the stock
        programs in it were built under another snapshot. (The kernels' ELFs are per snapshot on the disk and in the
        process: no kernel cache is ever cleared.)"""
        out = dict(program_cache_cleared=False)
        if cell.kind == "cwd":
            if self.cwd_snap not in (None, candidate.snap):
                self.device.clear_program_cache()
                out["program_cache_cleared"] = True
                out["why"] = "the cached stock programs were built from another snapshot"
            self.cwd_snap = candidate.snap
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
            reply.update(
                root=candidate.root, bundle=candidate.sha[:16], files=len(candidate.files), snap=candidate.snap
            )
            reply["open_s"] = round(self.ensure(cls.profile, cls), 3)
            cell = self.cells.get(cls.name)
            if cell is None:
                cell = self.cells[cls.name] = cls()
            t0 = time.perf_counter()
            cell.setup(self, opts)
            if self.floor is None or self.floor_of != self.resident():
                self.take_floor()  # (the setup's reference chains go from the program cache with it)
            reply["setup_s"] = round(time.perf_counter() - t0, 3)
            reply["caches"] = self.admit(cell, candidate)
            ttnn.synchronize_device(self.device)
            before = core.memory_state(self.device)
            programs = self.programs()
            scope = core.Scope(self.device)
            result = core.Result()
            reply["_resident"] = self.resident()
            t0 = time.perf_counter()
            # a "cwd" cell's stock ops find the candidate's kernels through the working directory (kernels the snapshot
            # does not hold: TT_METAL_KERNEL_PATH = the server's tree, window.sh); a "path" cell stays at home
            os.chdir(candidate.snap if cell.kind == "cwd" else self.home)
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
                grown = self.programs() - programs
                resident = reply.pop("_resident", None)
                if resident is not None and resident != self.resident():
                    # the request made more RESIDENT (a model cell's weights, loaded at its first build): a new floor
                    self.take_floor()
                    reply["baseline"] = dict(
                        restored=None, residents_grew=True, allocated={k: v[0] for k, v in self.floor.items()}
                    )
                elif after == before:
                    reply["baseline"] = dict(restored=True, allocated={k: v[0] for k, v in after.items()})
                elif grown > 0 and not req.get("strict"):
                    # programs entered the cache and own DRAM: not decidable here (``strict``, a later cached
                    # request of the same candidate, and the window's close decide it)
                    reply["baseline"] = dict(
                        restored=None,
                        grew=dict(
                            programs=grown,
                            **{
                                k: [after[k][0] - before[k][0], after[k][2].split(":")[0]]
                                for k in after
                                if after[k] != before[k]
                            },
                        ),
                        allocated={k: v[0] for k, v in after.items()},
                    )
                else:
                    reply["baseline"] = dict(restored=False, before=before, after=after)
                if req.get("strict"):
                    reply["baseline"] = dict(self.at_floor(), strict=True)
                if reply["baseline"]["restored"] is False:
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
        reply.pop("_resident", None)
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
