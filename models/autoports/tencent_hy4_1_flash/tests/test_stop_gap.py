# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The limits of the server's waits for the devices, when the process stands still and when the devices really are silent. Host only: no boards.

  python tests/test_stop_gap.py

stand   eng_loop_tokens (tt/engram/engram.cpp) while the whole process is stopped (SIGSTOP) for longer than the limit; its parent plays the devices, which go on, and writes
        the next line into the pinned page meanwhile. The threads that answer stand too, so a limit by the clock alone runs out with the answer microseconds away.
settle  OneUser.settle (tt/backend.py), held behind its look for longer than the limit, the feed answered meanwhile.
silent  both, when nobody answers: they must still end, at the limit.
report  DeviceBackend._wait with the plugin's two threads running into their limits at about the same time, either one first; the process ends with the first exception that
        gets out, as hard as it can. The report must be complete by then. And when the report itself hangs, the process must still end.
Each with the code as it was planted first: the fault has to be seen. tt/backend.py is read, not imported: that would open the boards."""
import ast
import collections
import ctypes as C
import os
import signal
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E

ROOT = Path(E.HERE).parent
# (now, as it was)
CPP = [("    double at = now_us(), left = timeout_us;\n", "    const double end = now_us() + timeout_us;\n"),
       ("        const double now = now_us();\n        left -= std::min(now - at, 1e5), at = now;", "        const double now = now_us();"),
       ("        const bool late = left < 0;\n", "        const bool late = now > end;\n")]  # fmt: skip
SETTLE = [("            left, at = left - min(now - at, 0.1), now\n", ""),
          ("            if self.loop.failed or left < 0:\n", "            if self.loop.failed or time.monotonic() - at > left:\n")]  # fmt: skip
WRAP = [("self._wait(lambda: self.spec.decode(step))", "self.spec.decode(step)")]
WAITS = [("self.reporting.acquire(timeout=self.REPORT_S)", "not self.reported and self.reporting.acquire()")]


def old(src, pairs):
    for a, b in pairs:
        assert src.count(a) == 1, f"not where this test expects it: {a}"
        src = src.replace(a, b)
    return src


def method(src, cls, name, **names):
    """one method out of a file's source"""
    f = next(f for c in ast.parse(src).body if isinstance(c, ast.ClassDef) and c.name == cls for f in c.body if isinstance(f, ast.FunctionDef) and f.name == name)
    ns = dict(names)
    exec(compile(ast.Module([f], []), name, "exec"), ns)
    return ns[name]


def opened(so=None):
    """a token loop without boards, behind its first feed"""
    if so:
        first, new = E.lib(), C.CDLL(str(so))
        for k in [k for k in dir(first) if k.startswith("eng_")]:
            getattr(new, k).restype, getattr(new, k).argtypes = getattr(first, k).restype, getattr(first, k).argtypes
        E._lib = new
    tab = E.Tables(ram=False, populate=False, keep_warm=0)
    lp = E.TokenLoop(tab, [], [(0, 0, 0, 0, 0)] * 4)
    lp.reload(1, np.full((16, 3), 5, np.int32), [1] * 16)
    lp.play(1)
    return tab, lp


# ---- stand, silent
CHILD = """
import sys, time
import numpy as np
from models.autoports.tencent_hy4_1_flash.tests import test_stop_gap as G
tab, lp = G.opened(sys.argv[1])
G.E.lib().test_host.restype, G.E.lib().test_host.argtypes = G.C.c_uint64, [G.C.c_void_p]
print(G.E.lib().test_host(lp.h), flush=True)
for f in range(2, 2 + int(sys.argv[2])):
    sys.stdin.readline()
    print("waiting", flush=True)
    t0 = time.monotonic()
    try:
        r = "right" if (lp.tokens(f, float(sys.argv[3])) == np.arange(16) + f).all() else "wrong"
    except (KeyError, TimeoutError) as e:
        r = type(e).__name__
    print(r, time.monotonic() - t0, flush=True)
    while lp.served < f:
        time.sleep(1e-3)
"""
HOST = '\nextern "C" uint64_t test_host(void* lp) { return (uint64_t)((Loop*)lp)->host; }\n'


class Vec(C.Structure):
    _fields_ = [("base", C.c_void_p), ("len", C.c_size_t)]


def waits(so, n, limit_s=0.3, stop_s=0.5):
    """one process, n waits; stop_s 0: silent devices, one wait -> [(how it ended, s)]"""
    libc, got = C.CDLL(None, use_errno=True), []
    p = subprocess.Popen([sys.executable, "-c", CHILD, str(so), str(n), str(limit_s)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        host = int(p.stdout.readline())
        for f in range(2, 2 + n):
            p.stdin.write("go\n"), p.stdin.flush()
            p.stdout.readline()
            if stop_s:
                time.sleep(limit_s / 5)
                os.kill(p.pid, signal.SIGSTOP)
                os.waitpid(p.pid, os.WUNTRACED)
                w = C.create_string_buffer(struct.pack("<16I", *[(f & 0x7FFF) << 17 | (i + f) for i in range(16)]), 64)
                a, b = Vec(C.addressof(w), 64), Vec(host, 64)
                if libc.process_vm_writev(p.pid, C.byref(a), 1, C.byref(b), 1, 0) != 64:
                    raise OSError(C.get_errno(), "process_vm_writev")
                time.sleep(stop_s)
                os.kill(p.pid, signal.SIGCONT)
            r = p.stdout.readline().split()
            got.append((r[0], float(r[1])))
    finally:
        p.kill(), p.wait()
    return got


def stand():
    fail = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, planted in (("planted", True), ("now", False)):
            src = Path(E.HERE, "engram.cpp").read_text()
            Path(tmp, f"{name}.cpp").write_text((old(src, CPP) if planted else src) + HOST)
            so = f"{tmp}/{name}.so"
            subprocess.check_call([str(Path(E.HERE) / "build.sh"), so, f"{tmp}/{name}.cpp"])
            with ThreadPoolExecutor(4) as pool:
                got = [x for r in pool.map(lambda _: waits(so, 12), range(4)) for x in r]
            ends = collections.Counter(x[0] for x in got)
            (how, s), = waits(so, 1, 0.3, 0)
            ok = ends["TimeoutError"] > 0 if planted else ends["right"] == len(got)
            quiet = how == "TimeoutError" and 0.29 < s < 1.5
            fail += (not ok) + (not quiet)
            print(f"RES {'ok   ' if ok else 'WRONG'} stand, {'as it was, planted' if planted else 'as it is'}: limit 0.3 s, stopped for 0.5 s in each of {len(got)} waits: {dict(ends)}", flush=True)
            print(f"RES {'ok   ' if quiet else 'WRONG'} silent devices, {name}: {how} after {s:.2f} s of 0.3 s", flush=True)
    return fail


def settle():
    fail, now = 0, (ROOT / "backend.py").read_text()
    for name, src in (("planted", old(now, SETTLE)), ("now", now)):
        f = method(src, "OneUser", "settle", time=time)
        for answered in (True, False):

            class Loop:
                failed, n = False, 0

                @property
                def served(self):
                    v = self.n
                    if answered and not v:
                        self.n = 7  # right behind the look
                        time.sleep(0.3)
                    return v

            t0 = time.monotonic()
            try:
                f(types.SimpleNamespace(loop=Loop(), feed=7), 0.2)
                r = "goes on"
            except RuntimeError as e:
                r = f"ends the server, {e}"
            s = time.monotonic() - t0
            ok = r.startswith("ends") and 0.19 < s < 1.5 if not answered else (r == "goes on") == (name == "now")
            fail += not ok
            print(f"RES {'ok   ' if ok else 'WRONG'} settle, {name}, {'answered while held for 0.3 s behind the look' if answered else 'never answered'}, limit 0.2 s: {r} [{s:.2f} s]", flush=True)
    return fail


# ---- report
SERVER = """
import collections, os, subprocess, sys, threading, time, types
import numpy as np
from models.autoports.tencent_hy4_1_flash.tests import test_stop_gap as G
src, first, top, limit = open(sys.argv[1]).read(), sys.argv[2], sys.argv[3], float(sys.argv[4])
names = dict(collections=collections, os=os, subprocess=subprocess, sys=sys, time=time, np=np, __file__=top + "/tt/backend.py")
B = type("B", (), {n: G.method(src, "DeviceBackend", n, **names) for n in ("decode", "read_end", "_wait", "_report", "_count")})
B.REPORT_S = limit
b = B()
b.counts, b.last_ops, b.reported, b.reporting, b.rows = {}, collections.deque([("round", 7), ("round", 8)]), False, threading.Lock(), None
b.arena = types.SimpleNamespace(now="verify", l1=types.SimpleNamespace(buffer_address=lambda: 4096))
def late(who):
    def f(*a):
        time.sleep(0.2 if who == first else 0.5)
        raise TimeoutError(f"feed 9: no tokens; seen by {who}")
    return f
b.spec = types.SimpleNamespace(decode=late("steps"), token=late("reader"))
def thread(f):
    try:
        f()
    except BaseException as e:
        sys.stderr.write(f"END by {e}\\n"); sys.stderr.flush()
        os._exit(3)  # nothing is waited for
threading.Thread(target=thread, args=(lambda: b.read_end(dict(want="token", ticket=1, out=np.zeros(1, np.int32))),)).start()
thread(lambda: b.decode(types.SimpleNamespace(reload=None, bucket=1, want="token")))
"""


def report():
    fail, now = 0, (ROOT / "backend.py").read_text()
    n = sum(int(p.split(chr(34))[0]) for p in now.split('["timeout", "')[1:])  # the limits of its parts
    limit = next(ast.literal_eval(a.value) for c in ast.parse(now).body if isinstance(c, ast.ClassDef) for a in c.body if isinstance(a, ast.Assign) and a.targets[0].id == "REPORT_S")
    print(f"RES {'ok   ' if limit > n else 'WRONG'} report: the other thread waits {limit:.0f} s at most, the report takes {n} s at most", flush=True)
    fail += limit <= n
    with tempfile.TemporaryDirectory() as tmp:
        for f, s in (("tools/l1dump.py", 0.3), ("tools/triage/triage.py", 1.0), ("slow/tools/triage/triage.py", 30.0)):
            Path(tmp, f).parent.mkdir(parents=True, exist_ok=True)
            Path(tmp, f).write_text(f"import time\nprint('begin', __file__, flush=True)\ntime.sleep({s})\nprint('end', flush=True)\n")

        def run(k):
            name, src, first, slow, want = k
            tag = f"{tmp}/{name.replace(' ', '_')}_{first}"
            Path(tag + ".py").write_text(src)
            env = dict(os.environ, HY41_TRIAGE=tag + ".triage", TT_METAL_HOME=tmp + "/slow" * slow)
            t0 = time.monotonic()
            p = subprocess.Popen([sys.executable, "-c", SERVER, tag + ".py", first, tmp, "2" if slow else "60"], stderr=subprocess.PIPE, text=True, env=env, start_new_session=True)
            try:
                err = p.communicate(timeout=40)[1]
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc, err = "did not end", ""
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)  # its own session: what a slow triage left behind
                except ProcessLookupError:
                    pass
            t = Path(tag + ".triage")
            t = t.read_text() if t.exists() else ""
            whole = f"seen by {first}" in err.split("\n")[0] and all(w in err for w in ("arena holds verify", "round 7", "round 8", "triage rc 0")) and t.count("end\n") == 3
            state = ("complete" if whole else "not complete") if rc == 3 else rc if isinstance(rc, str) else f"rc {rc}: {err[-200:]}"
            return state == want, f"report, {name}, {first} first: {state}, wanted {want}; the process ended after {time.monotonic() - t0:.1f} s"

        jobs = []
        for first in ("steps", "reader"):
            jobs += [("as it is", now, first, False, "complete"), ("triage hangs", now, first, True, "not complete"), ("planted, the second does not wait", old(now, WAITS), first, False, "not complete")]
        jobs.append(("planted, decode without _wait", old(now, WRAP), "steps", False, "not complete"))
        with ThreadPoolExecutor(4) as pool:
            for ok, text in pool.map(run, jobs):
                fail += not ok
                print(f"RES {'ok   ' if ok else 'WRONG'} {text}", flush=True)
    return fail


def main():
    E.lib()
    fail = stand() + settle() + report()
    print(f"RES {'PASS' if not fail else 'FAIL'}")
    sys.exit(bool(fail))


if __name__ == "__main__":
    main()
