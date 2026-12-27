# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Speculative decoding on the host when a thread, or the whole process, loses its CPU at the worst place. No boards.

  python tests/test_spec_gap.py

lines  two threads as in the plugin (steps from one, results read by another, two steps ahead at most). Each thread is held at every line of tt/spec/loop.py and
       turns.py in turn, long enough for the other one to go as far as it can, and then both at random. Runs start, stop with tokens unread, take ordinary steps in between,
       get their pages late and end with the table; every token must be the text's. A line (other than a `raise`) that no run came to is a failure. A planted fault (a round
       read without the lock) must be seen.
look   Verify.line on the real token loop: a pause of 1.5 s between its look at `served` and the read, though the read has 1.0 s; and 300 feeds in that pause.
stand  the whole process is stopped for longer than a wait's limit, and the devices go on: this process's parent writes the next line into the pinned page meanwhile.
settle OneUser.settle with a pause between its look and its clock.
The last two only print what they show (tt/engram/engram.cpp and tt/backend.py end the wait there, 2026-12-27); `lines` and `look` decide PASS."""
import ast
import collections
import ctypes as C
import os
import queue
import random
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np

from models.autoports.tencent_hy4_1_flash.tests import test_spec_turns as TT
from models.autoports.tencent_hy4_1_flash.tt.backend_api import DecodeStep, Reload, Sampling
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.spec import loop as L
from models.autoports.tencent_hy4_1_flash.tt.spec import turns as T

FILES = {L.__file__: "loop", T.__file__: "turns"}
ROOT = Path(L.__file__).parents[1]
NPUB = 256


def method(path, cls, name, **names):
    """one method's source, without importing its file (that would open the boards)"""
    f = next(f for c in ast.parse(path.read_text()).body if isinstance(c, ast.ClassDef) and c.name == cls for f in c.body if isinstance(f, ast.FunctionDef) and f.name == name)
    ns = dict(names)
    exec(compile(ast.Module([f], []), str(path), "exec"), ns)
    return ns[name]


def pair(seed, users, hold=None, met=None, pause=0.004, times=12, shake=0.0):
    """hold: (thread, file, line) to be held at; shake: chance of a pause at any line of either thread. -> mistakes"""
    rng, bad, left = random.Random(seed), [], [times]
    d = TT.Dev(rng, [rng.choice([0.5, 0.8, 1.0]) for _ in range(TT.SLOTS)], 0.5)
    lock = threading.RLock()  # of the stand-in only
    for name in ("block", "raise_limit", "round", "line", "single"):

        def locked(*a, f=getattr(d, name), name=name, **k):
            with lock:
                if name == "line" and a[0] <= d.feed - NPUB:
                    raise KeyError(f"feed {a[0]}: too old")
                return f(*a, **k)

        setattr(d, name, locked)
    reqs = [TT.Request(rng, slot, 700, False) for slot in range(users)]
    ends = min(r.n for r in reqs) - 8  # the table's end, as far as the rounds know: the last tokens are single rows
    todo, got, room, dice = queue.Queue(), [], threading.Semaphore(2), {k: random.Random(f"{k}{seed}") for k in ("steps", "reader")}

    def trace(thread):
        def lines(frame, event, arg):
            if event == "line":
                at = (thread, FILES[frame.f_code.co_filename], frame.f_lineno)
                if met is not None:
                    met[at] += 1
                if at == hold and left[0] > 0:
                    left[0] -= 1
                    time.sleep(pause)
                elif shake and dice[thread].random() < shake:
                    time.sleep(dice[thread].random() * 1e-3)
            return lines

        return lambda frame, event, arg: lines if frame.f_code.co_filename in FILES else None

    def reader():
        sys.settrace(trace("reader"))
        try:
            while (q := todo.get()) is not None:
                got.append(s.token(q))
                room.release()
        except Exception as e:
            bad.append(f"reader: {type(e).__name__}: {e}")
            room.release(1 << 20)

    sys.settrace(trace("steps"))
    s = L.Stream(d, TT.SLOTS, TT.COLS + 1, users=users, end=ends)

    def pages(j, r, upto):
        """as the adapter: a block when the next token needs it"""
        if r.blocks and upto < 256 * len(r.blocks):
            return
        r.blocks = list(range(1 + 7 * j, 2 + 7 * j + upto // 256))
        with lock:
            d.todo.append(("pages", r.slot, r.blocks + [0] * (TT.COLS - len(r.blocks))))
        s.pages(r.slot, 0, r.blocks + [0] * (TT.COLS + 1 - len(r.blocks)))

    for j, r in enumerate(reqs):
        pages(j, r, r.pos)
        d.todo.append(("text", r.slot, 0, r.ids[: r.pos], r.seed))
    t = threading.Thread(target=reader)
    t.start()
    B, n, fresh = 1 if users == 1 else 16, min(r.n - 1 - r.pos for r in reqs), True
    try:
        for k in range(n):
            if bad:
                break
            for j, r in enumerate(reqs):
                pages(j, r, r.pos + k)
            if not fresh and rng.random() < 0.04:  # tokens handed out may be unread: they are read from the old run
                how = rng.randrange(3)
                if how == 0:
                    s.stop()
                elif how == 1:
                    s.release(reqs[-1].slot)
                elif s.decode(DecodeStep(B, "logits", None)) is not None:
                    bad.append("a step for logits went to the rounds")
                with lock:
                    d.drain()
                fresh = True
            rl = None
            if fresh:
                sys.settrace(None)
                rl = Reload(np.array([r.slot for r in reqs] + [-1] * (B - users)), np.array([r.pos + k for r in reqs] + [-1] * (B - users)), np.zeros((B, 3), np.int64), [Sampling(0.9, r.seed) for r in reqs] + [Sampling(0.0, 0)] * (B - users))
                for j, r in enumerate(reqs):
                    rl.last3[j] = r.ids[r.pos + k - 2 : r.pos + k + 1]
                sys.settrace(trace("steps"))
                if users > 1 and rng.random() < 0.2:  # a prompt is read in parts: the ordinary way
                    s.reading.add(4)
                    if s.decode(DecodeStep(B, "token", rl)) is not None:
                        bad.append("turns between the parts of a prompt")
                    s.reading.discard(4)
            room.acquire()
            q, fresh = s.decode(DecodeStep(B, "token", rl)), False
            if rng.random() < 0.02:
                s.counts()
            todo.put(q)
    except Exception as e:
        bad.append(f"steps: {type(e).__name__}: {e}")
    finally:
        sys.settrace(None)
    todo.put(None)
    t.join(60)
    rows = [x if isinstance(x, list) else [x] for x in got]
    if not bad and (len(rows) != n or any(x != r.ids[r.pos + 1 + k] for k, row in enumerate(rows) for r, x in zip(reqs, row))):
        bad.append(f"{len(rows)} of {n} steps read, or wrong tokens")
    return bad + d.wrong


def lines():
    met, fail = collections.Counter(), 0
    for seed in range(6):
        for users in (1, 2):
            fail += bool(pair(seed, users, met=met))
    held, wrong = 0, []
    for i, at in enumerate(sorted(met)):
        for users in (1, 2):
            if (at[1] == "turns" and users == 1) or met[at] == 0:
                continue
            left = collections.Counter()
            b = pair(100 + i, users, hold=at, met=left)
            held += left[at] > 0
            wrong += [f"{at}: {b[0]}"] if b else []
    for i in range(30):
        for users in (1, 2):
            b = pair(1000 + i, users, met=met, shake=0.03)
            wrong += [f"at random, {i}: {b[0]}"] if b else []
    none = []
    for path, name in FILES.items():
        tree = ast.parse(Path(path).read_text())
        for f in (f for c in tree.body if isinstance(c, ast.ClassDef) for f in c.body if isinstance(f, ast.FunctionDef)):
            none += [f"{name}:{n.lineno}" for n in ast.walk(f) if isinstance(n, ast.stmt) and n is not f and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)) and not isinstance(n, (ast.With, ast.Global, ast.Raise)) and not any(k[1:] == (name, n.lineno) for k in met)]
    fail += len(wrong) + len(none)
    print(f"RES {'ok   ' if not fail else 'WRONG'} lines: held at {len(met)} places (thread and line), {held} runs with a pause there, 60 with pauses at random: {len(wrong)} with mistakes {wrong[:3]}; no run came to {sorted(set(none))}", flush=True)
    # planted
    good = L.Run.read

    def hasty(self, timeout_s):
        if not self.way:
            return False
        feed = self.way[0]
        t = self.dev.line(feed, timeout_s)
        if t is None:
            return False
        if not self.way or self.way[0] != feed:
            return True
        acc, a = int(t[8]), self.anchor
        time.sleep(1e-4)
        self.anchor = a + acc + 1
        for i in range(acc):
            self.tok[a + 1 + i] = self.drafted[i]
        self.tok[a + acc + 1] = int(t[2])
        self.drafted, self.first = [int(x) for x in t[3 : 3 + self.k] if x != L.NONE], False
        self.way.pop(0)
        return True

    L.Run.read = hasty
    seen = sum(bool(pair(i, 1)) for i in range(20))
    L.Run.read = good
    print(f"RES {'ok   ' if seen else 'WRONG'} lines: planted, a round read without the lock: {seen} of 20 runs with mistakes", flush=True)
    return fail + (not seen)


def opened(so=None):
    if so:
        first = E.lib()
        new = C.CDLL(str(so))
        for k in [k for k in dir(first) if k.startswith("eng_")]:
            getattr(new, k).restype, getattr(new, k).argtypes = getattr(first, k).restype, getattr(first, k).argtypes
        E._lib = new
    tab = E.Tables(ram=False, populate=False, keep_warm=0)
    lp = E.TokenLoop(tab, [], [(0, 0, 0, 0, 0)] * 4)
    lp.reload(1, np.full((16, 3), 5, np.int32), [1] * 16)
    lp.play(1)
    return tab, lp


def look():
    """-> mistakes"""
    line, fail = method(ROOT / "spec/program.py", "Verify", "line"), 0
    tab, lp = opened()
    ids = lambda f: np.arange(16, dtype=np.int32) + f % 7
    for name, more, want in (("two more rounds", 2, "right"), ("300 more feeds", 300, "KeyError")):
        f = lp.served + 1
        lp.play(f, ids(f))

        class Slow:
            tokens = staticmethod(lp.tokens)

            @property
            def served(self):
                v = lp.served
                for g in range(f + 1, f + 1 + more):
                    lp.play(g, ids(g))
                time.sleep(1.5)
                return v

        t0 = time.monotonic()
        try:
            got = "right" if (line(types.SimpleNamespace(one=types.SimpleNamespace(loop=Slow())), f, 0) == ids(f)).all() else "wrong"
        except (KeyError, TimeoutError) as e:
            got = type(e).__name__
        fail += got != want
        print(f"RES {'ok   ' if got == want else 'WRONG'} look: line({f}, 0) held for {time.monotonic() - t0:.1f} s between `served` and the read, {name} meanwhile: {got}", flush=True)
    lp.close(), tab.close()
    return fail


CHILD = """
import sys, time
import numpy as np
from models.autoports.tencent_hy4_1_flash.tests import test_spec_gap as G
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
    t = time.monotonic() - t0
    end = time.monotonic() + 2
    while lp.served < f and time.monotonic() < end:
        time.sleep(1e-3)
    print(r, round(t, 3), "answered", int(lp.served == f), flush=True)
"""

HOST = '\nextern "C" uint64_t test_host(void* lp) { return (uint64_t)((Loop*)lp)->host; }\n'


def stand(patch=None, n=20, limit_s=0.3, stop_s=0.5, name="as it is", write=True):
    """-> how the waits ended. patch: [(old, new)] in engram.cpp. write False: the devices never answer, nothing is stopped (the limit must still hold)"""
    libc = C.CDLL(None, use_errno=True)

    class Vec(C.Structure):
        _fields_ = [("base", C.c_void_p), ("len", C.c_size_t)]

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(E.HERE, "engram.cpp").read_text()
        for a, b in patch or []:
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        Path(tmp, "e.cpp").write_text(src + HOST)
        subprocess.check_call([str(Path(E.HERE) / "build.sh"), f"{tmp}/e.so", f"{tmp}/e.cpp"])
        p = subprocess.Popen([sys.executable, "-c", CHILD, f"{tmp}/e.so", str(n), str(limit_s)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            host, ends, took = int(p.stdout.readline()), collections.Counter(), []
            for f in range(2, 2 + n):
                p.stdin.write("go\n"), p.stdin.flush()
                p.stdout.readline()
                time.sleep(min(limit_s / 5, 2.0))
                if write:
                    os.kill(p.pid, signal.SIGSTOP)
                    os.waitpid(p.pid, os.WUNTRACED)
                    w = C.create_string_buffer(struct.pack("<16I", *[(f & 0x7FFF) << 17 | (i + f) for i in range(16)]), 64)
                    a, b = Vec(C.addressof(w), 64), Vec(host, 64)
                    if libc.process_vm_writev(p.pid, C.byref(a), 1, C.byref(b), 1, 0) != 64:
                        raise OSError(C.get_errno(), "process_vm_writev")
                    time.sleep(stop_s)
                    os.kill(p.pid, signal.SIGCONT)
                r = p.stdout.readline().split()
                ends[r[0]] += 1
                took.append(float(r[1]))
                answered = r[3] == "1"
                if not write:
                    break
        finally:
            p.kill(), p.wait()
    print(f"RES stand, {name}: limit {limit_s} s, " + (f"process stopped for {stop_s} s, the line written meanwhile" if write else "the devices silent") + f": {dict(ends)}, waits of {min(took):.2f} to {max(took):.2f} s; the last feed was {'answered' if answered else 'not answered'}", flush=True)
    return ends, took


def settle():
    f = method(ROOT / "backend.py", "OneUser", "settle", time=time)

    class Loop:
        failed, n = False, 0

        @property
        def served(self):
            v, self.n = self.n, 7  # answered right behind the look
            time.sleep(0.3 if not v else 0)
            return v

    try:
        f(types.SimpleNamespace(loop=Loop(), feed=7), 0.2)
        r = "goes on"
    except RuntimeError as e:
        r = f"SHOWN, ends the server: {e}"
    print(f"RES settle, held for 0.3 s (limit 0.2 s) behind a look, the feed answered meanwhile: {r}", flush=True)


def main():
    E.lib()
    fail = lines() + look()
    ends, _ = stand()
    print(f"RES {'SHOWN' if ends['TimeoutError'] else 'not shown'}: a stand of the process ends the server ({ends['TimeoutError']} of {sum(ends.values())})")
    settle()
    print(f"RES {'PASS' if not fail else 'FAIL'}")
    sys.exit(bool(fail))


if __name__ == "__main__":
    main()
