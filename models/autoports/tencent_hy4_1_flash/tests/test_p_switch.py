"""Switches between the programs that share L1, provoked: engram rows that come late, and a chip that is behind the others.

  python tests/test_p_switch.py [sizes] [verify]   (tools/djob.sh)   default 512,2048; three layers: 0 (dense), 1 (engram, sparse), 2
(sliding window). The programs: one user, prefill and 16 users, as served; with `verify` the verify pass in place of the 16 users, as its
own mailbox in L1 takes the room that the 16-user program's circular buffers need (320 bytes are left without it).

Ways to load an image: "plain" only enqueues the copy (prefill before 73fad0f51f3), "chips" then waits for all chips (since then), "behind"
then also until the host has answered the last feed (6cf56eb5ccf), "all": both waits in front of the copy, the chips again behind it
(Arena.load itself). The engram threads are held by a signal until some ms after the load has begun, as if they had lost their CPU.
1. L1 against the image in DRAM behind a load, for all pairs of programs.
2. A chunk behind decode steps, then decode again: rings, pool and tokens bit for bit against a run in which everything had ended
   before each switch.
3. The cost of a switch. 4. One chip 5 ms behind.
Passes if "all" is always equal and the rows were late. What the older ways do is printed; "chips" with late rows (it stopped the boards on
2026-12-26, behind a chunk with a wrong token) and plain with a chip behind come last: they may stop."""
import ctypes, os, shutil, subprocess, sys, tempfile, threading, time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")  # a stop becomes an exception
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import kernel, mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import PAGE, Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import GRID, M
from models.autoports.tencent_hy4_1_flash.tt.decode16.users import SixteenUsers
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill.device import per_chip
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.spec.program import Verify
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

SIZE = M.PM_TOP + 4 * M.PM_GEN  # as served (tt/backend.py); more leaves the 16-user program no room for its buffers
WAIT = """#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0), t = get_timestamp_32b();
    while (get_timestamp_32b() - t < n) {}
}
"""
HOLD = """#include <signal.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>
static volatile int held;
static void stay(int s) { while (held) usleep(20); }
void init(void) { struct sigaction a; memset(&a, 0, sizeof a); a.sa_handler = stay; a.sa_flags = SA_RESTART; sigaction(SIGUSR2, &a, 0); }
void hold(int tid) { held = 1; syscall(SYS_tgkill, getpid(), tid, SIGUSR2); }
void go(void) { held = 0; }
"""


class Slow:
    """holds the engram threads, as if they had lost their CPU: a signal whose handler waits"""

    def __init__(self, threads):
        d = tempfile.mkdtemp()
        open(f"{d}/hold.c", "w").write(HOLD)
        subprocess.check_call(["gcc", "-O1", "-shared", "-fPIC", "-o", f"{d}/hold.so", f"{d}/hold.c"])
        self.t, self.c = threads, ctypes.CDLL(f"{d}/hold.so")
        shutil.rmtree(d)
        self.c.init()

    def on(self):
        for t in self.t:
            self.c.hold(t)
        time.sleep(0.001)

    def off(self):
        self.c.go()


class Loads:
    """replaces arena.load. hold: ms that chip 2 is kept busy in front of it; late: ms from its start until the engram threads run again"""

    def __init__(self, arena, one, slow):
        self.a, self.one, self.slow, self.how, self.hold, self.late, self.log = arena, one, slow, "all", 0, None, []
        arena.load = self.load

    def load(self, name):
        a, open_ = self.a, lambda: self.one.feed - self.one.loop.served
        if a.now == name:
            return False
        if self.hold:
            ttnn.generic_op([a.l1, a.l1], per_chip(lambda c: ttnn.ProgramDescriptor(kernels=[kernel(WAIT, [(0, 0)], rt={(0, 0): [int(self.hold * 1.35e6) if c == 2 else 0]})], semaphores=[], cbs=[])))
        timer = None
        if self.late is not None:
            timer = threading.Timer(self.late / 1e3, self.slow.off)
            timer.start()
        t0, before = time.perf_counter(), open_()
        if self.how == "all":
            Arena.load(a, name)
        else:
            a._copy(name)
            # plain is the old way into prefill only; decode has always waited for the chips
            if self.how != "plain" or name != "prefill":
                ttnn.synchronize_device(a.m)
            if self.how == "behind":
                a.settle()
        self.log.append((name, before, open_(), (time.perf_counter() - t0) * 1e6))
        self.timer = timer
        return self.how != "plain" or name != "prefill"


def main(sizes):
    ck, tab, bad = Checkpoint(), E.Tables(ram=False, populate=False, keep_warm=0), []
    text = np.r_[[PAD_ID] * 2, np.asarray(Golden("mixed4k").tokens)].astype(np.int32)
    with mesh("FABRIC_1D_RING", trace=150_000_000) as m:
        t00 = time.time()
        say = lambda *a: print("RES", *a, f"[{time.time() - t00:.0f} s]", flush=True)
        W, layers = Weights(m, ck), range(3)
        arena = Arena(m, SIZE)
        one = OneUser(m, W, tab, layers, slots=2, bail=300_000_000, pool_blocks=64, arena=arena)
        for s in range(2):
            one.d.write_table(s, 0, 1 + 16 * s + np.arange(16))
        other, make = ("verify", Verify) if "verify" in sys.argv else ("sixteen", SixteenUsers)
        many = make(one, bail=300_000_000)
        p = Prefill(m, ck, W, tab, one.d, arena, sizes, layers)
        before = set(os.listdir("/proc/self/task"))
        start = dict(one=lambda: one.force(text[300:303], 300, 1),
                     sixteen=lambda: many.force([text[300:303]] + [[PAD_ID] * 3] * 15, [300] + [-1] * 15, [1] * 16, [GREEDY] * 16),
                     verify=lambda: many.block(text[300:310], 300, 1))  # fmt: skip
        prog = {"one": one, other: many}
        start["one"]()
        time.sleep(0.05)
        threads = [int(t) for t in set(os.listdir("/proc/self/task")) - before]
        names = {t: open(f"/proc/self/task/{t}/comm").read().strip() for t in threads}
        for n, q in prog.items():
            if n != "one":
                start[n]()
            q.step()
            ttnn.synchronize_device(m)
            q.capture()
        p.capture()
        ttnn.synchronize_device(m)
        slow = Slow(threads)
        L = Loads(arena, one, slow)
        say("ready; threads that came with the first feed:", names)

        def set_(how="all", hold=0, late=None):
            L.how, L.hold, L.late = how, hold, late

        def quiet():
            ttnn.synchronize_device(m)
            one.settle()
            time.sleep(0.005)

        def answered():  # the reload's own feed, for which no step has to run
            end = time.time() + 5
            while one.loop.served < one.feed and time.time() < end:
                time.sleep(1e-4)

        def steps(name, n, late):
            """n steps of a program; late: nobody answers the last one until the next load is under way"""
            set_()
            start[name]()
            f = [prog[name].step() for _ in range(n - 1)]
            if late:
                ttnn.synchronize_device(m)
                answered()
                slow.on()
            return f + [prog[name].step()]

        # 1. L1 against the image
        root = GRID.index(one.d.r.root)
        image = {n: np.stack([ttnn.to_torch(x).numpy().reshape(110, -1) for x in ttnn.get_device_tensors(t)]) for n, (t, *_) in arena.images.items()}
        rows = np.zeros(SIZE // 4, bool)
        for g in range(4):
            rows[(M.EVR + g * M.EVS) // 4 :][: M.EVS // 4] = True
        for how in ("behind", "all"):
            for a in prog:
                for b in arena.images:
                    if a == b:
                        continue
                    steps(a, 3, True)
                    set_(how, late=5)
                    del L.log[:]
                    L.load(b)
                    L.timer.join()
                    set_()
                    quiet()
                    x = np.stack([ttnn.to_torch(t).numpy().reshape(110, -1) for t in ttnn.get_device_tensors(arena.l1)])
                    n, zero = image[b].shape[2], [z // 4 for z in arena.images[b][2]]
                    d = np.argwhere(x[:, :, :n] != image[b])
                    in_rows = int(((d[:, 1] == root) & rows[d[:, 2]]).sum())
                    nz = int((x[:, :, zero] != 0).sum()) if zero else 0
                    say(f"image, {how}: {a} -> {b}: {len(d)} words differ, {in_rows} of them in the rows' space of the root; {nz} flags not zero; feeds open before {L.log[0][1]}, behind {L.log[0][2]}; load {L.log[0][3]:.0f} us")
                    if how == "all" and (len(d) or nz or L.log[0][1] == 0):
                        bad.append(("image", a, b))

        # 2. chunks and tokens
        def state():
            ttnn.synchronize_device(m)
            return [np.stack([ttnn.to_torch(x).numpy() for x in ttnn.get_device_tensors(t)]) for t in parts]

        # everything that is compared holds zeros before a case: what other cases wrote there is no difference
        parts = (one.d.ring, *one.d.pool[:3])
        zeros = [ttnn.from_torch(torch.zeros_like(torch.cat([ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)])), dtype=t.dtype, layout=t.layout, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0)) for t in parts]

        def chunk(T, name, how, late=None, hold=0):
            quiet()
            for z, t in zip(zeros, parts):
                ttnn.copy_host_to_device_tensor(z, t)
            steps(name, 20, late is not None)
            if late is None:
                quiet()
            set_(how, hold, late)
            del L.log[:]
            p.chunk(0, text[: T + 2], 0, T)
            log = L.log[:]
            s = state()
            if late is not None:
                L.timer.join()
            quiet()
            set_(how, hold)
            one.force(text[T : T + 3], T)
            return s, [one.token(i) for i in [one.step() for _ in range(8)]], log

        def pair(a, b, how, late=None, hold=0):
            quiet()
            steps(a, 20, late is not None)
            if late is None:
                quiet()
            set_(how, hold, late)
            del L.log[:]
            start[b]()
            log = L.log[:]
            f = [prog[b].step() for _ in range(20)]
            if late is not None:
                L.timer.join()
            set_()
            return [one.loop.tokens(i)[:8].tolist() for i in f], log

        diff = lambda a, b: [int((x != y).sum()) for x, y in zip(a[0], b[0])] + [int(a[1] != b[1])]
        ref = {(T, n): chunk(T, n, "all") for T in sizes for n in prog}
        two = [("one", other), (other, "one")]
        pref = {q: pair(*q, "all")[0] for q in two}
        for k, r in ref.items():
            d = diff(r, chunk(*k, "all"))
            say(f"quiet run again, {k}: {'equal' if not any(d) else f'DIFFERENT {d}'}")
            bad += [("quiet", k)] if any(d) else []
        def provoke(how):
            for (T, n), r in ref.items():
                wrong, log = [], []
                for late in (0.5, 1, 2, 4):
                    s = chunk(T, n, how, late)
                    d = diff(r, s)
                    log += s[2]
                    wrong += [(late, d)] if any(d) else []
                say(f"late rows, {how}: {T} tokens behind {n}: {4 - len(wrong)} of 4 equal; feeds open before {[x[1] for x in log]}, behind the load {[x[2] for x in log]}; (ms, differing words of ring, latents, keys, partial groups; tokens) {wrong}")
                if how == "all" and (wrong or not all(x[1] for x in log)):
                    bad.append(("late", T, n))
            for q in two:
                wrong, log = [], []
                for late in (0.5, 2):
                    x, l = pair(*q, how, late)
                    log += l
                    wrong += [late] if x != pref[q] else []
                say(f"late rows, {how}: {q[0]} -> {q[1]}: {2 - len(wrong)} of 2 equal; feeds open before {[x[1] for x in log]}, behind the load {[x[2] for x in log]}")
                if how == "all" and wrong:
                    bad.append(("late", q))

        for how in ("all", "behind"):
            provoke(how)

        # 3. cost of a switch when nothing is under way
        for a, b in (("one", "prefill"), ("one", other)):
            quiet()
            set_()
            L.load(a)
            quiet()
            t0 = time.perf_counter()
            for _ in range(50):
                arena._copy(b), arena._copy(a)
            ttnn.synchronize_device(m)
            line = f"switch {a} <-> {b}: copies alone {(time.perf_counter() - t0) / 50 * 1e6:.0f} us for both"
            for how in ("chips", "behind", "all"):
                set_(how)
                del L.log[:]
                for _ in range(50):
                    L.load(b), L.load(a)
                t = {x: [l[3] for l in L.log if l[0] == x] for x in (a, b)}
                line += f"; {how}: to {b} {np.median(t[b]):.0f} us (max {max(t[b]):.0f}), to {a} {np.median(t[a]):.0f} us (max {max(t[a]):.0f})"
            say(line)

        # 4. a chip behind
        for k, r in ref.items():
            d = diff(r, chunk(*k, "all", hold=5))
            say(f"chip 2 5 ms behind, all, {k}: {'equal' if not any(d) else f'DIFFERENT {d}'}")
            bad += [("behind", k)] if any(d) else []
        for q in two:
            same = pair(*q, "all", hold=5)[0] == pref[q]
            say(f"chip 2 5 ms behind, all, {q[0]} -> {q[1]}: {'equal' if same else 'DIFFERENT'}")
            bad += [] if same else [("behind", q)]
        say("FAIL" if bad else "PASS", bad, "(what follows is the old way, expected to stop)")
        k = "late rows, chips"
        try:
            provoke("chips")
            for k, r in ref.items():
                d = diff(r, chunk(*k, "plain", hold=5))
                say(f"chip 2 5 ms behind, plain, {k}: did not stop, {'equal' if not any(d) else f'different {d}'}")
        except Exception as e:
            say(f"{k}: stopped: {type(e).__name__} {str(e)[:300]}")
            os._exit(1 if bad else 130)  # the devices cannot be closed; djob resets them
        one.close()
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(tuple(int(x) for x in sys.argv[1].split(",")) if sys.argv[1:] and sys.argv[1][0].isdigit() else (512, 2048))
