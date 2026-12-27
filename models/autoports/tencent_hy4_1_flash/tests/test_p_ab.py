# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Whole prompts on two builds of prefill in turns, on one opening: this tree's and another one's (tt/prefill and tt/kernels of a commit).

  python -u tests/test_p_ab.py OTHER [start+]n:rounds[,..] [need=n:ms]     (tools/djob.sh)     OTHER: a folder with prefill/ and kernels/

Both share weights, decode, the pool and the L1 block; only their own tables and traces exist twice. A prompt of n tokens (long32k over and
over) is n tokens in chunks as Prefill.take splits them, timed from idle boards until they are idle again, then one decode step for the
logits. start+n: a turn: `start` tokens are prefilled first, outside the time, then n more are timed. The start is read once for the runs of
the case and of the next ones with the same start; before every run the rings are loaded from the snapshot taken behind it, as the server does
for a cached start (without that the decode step at start + 512 stands where start - 512 was: tests/test_p_turn.py).
A round is one prompt on each build, the order changes from round to round; a round before the first is not counted. Every change of
build loads the counters again (outside the time), as after decode.
Fails if the logits of the builds differ in one bit, or a repeat's do; if this tree's is slower by more than 0.5 % (mean over the rounds,
and more than two standard errors), a turn by more than 1.0 %; or if it does not save
what was asked of it: need=n:ms, that many ms on n tokens, beyond two standard errors; without need= at least 2 % at 131072 tokens (the limit
of the new scoring). It judges the rounds of this run only: several runs together are tests/p_turns.py pool. The weighted total of
real turns is tests/p_turns.py's: a PASS here does not cover it (item A passed here and missed there, 27.12.)."""
import importlib.util, os, sys, time, zlib
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt import prefill as here
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.decode.snapshots import Snapshots
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill import frame
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

SIZE, SIZES = 0x15A400, (128, 512, 2048)


def other(folder):
    """the Prefill class of another tree: its package under a second name beside ours, with its own kernels; all else is this tree's"""
    name = here.__name__ + "_other"
    spec = importlib.util.spec_from_file_location(name, f"{folder}/prefill/__init__.py", submodule_search_locations=[f"{folder}/prefill"])
    sys.modules[name] = mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    device = importlib.import_module(name + ".device")
    device.KD = f"{os.path.abspath(folder)}/kernels/"
    p = importlib.import_module(name + ".prefill")
    assert p.__file__.startswith(os.path.abspath(folder)) and p.F.kernel is device.kernel and p.Prefill is not Prefill
    return p.Prefill


def main(folder, cases, need=None):
    ck, tab, bad = Checkpoint(), E.Tables(), []
    text = np.asarray(Golden("long32k").tokens)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=max(256, max(b + n for b, n, _ in cases) // 256 + 18), arena=arena)
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks - 1)[: u.d.table.shape[1]])
        u.force([120002] * 3, 0)
        u.step()
        ttnn.synchronize_device(m)
        builds = {"other": other(folder)(m, ck, W, tab, u.d, arena, SIZES), "this": Prefill(m, ck, W, tab, u.d, arena, SIZES)}
        snaps = Snapshots(u.d, 1)
        u.capture()
        for p in builds.values():
            arena.now = None
            p.capture()
        print(f"RES loaded; this tree fuses the edges at {frame.FUSE}", flush=True)

        laid = [None]  # the start that lies in the slot's state

        def run(p, ids, at, n):
            i = 0
            while at < n:
                k = p.take(n - at, at)
                p.chunk(0, ids[at : at + k + 2], at, k)
                at, i = at + k, i + 1
                if i % 16 == 0:  # not more than 16 in the queue
                    ttnn.synchronize_device(m)
            ttnn.synchronize_device(m)

        def prompt(p, ids, begin, n):
            """tokens begin .. n - 1 timed, those before not -> seconds, logits"""
            arena.now = None  # the other build's counters are in L1
            p._load()
            if laid[0] != begin:
                run(p, ids, 0, begin)
                if begin:
                    snaps.save(0, 0)
            elif begin:
                snaps.load(0, 0)
            laid[0] = begin or None
            ttnn.synchronize_device(m)
            t0 = time.perf_counter()
            run(p, ids, begin, n)
            s = time.perf_counter() - t0
            u.force(ids[n : n + 3], n)
            u.step()
            return s, u.d.read_logits().copy()

        for begin, more, rounds in cases:
            n, what = begin + more, f"{begin}+{more}" if begin else f"{more}"
            ids, s, ref = np.r_[[120002, 120002], np.tile(text, -(-(n + 1) // len(text)))[: n + 1]].astype(np.int32), {k: [] for k in builds}, None
            for r in range(rounds + (n <= 4096 or begin > 0)):
                for k in list(builds)[:: 1 if r % 2 else -1]:
                    t, x = prompt(builds[k], ids, begin, n)
                    ref = x if ref is None else ref
                    if not np.array_equal(x, ref) or not np.isfinite(x).all():
                        bad.append((what, k, r, "logits"))
                    if r or (n > 4096 and not begin):
                        s[k].append(t)
            a, b = (np.array(s[k]) for k in ("other", "this"))
            d, gain = a - b, (a - b).mean() / a.mean()
            err = d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else 0.0
            slower = gain < (-0.01 if begin else -0.005) and -d.mean() > 2 * err
            short = what == need[0] and (d.mean() * 1e3 < need[1] or d.mean() <= 2 * err) if need else what == "131072" and gain < 0.02
            bad += [(what, f"{100 * gain:.2f} %")] * (slower or short)
            print(f"RES SUMMARY {what} tokens, s: other {a.mean():.4f} ({a.min():.4f}-{a.max():.4f}), this {b.mean():.4f} ({b.min():.4f}-{b.max():.4f}), {len(d)} rounds; this one saves {d.mean() * 1e3:.2f} +- {err * 1e3:.2f} ms, "
                  f"{100 * gain:.2f} %{' TOO SLOW' * slower}{' NOT ENOUGH' * short}; logits {zlib.crc32(np.ascontiguousarray(ref).tobytes()):08x}; round by round {(d * 1e3).round(1).tolist()}", flush=True)
        u.close()
    if need and need[0] not in [f"{b}+{n}" if b else f"{n}" for b, n, _ in cases]:
        bad.append((need[0], "asked for, not run"))
    print("RES NOT JUDGED HERE: the limit on real requests (total prefill time of round 1's turns). That is: python -m ...tests.p_turns judge OUTPUT_OF_THIS_RUN", flush=True)
    print("RES", "FAIL" if bad else "PASS", bad, "judged from the rounds of this run only; limits:", f"{need[1]} ms saved at {need[0]}" if need else "2 % saved at 131072 if it was run", "and none slower by more than 0.5 %, turns 1.0 %")
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = [x for x in sys.argv[2:] if not x.startswith("need=")]
    n = next((x[5:].split(":") for x in sys.argv[2:] if x.startswith("need=")), None)
    main(sys.argv[1], [(int(b or 0), int(n), int(r)) for c in a[0].split(",") for v, r in [c.split(":")] for b, _, n in [v.rpartition("+")]], n and (n[0], float(n[1])))
