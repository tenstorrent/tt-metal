# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A turn run again from the same start: what does it read that the turn itself, or the decode step behind it, has written?

  python -u tests/test_p_turn.py OTHER start+n[=checksum],..     (tools/djob.sh)     OTHER: as in test_p_ab.py, a second build

p_fab_a (27.12.): turns of 512 tokens gave other logits from the second run on, on both builds. For each turn and build:
  fresh      the start read anew, the turn, one decode step: the logits all others are compared with (and the checksum given, if any)
  as served  the rings saved behind the start (tt/decode/snapshots.py) and loaded before every further run: equal, 3 times
  nothing    the turn again as it is, as test_p_ab.py did: may differ, is only reported
  one row    before the turn only the ring position start - 512 is put back, in all layers, all else stays: equal, if that position is all
  the rest   all but that position put back: differs as "nothing" does, if that position is the cause
The rings are read before the turn, behind it and behind the decode step: which positions changed in each.
Fails if "fresh" differs between the builds or from the checksum, if "as served" or "one row" differs, or if the turn itself changes a
position other than its own."""
import sys, zlib

import numpy as np, torch, ttnn

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_p_ab import SIZE, SIZES, other
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.decode.snapshots import Snapshots
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

PAGE = 10240  # words of a ring page: 32 positions, 20 bf16 tiles
W_ = np.arange(PAGE)
TOKEN = np.arange(32)[:, None] * 32 + W_ // 256 % 2 * 16 + W_ // 8 % 16  # [page of a ring, word] -> position % 1024


def changed(a, b):
    """a, b: [chips, layers, 32 pages, words] -> {position % 1024 that differs in any chip: in how many layers}"""
    out = {}
    for x, y in zip(a.swapaxes(0, 1), b.swapaxes(0, 1)):
        for t in np.unique(TOKEN[(x != y).any(0)]):
            out[int(t)] = out.get(int(t), 0) + 1
    return out


def main(folder, cases):
    ck, tab, bad = Checkpoint(), E.Tables(), []
    text = np.asarray(Golden("long32k").tokens)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=max(256, max(b + n for b, n, _ in cases) // 256 + 18), arena=arena)
        d = u.d
        d.write_table(0, 0, np.arange(1, d.pool_blocks - 1)[: d.table.shape[1]])
        u.force([120002] * 3, 0)
        u.step()
        ttnn.synchronize_device(m)
        builds = {"old": other(folder)(m, ck, W, tab, d, arena, SIZES), "new": Prefill(m, ck, W, tab, d, arena, SIZES)}
        snaps = Snapshots(d, 1)
        u.capture()
        for p in builds.values():
            arena.now = None
            p.capture()
        print("RES loaded", flush=True)

        def ring():
            """-> [chips, layers, 32 pages, words] of slot 0"""
            ttnn.synchronize_device(m)
            x = np.stack([ttnn.to_torch(t).numpy().reshape(-1, PAGE).astype(np.uint32, copy=False) for t in ttnn.get_device_tensors(d.ring)])
            assert d.rings == 1 and x.shape[1] == len(d.swa) * 32
            return x.reshape(4, len(d.swa), 32, PAGE)

        def put(x):
            ttnn.synchronize_device(m)
            h = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(x.reshape(4, 1, -1, PAGE)).view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
            ttnn.copy_host_to_device_tensor(h, d.ring)
            ttnn.synchronize_device(m)

        def chunks(p, ids, at, n):
            arena.now = None
            p._load()
            while at < n:
                k = p.take(n - at, at)
                p.chunk(0, ids[at : at + k + 2], at, k)
                at += k
                if at // 2048 % 16 == 0:
                    ttnn.synchronize_device(m)
            ttnn.synchronize_device(m)

        def step(ids, n):
            u.force(ids[n : n + 3], n)
            u.step()
            return u.d.read_logits().copy()

        crc = lambda x: f"{zlib.crc32(np.ascontiguousarray(x).tobytes()):08x}"
        for begin, more, want in cases:
            n, what, first = begin + more, f"{begin}+{more}", {}
            ids = np.r_[[120002, 120002], np.tile(text, -(-(n + 1) // len(text)))[: n + 1]].astype(np.int32)
            for name, p in builds.items():
                chunks(p, ids, 0, begin)
                snaps.save(0, 0)
                r0 = ring()
                chunks(p, ids, begin, n)
                r1 = ring()
                x = first[name] = step(ids, n)
                r2 = ring()
                turn, behind = changed(r0, r1), changed(r1, r2)
                own = {q % 1024 for q in range(begin, n)}
                oldest = (begin - 512) % 1024
                print(f"RES {what} {name}: fresh {crc(x)}; the turn changed {len(turn)} ring positions, {len(set(turn) - own)} not its own; the decode step at {n} changed {behind} (position % 1024: layers of {len(d.swa)}); "
                      f"{begin} - 512 lies at {oldest}, the oldest position that the turn's first token may see at {(begin - 511) % 1024}", flush=True)
                bad += [(what, name, "ring")] * bool(set(turn) - own) + [(what, name, "checksum")] * bool(want and crc(x) != want)
                again, spot = {}, TOKEN == oldest

                def run(key, before):
                    before()
                    chunks(p, ids, begin, n)
                    again.setdefault(key, []).append(step(ids, n))

                run("nothing", lambda: None)
                run("one row", lambda: put(np.where(spot, r0, ring())))
                run("the rest", lambda: put(np.where(spot, ring(), r0)))
                for _ in range(3):
                    run("as served", lambda: (snaps.load(0, 0), ttnn.synchronize_device(m)))
                same = {k: [np.array_equal(x, y) for y in v] for k, v in again.items()}
                bad += [(what, name, k) for k in ("one row", "as served") if not all(same[k])]
                top = lambda y: float(np.abs(y - x).max())
                print(f"RES {what} {name}: equal to fresh: {same}; checksums { {k: [crc(y) for y in v] for k, v in again.items()} }; largest difference of a logit without anything put back {top(again['nothing'][0]):.3g}", flush=True)
            if not np.array_equal(first["old"], first["new"]):
                bad.append((what, "old and new differ"))
        u.close()
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(sys.argv[1], [(int(b), int(n), w) for c in sys.argv[2].split(",") for v, _, w in [c.partition("=")] for b, _, n in [v.partition("+")]])
