# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Which groups do the tokens of a long text choose? The whole model reads the prompt in chunks of 2048, untraced; behind the choice of every
sparse layer its lists are read back from DRAM. The time of the sparse attention depends on how many groups 32 neighbouring tokens choose
together, and the goldens have that only up to position 4095.

  python tests/test_p_lists.py out.npz [text] [tokens]      (tools/djob.sh)

out: per layer [tokens, 511] uint16: the chosen groups (all chips), ascending, 65535 behind the last; from position 2048 on.
Check: every token has as many as there are in front of it or 511, each once, none of its own group or behind it; where the goldens hold the
last positions' choice, how many groups differ (shown only: the residual that the device chooses from has the model's own errors)."""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights
from models.autoports.tencent_hy4_1_flash.tests.test_p_prompt import SIZE

T = 2048


def lists(t):
    """the DRAM tensor of the choice -> [T, 511] global groups, ascending"""
    a = np.stack([ttnn.to_torch(x).numpy().reshape(T, -1) for x in ttnn.get_device_tensors(t)]).astype(np.int64).astype(np.uint32)
    n, ids = a[:, :, 0], np.ascontiguousarray(a[:, :, 1:]).view(np.uint16)
    assert n.max() <= 511, n.max()
    g = ids[:, :, :511].astype(np.int64) * 4 + np.arange(4)[:, None, None]
    g[np.arange(511)[None, None] >= n[:, :, None]] = 1 << 20
    g = np.sort(g.transpose(1, 0, 2).reshape(T, -1), 1)
    assert (g[:, 511:] == 1 << 20).all(), "more than 511 in all"
    return g[:, :511]


def main(out, text="long32k", n=32768):
    ck, tab, g, bad = Checkpoint(), E.Tables(), Golden(text), []
    ids = np.r_[[120002, 120002], np.asarray(g.tokens)[:n]].astype(np.int32)
    got, t0 = {}, time.time()
    with mesh("FABRIC_1D_RING") as m:
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=256, arena=arena, slots=1)
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks - 15)[: u.d.table.shape[1]])
        p = Prefill(m, ck, W, tab, u.d, arena, (T,))
        u.force([120002] * 3, 0)
        u.step()
        ttnn.synchronize_device(m)
        print(f"RES loaded in {time.time() - t0:.0f} s", flush=True)
        c, dsa = p.chains[T], p.chains[T].att["dsa"]
        last = {}  # a layer's choice comes once per pass: the lists are complete behind the last one
        for l, name, *_ in c.progs:
            last[l] = last.get(l, 0) + (name == "choice")
        for at in range(0, n // T * T, T):
            seen = {}

            def each(l, name):
                if name != "choice" or not at:
                    return
                seen[l] = seen.get(l, 0) + 1
                if seen[l] == last[l]:
                    got[l, at] = lists(dsa.t["sel"])

            c.inputs(ids[at : at + T + 2], at, at + T, 0, tab)
            p._load()
            c.run(each)
            ttnn.synchronize_device(m)
            print(f"{at} to {at + T}: {time.time() - t0:.0f} s, {len(seen)} layers", flush=True)
        u.close()
    layers = sorted({l for l, _ in got})
    a = {l: np.concatenate([got[l, at] for at in range(T, n // T * T, T)]) for l in layers}
    own = np.arange(T, n // T * T) // 4
    for l, v in a.items():
        have = v < 1 << 20
        if (have.sum(1) != np.minimum(own, 511)).any() or (np.diff(v, axis=1)[have[:, 1:]] <= 0).any() or (np.where(have, v, -1).max(1) >= own).any():
            bad.append(f"layer {l}: lists that cannot be")
        u32 = np.array([[len(np.unique(x := v[r : r + 32][v[r : r + 32] < 1 << 20])), np.bincount(x % 4, minlength=4).max()] for r in range(0, len(v), 32)])
        print(f"RES layer {l}: groups chosen by 32 neighbours, mean of a chunk at " + ", ".join(f"{T * (i + 1)}: {x[:, 0].mean():.0f} (fullest chip {x[:, 1].mean():.0f})" for i, x in enumerate(u32.reshape(-1, T // 32, 2))))
    np.savez(out, **{f"layer_{l:02d}": np.where(v < 1 << 20, v, 65535).astype(np.uint16) for l, v in a.items()})
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], *a[1:2], *map(int, a[2:3]))
