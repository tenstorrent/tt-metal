# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-738 (2b): the DEVICE MERGE (``ttnn/draft/devmerge.py``) on the ttsim simulator (or a chip) against the host merge, bit for bit; NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_wide_g2b && source $CLAUDE_JOB_DIR/tmp/g2b_env.sh && g2b_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run devmerge -t 3000 -- env OMP_NUM_THREADS=1 nice -n 19 taskset -c 4-7 $PY models/demos/blackhole/qwen4_35b_a3b/tests/device_merge_sim.py

One device stands for the 4 chips: ``DeviceMerge`` objects on ``ViewRank`` placements (chip c's constants), every chip's ``pack``, the all_gather replaced by ``ttnn.concat`` of the 4 key tensors on dim 3 (the same layout), then
every chip's ``finish``. The oracle = ``lockstep.merge_candidates`` / ``pred_ids`` / ``local_ids`` on the same per-chip lists (what ``MeshDrafter._stage_host`` feeds trace B today): cand, vals, pidx, sidx of every chip must be IDENTICAL.
The per-chip lists carry their ties in RANDOM id order (the per-chip ``ttnn.topk`` of trace A is not stable); value kinds: normal, 4-value ties, all negative, signs mixed around 0, all-equal (the whole merge decided by ids), ids at the chip
and vocab boundaries. The audit mutant (the host merge with the id rule reversed) must DIFFER from the oracle on the tie kinds (else the test is vacuous). One SUMMARY line."""

import argparse
import sys
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.devmerge import DeviceMerge
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.devmergek import DeviceMergeK
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.lockstep import local_ids, merge_candidates, pred_ids
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.place import ViewRank

TP, PER, TK = (
    4,
    62080,
    16,
)  # the REAL vocab shard: vocab 248320 = 4 x 62080 (global ids need 18 bits; local ids < 62080 fit uint16)


def chip_lists(rng, n, kind):
    """(vals [n, TP, TK] float32 (bf16-exact), local ids [n, TP, TK] int64): every chip's top-16 per row, values descending, ties in random id order."""
    vals = np.zeros((n, TP, TK), np.float32)
    ids = np.zeros((n, TP, TK), np.int64)
    pool = np.array([-1.5, 0.5, 2.25, 7.0], np.float32)
    for r in range(n):
        for c in range(TP):
            if kind == "boundary":
                base = rng.choice([0, PER - TK], p=[0.5, 0.5])
                loc = base + rng.permutation(TK)
            else:
                loc = rng.choice(PER, size=TK, replace=False)
            if kind == "normal":
                v = rng.standard_normal(TK) * 3
            elif kind == "ties":
                v = rng.choice(pool, size=TK)
            elif kind == "neg":
                v = -np.abs(rng.standard_normal(TK)) * 10 - 0.01
            elif kind == "mixed":
                v = (
                    rng.choice([-1, 1], size=TK)
                    * np.abs(rng.standard_normal(TK))
                    * rng.choice([1e-3, 1.0, 50.0], size=TK)
                )
            elif kind == "alltie":
                v = np.full(TK, 3.0 if r % 2 == 0 else -3.0)
            else:  # boundary
                v = rng.choice(pool, size=TK)
            v = torch.tensor(v, dtype=torch.float32).to(torch.bfloat16).float().numpy()
            order = np.lexsort(
                (rng.random(TK), -v)
            )  # values descending, the ties in a random order (the chip's topk is not stable)
            vals[r, c], ids[r, c] = v[order], loc[order]
    return vals, ids


def oracle(vals, ids, x, B, k):
    n = B * k
    gids = ids + (np.arange(TP) * PER)[None, :, None]
    cand, val = merge_candidates(torch.from_numpy(vals.reshape(n, -1)), torch.from_numpy(gids.reshape(n, -1)), TK)
    pred = pred_ids(x, cand, B, k, TK)
    return (
        cand,
        val,
        [local_ids(pred, c * PER, PER) for c in range(TP)],
        [local_ids(cand, c * PER, PER) for c in range(TP)],
    )


def mutant_cand(vals, ids, B, k, rule):
    """The merge with another tie rule: 'last' = id DESCENDING among equal values."""
    n = B * k
    gids = (ids + (np.arange(TP) * PER)[None, :, None]).reshape(n, -1)
    v = vals.reshape(n, -1)
    order = np.lexsort((-gids if rule == "last" else gids, -v), axis=-1)[:, :TK]
    return np.take_along_axis(gids, order, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="7,3,1")
    ap.add_argument("--kinds", default="normal,ties,neg,mixed,alltie,boundary")
    ap.add_argument("--chips", default="all", help="'all' or a comma list of chips whose finish is checked")
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--count",
        action="store_true",
        help="print the number of ttnn calls of one pack / finish (the op count of the modelled D)",
    )
    ap.add_argument(
        "--mutant",
        default="",
        help="negative controls, the gate must FAIL: kernel mutants (implies --impl k) 'k1'..'k4' (merge kernel -DDM_MUTANT), 'p1' (pack kernel -DDP_MUTANT); stock-op mutants: 'u16' = the merged ids pass through a uint16 dtype (the silicon failure of the first version: ids > 65535 saturate); 'nosort' = step 1 (sort by global id) skipped: ties follow each chip's own unstable order",
    )
    ap.add_argument(
        "--impl",
        default="stock",
        choices=["stock", "k"],
        help="D-749 R1: 'k' = the two draft_merge kernels (devmergek.DeviceMergeK: pack -> the same concat stand-in of the all_gather -> merge) instead of the stock-op chain",
    )
    a = ap.parse_args()
    t0 = time.time()
    if a.mutant:
        if a.mutant in ("u16", "nosort"):
            pass
        elif a.mutant.startswith("k") or a.mutant == "p1":
            a.impl = "k"  # kernel audit mutants: 'k1' ties keep the larger id, 'k2' no chip offset, 'k3' shard's last row off by one, 'k4' no previous-slot dependency, 'p1' pack: value not shifted
            if a.mutant == "p1":
                DeviceMergeK.pack_mutant = 1
            else:
                DeviceMergeK.mutant = int(a.mutant[1:])
        else:
            raise SystemExit(f"unknown --mutant {a.mutant}")
    Impl = DeviceMergeK if a.impl == "k" else DeviceMerge
    if a.mutant == "u16":
        DeviceMerge._u32 = staticmethod(lambda f: ttnn.typecast(ttnn.typecast(f, ttnn.uint16), ttnn.uint32))
    elif a.mutant == "nosort":
        DeviceMerge.sort_by_id = False
    counts = {}
    if a.count:
        for name in (
            "typecast",
            "bitcast",
            "add",
            "lt",
            "ge",
            "rsub",
            "sub",
            "multiply",
            "where",
            "bitwise_or",
            "bitwise_and",
            "bitwise_xor",
            "to_layout",
            "topk",
            "copy",
            "slice",
            "concat",
            "reshape",
        ):
            orig = getattr(ttnn, name)

            def wrapped(*args, _o=orig, _n=name, **kw):
                counts[_n] = counts.get(_n, 0) + 1
                return _o(*args, **kw)

            setattr(ttnn, name, wrapped)
    dev = open_dev()
    rng = np.random.default_rng(a.seed)
    B = a.B
    bad, n_cases, mut_differs, tie_cases, big_ids, all_ids = [], 0, 0, 0, 0, 0
    chips = range(TP) if a.chips == "all" else [int(c) for c in a.chips.split(",")]
    for k in [int(x) for x in a.ks.split(",")]:
        n = B * k
        views = [ViewRank(dev, c) for c in range(TP)]
        dms = []
        for c, vr in enumerate(views):
            zero = torch.zeros(n, TK, dtype=torch.int32)
            outs = dict(
                cand=vr.put(zero, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
                vals=vr.put(torch.zeros(1, 1, n, TK).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
                pidx=vr.put(zero, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
                sidx=vr.put(zero, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            )
            dms.append(Impl(vr, TP, PER, B, k, outs, topk=TK))
        for kind in a.kinds.split(","):
            vals, ids = chip_lists(rng, n, kind)
            x = rng.integers(0, TP * PER, size=B)
            x[0] = 5  # anchors on the chips' boundaries too
            x[1] = PER  # (chip 1's first row)
            want_cand, want_val, want_pp, want_ss = oracle(vals, ids, x, B, k)
            big_ids += int(
                (want_cand > 65535).sum()
            )  # the class the first version failed on silicon: merged ids above the uint16 range
            all_ids += want_cand.numel()
            keys = []
            for c in range(TP):
                v = ttnn.from_torch(
                    torch.from_numpy(vals[:, c]).reshape(1, 1, n, TK).to(torch.bfloat16),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )  # fmt: skip
                ix = ttnn.from_torch(
                    torch.from_numpy(ids[:, c]).reshape(1, 1, n, TK).to(torch.int32),
                    dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )  # fmt: skip
                keys.append(dms[c].pack(v, ix))
            if a.count:
                print(
                    f"COUNT k={k} {kind} pack x4 + the stand-in concat: {dict(sorted(counts.items()))} (pack = 1/4 of these, minus 1 concat)",
                    flush=True,
                )
                counts.clear()
            gathered = ttnn.concat(keys, dim=3)  # the all_gather's layout: chip-major on dim 3
            for c in chips:
                dms[c].set_anchors(x)
                counts.clear()
                dms[c].finish(gathered)
                if a.count and c == 0:
                    print(
                        f"COUNT k={k} {kind} finish (chip 0): {sum(counts.values())} calls {dict(sorted(counts.items()))}",
                        flush=True,
                    )
                got = dict(
                    cand=ttnn.to_torch(dms[c].cand).reshape(n, TK).to(torch.int64) & 0xFFFFFFFF,
                    val=ttnn.to_torch(dms[c].vals).reshape(n, TK).float(),
                    pp=ttnn.to_torch(dms[c].pidx).reshape(n, TK).to(torch.int64) & 0xFFFFFFFF,
                    ss=ttnn.to_torch(dms[c].sidx).reshape(n, TK).to(torch.int64) & 0xFFFFFFFF,
                )
                for name, want in (("cand", want_cand), ("val", want_val), ("pp", want_pp[c]), ("ss", want_ss[c])):
                    ok = torch.equal(got[name], want.to(got[name].dtype))
                    n_cases += 1
                    if not ok:
                        bad.append(f"k={k} {kind} chip{c} {name}")
                        print(
                            f"MISMATCH k={k} {kind} chip{c} {name}\n got  {got[name][:2].tolist()}\n want {want[:2].tolist()}",
                            flush=True,
                        )
            mc = mutant_cand(vals, ids, B, k, "last")
            differs = not np.array_equal(mc, want_cand.numpy())
            if kind in ("ties", "alltie", "boundary"):
                tie_cases += 1
                mut_differs += differs
            print(
                f"k={k} {kind}: {'OK' if not [b for b in bad if b.startswith(f'k={k} {kind} ')] else 'MISMATCH'} (reversed-id-rule mutant {'differs' if differs else 'same'}) {time.time() - t0:.0f}s",
                flush=True,
            )
    close_dev(dev)
    vacuous = bool(tie_cases and not mut_differs) or big_ids == 0
    print(
        f"SUMMARY sim=1 impl={a.impl} mutant={a.mutant or '-'} checks={n_cases} bad={len(bad)} tie_cases={tie_cases} mutant_differs={mut_differs} merged_ids_over_65535={big_ids}/{all_ids} vacuous={vacuous} {'PASS' if not bad and not vacuous else 'FAIL'} {time.time() - t0:.0f}s",
        flush=True,
    )
    return 0 if not bad and not vacuous else 1


if __name__ == "__main__":
    sys.exit(main())
