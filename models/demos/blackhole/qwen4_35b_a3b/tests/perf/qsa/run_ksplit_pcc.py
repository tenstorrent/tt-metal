# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-QSA rung R5 + R0 (ONE chip OR the ttsim simulator; ``bin/sim.sh run b2-qsa -- python run_ksplit_pcc.py ...``): the FAST QSA chain with the K-split
(``ksplit=True``) vs the K = 1 chain (control, built first on the SAME case) vs the oracle (tt/qsa.py), real layer-3 weights, ``--users`` live users on the chip
(lanes 2 / 4 / 8 -> K = 16 / 8 / 8), ``--steps`` consecutive decode steps from position ``--hist`` (positions < 4 * 512 / K have fully masked splits, 12 / 700 / 2100 cover
masked, partly masked and the top-k regime).  Per step: out-proj partial and gated attention PCC (K-split vs oracle, K = 1 vs oracle, K-split vs K = 1), dead rows exactly
zero, no NaN, KV pool row (strip_ones) vs the oracle row, ones columns == 1.  ``--probe`` (R0): after every K = 1 step ``QsaChipStock.probe_margin`` (the merge precondition: row
max logit in [X - 75, X - 10]) and a ``margin`` report over all steps.  One ``SUMMARY`` line per step + one per run (sim=1 when TT_METAL_SIMULATOR is set)."""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import TILE, QsaChipStock, QsaShape, StepInputs  # noqa: E402

SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))
FAST = dict(
    fused=True, idx_tail=True, sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True
)  # qsa_flag.chain_options() with QWEN4_QSA_FAST=1


def summary(**kw):
    print("SUMMARY " + " ".join([f"sim={SIM}"] + [f"{k}={v}" for k, v in kw.items()]), flush=True)


def build(dev, ws, shape, ksplit, k_env):
    if k_env:
        os.environ[ksp.ENV_K] = str(k_env)
    chain = QsaChipStock(
        dev, ws, shape, 0, wdtype="bf8", sdpa_chunk=96, mask_out=False, kv_mode="row", ksplit=bool(ksplit), **FAST
    )
    os.environ.pop(ksp.ENV_K, None)
    chain.tap = (
        ("sparse", "flat", "att") if chain.ks else ("sparse", "flat")
    )  # att: the K-split merge tripwire (audit 2 F2-1)
    return chain


def run_steps(dev, chain, case, orc, ws, shape, a, probe):
    cos, sin = orc.cos, orc.sin
    blocks = qd.pool_blocks(case["raw"], cos, sin, ws.index_k_norm, ws.eps)
    chain.load_history(case["keys"][:, 0:1], case["values"][:, 0:1], blocks)
    if (
        a.zero_ones and chain.ks
    ):  # the MODEL's pool (reset zeroes kv): ones columns only on the written rows [0, hist); the writers add one row per step
        kv = ttnn.to_torch(chain.kv).clone()
        kv[:, :, a.hist :, ksp.HD : ksp.K_COL] = 0
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(kv, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), chain.kv
        )
    chain.check_dummy_row(
        "after load_history"
    )  # audit 2 F2-2: one readback of the all-zero dummy row at the start and the end of the run
    inputs = StepInputs(shape, 0, cos, sin)
    g = torch.Generator().manual_seed(100)
    outs, flats, margins = [], [], []
    chain.wires = []
    for t in range(a.steps):
        pos = a.hist + t
        x32 = torch.randn(TILE, ws.dims.hidden_size, generator=g).bfloat16()
        x32[: a.users] = case["hidden"][t]
        chain.set_inputs(inputs.host(pos))
        chain.set_hidden(x32)
        out = ttnn.to_torch(chain.run())
        outs.append(out[0, 0].float())
        flats.append(chain.dbg["flat"][0, 0].float())
        if chain.ks:
            chain.wires.append(chain.ks_tripwire())  # raises when the merge margin is visibly violated
        if probe:
            margins.append(chain.probe_margin()[0])
    chain.check_dummy_row("after the last step")
    return outs, flats, margins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--hist", type=int, default=700)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--cap", type=int, default=8320)
    ap.add_argument("--head", type=int, default=0)
    ap.add_argument(
        "--chip",
        type=int,
        default=None,
        help="the chip SHARD (pair * 2 + kv head) whose weights / data are used (default: --head); any shard runs on any device",
    )
    ap.add_argument("--layer", type=int, default=3, help="QSA layer of the checkpoint (3, 7, ..., 39)")
    ap.add_argument(
        "--probe-only",
        action="store_true",
        help="R0: only the K = 1 chain + the margin probe (no oracle, no PCC): one summary line per run",
    )
    ap.add_argument("--k", type=int, default=0, help="override the K table (QWEN4_QSA_KSPLIT_K) for the K-split chain")
    ap.add_argument("--probe", action="store_true", help="R0: the margin probe on the K = 1 chain")
    ap.add_argument("--no-split", action="store_true", help="only the K = 1 chain (R0)")
    ap.add_argument(
        "--zero-ones",
        action="store_true",
        help="F-1/F-5: zero the ones columns of every row >= hist after load_history (the model flow: reset zeroes the pool)",
    )
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--tailfuse",
        type=int,
        default=0,
        help="D-116 (c): both chains with tail_fuse (index_tail4 + main_tail_live in one program); compare with a --save-dir run without it",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-dir", default=None, help="sim run: save the per-step outputs of both chains (.pt)")
    ap.add_argument(
        "--compare-dir", default=None, help="silicon run: bit-compare the per-step outputs with the saved sim outputs"
    )
    a = ap.parse_args()
    a.probe = a.probe or a.probe_only  # --probe-only is the R0 run: it always probes
    if a.tailfuse:
        FAST["tail_fuse"] = True
    torch.set_num_threads(4)
    w, cfg = qd.load_weights(a.layer)
    geom = cfg.per_chip(4).qsa
    chip = a.head if a.chip is None else a.chip
    ws = w.chip_shard(geom, chip)
    U = a.users
    case = qd.make_case(w, users=U, hist=a.hist, steps=a.steps, seed=a.seed)
    kvh = chip % geom.kv_tp
    orc = qd.Oracle(ws, qd.shard_case(case, w, slice(0, U), kvh), U, a.hist, a.steps)
    shape = QsaShape.from_dims(ws.dims, users=U, ctx=a.cap, pad_to=2112)
    o = (
        [] if a.probe_only else [orc.step(case["hidden"][t]) for t in range(a.steps)]
    )  # oracle: out, pre-out gated attention, selection, new k row, v row
    case = dict(
        case, keys=case["keys"][:, kvh : kvh + 1], values=case["values"][:, kvh : kvh + 1]
    )  # this shard's kv head
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    ok = True
    res = {}
    try:
        for name, ksplit in (("k1", 0), ("ks", 1)):
            if ksplit and (a.no_split or a.probe_only):
                continue
            t0 = time.time()
            chain = build(dev, ws, shape, ksplit, a.k)
            kk = chain.ks.k if chain.ks else 1
            outs, flats, margins = run_steps(dev, chain, case, orc, ws, shape, a, a.probe and not ksplit)
            res[name] = (outs, flats)
            tag = f"R5_{name}_u{U}_h{a.hist}_s{a.steps}_k{a.k}"
            if a.save_dir:
                Path(a.save_dir).mkdir(parents=True, exist_ok=True)
                torch.save(dict(outs=torch.stack(outs), flats=torch.stack(flats)), Path(a.save_dir) / f"{tag}.pt")
            if a.compare_dir:
                ref = torch.load(Path(a.compare_dir) / f"{tag}.pt")
                bad = int((ref["outs"].view(torch.int32) != torch.stack(outs).view(torch.int32)).sum()) + int(
                    (ref["flats"].view(torch.int32) != torch.stack(flats).view(torch.int32)).sum()
                )
                ok &= bad == 0
                summary(rung="SIMCMP", case=tag, ok=int(bad == 0), mismatching_elements=bad)
            pool = ttnn.to_torch(chain.kv)[0].float()  # [U, ctx, 512 | 544]
            for t in range(0 if a.probe_only else a.steps):
                pos = a.hist + t
                live = outs[t][:U]
                dead = torch.cat([outs[t][U:]])
                dead_max = float(dead.abs().max()) if dead.numel() else 0.0  # 32 users: no dead rows
                row = torch.cat([o[t][4][:, 0], o[t][3][:, 0]], -1).float()  # [V | K] of the oracle's new row
                kv_pcc = qd.pcc(ksp.strip_ones(pool)[:, pos], row)
                okk = (
                    qd.pcc(live, o[t][0].float()) > 0.9995
                    and qd.pcc(flats[t][:U], o[t][1].float()) > 0.9995
                    and dead_max == 0.0
                    and bool(torch.isfinite(outs[t]).all())
                    and float(live.abs().max())
                    > 0.0  # audit 2 F2-5: an all-zero chain output never passes (qd.pcc is zero-norm safe now, this is the explicit gate)
                    and float(flats[t][:U].abs().max()) > 0.0
                    and kv_pcc > 0.9999
                    and (chain.ks is None or bool((pool[:, pos, ksp.HD : ksp.K_COL] == 1).all()))
                    and (
                        chain.ks is None or bool((pool[0, -1, ksp.HD : ksp.K_COL] == 0).all())
                    )  # F-1: the dummy-key row stays all-zero
                )
                ok &= bool(okk)
                summary(rung="R5", chain=name, users=U, k=kk, hist=a.hist, step=t, pos=pos, ok=int(okk),
                        pcc_out=round(qd.pcc(live, o[t][0].float()), 6), pcc_attn=round(qd.pcc(flats[t][:U], o[t][1].float()), 6),
                        pcc_kv_row=round(kv_pcc, 6), dead_absmax=dead_max, nan=int(torch.isnan(outs[t]).any()),
                        out_absmax=round(float(live.abs().max()), 4), wire_dmax=chain.wires[t]["dmax"] if chain.ks else "na",
                        wire_nmax=chain.wires[t]["nmax"] if chain.ks else "na")  # fmt: skip
            if margins:
                rep = ksp.margin_report(
                    torch.stack(margins), sink=chain.sink_x
                )  # against the X of this run (QWEN4_QSA_KSPLIT_X), not the default line
                summary(
                    rung="R0",
                    layer=a.layer,
                    chip=chip,
                    users=U,
                    hist=a.hist,
                    steps=a.steps,
                    **{
                        k: (int(v) if isinstance(v, bool) else round(v, 3) if isinstance(v, float) else v)
                        for k, v in rep.items()
                    },
                    x_minus_max=round(
                        rep["sink"] - rep["max"], 2
                    ),  # headroom of the upper line: must stay >= 10 (ksplit.MARGIN)
                    x_minus_min=round(
                        rep["sink"] - rep["min"], 2
                    ),  # lower line: must stay <= 75 (ksplit.EXP_UNDERFLOW)
                )
            if (
                a.tailfuse
            ):  # every step must have run the merged program (a silent fallback to the two programs would make the A/B vacuous)
                ok &= chain.tail_fused_runs == a.steps
            summary(rung="R5", chain=name, users=U, k=kk, hist=a.hist, built_and_ran_s=round(time.time() - t0, 1),
                    tailfuse=a.tailfuse, tail_fused_runs=chain.tail_fused_runs)  # fmt: skip
            chain.close()
        if "ks" in res:
            for t in range(a.steps):
                p_o = qd.pcc(res["ks"][0][t][:U], res["k1"][0][t][:U])
                p_a = qd.pcc(res["ks"][1][t][:U], res["k1"][1][t][:U])
                okk = (
                    p_o > 0.9998
                    and p_a > 0.9998
                    and float(res["ks"][0][t][:U].abs().max())
                    > 0.0  # audit 2 F2-5: the K-split output must be non-zero
                    and float(res["ks"][1][t][:U].abs().max()) > 0.0
                )
                ok &= bool(okk)
                summary(
                    rung="R5",
                    cmp="ks_vs_k1",
                    users=U,
                    hist=a.hist,
                    step=t,
                    ok=int(okk),
                    pcc_out=round(p_o, 6),
                    pcc_attn=round(p_a, 6),
                )
    finally:
        ttnn.close_mesh_device(dev)
    summary(rung="R5", done=1, ok=int(ok))
    if a.out:
        open(a.out, "a").write(json.dumps(dict(users=U, hist=a.hist, ok=ok)) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
