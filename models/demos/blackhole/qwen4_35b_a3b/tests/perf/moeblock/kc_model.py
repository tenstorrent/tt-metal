# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-C (Dflash2 wide verify, D-714) host model of the MoE slope c_moe [ms per extra verify row]: DRAM floor, the active-expert count A, the readout of the chip window.  No device.

  python kc_model.py floor                          # DRAM floor per active expert vs the measured slopes (item 1)
  python kc_model.py scenarios [--w 8]              # c_moe scenarios and the routing-correlation lever (items 1, 2); ``summary`` = floor / central / ceiling per W
  python kc_model.py proxy  --taps DIR --out npz    # A(W) from REAL hidden states: the g0 tap-A rows through the real router weights of the tapped layers (a PROXY of the MoE input), + routing file
  python kc_model.py rounds --npz FILE              # A per chip per layer from a recorded routing file (proxy now, a real capture later: same format)
  python kc_model.py roundslog --npz FILE [--a2 X]   # per-layer / per-chip A of REAL recorded wide rounds (``dump_expert_log`` from mtp_v2.ExpertLog) + c_moe
  python kc_model.py readout --jsonl FILE           # c_moe from the chip window (bench_wide_experts.py records) + the G-C1 verdict

c_moe(W) = LAYERS x (slope_us x (A_W - A_2) + loss_us) / (W - 2) / 1000   (D-702 / DFLASH2_PLAN 3.4): A_2 = active experts per chip of today's 8-row K2a round (plan convention 18; the proxy
and D-105 measured 13.6-14.0), loss_us = 28.5 = 1.14 ms / 40 layers, the K2a saving that the stock block at > 8 rows gives up (D-256 [M]), slope_us = stock op us per extra active expert (G-M0, LoFi).
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

# ---- geometry [M]: config.json of Qwen4-35B-A3B, ``experts_stock.Geo`` (EP4: 64 whole experts per chip) -----------------------------------------------------------------------------
HIDDEN, INTER, EL, TOPK, E_GLOBAL, LAYERS, CHIPS = 2048, 512, 64, 8, 256, 40, 4
BANKS = 8  # DRAM banks of a Blackhole chip (``mesh.dram_grid_size().x``)
BFP4_TILE_BYTES = 576
EXPERT_TILES = 3 * HIDDEN * INTER // 1024  # gate + up + down = 3 x 1024 tiles
EXPERT_BYTES = EXPERT_TILES * BFP4_TILE_BYTES  # 1,769,472 B
BW_PRACTICAL = 455e9  # B2-EXPERTS RESULT.md: the bandwidth bound the experts agent used (83.8 % of it at A = 41)
BW_PEAK = 511.5e9  # custom-kernel DRAM read peak (tests/perf/dram_peak.py)

# ---- measured slopes [M], us per active expert per layer ------------------------------------------------------------------------------------------------------------------------------
GM0 = ((14, 107.0), (45, 236.0))  # D-702: stock moe_compute op, LoFi, 32 rows, 14 -> 45 active experts
SLOPE_GM0 = (GM0[1][1] - GM0[0][1]) / (GM0[1][0] - GM0[0][0])  # 4.161 us / expert
OFFSET_GM0 = GM0[0][1] - SLOPE_GM0 * GM0[0][0]  # 48.8 us
MEASURED = {  # name -> (us per expert, source)
    "stock LoFi 32 rows (G-M0, the production recipe)": (SLOPE_GM0, "D-702"),
    "stock T=16 A=20 -> 40 (D-105 window4)": ((185.7 - 104.5) / 20, "D-105"),
    "stock rows 8/16 edge fit (RUNGB_DIAGNOSIS)": (4.64, "b2-moeblock rung A/B"),
    "K2a stream rows 8 (DRAM-bound)": (3.99, "RUNGB_DIAGNOSIS: 442 GB/s"),
    "K2a stream rows 16 (compute-bound, NBLK 2)": (5.74, "RUNGB_DIAGNOSIS"),
}
LOSS_US = 1140.0 / 40  # 28.5 us / layer: K2a saving at rows 8 (D-256), lost at rows > 8
A_BASE_PLAN = 18  # the plan's baseline A of the 8-row round (D-702); measured 13.6 (D-105 busiest, MTP k = 1 B = 4) / 14.0 (rung A real mean)
GATES = dict(
    pass_=0.95, stop=1.4, target=0.8, stretch=0.5
)  # G-C1 (plan) and the user's c target (1.73 central total, target <= 0.8, stretch 0.5)


def floor_us(bw: float = BW_PRACTICAL, experts: float = 1.0) -> float:
    return experts * EXPERT_BYTES / bw * 1e6


def bank_layout() -> dict:
    """Bytes per bank per active expert (``experts_stream.gate_up_layout`` / ``down_layout``: bank-local column-major BFP4): gate|up 16 I tiles / 8 banks = 2 (gate, up) column pairs of 64 K tiles
    per bank, down 64 H tiles / 8 banks = 8 columns of 16 K tiles per bank -> exactly balanced."""
    gu = (INTER // 32 // BANKS) * 2 * (HIDDEN // 32)
    dn = (HIDDEN // 32 // BANKS) * (INTER // 32)
    tiles = gu + dn
    return dict(
        gate_up_tiles=gu,
        down_tiles=dn,
        tiles_per_bank=tiles,
        bytes_per_bank=tiles * BFP4_TILE_BYTES,
        balanced=tiles * BANKS == EXPERT_TILES,
    )


def op_us(a: float, slope: float = SLOPE_GM0) -> float:
    return OFFSET_GM0 + slope * a


def c_moe(a_w: float, w: int, a_base: float = A_BASE_PLAN, loss_us: float = LOSS_US, slope: float = SLOPE_GM0) -> float:
    """ms per extra verify row (the plan's readout; ``a_w`` = busiest-chip active experts at width ``w``)."""
    if w <= 2:
        raise ValueError("c_moe needs W > 2")
    return LAYERS * (slope * (a_w - a_base) + loss_us) / (w - 2) / 1000.0


def a_uniform(t: float) -> float:
    """E[active local experts of one chip] for ``t`` independent rows routing uniformly (``Geo.expected_active``)."""
    return EL * (1.0 - (1.0 - TOPK / E_GLOBAL) ** t)


# ---- item 1 / 2: floor and scenarios ----------------------------------------------------------------------------------------------------------------------------------------------------
def floor_report() -> dict:
    rep = dict(
        expert_bytes=EXPERT_BYTES,
        expert_tiles=EXPERT_TILES,
        bank=bank_layout(),
        layers=LAYERS,
        bytes_per_layer_per_expert_chip=EXPERT_BYTES,
        stream_copy_gib=EL * LAYERS * EXPERT_BYTES / 2**30,
    )
    rep["floor_us_per_expert"] = {
        "455 GB/s practical bound": round(floor_us(BW_PRACTICAL), 3),
        "511.5 GB/s custom peak": round(floor_us(BW_PEAK), 3),
    }
    rep["floor_ms_per_round_per_extra_expert"] = {
        k: round(v * LAYERS / 1000, 4) for k, v in rep["floor_us_per_expert"].items()
    }
    rows = {}
    for name, (us, src) in MEASURED.items():
        rows[name] = dict(
            us_per_expert=round(us, 3),
            GBps=round(EXPERT_BYTES / us / 1e3, 1),
            pct_of_455=round(100 * floor_us(BW_PRACTICAL) / us, 1),
            pct_of_peak=round(100 * floor_us(BW_PEAK) / us, 1),
            src=src,
        )
    rep["measured"] = rows
    return rep


# A (busiest chip, mean over the 5 sampled layers) from the REAL-hidden-state proxy (``proxy`` + ``rounds``, 12 AgentX users, 400 draws, B = 4): W -> (A_2 of the 8-row round, A_W of the W-row round).
PROXY_AGENTX = {4: (13.1, 18.63), 5: (13.1, 20.54), 6: (13.1, 22.25), 8: (13.1, 25.25)}
PROXY_INDEP_T32 = (
    28.59  # same rows drawn independently (no consecutive-token structure): correlation alone is worth 0.88 x
)
PROXY_TO_REAL = (
    1.0,
    1.12,
    1.21,
)  # the proxy under-counts the real busiest-chip A (D-105 real text: 13.6 vs proxy 13.1 at W = 2 corr -> 1.04; plain B = 8 / 16: 16.2 / 25.0 vs 14.05 / 20.66 -> 1.15 / 1.21)


def scenarios(w: int = 8) -> list[dict]:
    """c_moe at ``w`` rows (B = 4 -> T = 4 w).  Two families: (a) the PLAN's A (uniform, baseline 18), (b) the real-hidden-state proxy scaled by PROXY_TO_REAL on BOTH A_2 and A_W (the baseline must come from the same routing kind)."""
    pr, pk = floor_us(BW_PRACTICAL), floor_us(BW_PEAK)
    out = []

    def add(name, a, slope=SLOPE_GM0, loss=LOSS_US, a_base=A_BASE_PLAN):
        out.append(
            dict(
                name=name,
                A=round(a, 2),
                slope_us=round(slope, 3),
                loss_us=round(loss, 1),
                A_base=round(a_base, 2),
                c_moe=round(c_moe(a, w, a_base, loss, slope), 3),
            )
        )

    add("plan ceiling (hi): busiest chip A 45, A_2 18", 45)
    add("plan central: uniform A 41, A_2 18", 41)
    add("uniform A 41 vs the measured-uniform A_2 14.4", 41, a_base=14.4)
    if w in PROXY_AGENTX:
        a2, aw = PROXY_AGENTX[w]
        for f in PROXY_TO_REAL:
            add(f"proxy x{f}: consecutive-token routing (A_2 {a2 * f:.1f}, A_W {aw * f:.1f})", aw * f, a_base=a2 * f)
        add("proxy x1.0, stock slope at the 455 GB/s floor", aw, slope=pr, a_base=a2)
        add("proxy x1.0, K2a-at-32 rows (no 28.5 loss), slope 3.99", aw, slope=3.99, loss=0.0, a_base=a2)
        add("proxy x1.0, no loss + slope at the 455 GB/s floor (FLOOR)", aw, slope=pr, loss=0.0, a_base=a2)
        add("proxy x1.0, no loss + slope at the 511.5 GB/s peak (absolute)", aw, slope=pk, loss=0.0, a_base=a2)
    return out


def summary(w: int = 8) -> dict:
    """The three numbers asked for: c_moe floor / central / ceiling at W = ``w``, B = 4, 8K [E]."""
    a2, aw = PROXY_AGENTX[w]
    mid = PROXY_TO_REAL[1]
    pr = floor_us(BW_PRACTICAL)
    return dict(
        W=w,
        ceiling=round(
            c_moe(a_uniform(4 * w) * 45 / 41, w), 3
        ),  # plan hi: uniform routing, busiest chip (45 / 41 at T = 32)
        central=round(c_moe(aw * mid, w, a_base=a2 * mid), 3),  # real-routing proxy x 1.12
        floor=round(
            c_moe(aw, w, a_base=a2, loss_us=0.0, slope=pr), 3
        ),  # + K2a at 32 rows + slope at the 455 GB/s bound
        floor_without_new_kernel=round(c_moe(aw, w, a_base=a2), 3),  # proxy as measured, stock block, stock slope
        plan_central=round(c_moe(a_uniform(4 * w), w), 3),
    )


# ---- the real-hidden-state proxy ----------------------------------------------------------------------------------------------------------------------------------------------------
def _router_weight(layer: int):
    import json as _j
    import os

    import torch
    from safetensors import safe_open

    snap = os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
    )
    name = f"model.language_model.layers.{layer}.mlp.gate.weight"
    shard = _j.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"][name]
    with safe_open(f"{snap}/{shard}", framework="pt") as f:
        return f.get_tensor(name).to(torch.bfloat16)  # [256, 2048]


def build_proxy(taps_dir: str, out: str, layers=(20, 24, 28, 32, 36), users=None, threads: int = 2) -> dict:
    """tap A of layer L = the normed block layer L's attention reads (``dfl/INTERFACE.md`` I3); the router of layer L on it is a PROXY of layer L's MoE input (the residual one attention + MoE
    earlier / later): the same kind of tensor, scale and token-to-token structure, not the same values.  -> ``out`` npz: ids int16 [U, n_max, L, 8] (-1 pad), n [U].
    """
    import glob
    import os

    import torch

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_front import reference as ref

    torch.set_num_threads(threads)
    W = {l: _router_weight(l) for l in layers}
    files = sorted(glob.glob(os.path.join(taps_dir, "u*.pt")))
    if users is not None:
        files = [files[i] for i in users]
    per_user = []
    for fpath in files:
        d = torch.load(fpath, map_location="cpu", weights_only=False)
        a = d["A"]  # bf16 [5, n, 2048], tap k at layer 20 + 4 k
        n = a.shape[1]
        ids = np.full((n, len(layers), TOPK), -1, np.int16)
        for li, l in enumerate(layers):
            k = (l - 20) // 4
            lg = (a[k].float() @ W[l].float().T).bfloat16()  # [n, 256] bf16 logits like the device router
            i, _ = ref.router_top8(lg)
            ids[:, li, :] = i.numpy().astype(np.int16)
        per_user.append(ids)
        del d, a
    nmax = max(p.shape[0] for p in per_user)
    arr = np.full((len(per_user), nmax, len(layers), TOPK), -1, np.int16)
    for u, p in enumerate(per_user):
        arr[u, : p.shape[0]] = p
    np.savez_compressed(
        out,
        ids=arr,
        n=np.array([p.shape[0] for p in per_user]),
        layers=np.array(layers),
        kind="proxy:tapA-through-router",
    )
    return dict(users=len(per_user), n=[int(p.shape[0]) for p in per_user], layers=list(layers), out=out)


def active_per_chip(rows_ids: np.ndarray, chip_of: np.ndarray | None = None) -> np.ndarray:
    """rows_ids [T, 8] global expert ids of one layer -> active experts of each of the 4 chips (default: chip c owns ids 64 c .. 64 c + 63; ``chip_of`` [256] = any other static expert -> chip map)."""
    u = np.unique(rows_ids[rows_ids >= 0])
    return np.bincount(u // EL if chip_of is None else chip_of[u], minlength=CHIPS)[:CHIPS]


def balanced_chip_of(ids: np.ndarray, n: np.ndarray, users) -> np.ndarray:
    """Static per-layer expert -> chip map [L, 256] that spreads the popular experts: sort by routing frequency over ``users``' tokens, deal 0 1 2 3 3 2 1 0 ... (64 per chip).  A conversion-time
    permutation (the ``moe_compute`` ``mapping`` tensor already carries expert ownership); no new numerics."""
    L = ids.shape[2]
    out = np.empty((L, E_GLOBAL), np.int64)
    snake = np.array([r if r < CHIPS else 2 * CHIPS - 1 - r for r in (np.arange(E_GLOBAL) % (2 * CHIPS))])
    for l in range(L):
        f = np.zeros(E_GLOBAL, np.int64)
        for u in users:
            f += np.bincount(ids[u, : n[u], l, :].ravel().astype(np.int64), minlength=E_GLOBAL)
        out[l, np.argsort(-f, kind="stable")] = snake
    return out


def sample_rows(ids, n, rng, B: int, W: int, indep: bool, users):
    """-> ids [L, B W, 8] in compact order (row j B + u).  ``indep``: every row from an independent random (user, position) = no consecutive-token structure."""
    L = ids.shape[2]
    out = np.empty((L, B * W, TOPK), np.int64)
    if indep:
        for r in range(B * W):
            u = users[rng.integers(len(users))]
            p = rng.integers(64, n[u])
            out[:, r, :] = ids[u, p]
        return out
    us = rng.choice(users, size=B, replace=False)
    for ui, u in enumerate(us):
        p = rng.integers(64, n[u] - W)
        for j in range(W):
            out[:, j * B + ui, :] = ids[u, p + j]
    return out


def rounds_report(
    npz: str, B: int = 4, widths=(2, 4, 5, 6, 8), draws: int = 600, seed: int = 0, users=None, balance_train=None
) -> dict:
    """``balance_train``: users whose routing frequencies define a static balanced expert -> chip map; ``users`` (disjoint) are then the held-out test users (tag ``bal``)."""
    d = np.load(npz, allow_pickle=True)
    ids, n = d["ids"], d["n"]
    users = list(range(ids.shape[0])) if users is None else list(users)
    rng = np.random.default_rng(seed)
    bal = balanced_chip_of(ids, n, balance_train) if balance_train else None
    res = {}
    for w in widths:
        row = {}
        for tag, indep in (("corr", False), ("indep", True)) + ((("bal", False),) if bal is not None else ()):
            busy, mean = [], []
            for _ in range(draws):
                r = sample_rows(ids, n, rng, B, w, indep, users)
                a = np.stack(
                    [active_per_chip(r[l], bal[l] if tag == "bal" else None) for l in range(r.shape[0])]
                )  # [L, 4]
                busy.append(a.max(axis=1).mean())  # the busiest chip of each layer bounds the step
                mean.append(a.mean())
            row[tag] = dict(
                A_busiest=round(float(np.mean(busy)), 2),
                A_chipmean=round(float(np.mean(mean)), 2),
                A_busiest_sd=round(float(np.std(busy)), 2),
            )
        row.update(
            T=B * w,
            A_uniform=round(a_uniform(B * w), 2),
            ratio_corr_over_indep=round(row["corr"]["A_busiest"] / row["indep"]["A_busiest"], 3),
        )
        res[w] = row
    base = res[2]["corr"]["A_busiest"] if 2 in res else A_BASE_PLAN
    for w, row in res.items():
        if w > 2:
            aw = row["corr"]["A_busiest"]
            row["c_moe_vs_measured_A2"] = round(c_moe(aw, w, a_base=base), 3)
            row["c_moe_vs_plan_A2_18"] = round(c_moe(aw, w), 3)
            row["c_moe_if_uniform_A41ish"] = round(c_moe(row["indep"]["A_busiest"], w, a_base=base), 3)
    return dict(npz=npz, kind=str(d["kind"]) if "kind" in d else "?", B=B, draws=draws, A_2_measured=base, widths=res)


# ---- real traffic: record the router ids of the wide rounds (ExpertLog, eager rounds) and read them back ----------------------------------------------------------------------------
def dump_expert_log(log, path: str, B: int, W: int, note: str = "") -> dict:
    """``mtp_v2.ExpertLog`` (its ``rows`` = [(layer, ids [rows, 8])], the persistent router ids of every device's front, checked identical) -> ``path`` npz ``rounds_ids`` int16 [N, L, 32, 8]
    (compact carrier rows; rows >= B W carry row 0's routing under the fold).  K-H calls this at the end of the eager wide-round window (G1) so the per-layer, per-chip active experts of REAL
    traffic are on disk; ``rounds`` / ``bench_wide_experts.py --routing-npz`` read it."""
    per: dict = {}
    for layer, ids in log.rows:
        per.setdefault(int(layer), []).append(np.asarray(ids).reshape(-1, TOPK)[:32])
    layers = sorted(per)
    n = min(len(v) for v in per.values())
    arr = np.stack([np.stack(per[l][:n]) for l in layers], axis=1).astype(np.int16)
    np.savez_compressed(path, rounds_ids=arr, layers=np.array(layers), B=B, W=W, kind=f"real:ExpertLog {note}".strip())
    return dict(path=path, rounds=n, layers=len(layers), B=B, W=W)


def rounds_log_report(npz: str, a2: float | None = None) -> dict:
    """Per layer and per chip: active experts over the recorded wide rounds (live rows B W only), the busiest chip per layer, and the c_moe they imply (``a2`` = the 8-row round's A from the same
    kind of traffic; default the proxy's 13.1)."""
    d = np.load(npz, allow_pickle=True)
    arr, B, W = d["rounds_ids"].astype(np.int64), int(d["B"]), int(d["W"])
    live = arr[:, :, : B * W, :]  # [N, L, B W, 8]
    N, L = live.shape[:2]
    a = np.array([[active_per_chip(live[r, l]) for l in range(L)] for r in range(N)])  # [N, L, 4]
    busy = a.max(axis=2)  # [N, L]
    a2 = PROXY_AGENTX[4][0] if a2 is None else a2
    mean_busy = float(busy.mean())
    return dict(
        npz=npz, kind=str(d["kind"]), B=B, W=W, rounds=N, layers=[int(v) for v in d["layers"]],
        A_chip_mean_per_layer=[round(float(v), 2) for v in a.mean(axis=0).mean(axis=1)],
        A_busiest_per_layer=[round(float(v), 2) for v in busy.mean(axis=0)],
        A_per_chip_mean=[round(float(v), 2) for v in a.mean(axis=(0, 1))],
        A_busiest_mean=round(mean_busy, 2), A_busiest_p90=round(float(np.percentile(busy, 90)), 2), A_2_used=a2,
        c_moe=round(c_moe(mean_busy, W, a_base=a2), 3) if W > 2 else None,
    )  # fmt: skip


# ---- chip window readout --------------------------------------------------------------------------------------------------------------------------------------------------------------
def readout(jsonl: str) -> dict:
    """``bench_wide_experts.py`` records ``ev = wide_op`` {W, mode, A (busiest), us}; the reference row is the W = 2 record of the SAME routing source (the 8-row round whose stock op is the baseline;
    the K2a saving 28.5 us is added back: today's round runs K2a at W = 2).  c_moe(W) = 40 (us_W - us_2 + 28.5) / (W - 2) / 1000, medians over the records.
    """
    recs = [json.loads(line) for line in open(jsonl) if line.strip()]
    ops = [r for r in recs if r.get("ev") == "wide_op"]
    by = {}
    for r in ops:
        by.setdefault((r.get("src", "?"), r["W"]), []).append(r)
    out = {}
    for (src, w), rs in sorted(by.items()):
        out.setdefault(src, {})[w] = dict(
            us=float(np.median([r["us"] for r in rs])), A=float(np.median([r["A"] for r in rs])), n=len(rs)
        )
    res = dict(sources=out, c_moe={}, gates=GATES)
    verdict = "NO-DATA"
    for src, per in out.items():
        if 2 not in per:
            continue
        for w, v in per.items():
            if w > 2:
                res["c_moe"].setdefault(src, {})[w] = round(
                    LAYERS * (v["us"] - per[2]["us"] + LOSS_US) / (w - 2) / 1000, 3
                )
    worst = [c for per in res["c_moe"].values() for w, c in per.items() if w in (5, 6, 8)]
    if worst:
        m = max(worst)
        verdict = "PASS" if m <= GATES["pass_"] else ("STOP" if m > GATES["stop"] else "CONDITIONAL")
    res["verdict"] = verdict
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("floor")
    p = sub.add_parser("scenarios")
    p.add_argument("--w", type=int, default=8)
    sub.add_parser("summary")
    p = sub.add_parser("proxy")
    p.add_argument("--taps", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--users", default="")
    p = sub.add_parser("rounds")
    p.add_argument("--npz", required=True)
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--draws", type=int, default=600)
    p.add_argument("--users", default="")
    p.add_argument(
        "--balance-train", default=""
    )  # users that define the static balanced expert -> chip map (disjoint from --users)
    p = sub.add_parser("roundslog")
    p.add_argument("--npz", required=True)
    p.add_argument("--a2", type=float, default=None)
    p = sub.add_parser("readout")
    p.add_argument("--jsonl", required=True)
    a = ap.parse_args(argv)
    users = [int(v) for v in a.users.split(",")] if getattr(a, "users", "") else None
    if a.cmd == "floor":
        r = floor_report()
    elif a.cmd == "scenarios":
        r = scenarios(a.w)
    elif a.cmd == "summary":
        r = {w: summary(w) for w in PROXY_AGENTX}
    elif a.cmd == "proxy":
        r = build_proxy(a.taps, a.out, users=users)
    elif a.cmd == "rounds":
        r = rounds_report(
            a.npz,
            a.B,
            draws=a.draws,
            users=users,
            balance_train=[int(v) for v in a.balance_train.split(",")] if a.balance_train else None,
        )
    elif a.cmd == "roundslog":
        r = rounds_log_report(a.npz, a.a2)
    else:
        r = readout(a.jsonl)
    print(json.dumps(r, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
