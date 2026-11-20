# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which chip is the slowest in the MLP layer program, replay after replay: the same chips (placement: the DRAM
banks' endpoints differ between chips and the MoE placement is computed from chip (0, 0)) or a different one every
time?

    HY4_MOCK=1 run_in_ktree.sh mlpt_hist_mock <this file>
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 run_in_ktree.sh mlpt_hist <this file> -x

The program of tests/test_mlp_latency.py (stamped build, crafted router, zero expert weights, union of 48 + the
shared expert, post + pre form), nothing new in it. One trace of one call; per sample the stamps of every chip's hub
and the MoE piece's per-core timing words are read back:
  single   SINGLES replays, each blocking, read after each (the chips are idle between replays)
  burst    BURSTS rounds of 20 replays back to back and one synchronize, read after each round (the stamps of a
           round's last replay: what a chain of programs sees)
Per chip and sample: router phase (x arrived -> expert cores released), expert phase (released -> partial
complete), and inside the expert phase the latest gate|up core, finisher and down core of every DRAM bank.
The raw samples go to $HY4_MLPT_DUMP (default /mnt/data/zni/hy4/logs/mlpt_hist/samples.pt). Log lines start with
HY4_MLPT."""

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.layer_mlp.program import E, HIDDEN, MlpLayer, is_mock
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_latency import CYCLE_NS, crafted, zero_streams
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import FIRST_WAIT, galaxy, site_params
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import bank_anchors

UNION = 48
SINGLES = int(os.environ.get("HY4_MLPT_SINGLES", "24"))
BURSTS = int(os.environ.get("HY4_MLPT_BURSTS", "8"))
DUMP = Path(os.environ.get("HY4_MLPT_DUMP", "/mnt/data/zni/hy4/logs/mlpt_hist/samples.pt"))


def us(ticks):
    return (int(ticks) & 0xFFFFFFFF) * CYCLE_NS / 1e3


def chip_anchors(mesh_device):
    """{coord: ((x, y) of the worker core next to each DRAM bank's NOC0 endpoint)} chip by chip (None: no per-chip
    query in this build)."""
    out = {}
    rows, cols = tuple(mesh_device.shape)
    for r in range(rows):
        for c in range(cols):
            try:
                a = mesh_device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, ttnn.MeshCoordinate(r, c))
            except TypeError:
                return None
            out[(r, c)] = tuple((v.x, v.y) for v in ([a[b] for b in sorted(a)] if isinstance(a, dict) else list(a)))
    return out


def sample(mlp):
    """One sample: per chip the hub's five stamps (us on the chip's clock, from the hub's start) and the MoE piece's
    per-core (first hand-over, end) after the release, by role and bank."""
    topo, t = mlp.topo, mlp.t
    words = t.read_words()
    hub = (mlp.op.hub.x, mlp.op.hub.y)
    status = ttnn.get_device_tensors(mlp.op.status)
    out = {}
    for coord in topo.chips:
        w = t.core_words(words[coord], hub)
        st = [int(v) for v in w[tp.W_STAMP : tp.W_STAMP + 4]] + [int(w[15])]
        op = mlp.op_root if coord == topo.root else mlp.op
        sw = [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(status[topo.chip(coord)]).flatten().tolist()]

        def core(c):
            n = op._noc(c)
            i = 16 + 2 * ((n.y - 2) * 16 + n.x)
            return (us(sw[i]), us(sw[i + 1]))

        out[coord] = {
            "x": us(st[1] - st[0]),
            "router": us(st[2] - st[1]),
            "experts": us(st[3] - st[2]),
            "feed": us(st[4] - st[3]),
            "moe_hub": [us(v) for v in sw[8:11]],
            "gate_up": {b: [core(c) for c in op.g_cores[b]] for b in op.banks},
            "down": {b: [core(c) for c in op.d_cores[b]] for b in op.banks},
            "finish": [core(c) for c in op.fin],
            "status": sw[:6],
        }
    return out


def analyse(samples, anchors, root, label):
    """Log the per-chip table and the split of the slowest chip's excess into a per-chip part and a per-replay part.
    Returns the figures as a dict."""
    chips = sorted(samples[0])
    n = len(samples)
    ex = torch.tensor([[s[c]["experts"] for c in chips] for s in samples])  # [samples, chips]
    ro = torch.tensor([[s[c]["router"] for c in chips] for s in samples])
    others = [i for i, c in enumerate(chips) if c != root]
    med_chip = ex.median(dim=0).values  # each chip's own median over the samples
    grand = med_chip[others].median().item()
    slowest = ex.argmax(dim=1)
    counts = torch.bincount(slowest, minlength=len(chips)).tolist()
    worst = ex.max(dim=1).values
    med_sample = ex[:, others].median(dim=1).values
    # the slowest chip's excess over the sample's median chip, split: how much of it that chip has in every sample
    # (its own median over the samples minus the grand median: placement) and how much only in this sample
    own = torch.tensor([med_chip[slowest[i]].item() - grand for i in range(n)])
    excess = worst - med_sample
    order = sorted(range(len(chips)), key=lambda i: -med_chip[i].item())
    table = "; ".join(
        f"{chips[i]} med {med_chip[i]:.1f} min {ex[:, i].min():.1f} max {ex[:, i].max():.1f} slowest x{counts[i]}"
        + (f" bank cols {sorted({a[0] for a in anchors[chips[i]]})}" if anchors else "")
        for i in order
    )
    logger.info(f"HY4_MLPT {label}: expert phase per chip over {n} samples (us; sorted by the chip's median): {table}")
    # rank agreement between the two halves of the samples (do the same chips stay slow?)
    half = n // 2
    a, b = ex[:half].mean(dim=0), ex[half:].mean(dim=0)
    rank = lambda v: v.argsort().argsort().float()
    spearman = torch.corrcoef(torch.stack((rank(a), rank(b))))[0, 1].item() if half >= 2 else float("nan")
    by_class = {}
    if anchors:
        for i, c in enumerate(chips):
            by_class.setdefault(tuple(sorted({a_[0] for a_ in anchors[c]})), []).append(i)
    cls = "; ".join(
        f"bank columns {list(k)}: {len(v)} chips, median of medians {med_chip[v].median():.1f}, mean max {ex[:, v].max(dim=0).values.mean():.1f}, slowest in {sum(counts[i] for i in v)} of {n}"
        for k, v in by_class.items()
    )
    out = dict(
        grand_median=grand,
        slowest_mean=worst.mean().item(),
        excess_mean=excess.mean().item(),
        own_mean=own.mean().item(),
        chip_median_spread=(med_chip[others].min().item(), med_chip[others].max().item()),
        distinct_slowest=sum(1 for v in counts if v),
        top_count=max(counts),
        spearman=spearman,
        router=(ro.min().item(), ro.median().item(), ro.max().item()),
    )
    logger.info(
        f"HY4_MLPT {label} summary: {n} samples x {len(chips)} chips; expert phase: median chip {grand:.1f} us (chips' own "
        f"medians {out['chip_median_spread'][0]:.1f} to {out['chip_median_spread'][1]:.1f}); slowest chip of a sample "
        f"mean {out['slowest_mean']:.1f} (min {worst.min():.1f}, max {worst.max():.1f}), i.e. {out['excess_mean']:.1f} over "
        f"the sample's median chip, of which {out['own_mean']:.1f} is that chip's own median over the grand median "
        f"(placement) and {out['excess_mean'] - out['own_mean']:.1f} only in that sample; the slowest chip was "
        f"{out['distinct_slowest']} different chips (the most frequent one {out['top_count']} times of {n}); rank "
        f"correlation of the chips' means between the two halves of the samples {spearman:.2f}; router phase min "
        f"{out['router'][0]:.1f} median {out['router'][1]:.1f} max {out['router'][2]:.1f}" + (f"; {cls}" if cls else "")
    )
    # inside the slowest chip of each sample: which stage is late against the same stage on the sample's other chips
    lines = []
    for i, s in enumerate(samples):
        c = chips[slowest[i]]
        d = s[c]
        end = lambda cores: max(v[1] for v in cores)
        g = {b: end(v) for b, v in d["gate_up"].items()}
        dn = {b: end(v) for b, v in d["down"].items()}
        ref_g = torch.tensor([max(end(v) for v in s[o]["gate_up"].values()) for o in chips if o not in (c, root)]).median().item()
        ref_f = torch.tensor([end(s[o]["finish"]) for o in chips if o not in (c, root)]).median().item()
        lines.append(
            f"#{i} {c} experts {d['experts']:.1f}: gate|up end by bank {[round(g[b], 1) for b in sorted(g)]} (other chips' "
            f"latest, median {ref_g:.1f}), finishers {end(d['finish']):.1f} ({ref_f:.1f}), down end by bank {[round(dn[b], 1) for b in sorted(dn)]}"
        )
    logger.info(f"HY4_MLPT {label} the slowest chip of each sample, by stage (us after the release): " + " | ".join(lines))
    return out


@galaxy
def test_chip_histogram(mesh_device):
    mlp = MlpLayer(mesh_device, timing=True, wait_limit=FIRST_WAIT)
    streams = (
        tuple(L.to_device_stream(mesh_device, torch.zeros(64, 256)) for _ in range(2)) if is_mock() else zero_streams(mesh_device)
    )
    mlp.set_layer(1, [site_params(1)], 0, torch.ones(HIDDEN), torch.eye(E, HIDDEN), torch.zeros(E), streams=streams)
    if is_mock():  # the build compiles; nothing is timed
        mlp.run(post=True)
        return
    anchors = chip_anchors(mesh_device)
    if anchors:
        kinds = {}
        for c, a in anchors.items():
            kinds.setdefault(a, []).append(c)
        for a, chips in kinds.items():
            logger.info(f"HY4_MLPT bank anchors {list(a)}: {len(chips)} chips {chips}")
    x, picks = crafted(UNION)
    mlp.set_streams(x)
    mlp.set_f(torch.zeros(L.ROWS, HIDDEN))
    ttnn.synchronize_device(mesh_device)
    run = lambda: mlp.run(post=True)
    run()
    ttnn.synchronize_device(mesh_device)
    status = mlp.status()
    assert not status, f"words not at rest: {status}"
    ids = mlp.read_chip(mlp.topo.root)["ids"]
    assert all(sorted(ids[r].tolist()) == picks[r] for r in range(L.ROWS)), f"picks {ids.tolist()}"
    trace_id, _ = tracing.capture(mesh_device, run)
    singles, bursts, burst_us = [], [], []
    try:
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        for _ in range(SINGLES):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            ttnn.synchronize_device(mesh_device)
            singles.append(sample(mlp))
        for _ in range(BURSTS):
            burst_us.append(tracing.replay_ms(mesh_device, trace_id, 20) * 1e3)
            bursts.append(sample(mlp))
    finally:
        ttnn.release_trace(mesh_device, trace_id)
    status = mlp.status()
    assert not status, f"after the replays: words not at rest: {status}"
    DUMP.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"singles": singles, "bursts": bursts, "burst_us": burst_us, "anchors": anchors, "union": UNION}, DUMP)
    logger.info(f"HY4_MLPT traced, 20 replays back to back, one call per trace: {[round(v, 1) for v in burst_us]} us per call")
    analyse(singles, anchors, mlp.topo.root, f"single U={UNION}")
    analyse(bursts, anchors, mlp.topo.root, f"burst U={UNION}")
    analyse(singles + bursts, anchors, mlp.topo.root, f"all U={UNION}")
