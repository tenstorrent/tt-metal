# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SP.2 probe (F340; not a gate): ttnn.bringup.ds41.sparse_sdpa alone at DeepSeek-V4.1's real shapes on the mesh, with
the ROW_BFP4 records inside main's KV staging (#67925 / #68547: sample -> plan -> copy -> per-pick table), the fork
option kv_staging=False (every pick from DRAM: SP.1's record gathers) vs True (main's planner decides), both sides in
one process (the option is a call argument). The cases, inputs and seed are test_sp1_sdpa_probe's (the same random
data in the same order), so chip 0's outputs also compare byte for byte with SP.1's saved committed-fork outputs
(SP2_SP1_OUT, default /tmp/sp1/probe/new.pt) when present.

Cases (64 heads, 256 queries a chip = an 8192 chunk on 32 chips, k_chunk 128, scale 1, an attention sink, the model's
attention compute config and its core cap, max_grid):
- c131k / c1m: ROW_BFP4 records (131072 / 4 and 1044480 / 4 history rows) + a bf16 window region, [window 128 | top-k
  512] with random top-k picks over the history;
- lanes131k / lanes1m: the same with kv_lanes (4 lane histories) and the lane map a runtime value;
- win: a window-only layer, BF16 region (not staged in main either: off / on are one program);
- hot131k: c131k with every top-k pick inside rows [0, 1024) (one staging block: the best case).
For every case also main's plan emulated on the case's picks (BlockPlan / sample_picks in sparse_sdpa_gather.hpp, the
whole-token split over the op's cores): the staged blocks and the share of all top-k picks inside them.
Prints `[sp2] <case> off <ms> on <ms> ...` (device time per call, real-time profiler, slowest chip).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh \
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_sp2_sdpa_probe.py"
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing import profiler
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True

_spec = importlib.util.spec_from_file_location(
    "ckv_bfp4_reference", Path(ttnn.__file__).parent / "bringup" / "ds41" / "bfp_pack" / "tests" / "reference.py"
)
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

ITERS = int(os.environ.get("SP2_ITERS", "20"))
CHECK = int(os.environ.get("SP2_CHECK", "8"))
OUT = Path(os.environ.get("SP2_OUT", "/tmp/sp2/probe"))
SP1_OUT = Path(os.environ.get("SP2_SP1_OUT", "/tmp/sp1/probe/new.pt"))
CASES = [c for c in os.environ.get("SP2_CASES", "c131k,c1m,lanes131k,lanes1m,win,hot131k").split(",") if c]
HOT = 1024  # hot131k: every top-k pick inside one 1024-row block (main's staged block: the best case for KV staging)
K_DIM, WIN, TOP, KC, H, S = 512, 128, 512, 128, 64, 256
TW = WIN + S  # the window region: 128 carry rows + the chip's rows
DISTINCT = 4096  # distinct encoded rows, tiled over the history (values do not change the timing)
LANES, SENT = 4, -1


def _dev(mesh, t, dtype):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _history(g, T):
    x = torch.randn(DISTINCT, K_DIM, generator=g) * torch.pow(
        2.0, torch.randint(-3, 3, (DISTINCT, 1), generator=g).float()
    )
    rows = ref.encode_rows(x.bfloat16())
    vals = ref.decode_rows(rows).to(torch.bfloat16)  # exact in bf16
    reps = (T + DISTINCT - 1) // DISTINCT
    return rows.repeat(reps, 1)[:T], vals  # row r holds vals[r % DISTINCT]


def _index(g, T, top, hot=0):
    idx = torch.full((1, 1, S, WIN + top), SENT, dtype=torch.int64)
    for s in range(S):
        idx[0, 0, s, :WIN] = torch.arange(s + 1, s + 1 + WIN)  # the window: region rows s+1 .. s+128
        if top:
            idx[0, 0, s, WIN:] = torch.randint(0, hot or T, (top,), generator=g)
    return idx


def _golden(q, win, vals, idx, sink, rows):
    """float32 softmax(q k^T) v with the sink, on the stored values, for query rows ``rows`` (all heads)."""
    out = []
    for s in rows:
        i = idx[0, 0, s]
        w = i[:WIN]
        keys = [win[w[w >= 0]].float()]
        if i.numel() > WIN:
            t = i[WIN:]
            keys.append(vals[t[t >= 0] % DISTINCT].float())
        k = torch.cat(keys)
        sc = q[0, :, s].float() @ k.T  # [H, n]
        m = torch.maximum(sc.amax(-1, keepdim=True), sink.float().view(-1, 1))
        p = torch.exp(sc - m)
        den = p.sum(-1, keepdim=True) + torch.exp(sink.float().view(-1, 1) - m)
        out.append((p @ k) / den)
    return torch.stack(out, 1)  # [H, len(rows), K]


def plan_emulated(idx_t, rows, cores, top_from=WIN, shift=10, cap=None):
    """main's KV staging plan on these picks (sparse_sdpa_gather.hpp sample_picks / BlockPlan, tuning constants of
    sparse_sdpa_tuning.hpp), the whole-token split over ``cores``: (staged blocks, share of every valid top-k pick inside
    them, samples). ``cap``: the staging L1's block capacity (None: unbounded; the device's is set by its free L1)."""
    stride, samples, levels, knee_pct, miss_cost, copy_1k = 8, 32, 64, 65, 30, 25
    picks = idx_t[0, 0, :, top_from:]
    topk = picks.shape[-1]
    step = max(topk // samples, 1)
    nblocks = rows >> shift
    base, extra = divmod(S, cores)
    counts, seen, total = {}, [], 0
    for c in range(0, cores, stride):
        if base + (1 if c < extra else 0) == 0:
            continue
        row = picks[c * base + min(c, extra)].tolist()
        n = 0
        for k in range(0, topk, step):
            if n >= samples or row[k] < 0:
                break
            b = row[k] >> shift
            b = b if b < nblocks else -1  # (the partial last block and ids past the cache: always missed)
            if counts.get(b, 0) == 0:
                seen.append(b)
            counts[b] = min(counts.get(b, 0) + 1, 255)
            n += 1
            total += 1
    if nblocks == 0 or total == 0:
        return set(), 0.0, total
    level = [0] * levels
    for b in seen:
        if b >= 0:
            level[min(counts[b], levels - 1)] += 1
    cap = cap if cap is not None else 1 << 30
    knee = knee_pct * total
    best_cost, best_level, best_blocks, taken, covered = miss_cost * knee, levels, 0, 0, 0
    for v in range(levels - 1, 0, -1):
        if taken >= cap:
            break
        take = min(level[v], cap - taken)
        if take == 0:
            continue
        taken += take
        covered += take * v
        miss = max(knee - covered * 100, 0)
        cost = copy_1k * (taken << shift) // 1024 * total + miss_cost * miss
        if cost < best_cost:
            best_cost, best_level, best_blocks = cost, v, taken
    staged = []
    for pass_ in range(2):
        for b in seen:
            if len(staged) >= best_blocks:
                break
            v = min(counts[b], levels - 1)
            if b >= 0 and (v > best_level if pass_ == 0 else v == best_level):
                staged.append(b)
    valid = picks[picks >= 0]
    hit = torch.isin(valid >> shift, torch.tensor(staged, dtype=valid.dtype)).sum().item() if staged else 0
    return set(staged), hit / max(valid.numel(), 1), total


@mesh_parametrize
@pytest.mark.timeout(3600)
def test_sp2_sdpa_probe(mesh_device):
    from models.demos.deepseek_v41_flash_d_p.tt.common import attn_compute_config
    from models.demos.deepseek_v41_flash_d_p.tt.cores import max_grid

    mesh = mesh_device
    ckc = attn_compute_config(mesh)
    grid = max_grid(mesh)
    n_cores = grid.x * grid.y
    n_chips = mesh.get_num_devices()
    g = torch.Generator().manual_seed(0)
    q_t = (torch.randn(1, H, S, K_DIM, generator=g) * K_DIM**-0.5).to(torch.bfloat16)
    win_t = torch.randn(TW, K_DIM, generator=g).to(torch.bfloat16)
    sink_t = (torch.randn(H, generator=g) * 0.5).to(torch.bfloat16)
    q, win, sink = _dev(mesh, q_t, ttnn.bfloat16), _dev(mesh, win_t.view(1, 1, TW, K_DIM), ttnn.bfloat16), None
    sink = _dev(mesh, sink_t.view(1, 1, 1, H), ttnn.bfloat16)
    hist = {}

    def history(T):
        if T not in hist:
            rows, vals = _history(g, T)
            hist[T] = (_dev(mesh, rows.view(1, 1, T, -1), ttnn.uint8), vals, rows)
        return hist[T]

    cases = []  # (name, run(staging), idx_t, vals, T)
    for name in CASES:
        if name == "win":
            idx_t = _index(g, 0, 0)
            idx = _dev(mesh, idx_t.to(torch.int32), ttnn.uint32)

            def run(staging, idx=idx):
                return ttnn.bringup.ds41.sparse_sdpa(
                    q,
                    win,
                    idx,
                    K_DIM,
                    kv_format=ttnn.bringup.ds41.SparseKVFormat.BF16,
                    scale=1.0,
                    k_chunk_size=KC,
                    compute_kernel_config=ckc,
                    attention_sink=sink,
                    max_grid=grid,
                    kv_staging=staging,
                )

            cases.append((name, run, idx_t, None, 0))
            continue
        T = (131072 if name.endswith("131k") else 1044480) // 4
        kv, vals, rows = history(T)
        idx_t = _index(g, T, TOP, HOT if name.startswith("hot") else 0)
        idx = _dev(mesh, idx_t.to(torch.int32), ttnn.uint32)
        lanes = None
        if name.startswith("lanes"):  # 4 lane histories (the same values: the timing reads 4 buffers)
            lanes = [kv] + [_dev(mesh, rows.view(1, 1, T, -1), ttnn.uint8) for _ in range(LANES - 1)]
            lane_of_chip = [c * LANES // n_chips for c in range(n_chips)]

        def run(staging, kv=kv, idx=idx, lanes=lanes):
            extra = {"kv_lanes": lanes, "kv_lane_of_chip": lane_of_chip, "kv_lane_map_runtime": True} if lanes else {}
            return ttnn.bringup.ds41.sparse_sdpa(
                q,
                kv,
                idx,
                K_DIM,
                kv_format=ttnn.bringup.ds41.SparseKVFormat.ROW_BFP4,
                scale=1.0,
                k_chunk_size=KC,
                compute_kernel_config=ckc,
                attention_sink=sink,
                kv_window=win,
                max_grid=grid,
                kv_staging=staging,
                **extra,
            )

        cases.append((name, run, idx_t, vals, T))

    sides = (("off", False), ("on", True))
    outs, rels = {}, {}
    for name, run, idx_t, vals, _ in cases:
        gold = _golden(q_t, win_t, vals, idx_t, sink_t, range(CHECK))
        for side, st in sides:
            o = run(st)
            o0 = ttnn.to_torch(ttnn.get_device_tensors(o)[0])
            ttnn.deallocate(o)
            outs[(name, side)] = o0
            rels[(name, side)] = ((o0[0, :, :CHECK].float() - gold).norm() / gold.norm()).item()
            o2 = run(st)  # deterministic: the same bytes again
            assert torch.equal(ttnn.to_torch(ttnn.get_device_tensors(o2)[0]), o0), f"{name} {side}: not deterministic"
            ttnn.deallocate(o2)
    profiler.enable(mesh, rt=True)
    try:
        for name, run, *_ in cases:
            for side, st in sides:
                profiler.signpost(f"{name}|{side}")
                for _ in range(ITERS):
                    ttnn.deallocate(run(st))
        profiler.signpost("end")
        profiler.finish_rt()
        prof = profiler.result()
    finally:
        profiler.disable()
    ms = {k: prof["kernel_ns"].get(f"{k[0]}|{k[1]}", float("nan")) / ITERS / 1e6 for k in outs}
    sp1 = torch.load(SP1_OUT) if SP1_OUT.exists() else None
    bad = []
    for name, _, idx_t, _, T in cases:
        same = torch.equal(outs[(name, "off")], outs[(name, "on")])
        vs1 = "n/a"
        if sp1 is not None and name in sp1["outs"]:
            vs1 = all(torch.equal(outs[(name, s)], sp1["outs"][name]) for s, _ in sides)
            bad += [] if vs1 else [f"{name} vs SP.1"]
        bad += [] if same else [f"{name} off vs on"]
        staged, share, nsamp = plan_emulated(idx_t, T, n_cores) if T else (set(), 0.0, 0)
        off, on = ms[(name, "off")], ms[(name, "on")]
        print(
            f"[sp2] {name:10s} off {off:.4f} on {on:.4f} ms ({(on - off) / off * 100:+.1f} %), SP.1 "
            f"{sp1['ms'].get(name, float('nan')) if sp1 else float('nan'):.4f}; bytes off==on {same}, == SP.1 {vs1}; "
            f"rel {rels[(name, 'off')]:.5f} / {rels[(name, 'on')]:.5f}; plan (emulated, {nsamp} samples): "
            f"{len(staged)} of {T >> 10} blocks staged, {share * 100:.1f} % of the picks inside them",
            flush=True,
        )
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"ms": {f"{a}|{b}": v for (a, b), v in ms.items()}, "rels": {f"{a}|{b}": v for (a, b), v in rels.items()}},
        OUT / "sp2.pt",
    )
    assert not bad, f"outputs differ: {bad}"
