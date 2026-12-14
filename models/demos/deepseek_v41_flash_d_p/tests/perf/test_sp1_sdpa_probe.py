# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SP.1 probe (F340; not a gate): ttnn.bringup.ds41.sparse_sdpa alone at DeepSeek-V4.1's real shapes on the mesh, to
time the fork synced to main's sparse_sdpa (05a10441d31: #67681 / #67925 / #68789 / #68547) against the committed fork.
Both sides run this same file in their own process (the fork is C++: one build per side); SP1_SIDE names the side.

Cases (64 heads, 256 queries a chip = an 8192 chunk on 32 chips, k_chunk 128, scale 1, an attention sink, the model's
attention compute config and its core cap, max_grid):
- c131k / c1m: a compressed layer, kv_format ROW_BFP4 (bfloat4_b row records, 131072 / 4 and 1044480 / 4 history rows)
  + a bf16 window region (128 carry + 256 rows), index [window 128 | top-k 512];
- lanes131k / lanes1m: the same as a packed 4 x 2k chunk: kv_lanes (4 lane histories, chips 8 a lane) with the lane
  map a runtime value (tt/packed_onecall.sdpa_lanes);
- win: a window-only layer, kv_format BF16 on the bf16 region, TOPK 128 (TtWindowAttention's region path);
- hot131k: c131k with every top-k pick inside rows [0, 1024) (one staged block of main's KV staging, #67925 / #68547):
  the most a staging of the hot rows could save on the row records' gathers (vs c131k's random picks).
Prints `[sp1] <side> <case> <ms> rel <rel>` (device time per call, real-time profiler, slowest chip; rel = L2 of the
first SP1_CHECK query rows of chip 0 vs a float32 golden on the same stored values) and saves chip 0's outputs to
SP1_OUT/<side>.pt for a byte comparison of the sides.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "SP1_SIDE=new \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_sp1_sdpa_probe.py"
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

SIDE = os.environ.get("SP1_SIDE", "new")
ITERS = int(os.environ.get("SP1_ITERS", "20"))
CHECK = int(os.environ.get("SP1_CHECK", "8"))
OUT = Path(os.environ.get("SP1_OUT", "/tmp/sp1/probe"))
CASES = [c for c in os.environ.get("SP1_CASES", "c131k,c1m,lanes131k,lanes1m,win,hot131k").split(",") if c]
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


@mesh_parametrize
@pytest.mark.timeout(3600)
def test_sp1_sdpa_probe(mesh_device):
    from models.demos.deepseek_v41_flash_d_p.tt.common import attn_compute_config
    from models.demos.deepseek_v41_flash_d_p.tt.cores import max_grid

    mesh = mesh_device
    ckc = attn_compute_config(mesh)
    grid = max_grid(mesh)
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

    cases = []
    for name in CASES:
        if name == "win":
            idx_t = _index(g, 0, 0)
            idx = _dev(mesh, idx_t.to(torch.int32), ttnn.uint32)

            def run(idx=idx):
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
                )

            cases.append((name, run, idx_t, None))
            continue
        T = (131072 if name.endswith("131k") else 1044480) // 4
        kv, vals, rows = history(T)
        idx_t = _index(g, T, TOP, HOT if name.startswith("hot") else 0)
        idx = _dev(mesh, idx_t.to(torch.int32), ttnn.uint32)
        lanes = None
        if name.startswith("lanes"):  # 4 lane histories (the same values: the timing reads 4 buffers)
            lanes = [kv] + [_dev(mesh, rows.view(1, 1, T, -1), ttnn.uint8) for _ in range(LANES - 1)]
            lane_of_chip = [c * LANES // n_chips for c in range(n_chips)]

        def run(kv=kv, idx=idx, lanes=lanes):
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
                **extra,
            )

        cases.append((name, run, idx_t, vals))

    outs, rels = {}, {}
    for name, run, idx_t, vals in cases:
        o = run()
        o0 = ttnn.to_torch(ttnn.get_device_tensors(o)[0])
        ttnn.deallocate(o)
        outs[name] = o0
        gold = _golden(q_t, win_t, vals, idx_t, sink_t, range(CHECK))
        dev = o0[0, :, :CHECK].float()
        rels[name] = ((dev - gold).norm() / gold.norm()).item()
        o2 = run()  # deterministic: the same bytes again
        assert torch.equal(ttnn.to_torch(ttnn.get_device_tensors(o2)[0]), o0), f"{name}: not deterministic"
        ttnn.deallocate(o2)
    profiler.enable(mesh, rt=True)
    try:
        for name, run, _, _ in cases:
            profiler.signpost(name)
            for _ in range(ITERS):
                ttnn.deallocate(run())
        profiler.signpost("end")
        profiler.finish_rt()
        prof = profiler.result()
    finally:
        profiler.disable()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"outs": outs, "rels": rels, "ms": {}}, OUT / f"{SIDE}.pt")
    ms = {}
    for name, *_ in cases:
        ms[name] = prof["kernel_ns"].get(name, float("nan")) / ITERS / 1e6
        print(f"[sp1] {SIDE} {name:10s} {ms[name]:.4f} ms rel {rels[name]:.5f}")
    torch.save({"outs": outs, "rels": rels, "ms": ms}, OUT / f"{SIDE}.pt")
    other = OUT / ("old.pt" if SIDE == "new" else "new.pt")
    if other.exists():
        o = torch.load(other)
        for name in outs:
            if name in o["outs"]:
                a, b = outs[name], o["outs"][name]
                diff = (a.float() - b.float()).abs()
                print(
                    f"[sp1] cmp {name:10s} {o['ms'].get(name, float('nan')):.4f} -> {ms[name]:.4f} ms, "
                    f"bytes equal {torch.equal(a, b)}, max |diff| {diff.max().item():.3g}, "
                    f"rel {o['rels'].get(name, float('nan')):.5f} -> {rels[name]:.5f}"
                )
