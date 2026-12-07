# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The routed-expert op of a SLICED MoE layer (``unified_routed_expert_moe`` on the 64 per-expert views of a chip's
1/8 slices, ``tt/hy4/shared_experts.py`` ``TtSlicedRoutedExperts.routed``) on ONE chip as a trace: the time of a
replay, and its output against a SAVED run's in every bit.

    test_routed_cell   one device session; host-made weights (64 slices: gate, up [256, 6144], down [6144, 256],
                       BFP4) and, for each token count S of HY4_PF_CELL_TOKENS (the rows of a short and of a long
                       pass: 1024, 4096), a dispatch buffer [4 S + 2016, 6144] bf16 with the rows of S tokens' picks
                       (8 of 256 experts a token, skewed; the chip's 64 experts get about a quarter of the pairs):
                         1. the op, eager: the rows of the pairs (an expert's count rows from its region's start; the
                            rows that pad a region to a multiple of 32 are computed from whatever the core's L1 held
                            and are NOT compared) against the saved run's, bit for bit;
                         2. the op captured as a trace, HY4_PF_CELL_SAMPLES samples of HY4_PF_CELL_REPLAYS replays
                            behind one wait each: us a replay (HY4_PF_CELL_REPLAYS=0: one replay, no time);
                         3. the last replay's output against the saved run's;
                         4. ANOTHER case (other picks, counts, regions and rows) written by the host into the same
                            device tensors, one more replay, its output against that case's saved run.

HY4_PF_CELL_OP=unit runs the UNIT program instead (``TtSlicedRoutedExperts.routed_unit``, the trim ``unit``: one core
a slice, kernels/unit_*.cpp) on the same inputs against the SAME saved runs: its rows of the pairs are the op's.
The unit program's circular buffers (the sum of the program descriptor's buffer sizes, read where the program is
handed to the device) must not exceed HY4_PF_CELL_L1_CAP bytes a core (default 834,368: in the serving process a
core's buffers start at 112,576 and the decode model's lowest L1 tensor is at 946,944); also checked on the mock.

The saved runs (``<HY4_PF_CELL_GOLDEN>/routed_cell_S<S>_<case>.pt``: the output rows of the pairs as bf16 and their
SHA-256) are written only with HY4_PF_CELL_SAVE=1 (by a run of the kernels to compare with); without it a missing
file fails the test. The packed weights are kept under HY4_PF_CELL_CACHE when it is set (made on first use).
Lines start with HY4_PF_CELL; the last ones are, per sample, ``HY4_PF_CELL sample us=<sum over the token counts>``
and once ``HY4_PF_CELL routed us=<the median sample>``. On the mock the programs are compiled and placed; nothing
runs, nothing is compared, no time is printed.
"""

from __future__ import annotations

import hashlib
import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.hy4.shared_experts import SharedExpertTensors, TtSlicedRoutedExperts
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import COMPUTE_KERNEL_CONFIG_LOFI
from models.experimental.hy4_preview.fused.moe import layout as L

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
TOKENS = [int(v) for v in os.environ.get("HY4_PF_CELL_TOKENS", "1024,4096").split(",") if v]
REPLAYS = int(os.environ.get("HY4_PF_CELL_REPLAYS", "20"))
SAMPLES = int(os.environ.get("HY4_PF_CELL_SAMPLES", "9"))
GOLDEN = os.environ.get("HY4_PF_CELL_GOLDEN", "")
SAVE = os.environ.get("HY4_PF_CELL_SAVE", "0") == "1"
CACHE = os.environ.get("HY4_PF_CELL_CACHE", "")
UNIT = os.environ.get("HY4_PF_CELL_OP", "op") == "unit"
L1_CAP = int(os.environ.get("HY4_PF_CELL_L1_CAP", "834368"))
E, LOCAL, K, H, CH = 256, 64, 8, L.HIDDEN, L.TILE * L.BANKS  # experts, a chip's, picks a token, hidden, slice channels
WEIGHT_SEED = 5


def host_weights():
    """(gate | up stream, down stream) of 64 expert slices in the shared order, as host BFP4 tensors."""
    paths = [os.path.join(CACHE, f"routed_cell_{kind}_seed{WEIGHT_SEED}.tensorbin") for kind in ("gate_up", "down")]
    if CACHE and all(os.path.exists(p) for p in paths):
        return [ttnn.load_tensor(p) for p in paths]
    g = torch.Generator().manual_seed(WEIGHT_SEED)
    share = L.tp_share(8)
    gate = torch.randn(LOCAL, CH, H, generator=g) * 0.03
    up = torch.randn(LOCAL, CH, H, generator=g) * 0.03
    down = torch.randn(LOCAL, H, CH, generator=g) * 0.03
    streams = (L.gate_up_stream(gate, up, share, order="shared"), L.down_stream(down, share, order="shared"))
    hosts = [ttnn.from_torch(s[None, None], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT) for s in streams]
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
        for p, host in zip(paths, hosts):
            ttnn.dump_tensor(p, host)
    return hosts


def host_case(S, seed):
    """Picks of S tokens (8 distinct experts of 256 a token, with unequal expert weights), the counts and region
    offsets of the chip's experts 0 .. 63 as offset_cumsum gives them (a region a multiple of 32 rows), and the
    dispatch buffer [cap, H]: random bf16 rows over a few magnitudes at the rows in use, zeros elsewhere."""
    g = torch.Generator().manual_seed(seed)
    weight = torch.rand(E, generator=g) ** 2 + 0.05
    picks = torch.multinomial(weight.expand(S, E), K, replacement=False, generator=g)
    hist = torch.bincount(picks.flatten(), minlength=E)
    counts, regions = torch.zeros(E, dtype=torch.long), torch.zeros(E, dtype=torch.long)
    cap = -(-(4 * S + 32 * (LOCAL - 1)) // 32) * 32
    in_use = torch.zeros(cap, dtype=torch.bool)
    at = 0
    for e in range(LOCAL):
        counts[e], regions[e] = hist[e], at
        in_use[at : at + int(hist[e])] = True
        at += -(-int(hist[e]) // 32) * 32
    assert at <= cap, (at, cap)
    rows = torch.randn(cap, H, generator=g) * torch.pow(10.0, torch.randint(-1, 2, (cap, 1), generator=g).float())
    rows[::9, ::13] = 0.0
    buffer = torch.where(in_use[:, None], rows, torch.zeros(())).to(torch.bfloat16).float()
    return dict(counts=counts, regions=regions, buffer=buffer, used=at, cap=cap, pairs=int(counts.sum()), rows=in_use)


def _rm(t, dtype, device=None):
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=None if device is None else ttnn.DRAM_MEMORY_CONFIG,
    )


def _u32(v):
    return v.reshape(1, E).to(torch.int32)


def _rows(device, y, case):
    """The op's output rows of the case's pairs, on the host, as bf16 (BFP8 values: exact in bf16; checked)."""
    y_rm = ttnn.untilize(y, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    got = ttnn.to_torch(y_rm).float().reshape(-1, H)[case["rows"]]
    ttnn.deallocate(y_rm)
    out = got.to(torch.bfloat16)
    assert torch.equal(out.float(), got), "an output value is not a bf16 value"
    return out.contiguous()


def _against_saved(label, name, got):
    """True when ``got`` is the saved run's in every bit (or was saved now, with HY4_PF_CELL_SAVE=1)."""
    assert GOLDEN, "HY4_PF_CELL_GOLDEN is not set"
    path = os.path.join(GOLDEN, f"{name}.pt")
    sha = hashlib.sha256(got.view(torch.int16).numpy().tobytes()).hexdigest()
    if not os.path.exists(path):
        assert SAVE, f"{path}: no saved run (HY4_PF_CELL_SAVE=1 writes one)"
        os.makedirs(GOLDEN, exist_ok=True)
        torch.save({"y": got, "sha": sha}, path)
        logger.info(f"HY4_PF_CELL {label}: {tuple(got.shape)} output rows saved to {path} (sha256 {sha[:16]})")
        return True
    ref = torch.load(path)
    differ = ref["y"].view(torch.int16) != got.view(torch.int16)
    n = int(differ.sum())
    logger.info(
        f"HY4_PF_CELL {label}: {n} of {differ.numel()} values differ in a bit from the saved run's "
        f"({int(differ.any(dim=1).sum())} of {differ.shape[0]} rows; sha256 {sha[:16]} against {ref['sha'][:16]})"
    )
    return n == 0 and sha == ref["sha"]


def _capture(device, fn):
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        try:
            out = fn()
        finally:
            ttnn.end_trace_capture(device, tid, cq_id=0)
    except BaseException:
        ttnn.release_trace(device, tid)
        raise
    return tid, out


def _one_size(device, shared, views, local_ids, S):
    """(us a replay per sample, every comparison equal)."""
    a, b = host_case(S, seed=S + 1), host_case(S, seed=3 * S + 7)
    label = f"[1 chip, {S} tokens, buffer {a['cap']} rows]"
    buffer = _rm(a["buffer"], ttnn.bfloat16, device)
    counts, regions = _rm(_u32(a["counts"]), ttnn.uint32, device), _rm(_u32(a["regions"]), ttnn.uint32, device)
    g_views, u_views, d_views = views
    for tag, case in (("case A", a), ("case B", b)):
        logger.info(
            f"HY4_PF_CELL {label} {tag}: {case['pairs']} pairs local ({case['pairs'] / S:.2f} S), "
            f"{case['used']} buffer rows used, experts with no row {int((case['counts'][:LOCAL] == 0).sum())}, "
            f"largest expert {int(case['counts'].max())} rows"
        )

    unit = None
    if UNIT:
        unit = object.__new__(TtSlicedRoutedExperts)
        unit.mesh_device, unit.shared, unit.local, unit.emb_dim, unit.tokens = device, shared, LOCAL, H, S
        unit.num_routed_experts, unit.cap, unit.local_ids = E, a["cap"], local_ids
        grid = device.compute_with_storage_grid_size()
        unit.grid = (grid.x, grid.y)
        run = unit._run

        def checked(io, program):
            total = sum(int(cb.total_size) for cb in program.cbs)
            logger.info(f"HY4_PF_CELL {label} unit program: circular buffers {total} B a core (cap {L1_CAP})")
            assert total <= L1_CAP, f"the unit program's circular buffers take {total} B a core: more than {L1_CAP}"
            return run(io, program)

        unit._run = checked

    def op():
        if unit is not None:
            return unit.routed_unit(buffer, regions, counts)
        return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            buffer,
            regions,
            counts,
            local_ids,
            g_views,
            u_views,
            d_views,
            max_dispatched_tokens_per_expert=min(S, a["cap"]),
            compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI,
            activation=ttnn.RoutedExpertActivation.ClampedSiluGlu,
        )

    y = op()
    ttnn.synchronize_device(device)
    if MOCK:
        ttnn.deallocate(ttnn.untilize(y, memory_config=ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(y)
        logger.info(f"HY4_PF_CELL {label}: the op compiled and placed on the mock")
        return [], True
    ok = _against_saved(f"{label} eager, case A", f"routed_cell_S{S}_a", _rows(device, y, a))
    ttnn.deallocate(y)

    tid, y = _capture(device, op)
    try:
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(device)
        times = []
        for _ in range(SAMPLES if REPLAYS else 0):
            t0 = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            times.append(1e6 * (time.perf_counter() - t0) / REPLAYS)
        n = 1 + len(times) * REPLAYS
        ok = _against_saved(f"{label} replay {n}, case A", f"routed_cell_S{S}_a", _rows(device, y, a)) and ok
        # another case in the same device tensors: a replay must give ITS result
        ttnn.copy_host_to_device_tensor(_rm(b["buffer"], ttnn.bfloat16), buffer)
        ttnn.copy_host_to_device_tensor(_rm(_u32(b["counts"]), ttnn.uint32), counts)
        ttnn.copy_host_to_device_tensor(_rm(_u32(b["regions"]), ttnn.uint32), regions)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(device)
        ok = _against_saved(f"{label} one replay, case B", f"routed_cell_S{S}_b", _rows(device, y, b)) and ok
    finally:
        ttnn.release_trace(device, tid)
        ttnn.deallocate(y)
    if times:
        logger.info(
            f"HY4_PF_CELL {label} the {'unit program' if UNIT else 'op'} as a trace, us a replay ({SAMPLES} samples of {REPLAYS} replays): "
            f"min {min(times):.1f}, median {statistics.median(times):.1f}, max {max(times):.1f}"
        )
    for t in (buffer, counts, regions):
        ttnn.deallocate(t)
    return times, ok


@pytest.mark.parametrize("device_params", [{"trace_region_size": 32 << 20}], indirect=True)
def test_routed_cell(device):
    hosts = host_weights()
    shared = SharedExpertTensors(
        *[ttnn.to_device(host, device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for host in hosts], routed=LOCAL
    )
    views = shared.views(H)
    local_ids = _rm(torch.arange(LOCAL).to(torch.int32), ttnn.uint32, device)
    per_size, ok = [], True
    for S in TOKENS:
        times, same = _one_size(device, shared, views, local_ids, S)
        per_size.append(times)
        ok = ok and same
    if MOCK:
        return
    assert ok, "the op's output is not the saved run's in every bit"
    if not REPLAYS:
        return
    sums = [sum(sample) for sample in zip(*per_size)]
    for value in sums:
        logger.info(f"HY4_PF_CELL sample us={value:.2f}")
    logger.info(
        f"HY4_PF_CELL tokens {TOKENS}: " + ", ".join(f"{statistics.median(t):.1f}" for t in per_size) + " us a replay"
    )
    logger.info(f"HY4_PF_CELL routed us={statistics.median(sums):.2f}")
