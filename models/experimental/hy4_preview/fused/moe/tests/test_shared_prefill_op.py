# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prefill stack's routed-expert op on the SHARED expert tensor of one chip of the 8-chip-group layout
(layout.py order "shared"; goal50/SHARED_EXPERTS.md step 1 b). One chip, one layer's checkpoint weights, no fabric.

The chip is slice ``HY4_SHARE_SLICE`` of group g of tp8g4 (prepare.chip_weights): 64 routed experts' channels
[256 s, 256 s + 256) and the two shared-expert entries behind them, as ONE DRAM-interleaved BFP4 tensor
[1, 1, 66 * 12288, 256] (gate | up) and one [1, 1, 66 * 256, 6144] (down): the tensors the decode MoE streams.
ttnn.experimental.deepseek_prefill.unified_routed_expert_moe reads them through 64 ttnn.narrow views a kind
(layout.expert_views): 64 local "experts" of intermediate 256 (N = 8 tiles: 3 of the op's 11 weight columns hold no
tile).

Token mix: the recorded router picks of a text at the layer (logs/mk11_picks.pt), repeated to a chunk of 4,096
tokens; the rows a chip's op reads are the (token, pick) pairs of its experts.
    slices   the busiest group's 64 experts: every chip of the group reads all of the group's pairs
    whole    today's layout on the same picks: the busiest chip's 8 whole experts (own ND-sharded tensors)
x is random (BF16), one row per pair, an expert's rows a tile-aligned region as offset_cumsum lays them out.

    smoke    the 64-view program with two small regions: the first board run of the op at N = 8 tiles
    golden   every region's rows against the golden of the slice (BFP4-rounded and exact weights): PCC, max error
    time     the op's wall time (launch to synchronize, program cache warm), slices against whole experts

Mock: the tensors, the views and the program build (nothing executes). Log lines start with HY4_G50S."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe import prepare
from models.experimental.hy4_preview.fused.moe.program import MOCK
from models.experimental.hy4_preview.tests.common import pcc

LAYER = int(os.environ.get("HY4_SHARE_LAYER", "8"))
SLICE = int(os.environ.get("HY4_SHARE_SLICE", "2"))
TEXT = os.environ.get("HY4_SHARE_TEXT", "heapq")
PICKS = os.environ.get("HY4_SHARE_PICKS", "/mnt/data/zni/hy4/logs/mk11_picks.pt")
CHUNK = 4096  # tokens of a prefill chunk; also the op's rows per expert (max_dispatched_tokens_per_expert)
ROUTED = 256
GROUP_EXPERTS = 64
SHARE = L.tp_share(8)
REPEATS = int(os.environ.get("HY4_SHARE_REPEATS", "5"))


def _need():
    if not os.environ.get("HY4_HF_MODEL"):
        pytest.skip("HY4_HF_MODEL is not set")
    if not os.path.isfile(PICKS):
        pytest.skip(f"no recorded picks at {PICKS}")


def chunk_counts():
    """(token, pick) pairs per routed expert [256] of a 4,096-token chunk: the text's recorded positions at the layer,
    repeated."""
    picks = torch.load(PICKS, map_location="cpu", weights_only=False)[TEXT]["picks"].long()[:, LAYER - 1]  # [n, 8]
    reps = -(-CHUNK // picks.shape[0])
    return torch.bincount(picks.repeat(reps, 1)[:CHUNK].flatten(), minlength=ROUTED)


def regions(counts):
    """Tile-aligned regions in expert order: (offsets, total rows)."""
    offsets, at = [], 0
    for c in counts.tolist():
        offsets.append(at)
        at += -(-c // L.TILE) * L.TILE
    return torch.tensor(offsets), at


def u32(device, values, width=ROUTED):
    row = torch.zeros(1, width, dtype=torch.int32)
    row[0, : len(values)] = torch.as_tensor(values, dtype=torch.int32)
    return ttnn.from_torch(row, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def x_rows(rows, seed=5):
    return torch.randn(rows, L.HIDDEN, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16).float()


def run_op(device, x, counts, offsets, gate, up, down, **geometry):
    """One call of the op for len(gate) local experts (global ids 0 ..); the bf8 TILE output [rows, 6144]."""
    from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import COMPUTE_KERNEL_CONFIG_LOFI

    local = len(gate)
    return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        x,
        u32(device, offsets),
        u32(device, counts),
        u32(device, list(range(local)), width=local),
        gate,
        up,
        down,
        max_dispatched_tokens_per_expert=CHUNK,
        compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI,
        activation=ttnn.RoutedExpertActivation.ClampedSiluGlu,
        **geometry,
    )


def to_x(device, x, rows):
    """x [n, 6144] in a row-major BF16 buffer of at least ``rows`` rows (the op's per-expert M bounds it below)."""
    rows = max(rows, CHUNK)
    buf = torch.zeros(rows, L.HIDDEN)
    buf[: x.shape[0]] = x
    return ttnn.from_torch(
        buf, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def golden(x, counts, offsets, gate, up, down):
    """Per local expert e the rows [offsets[e], + counts[e]) through the expert's weights (gate, up [E, I, 6144],
    down [E, 6144, I]): [rows of x, 6144], zero outside the regions."""
    out = torch.zeros(x.shape[0], L.HIDDEN)
    for e, (c, o) in enumerate(zip(counts.tolist(), offsets.tolist())):
        if c:
            xe = x[o : o + c].double()
            act = L.swiglu(xe @ gate[e].double().T, xe @ up[e].double().T)
            out[o : o + c] = (act @ down[e].double().T).float()
    return out


def region_mask(rows, counts, offsets):
    m = torch.zeros(rows, dtype=torch.bool)
    for c, o in zip(counts.tolist(), offsets.tolist()):
        m[o : o + c] = True
    return m


def compare(label, want, got, mask):
    w, g = want[mask], got[mask]
    err = (w - g).abs()
    p = pcc(w, g)
    gain = float((w * g).sum() / (w * w).sum())
    logger.info(
        f"HY4_G50S {label}: PCC {p:.5f}, gain {gain:.4f}, max abs error {err.max():.4f} (rms of the golden "
        f"{w.pow(2).mean().sqrt():.4f}, rms error {err.pow(2).mean().sqrt():.4f}), {int(mask.sum())} rows"
    )
    return p


def shared_tensors(device, group, slice_):
    """The chip's two shared-order tensors, its 64 routed entries' views and the fp32 weights behind them."""
    gate_up, down = prepare.layer_experts(LAYER, shared=True)
    chip = slice_ * 4 + group  # tp8g4: chip c is slice c // 4 of group c % 4
    gate, up, dn = prepare.chip_weights(gate_up, down, "tp8g4", chip)  # [66, 256, 6144] x 2, [66, 6144, 256]
    w_gu = L.to_device_shared(device, L.gate_up_stream(gate, up, SHARE, order="shared"))
    w_dn = L.to_device_shared(device, L.down_stream(dn, SHARE, order="shared"))
    views = L.expert_views(w_gu, w_dn, GROUP_EXPERTS)
    return (w_gu, w_dn), views, (gate[:GROUP_EXPERTS], up[:GROUP_EXPERTS], dn[:GROUP_EXPERTS]), (gate_up, down)


def whole_tensors(device, gate_up, down, first):
    """Today's form: the 8 whole experts [first, first + 8), each three BFP4 tensors of W^T, DRAM ND-sharded as the
    stack places them. Returns (gate, up, down lists), the fp32 weights."""
    from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import routed_expert_weight_memory_config

    I = L.INTERMEDIATE
    sel = slice(first, first + 8)
    g, u, d = gate_up[sel, :I].float(), gate_up[sel, I:].float(), down[sel].float()

    def dev(w_t):  # [K, N] = W^T
        host = ttnn.from_torch(w_t.contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
        return ttnn.to_device(
            host, device, memory_config=routed_expert_weight_memory_config(device, w_t.shape[-1], dram_nd_sharded=True)
        )

    lists = tuple([dev(w[e].T) for e in range(8)] for w in (g, u, d))
    return lists, (g, u, d)


def bfp4(w):
    """[E, a, b] weights as the device holds them: BFP4 tiles of W^T."""
    return L.bfp4_round(w.transpose(1, 2)).transpose(1, 2)


def test_shared_views_smoke(device):
    """The first run of the op with 64 local experts of intermediate 256 on views of one tensor: two small regions."""
    _need()
    counts = chunk_counts()
    group = int(counts.reshape(4, GROUP_EXPERTS).sum(1).argmax())
    _, (gate, up, down), (g, u, d), _ = shared_tensors(device, group, SLICE)
    n = torch.zeros(GROUP_EXPERTS, dtype=torch.long)
    n[0], n[5] = 32, 40
    offsets, rows = regions(n)
    x = x_rows(rows)
    out = run_op(device, to_x(device, x, rows), n, offsets, gate, up, down)
    if MOCK:
        logger.info("HY4_G50S smoke: built and compiled (mock)")
        return
    got = ttnn.to_torch(out).float().reshape(-1, L.HIDDEN)[:rows]
    mask = region_mask(rows, n, offsets)
    p = compare(
        f"smoke layer {LAYER} group {group} slice {SLICE}, 2 regions vs BFP4-rounded weights",
        golden(x, n, offsets, bfp4(g), bfp4(u), bfp4(d)),
        got,
        mask,
    )
    assert p > 0.97


def test_shared_views_golden_and_time(device):
    """A chunk's rows on the busiest group's chip through the 64 views, against the golden of the slice; then the
    op's time next to today's 8 whole experts at the busiest whole-expert chip's rows of the same chunk."""
    _need()
    counts = chunk_counts()
    group = int(counts.reshape(4, GROUP_EXPERTS).sum(1).argmax())
    ep_chip = int(counts.reshape(32, 8).sum(1).argmax())
    c_slices = counts[group * GROUP_EXPERTS : (group + 1) * GROUP_EXPERTS]
    c_whole = counts[ep_chip * 8 : ep_chip * 8 + 8]
    logger.info(
        f"HY4_G50S chunk of {CHUNK} tokens ({TEXT}, layer {LAYER}): busiest group {group} has "
        f"{int(c_slices.sum())} pairs ({c_slices.sum() / CHUNK:.2f} S; max {int(c_slices.max())} an expert), busiest "
        f"whole-expert chip {ep_chip} {int(c_whole.sum())} ({c_whole.sum() / CHUNK:.2f} S; max {int(c_whole.max())})"
    )
    (w_gu, w_dn), (gate, up, down), (g, u, d), (gate_up, down_w) = shared_tensors(device, group, SLICE)
    results = {}

    def measure(label, cnt, lists, weights):
        offsets, rows = regions(cnt)
        x = x_rows(rows)
        tx = to_x(device, x, rows)
        out = run_op(device, tx, cnt, offsets, *lists)
        if MOCK:
            logger.info(f"HY4_G50S {label}: built and compiled (mock)")
            return
        got = ttnn.to_torch(out).float().reshape(-1, L.HIDDEN)[:rows]
        mask = region_mask(rows, cnt, offsets)
        p = compare(f"{label} vs BFP4-rounded weights", golden(x, cnt, offsets, *(bfp4(w) for w in weights)), got, mask)
        compare(f"{label} vs exact weights", golden(x, cnt, offsets, *weights), got, mask)
        assert p > 0.97, label
        ttnn.deallocate(out)
        ttnn.synchronize_device(device)
        times = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            out = run_op(device, tx, cnt, offsets, *lists)
            ttnn.synchronize_device(device)
            times.append((time.perf_counter() - t0) * 1e3)
            ttnn.deallocate(out)
        results[label] = (min(times), sorted(times)[len(times) // 2], rows, int(cnt.sum()))
        logger.info(
            f"HY4_G50S {label}: {int(cnt.sum())} rows in {int((cnt > 0).sum())} regions ({rows} with the tile "
            f"padding): op {min(times):.2f} ms min, {sorted(times)[len(times) // 2]:.2f} ms median of {REPEATS} "
            f"(wall, launch to synchronize; all {[round(t, 2) for t in times]})"
        )
        ttnn.deallocate(tx)

    measure(f"slices 64 x 256, group {group} slice {SLICE}", c_slices, (gate, up, down), (g, u, d))
    # gate | up through the views of the shared tensor, down as tensors of the stack's own, DRAM ND-sharded as it
    # places whole experts (one read a K row for a core's 18 tile columns instead of 18): the form of a layer that
    # shares gate | up only
    from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import routed_expert_weight_memory_config

    down_nd = [
        ttnn.to_device(
            ttnn.from_torch(d[e].T.contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT),
            device,
            memory_config=routed_expert_weight_memory_config(device, L.HIDDEN, dram_nd_sharded=True),
        )
        for e in range(GROUP_EXPERTS)
    ]
    measure(f"slices 64 x 256, gate|up views, down ND-sharded own tensors", c_slices, (gate, up, down_nd), (g, u, d))
    for t in down_nd:
        ttnn.deallocate(t)
    lists, weights = whole_tensors(device, gate_up, down_w, ep_chip * 8)
    measure(f"whole 8 x 2048, experts {ep_chip * 8}..", c_whole, lists, weights)
    # the same rows on both forms: the slices' rows through whole experts would be 8 chips' worth; the whole
    # experts' busiest load on the slices says what the 64-expert program costs at a small load
    measure(f"slices 64 x 256 at the whole-expert chip's row count", (c_slices.float() * c_whole.sum() / c_slices.sum()).long(), (gate, up, down), (g, u, d))
    if results:
        (a, _, _, ra) = list(results.values())[0]
        (b, _, _, rb) = next(v for k, v in results.items() if k.startswith("whole"))
        logger.info(
            f"HY4_G50S step 1b: the op on 64 views of the shared tensor {a:.2f} ms for {ra} rows against {b:.2f} ms "
            f"for {rb} rows of 8 whole experts: {a / b:.2f} x"
        )


def test_tp4_views_time(device):
    """The study's fallback layout A2 for comparison, the op's term only: a mesh ROW owns 32 experts, a chip 1/4 of
    each (512 channels): 32 views of [6144, 512] / [512, 6144] of interleaved tensors, at the busiest row group's rows
    of the same chunk. (Not a container decode reads: at 16 tile columns two columns share a bank.)"""
    _need()
    counts = chunk_counts()
    group = int(counts.reshape(8, 32).sum(1).argmax())
    cnt = counts[group * 32 : group * 32 + 32]
    gate_up, down = prepare.layer_experts(LAYER, shared=False)
    I, c0 = L.INTERMEDIATE, 512 * (SLICE % 4)
    sel = slice(group * 32, group * 32 + 32)
    g = gate_up[sel, c0 : c0 + 512].float()
    u = gate_up[sel, I + c0 : I + c0 + 512].float()
    d = down[sel][:, :, c0 : c0 + 512].float()
    dev = lambda s: ttnn.to_device(
        ttnn.from_torch(s[None, None], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT),
        device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    w_gu = dev(torch.stack((g.transpose(1, 2), u.transpose(1, 2)), dim=1).reshape(32 * 2 * L.HIDDEN, 512))
    w_dn = dev(d.transpose(1, 2).reshape(32 * 512, L.HIDDEN))
    lists = L.expert_views(w_gu, w_dn, 32, channels=512)
    offsets, rows = regions(cnt)
    x = x_rows(rows)
    tx = to_x(device, x, rows)
    out = run_op(device, tx, cnt, offsets, *lists)
    if MOCK:
        logger.info("HY4_G50S tp4 32 x 512: built and compiled (mock)")
        return
    got = ttnn.to_torch(out).float().reshape(-1, L.HIDDEN)[:rows]
    p = compare(
        f"tp4 32 x 512, row group {group} vs BFP4-rounded weights",
        golden(x, cnt, offsets, bfp4(g), bfp4(u), bfp4(d)),
        got,
        region_mask(rows, cnt, offsets),
    )
    assert p > 0.97
    ttnn.deallocate(out)
    ttnn.synchronize_device(device)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        out = run_op(device, tx, cnt, offsets, *lists)
        ttnn.synchronize_device(device)
        times.append((time.perf_counter() - t0) * 1e3)
        ttnn.deallocate(out)
    logger.info(
        f"HY4_G50S tp4 32 x 512, row group {group}: {int(cnt.sum())} rows ({cnt.sum() / CHUNK:.2f} S) in "
        f"{int((cnt > 0).sum())} regions: op {min(times):.2f} ms min of {REPEATS} ({[round(t, 2) for t in times]})"
    )


# (gu_block_w, max_per_core_m) requests of the op (0, 0: its own choice, K-blocks of 16 tiles and up to 4 tile-rows
# a core); needs a build whose op has the two attributes
GEOMETRIES = [
    tuple(int(v) for v in item.split(":"))
    for item in os.environ.get("HY4_SHARE_GEOMETRIES", "0:0,48:4,96:2,192:1,96:1,192:2,64:2,48:1").split(",")
]


def test_op_geometry(device):
    """The op on the 64 views at the busiest group's rows, per geometry request: the rows against the golden of the
    slice and its time. One sitting."""
    _need()
    counts = chunk_counts()
    group = int(counts.reshape(4, GROUP_EXPERTS).sum(1).argmax())
    cnt = counts[group * GROUP_EXPERTS : (group + 1) * GROUP_EXPERTS]
    _, lists, (g, u, d), _ = shared_tensors(device, group, SLICE)
    offsets, rows = regions(cnt)
    x = x_rows(rows)
    tx = to_x(device, x, rows)
    want = golden(x, cnt, offsets, bfp4(g), bfp4(u), bfp4(d))
    mask = region_mask(rows, cnt, offsets)
    table = {}
    for w, m in GEOMETRIES:
        kw = {} if (w, m) == (0, 0) else dict(gu_block_w=w, max_per_core_m=m)
        label = f"geometry K-block {w or 'default (16)'} tiles, {m or 'default (4)'} tile-rows a core"
        out = run_op(device, tx, cnt, offsets, *lists, **kw)
        if MOCK:
            logger.info(f"HY4_G50S {label}: built and compiled (mock)")
            continue
        got = ttnn.to_torch(out).float().reshape(-1, L.HIDDEN)[:rows]
        p = compare(f"{label} vs BFP4-rounded weights", want, got, mask)
        assert p > 0.99, label
        ttnn.deallocate(out)
        ttnn.synchronize_device(device)
        times = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            out = run_op(device, tx, cnt, offsets, *lists, **kw)
            ttnn.synchronize_device(device)
            times.append((time.perf_counter() - t0) * 1e3)
            ttnn.deallocate(out)
        table[f"{w}:{m}"] = round(min(times), 2)
        logger.info(f"HY4_G50S {label}: op {min(times):.2f} ms min of {REPEATS} ({[round(t, 2) for t in times]})")
    logger.info(
        f"HY4_G50S op on 64 views, {int(cnt.sum())} rows, ms by geometry request (K-block tiles : tile-rows a core): {table}"
    )
