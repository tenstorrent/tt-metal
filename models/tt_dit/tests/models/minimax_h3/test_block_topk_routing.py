# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""BlockTopKRouting (models/tt_dit/layers/block_topk_routing.py) on device vs its torch mirror, on VSA geometries at
64-, 128- and 256-token tiles, with and without reference-video regions.

`test_pool`: tile means vs the mirror, and their gather: every device holds every shard. `test_route`: the tile mask
against tie-robust top-k bounds in every region, with exact ties in the data, `k = k_max`, a cached second call, and
in-place request swaps, one of them from one region to two. `test_coarse`: the coarse output vs the mirror. `test_runtime_rows`: one instance built at a row capacity serves two
row counts, each as the instance built at its rows, bit for bit, with no new program on the second. `test_large_rungs`: the production rungs, device only: an eager
call, a two-call capture replayed back to back and a following all-gather complete. `test_traced_replays`: two
consecutive calls captured once and replayed back to back reproduce eager, also after an in-place request swap.
`test_repeated_calls`: many eager calls and trace replays all reproduce the first call (the per-call unit claims, unit
pages and completion flags). `test_capacity_budget`: VSAPrepass at the ref2va top rung with a reference keep rate fits
the route's L1 budget and routes as an instance at the request's rows. `test_eager_width_follows_request`: an eager
pre-pass call sorts as wide as its request's regions, a traced one as wide as any request of its rows.

Run (Galaxy): pytest models/tt_dit/tests/models/minimax_h3/test_block_topk_routing.py -k 4x8 -s --tb=short
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from loguru import logger

import ttnn

from ....layers.block_topk_routing import BlockTopKRouting, RoutingRegion, RoutingRequest, torch_reference
from ....models.transformers.minimax_h3.vsa_prepass import (
    MAX_REGIONS,
    MiniMaxH3VSAConfig,
    VSAPrepass,
    _round_up,
    compute_topk,
    vsa_routing_request,
)
from ....parallel.manager import CCLManager
from ....pipelines.minimax_h3.vsa_geometry import build_vsa_geometry, vsa_min_padded_len
from ....utils.tensor import from_torch
from .common import (
    _BH_ONLY,
    GALAXY_RING,
    REF2VA_H_15S_REGIONS,
    REF2VA_H_15S_SEGMENTS,
    REF2VA_M_10S_SEGMENTS,
    _ring_8k,
    _ring_8k_trace,
)

# GALAXY_RING's rows with a trace region: 4x8 gets one, 4x32 has its own.
TRACED_RING = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    [
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**_ring_8k, "trace_region_size": 50_000_000},
            ttnn.Topology.Ring,
            False,
            id="4x8sp1tp0nl2_ring_is_fsdp0",
            marks=_BH_ONLY,
        ),
        pytest.param(
            (4, 32),
            1,
            0,
            2,
            _ring_8k_trace,
            ttnn.Topology.Ring,
            False,
            id="4x32sp1tp0nl2_ring_is_fsdp0",
            marks=_BH_ONLY,
        ),
    ],
    indirect=["mesh_device", "device_params"],
)

HEADS = 14
HEAD_DIM = 128
SPARSITY = 0.9
REF_KEEP_RATE = 0.1
SWAPPED_IN = (300, 0, 200, (8, 32, 32))
# SWAPPED_IN with a reference-video region: the same number of regions as REGIONS, a different k in each.
SWAPPED_IN_REGIONS = (300, (2, 8, 8), 200, (8, 32, 32))
TAU_OF_ROW_SCALE = 2.0**-10
VSA_TILE_SIZES = pytest.mark.parametrize("vsa_tile_size", [64, 128, 256])
REF2VA_TOP_RUNG = 326656

QUICK = [
    pytest.param((512, 0, 0, (8, 16, 16)), 18944, id="quick-aligned"),
    pytest.param((70, 5, 130, (9, 10, 13)), 20224, id="quick-ragged-straggler"),
]
# 2432 rows per shard, 9.5 tiles of 256; at 256-token tiles the video's last tile holds 224 tokens.
RAGGED_256 = [pytest.param((70, 5, 130, (8, 16, 15)), 19456, id="quick-ragged-256")]
# Two regions: a ragged reference video between dense runs, and the 15 s served request with its reference video.
REGIONS = [
    pytest.param((70, 5, (5, 12, 14), 130, (9, 10, 13)), 20224, id="quick-regions"),
    pytest.param(REF2VA_H_15S_REGIONS, 240640, id="ref2va-h-15s-regions"),
]
LARGE = [
    pytest.param((39, 0, 414, (37, 24, 42)), 45312, id="5s-1344x768"),
    pytest.param((39, 0, 1206, (107, 24, 42)), 120320, id="15s-1344x768"),
    pytest.param((*REF2VA_M_10S_SEGMENTS, (37, 24, 42)), 106496, id="ref2va-m-5s"),
    pytest.param((*REF2VA_M_10S_SEGMENTS, (72, 24, 42)), 147712, id="ref2va-m-10s"),
    pytest.param((*REF2VA_M_10S_SEGMENTS, (107, 24, 42)), 204544, id="ref2va-m-15s"),
    pytest.param((*REF2VA_H_15S_SEGMENTS, (107, 24, 42)), 240640, id="ref2va-h-15s"),
    pytest.param((*REF2VA_H_15S_SEGMENTS, (107, 24, 42)), 326656, id="ref2va-top"),
    pytest.param(REF2VA_H_15S_REGIONS, 240640, id="ref2va-h-15s-regions"),
]


def _geometry(segments, sp: int, rung: int, vsa_tile_size: int = 64):
    """The geometry in ``rung``, or in the smallest length that holds its tiles when the tile size needs more."""
    padded_len = max(rung, vsa_min_padded_len(segments, sp, vsa_tile_size))
    return build_vsa_geometry(segments, sp_factor=sp, padded_len=padded_len, tile_size=vsa_tile_size)


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


class _Case:
    """One geometry on the mesh: its routing request, sharded Q/K/V on host and device, and readback helpers."""

    def __init__(
        self, mesh_device, sp_axis, tp_axis, geometry, *, seed: int, tie: bool, ref_keep_rate: float = REF_KEEP_RATE
    ) -> None:
        self.mesh_device, self.sp_axis, self.tp_axis = mesh_device, sp_axis, tp_axis
        self.geometry = geometry
        sp = geometry.sp_factor
        self.rows = geometry.rows_per_shard
        self.vsa_tile_size = geometry.tile_size
        self.nb_pad = _round_up(geometry.tiles_per_shard, 32)
        self.request = vsa_routing_request(geometry, self.nb_pad, SPARSITY, ref_keep_rate)
        self.k = max(region.k for region in self.request.regions)
        self.k_max = compute_topk(SPARSITY, geometry.n_tiles)

        torch.manual_seed(seed)
        packed = [torch.randn(geometry.seq_len, HEADS, HEAD_DIM).bfloat16().float() for _ in range(3)]
        q, k, v = (geometry.permute_metadata(x).permute(1, 0, 2) for x in packed)
        if tie:
            # Two full candidate tiles of one region with identical keys: their columns score identically in every row.
            full = (geometry.region_of_tile == 0) & (geometry.tile_counts == self.vsa_tile_size)
            full = torch.nonzero(full).reshape(-1)
            a, b = (int(geometry.tile_starts[i]) for i in (full[0], full[len(full) // 2]))
            k[:, b : b + self.vsa_tile_size] = k[:, a : a + self.vsa_tile_size]
        self.shards = [x.reshape(HEADS, sp, self.rows, HEAD_DIM).permute(1, 0, 2, 3).contiguous() for x in (q, k, v)]
        self.device = [
            from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[sp_axis, None, None, None])
            for x in self.shards
        ]

    def reference(self) -> dict:
        return torch_reference(*self.shards, self.request, self.vsa_tile_size)

    def to_host(self, t: ttnn.Tensor, rows: int | None = None) -> torch.Tensor:
        """Per-device [1, ...] -> [S, TP, ...], replicas along TP checked identical, first replica returned. With
        ``rows``, only the first ``rows`` of dim -2 are checked and returned (a capacity call leaves the rest unwritten).
        """
        dims = [None, None]
        dims[self.sp_axis] = 0
        dims[self.tp_axis] = 1
        out = ttnn.to_torch(
            t,
            mesh_composer=ttnn.ConcatMesh2dToTensor(
                self.mesh_device, dims=dims, mesh_shape=tuple(self.mesh_device.shape)
            ),
        )
        tp = tuple(self.mesh_device.shape)[self.tp_axis]
        out = out.reshape(out.shape[0], tp, out.shape[1] // tp, *out.shape[2:])[..., :rows, :]
        assert all(torch.equal(out[:, 0], out[:, i]) for i in range(1, tp)), "TP replicas differ"
        return out[:, 0]


def _routing(case: _Case, ccl_manager) -> BlockTopKRouting:
    return BlockTopKRouting(
        mesh_device=case.mesh_device,
        ccl_manager=ccl_manager,
        sp_axis=case.sp_axis,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        rows=case.rows,
        k_max=case.k_max,
        vsa_tile_size=case.vsa_tile_size,
        max_regions=MAX_REGIONS,
    )


def _local_slots(case: _Case, kv_g: torch.Tensor) -> torch.Tensor:
    """Each device's own shard of the gathered [S, 2H, S * nb_pad, D]: [S, 2H, nb_pad, D]."""
    nb = case.nb_pad
    return torch.stack([kv_g[s, :, s * nb : (s + 1) * nb] for s in range(kv_g.shape[0])])


def _mirror_scores(case: _Case, routing: BlockTopKRouting) -> torch.Tensor:
    """fp32 scores from the device's own tile means: [S, H, nb_pad, S * nb_pad]."""
    q_bar, kv_g = routing.pool(*case.device)
    qb, kvb = case.to_host(q_bar).float(), _local_slots(case, case.to_host(kv_g).float())
    ttnn.deallocate(q_bar)
    ttnn.deallocate(kv_g)
    k_glob = kvb[:, :HEADS].permute(1, 0, 2, 3).reshape(HEADS, -1, HEAD_DIM)
    return torch.einsum("shbd,hcd->shbc", qb, k_glob)


def _routed_mask(case: _Case, routing: BlockTopKRouting) -> torch.Tensor:
    out = routing(*case.device, coarse=False)
    mask = case.to_host(out["block_mask"]).long()
    ttnn.deallocate(out["block_mask"])
    return mask


def _check_mask(mask: torch.Tensor, scores: torch.Tensor, request: RoutingRequest, label: str) -> None:
    """Unscored rows: all ones if real, all zeros if pad. Scored rows: exact rules outside the candidate columns,
    tie-robust top-k bounds inside each region's."""
    assert set(mask.unique().tolist()) <= {0, 1}, mask.unique()
    kept = mask != 0
    cand = torch.stack([region.candidate.reshape(-1) for region in request.regions]).any(0)
    exempt = request.exempt.reshape(-1)
    scored = request.scored[:, None, :].expand(kept.shape[:3])
    real = (request.counts > 0)[:, None, :].expand(kept.shape[:3])
    assert bool(kept[~scored & real].all()), f"{label}: an unscored real row is not dense"
    assert not kept[~scored & ~real].any(), f"{label}: a pad row keeps a tile"
    expected_rest = (exempt & ~cand).expand(int(scored.sum()), -1)
    assert torch.equal(kept[scored][:, ~cand], expected_rest[:, ~cand]), f"{label}: non-candidate columns"
    for r, region in enumerate(request.regions):
        _check_region(kept, scores, request, region, f"{label}, region {r}")


def _check_region(kept: torch.Tensor, scores: torch.Tensor, request, region: RoutingRegion, label: str) -> None:
    cand, k = region.candidate.reshape(-1), region.k
    rows = request.scored[:, None, :].expand(scores.shape[:3])
    sc = scores[..., cand][rows]
    kc = kept[..., cand][rows]
    v = sc.topk(k, dim=-1).values[:, -1:]
    row_scale = sc.abs().amax(dim=-1, keepdim=True)
    # The device's dot products differ from torch's by up to ~5e-4 of the row's largest |score| (measured as the
    # largest dropped-above-kept inversion of the mask on these data), so the band is twice that.
    tau = TAU_OF_ROW_SCALE * row_scale
    inverted = torch.where(~kc, sc, -torch.inf).amax(-1) - torch.where(kc, sc, torch.inf).amin(-1)
    worst_inversion = float((inverted.clamp(min=0) / row_scale[:, 0]).max())
    above, below = sc > v + tau, sc < v - tau
    free = ~above & ~below
    n_kept, n_free = kc.sum(-1), free.sum(-1)
    assert bool((kc | ~above).all()), f"{label}: a candidate clearly above the k-th score is dropped"
    assert bool((~kc | ~below).all()), f"{label}: a candidate clearly below the k-th score is kept"
    assert bool((n_kept >= k).all() and (n_kept <= k + n_free).all()), f"{label}: kept count out of bounds"
    exact = n_free == 1
    assert bool((n_kept[exact] == k).all()), f"{label}: rows without a tie must keep exactly k"
    logger.info(
        f"{label}: k={k}, {rows.sum().item()} scored rows, {int((n_free > 1).sum())} with a free zone, "
        f"{int((n_kept > k).sum())} keep more than k (max {int(n_kept.max())}), "
        f"worst kept/dropped inversion {worst_inversion:.2e} of the row scale"
    )


def _tile_rows(case: _Case) -> tuple[torch.Tensor, torch.Tensor]:
    """The tile of each local row and whether it is real, [S, rows]."""
    tile = torch.arange(case.rows) // case.vsa_tile_size
    return tile, case.request.counts[:, tile] > 0


@GALAXY_RING
@VSA_TILE_SIZES
@pytest.mark.parametrize(("segments", "rung"), QUICK + RAGGED_256 + REGIONS[:1])
def test_pool(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, segments, rung, vsa_tile_size, reset_seeds):
    sp = tuple(mesh_device.shape)[sp_axis]
    case = _Case(mesh_device, sp_axis, tp_axis, _geometry(segments, sp, rung, vsa_tile_size), seed=0, tie=False)
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    routing = _routing(case, ccl_manager)
    routing.update(case.request, traced=False)
    ref = case.reference()

    q_bar, kv_g = routing.pool(*case.device)
    gathered = case.to_host(kv_g)
    # The gather copies bf16 tiles: every device holds the same S shards, bit for bit.
    assert all(torch.equal(gathered[0], gathered[s]) for s in range(1, sp)), "the devices' gathered buffers differ"
    qb, kvb = case.to_host(q_bar).float(), _local_slots(case, gathered).float()
    pad = case.request.counts == 0
    for name, dev, expected in (
        ("q", qb, ref["q_bar"]),
        ("k", kvb[:, :HEADS], ref["k_bar"]),
        ("v", kvb[:, HEADS:], ref["v_bar"]),
    ):
        torch.testing.assert_close(dev, expected, atol=3e-2, rtol=3e-2, msg=lambda m: f"{name}_bar: {m}")
        assert torch.equal(dev.permute(0, 2, 1, 3)[pad], torch.zeros_like(dev.permute(0, 2, 1, 3)[pad])), name
        logger.info(
            f"{name}_bar: max abs err {float((dev - expected).abs().max()):.3e}, bit-equal {float((dev == expected).float().mean()):.4f}"
        )


@GALAXY_RING
@VSA_TILE_SIZES
@pytest.mark.parametrize(("segments", "rung"), QUICK + RAGGED_256 + REGIONS)
def test_route(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, segments, rung, vsa_tile_size, reset_seeds):
    sp = tuple(mesh_device.shape)[sp_axis]
    case = _Case(mesh_device, sp_axis, tp_axis, _geometry(segments, sp, rung, vsa_tile_size), seed=0, tie=True)
    rung = case.geometry.padded_len
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    routing = _routing(case, ccl_manager)
    logger.info(
        f"rung {rung}: nb_pad {case.nb_pad}, {len(case.request.regions)} regions, k {case.k}, k_max {case.k_max} "
        f"({routing.kt} sorted tiles)"
    )

    routing.update(case.request, traced=False)
    scores = _mirror_scores(case, routing)
    first = _routed_mask(case, routing)
    _check_mask(first, scores, case.request, "request")
    expected = case.reference()["block_mask"].long()
    agreement = float((first == expected).float().mean())
    logger.info(f"mask vs mirror: {agreement:.6f} of the entries agree")
    assert torch.equal(
        _routed_mask(case, routing), first
    ), "the cached program (rebound buffers) must reproduce the first call"

    regions = tuple(
        dataclasses.replace(region, k=min(case.k_max, int(region.candidate.sum()))) for region in case.request.regions
    )
    at_k_max = dataclasses.replace(case.request, regions=regions)
    routing.update(at_k_max, traced=True)
    _check_mask(_routed_mask(case, routing), scores, at_k_max, "k = k_max")

    swapped = SWAPPED_IN_REGIONS if len(case.request.regions) == 1 else SWAPPED_IN
    other = _Case(mesh_device, sp_axis, tp_axis, _geometry(swapped, sp, rung, vsa_tile_size), seed=1, tie=False)
    assert len(other.request.regions) != len(case.request.regions), "the swapped-in request must change the regions"
    routing.update(other.request, traced=True)
    other_mask = _routed_mask(other, routing)
    _check_mask(other_mask, _mirror_scores(other, routing), other.request, "swapped in")
    fresh = _routing(other, ccl_manager)
    fresh.update(other.request, traced=False)
    assert torch.equal(_routed_mask(other, fresh), other_mask), "an in-place update must route as a fresh instance"

    routing.update(case.request, traced=True)
    assert torch.equal(_routed_mask(case, routing), first), "updating back in place must restore the routing"


@GALAXY_RING
@VSA_TILE_SIZES
@pytest.mark.parametrize(("segments", "rung"), QUICK + RAGGED_256 + REGIONS[:1])
def test_coarse(
    mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, segments, rung, vsa_tile_size, reset_seeds
):
    sp = tuple(mesh_device.shape)[sp_axis]
    case = _Case(mesh_device, sp_axis, tp_axis, _geometry(segments, sp, rung, vsa_tile_size), seed=0, tie=False)
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    routing = _routing(case, ccl_manager)
    routing.update(case.request, traced=False)
    ref = case.reference()

    def coarse_rows(r: BlockTopKRouting) -> torch.Tensor:
        out = r(*case.device, coarse=True)
        ttnn.deallocate(out["block_mask"])
        rows = case.to_host(out["coarse_out"])[:, 0].float().reshape(sp, case.rows, HEADS, HEAD_DIM)
        ttnn.deallocate(out["coarse_out"])
        return rows

    rows = coarse_rows(routing)
    # Every row of a tile carries the tile's coarse output: compare all rows of the real tiles.
    tile, real = _tile_rows(case)
    a = rows[real]
    b = ref["coarse"].permute(0, 2, 1, 3)[:, tile][real]
    pcc = _pcc(a, b)
    logger.info(f"coarse vs mirror: PCC {pcc:.6f}, max abs err {float((a - b).abs().max()):.3e}")
    assert pcc >= 0.999, pcc
    torch.testing.assert_close(a, b, atol=3e-2, rtol=3e-2)


@GALAXY_RING
@VSA_TILE_SIZES
def test_runtime_rows(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, vsa_tile_size, reset_seeds):
    """The QUICK geometries (two row counts of one nb_pad) through one instance built at the larger: each call's mask
    and coarse output equal the instance built at its own rows (same nb_pad and k_max) bit for bit, the mask passes
    the top-k bounds, the coarse output matches the mirror, and the second row count compiles nothing. The same calls
    through an instance at 32 tiles more than the larger rows (a wider nb_pad, of which a call computes the first tiles
    per shard, with the call's own k_max): the coarse output and the mask's computed rows and columns equal the per-rows
    instance bit for bit, the other columns of those rows are zero, and the second row count compiles nothing."""
    sp = tuple(mesh_device.shape)[sp_axis]
    geometries = [_geometry(segments, sp, rung, vsa_tile_size) for segments, rung in (p.values for p in QUICK)]
    capacity = max(g.rows_per_shard for g in geometries)
    k_max = max(compute_topk(SPARSITY, g.n_tiles) for g in geometries)
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)

    def build(rows: int) -> BlockTopKRouting:
        return BlockTopKRouting(
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
            num_heads=HEADS,
            head_dim=HEAD_DIM,
            rows=rows,
            k_max=k_max,
            vsa_tile_size=vsa_tile_size,
        )

    def outputs(case: _Case, routing: BlockTopKRouting) -> tuple[torch.Tensor, torch.Tensor]:
        out = routing(*case.device, coarse=True)
        mask, coarse = case.to_host(out["block_mask"]).long(), case.to_host(out["coarse_out"]).float()
        ttnn.deallocate(out["block_mask"])
        ttnn.deallocate(out["coarse_out"])
        return mask, coarse

    shared = build(capacity)
    wide_rows = capacity + 32 * vsa_tile_size
    wide = build(wide_rows)
    assert wide.nb_pad > shared.nb_pad, (wide.nb_pad, shared.nb_pad)
    assert len({g.rows_per_shard for g in geometries}) == 2, "the QUICK geometries must differ in rows"
    for i, geometry in enumerate(geometries):
        case = _Case(mesh_device, sp_axis, tp_axis, geometry, seed=i, tie=False)
        assert case.nb_pad == shared.nb_pad, (case.nb_pad, shared.nb_pad)
        own = build(case.rows)
        shared.update(case.request, traced=False)
        own.update(case.request, traced=False)
        before = mesh_device.num_program_cache_entries()
        mask, coarse = outputs(case, shared)
        added = mesh_device.num_program_cache_entries() - before
        own_mask, own_coarse = outputs(case, own)
        label = f"rows {case.rows} of {capacity}"
        logger.info(f"{label}: {added} new programs")
        assert i == 0 or added == 0, f"{label}: {added} new programs on a second row count"
        assert torch.equal(mask, own_mask), f"{label}: mask differs from the instance built at these rows"
        assert torch.equal(coarse, own_coarse), f"{label}: coarse output differs from the instance built at these rows"

        wide.update(vsa_routing_request(geometry, wide.nb_pad, SPARSITY), traced=False)
        before = mesh_device.num_program_cache_entries()
        out = wide(*case.device, coarse=True, k_max=case.k)
        added = mesh_device.num_program_cache_entries() - before
        wide_mask, wide_coarse = case.to_host(out["block_mask"]).long(), case.to_host(out["coarse_out"]).float()
        ttnn.deallocate(out["block_mask"])
        ttnn.deallocate(out["coarse_out"])
        wide_label = f"rows {case.rows} of {wide_rows}"
        logger.info(f"{wide_label}: {added} new programs")
        assert i == 0 or added == 0, f"{wide_label}: {added} new programs on a second row count"
        nb = case.nb_pad
        rows_computed = wide_mask[..., :nb, :].unflatten(-1, (sp, wide.nb_pad))
        assert torch.equal(rows_computed[..., :nb], own_mask.unflatten(-1, (sp, nb))), f"{wide_label}: mask differs"
        assert not rows_computed[..., nb:].any(), f"{wide_label}: a column past the computed tiles is kept"
        assert torch.equal(wide_coarse, own_coarse), f"{wide_label}: coarse output differs"
        _check_mask(mask, _mirror_scores(case, shared), case.request, label)
        ref = case.reference()
        tile, real = _tile_rows(case)
        rows = coarse[:, 0].reshape(sp, case.rows, HEADS, HEAD_DIM)
        pcc = _pcc(rows[real], ref["coarse"].permute(0, 2, 1, 3)[:, tile][real])
        logger.info(f"{label}: coarse vs mirror PCC {pcc:.6f}")
        assert pcc >= 0.999, pcc


@TRACED_RING
@pytest.mark.parametrize(("segments", "rung"), LARGE)
def test_large_rungs(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, segments, rung, reset_seeds):
    """The pipeline's rungs, device only (the correctness checks run on QUICK): the program fits and the calls, the
    replays and the next fabric op after them complete."""
    sp = tuple(mesh_device.shape)[sp_axis]
    case = _Case(mesh_device, sp_axis, tp_axis, _geometry(segments, sp, rung), seed=0, tie=False)
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    routing = _routing(case, ccl_manager)
    logger.info(f"rung {rung}: nb_pad {case.nb_pad}, k {case.k}, k_max {case.k_max} ({routing.kt} sorted tiles)")
    routing.update(case.request, traced=False)

    outs = [routing(*case.device, coarse=True)]
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outs += [routing(*case.device, coarse=True) for _ in range(2)]
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    for _ in range(8):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)

    probe = from_torch(
        torch.randn(sp, 1, 32, 32), device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[sp_axis, None, None, None]
    )
    ccl_manager.all_gather_persistent_buffer(probe, dim=2, mesh_axis=sp_axis)
    ttnn.synchronize_device(mesh_device)
    ttnn.release_trace(mesh_device, trace_id)
    for out in outs:
        ttnn.deallocate(out["block_mask"])
        ttnn.deallocate(out["coarse_out"])
    ttnn.deallocate(probe)


@TRACED_RING
@pytest.mark.parametrize(("segments", "rung"), QUICK + REGIONS[:1])
def test_traced_replays(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, segments, rung, reset_seeds):
    """Production shape: one routing call per layer, so the ping-pong buffers alternate inside the capture. Replays
    back to back, where a fast peer's arrival increment for the next call can land before this device took its own.
    A request with regions captures its route passes; the in-place swap keeps the number of regions."""
    sp = tuple(mesh_device.shape)[sp_axis]
    case = _Case(mesh_device, sp_axis, tp_axis, _geometry(segments, sp, rung), seed=0, tie=False)
    swapped = SWAPPED_IN if len(case.request.regions) == 1 else SWAPPED_IN_REGIONS
    other = _Case(mesh_device, sp_axis, tp_axis, _geometry(swapped, sp, rung), seed=1, tie=False)
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)

    def read(c: _Case, out: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return c.to_host(out["block_mask"]), c.to_host(out["coarse_out"])

    def eager(c: _Case, routing: BlockTopKRouting) -> tuple[torch.Tensor, torch.Tensor]:
        out = routing(*c.device, coarse=True)
        result = read(c, out)
        ttnn.deallocate(out["block_mask"])
        ttnn.deallocate(out["coarse_out"])
        return result

    fresh = _routing(other, ccl_manager)
    fresh.update(other.request, traced=False)
    expected_other = eager(other, fresh)
    routing = _routing(case, ccl_manager)
    routing.update(case.request, traced=False)
    expected = eager(case, routing)

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outs = [routing(*case.device, coarse=True) for _ in range(2)]
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    for _ in range(8):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    for i, out in enumerate(outs):
        mask, coarse = read(case, out)
        assert torch.equal(mask, expected[0]), f"call {i} of the replayed capture: mask differs from eager"
        assert torch.equal(coarse, expected[1]), f"call {i} of the replayed capture: coarse output differs from eager"

    routing.update(other.request, traced=True)
    for src, dst in zip(other.device, case.device):
        ttnn.copy(src, dst)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    for i, out in enumerate(outs):
        mask, coarse = read(other, out)
        assert torch.equal(mask, expected_other[0]), f"call {i} after the in-place swap: mask differs from eager"
        assert torch.equal(coarse, expected_other[1]), f"call {i} after the in-place swap: coarse differs from eager"
    ttnn.release_trace(mesh_device, trace_id)

    # The pipeline hung in the first fabric op after routing: an all-gather over the same links must complete.
    probe = torch.randn(sp, 1, 32, 32).bfloat16()
    gathered = ccl_manager.all_gather_persistent_buffer(
        from_torch(probe, device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[sp_axis, None, None, None]),
        dim=2,
        mesh_axis=sp_axis,
    )
    ttnn.synchronize_device(mesh_device)
    expected_gather = probe.reshape(1, 1, sp * 32, 32).expand(sp, -1, -1, -1)
    assert torch.equal(case.to_host(gathered), expected_gather), "the all-gather after the replays differs"


@TRACED_RING
@pytest.mark.parametrize(("segments", "rung"), QUICK[1:])
def test_repeated_calls(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, segments, rung, reset_seeds):
    """Which core pools which unit changes from call to call, the outputs must not: a flag written before its reset,
    a unit claimed twice or lost, or a stale unit page shows up as a difference in some call. Three inputs take turns,
    so data left from an earlier call in either ping-pong buffer or in q_bar never matches; each call is read back on
    one device, a different one each call."""
    sp = tuple(mesh_device.shape)[sp_axis]
    geometry = _geometry(segments, sp, rung)
    cases = [_Case(mesh_device, sp_axis, tp_axis, geometry, seed=seed, tie=False) for seed in range(3)]
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    routing = _routing(cases[0], ccl_manager)
    routing.update(cases[0].request, traced=False)

    def per_device(out: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
        masks, coarse = ttnn.get_device_tensors(out["block_mask"]), ttnn.get_device_tensors(out["coarse_out"])
        return [(ttnn.to_torch(m), ttnn.to_torch(c)) for m, c in zip(masks, coarse)]

    def one_device(out: dict, d: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            ttnn.to_torch(ttnn.get_device_tensors(out["block_mask"])[d]),
            ttnn.to_torch(ttnn.get_device_tensors(out["coarse_out"])[d]),
        )

    def drop(out: dict) -> None:
        ttnn.deallocate(out["block_mask"])
        ttnn.deallocate(out["coarse_out"])

    expected = []
    for c in cases:
        out = routing(*c.device, coarse=True)
        expected.append(per_device(out))
        drop(out)
    n_devices = len(expected[0])
    assert not torch.equal(expected[0][0][1], expected[1][0][1]), "the inputs must change the coarse output"

    for i in range(200):
        out = routing(*cases[i % 3].device, coarse=True)
        d = i % n_devices
        mask, coarse = one_device(out, d)
        drop(out)
        assert torch.equal(mask, expected[i % 3][d][0]), f"eager call {i}, device {d}: mask differs"
        assert torch.equal(coarse, expected[i % 3][d][1]), f"eager call {i}, device {d}: coarse differs"

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outs = [routing(*c.device, coarse=True) for c in cases]
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    for i in range(50):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        for j, out in enumerate(outs):
            d = (3 * i + j) % n_devices
            mask, coarse = one_device(out, d)
            assert torch.equal(mask, expected[j][d][0]), f"replay {i}, call {j}, device {d}: mask differs"
            assert torch.equal(coarse, expected[j][d][1]), f"replay {i}, call {j}, device {d}: coarse differs"
    ttnn.release_trace(mesh_device, trace_id)


def _prepass(mesh_device, sp_axis, ccl_manager, rung: int, ref_keep_rate: float) -> VSAPrepass:
    return VSAPrepass(
        rung=rung,
        sp_factor=tuple(mesh_device.shape)[sp_axis],
        config=MiniMaxH3VSAConfig(sparsity=SPARSITY, tile_size=64, ref_keep_rate=ref_keep_rate),
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        sp_axis=sp_axis,
    )


@TRACED_RING
@pytest.mark.parametrize("ref_keep_rate", [0.1, 1.0])
def test_capacity_budget(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, ref_keep_rate, reset_seeds):
    """The pre-pass at the ref2va top rung sorts no wider than the generated video, so its first call fits the route's
    L1 budget. Its mask of the quick-regions request equals an instance's at the request's rows on the computed rows
    and columns, and that mask passes the top-k bounds; a keep-all reference region keeps all its candidates."""
    sp = tuple(mesh_device.shape)[sp_axis]
    if sp != 8:
        pytest.skip("the ref2va top rung is the 4x8 mesh's")
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    prepass = _prepass(mesh_device, sp_axis, ccl_manager, REF2VA_TOP_RUNG, ref_keep_rate)
    logger.info(f"k_max {prepass.k_max} ({prepass.routing.kt} sorted tiles), reference {prepass.reference_tiles_max}")
    assert prepass.k_max == compute_topk(SPARSITY, sp * prepass.tiles_per_shard), prepass.k_max

    segments, rung = REGIONS[0].values
    case = _Case(
        mesh_device, sp_axis, tp_axis, _geometry(segments, sp, rung), seed=0, tie=False, ref_keep_rate=ref_keep_rate
    )
    assert case.request.regions[0].dense == (ref_keep_rate == 1.0), case.request.regions[0].k
    prepass.update(case.geometry, traced=False)
    out = prepass(*case.device)
    nb = case.nb_pad
    mask = case.to_host(out["block_mask"], rows=nb).long()
    ttnn.deallocate(out["block_mask"])
    ttnn.deallocate(out["coarse_out"])

    own = _routing(case, ccl_manager)
    own.update(case.request, traced=False)
    own_mask = _routed_mask(case, own)
    computed = mask.unflatten(-1, (sp, prepass.nb_pad))
    assert torch.equal(computed[..., :nb], own_mask.unflatten(-1, (sp, nb))), "differs from the instance at its rows"
    assert not computed[..., nb:].any(), "a column past the computed tiles is kept"
    _check_mask(own_mask, _mirror_scores(case, own), case.request, f"ref_keep_rate {ref_keep_rate}")


@GALAXY_RING
def test_eager_width_follows_request(
    mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, monkeypatch, reset_seeds
):
    """With a reference keep rate configured, a request without a reference sorts eagerly at its generated video's
    ``k``, and after a traced update at the width of any request of the call's rows; both route the same mask."""
    sp = tuple(mesh_device.shape)[sp_axis]
    segments, rung = QUICK[0].values
    case = _Case(mesh_device, sp_axis, tp_axis, _geometry(segments, sp, rung), seed=0, tie=False)
    (region,) = case.request.regions
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    prepass = _prepass(mesh_device, sp_axis, ccl_manager, case.geometry.padded_len, REF_KEEP_RATE)

    widths = []
    call = BlockTopKRouting.__call__

    def spy(self, *args, **kwargs):
        widths.append(kwargs["k_max"])
        return call(self, *args, **kwargs)

    monkeypatch.setattr(BlockTopKRouting, "__call__", spy)

    def routed(traced: bool) -> torch.Tensor:
        prepass.update(case.geometry, traced=traced)
        out = prepass(*case.device, coarse=False)
        mask = case.to_host(out["block_mask"])
        ttnn.deallocate(out["block_mask"])
        return mask

    eager, traced = routed(traced=False), routed(traced=True)
    logger.info(f"sort widths: eager {widths[0]}, traced {widths[1]}")
    assert widths == [region.k, prepass.k_max], (widths, region.k, prepass.k_max)
    assert region.k < prepass.k_max, "the request must sort narrower than the rows allow"
    assert torch.equal(eager, traced), "the sort width must not change the mask"
