# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""VSA attention on device vs the torch VSA oracle, in a 4x8 ladder rung.

Every VSA case runs at 64- and 128-token tiles (``mask_block_factor`` 1 and 2), and the region cases route each
reference video by its own top-k (``REF_KEEP_RATE``).

`test_vsa_fine_attention`: `ttnn.transformer.sparse_ring_sdpa` computes exactly the blocks the VSA pre-pass selects.
Synthetic Q/K/V (pad rows repeat a real row of their tile, as in the model), the device VSAPrepass mask, and the op
without pooled K/V (exact step only) at `logical_n` = rung, against the torch block-sparse reference fed the same mask.
The ragged geometry runs in a rung whose shards end in a 32-row straggler, and also without `block_counts`, which
must miss the bar: that proves the counts reach the kernel. The `check` case also rewrites the pre-pass in place for
another request, eagerly and under one traced capture. The `logical_n_ab` case runs the op at `logical_n` = rung
and at the geometry's real length and compares output and traced time.

`test_sparse_ring_sdpa_l1_top`: pins the omni pipeline's L1 clash at rung 147712 and asserts that the op's CBs fit
both when built at each L1 top around it and when the cached program launches under a top lowered by the headroom.

`test_vsa_attention`: MiniMaxH3Attention on the VSA path: pre-pass, coarse branch, gate and fine attention. The torch
reference is the diffusers attention with dense SDPA swapped for the oracle in device row order. The check case
reports three numbers:
- `pcc_given_mask` (gates): module output vs the reference driven by the device's own block selection, captured from
  the module's call into the fine op. It measures the module's numerics with routing held equal.
- `selection_agreement` (gates): fraction of (head, scored query block, candidate key block) entries where the device
  keeps the same block as the oracle's fp32 top-k. Exempt and pad blocks are forced on both sides, so excluded.
  Near-ties at the k-th score flip between bf16 device scores and fp32 oracle scores; this bounds how many.
- `pcc_independent` (logged only): module output vs the reference with the oracle's own selection, i.e. both effects.

`test_vsa_attention_dynamic_length`: the same checks with `dynamic_length` for two requests, each padded to its own
VSA length, through one module and one pre-pass built at a capacity; the second request compiles nothing.

`test_vsa_attention_k_chunk_split`: dynamic_length VSA for two production-size requests on either side of the rows
the smallest K chunk covers, checked against the ladder module on device; each compiles nothing on its second call.
"""

from __future__ import annotations

import functools
import math
import os
import statistics
import time

import pytest
import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention as TorchMiniMaxH3Attention
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed, _apply_rotary_emb
from loguru import logger
from tracy import signpost

import ttnn

from ....models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention, prepare_rope_tables
from ....models.transformers.minimax_h3.vsa_prepass import (
    MiniMaxH3VSAConfig,
    VSAPrepass,
    compute_topk,
    region_sparsities,
)
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....pipelines.minimax_h3.packing import padded_sequence_length
from ....pipelines.minimax_h3.pipeline_minimax_h3 import (
    MINIMAX_H3_BUCKET_LADDER_4X8,
    MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8,
)
from ....pipelines.minimax_h3.vsa_geometry import VSA_BLOCK_ROWS, Segment, build_vsa_geometry, vsa_min_padded_len
from ....utils.tensor import bf16_tensor_2dshard, from_torch
from .common import (
    _BH_ONLY,
    GALAXY_RING,
    REAL_BLOCK_CONFIG,
    REF2VA_H_15S_REGIONS,
    REF2VA_H_15S_SEGMENTS,
    REF2VA_M_10S_REGIONS,
    REF2VA_M_10S_SEGMENTS,
    ROPE_FREQ_DIM,
    ROPE_THETA,
    _ring_8k,
    format_host_times,
    grid_position_ids,
    randomize_norm_weights,
    upload_rope,
)
from .test_performance_minimax_h3 import _REF2VA_L1_SMALL
from .test_transformer_minimax_h3 import logical_length_tensor
from .vsa_campaign import CAMPAIGN_CASES, LOGGED_LAYOUTS, CampaignCase, campaign_layout, campaign_request_rejection
from .vsa_oracle import VSA_INDEX_SENTINEL, coarse_output, coarse_scores, fine_attention_batched, select_index_rows

MIN_PCC_GIVEN_MASK = 0.999
MIN_SELECTION_AGREEMENT = 0.998
SPARSITY = 0.9
REF_KEEP_RATE = 0.1
NUM_HEADS = REAL_BLOCK_CONFIG["num_attention_heads"]
HEAD_DIM = REAL_BLOCK_CONFIG["attention_head_dim"]
HIDDEN_SIZE = REAL_BLOCK_CONFIG["hidden_size"]
QK_NORM_EPS = REAL_BLOCK_CONFIG["qk_norm_eps"]

FINE_MIN_PCC = 0.999
FINE_NUM_HEADS = 4
FINE_HEAD_DIM = 128
AB_REPS = 6
AB_TRACE_REGION_BYTES = 50_000_000
# The 4x8 omni sweep's clash at rung 147712: the cached program's CBs end at OMNI_CLASH_CB_END and the lowest L1 buffer
# at its launch sat at OMNI_CLASH_L1_TOP.
OMNI_CLASH_CB_END = 1532480
OMNI_CLASH_L1_TOP = 1531648
# kL1Headroom in sparse_ring_sdpa_program_factory.cpp.
SDPA_L1_HEADROOM = 4096
# Requests the in-place check swaps in, one per region count (a traced pre-pass keeps its count of route passes):
# 128 target candidates at 64-token tiles, so a different top-k k than any case.
SWAPPED_IN = {1: (300, 0, 200, (8, 32, 32)), 2: (300, (4, 16, 16), 200, (8, 32, 32))}
# A small request whose reference video is a region of its own.
QUICK_REGIONS = (70, 5, (5, 12, 14), 130, (9, 10, 13))


def _rows(segments) -> int:
    return sum(math.prod(s) if isinstance(s, tuple) else s for s in segments)


def _config(tile_size: int) -> MiniMaxH3VSAConfig:
    return MiniMaxH3VSAConfig(sparsity=SPARSITY, tile_size=tile_size, ref_keep_rate=REF_KEEP_RATE)


def _fitting_rung(rung: int, segments: tuple[Segment, ...], sp: int, tile_size: int) -> int:
    """The case's rung, or the smallest 4x8 rung the request's tiles fit in: larger tiles pad each region further."""
    need = vsa_min_padded_len(segments, sp, tile_size)
    if rung >= need:
        return rung
    return min(r for r in (*MINIMAX_H3_BUCKET_LADDER_4X8, *MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8) if r >= need)


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def mask_to_kept(mask: torch.Tensor, geometry, nt_pad: int) -> torch.Tensor:
    """[H, S * nt_pad, S * nt_pad] 0/1 (local Q tile rows per shard, padded global tile columns) -> [H, n_tiles,
    n_tiles] bool in global tile slots: the tiles the op attends, i.e. a dense row's real tiles only."""
    slot = torch.arange(geometry.sp_factor * nt_pad)
    real_slot = (slot % nt_pad) < geometry.tiles_per_shard
    rows = mask[:, real_slot] != 0
    dense = geometry.is_exempt
    pad = geometry.tile_counts == 0
    assert bool(rows[:, dense][:, :, real_slot].all()), "a prefix query row is not dense"
    assert not bool(rows[:, ~dense][:, :, ~real_slot].any()), "a sparse row selects a padding column"
    kept = rows[:, :, real_slot]
    assert not bool(kept[:, ~dense][:, :, pad].any()), "a sparse row selects a pad block"
    assert not bool(kept[:, pad].any()), "a pad block's query row keeps a block"
    return kept & ~pad


def kept_to_indices(kept: torch.Tensor) -> torch.Tensor:
    """[H, n_tiles, n_tiles] bool -> oracle index rows [1, H, n_tiles, n_tiles], sentinel-tailed."""
    heads, n_tiles, _ = kept.shape
    indices = torch.full((1, heads, n_tiles, n_tiles), VSA_INDEX_SENTINEL, dtype=torch.int64)
    for h in range(heads):
        for r in range(n_tiles):
            cols = torch.nonzero(kept[h, r]).reshape(-1)
            indices[0, h, r, : cols.numel()] = cols
    return indices


def _torch_reference(torch_model, x, rope_cos, rope_sin, geometry, gate_weight):
    """The oracle's own selection, [H, n_tiles, n_tiles] bool, and `output(kept)`: the attention output for a
    given selection (fine attention over `kept`, coarse branch, gate, `to_out`), in packed order."""
    with torch.no_grad():
        heads = lambda t: t.unflatten(-1, (NUM_HEADS, HEAD_DIM))
        q = _apply_rotary_emb(torch_model.norm_q(heads(torch_model.to_q(x))), rope_cos, rope_sin)
        k = _apply_rotary_emb(torch_model.norm_k(heads(torch_model.to_k(x))), rope_cos, rope_sin)
        v = heads(torch_model.to_v(x))
        gate = heads(x @ gate_weight.T)
        # Packed [1, S, H, D] -> [1, H, rung, D] in device row order, zeros at pad rows.
        to_device_order = lambda t: geometry.pack_rows(t[0]).permute(1, 0, 2).unsqueeze(0)
        qt, kt, vt, gt = (to_device_order(t) for t in (q, k, v, gate))

        scores = coarse_scores(qt, kt, geometry)
        indices, _ = select_index_rows(scores, geometry, SPARSITY, REF_KEEP_RATE, with_sets=False)
        listed = indices[0].long()
        n_tiles = geometry.n_tiles
        kept = torch.zeros(NUM_HEADS, n_tiles, n_tiles + 1, dtype=torch.bool)
        kept.scatter_(-1, torch.where(listed == VSA_INDEX_SENTINEL, n_tiles, listed), True)

    def output(selection: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            fine = fine_attention_batched(qt, kt, vt, kept_to_indices(selection), geometry)
            coarse = coarse_output(scores, vt, geometry, fine.dtype)
            out = geometry.unpack_rows((fine + gt * coarse)[0].permute(1, 0, 2))
            return torch_model.to_out[0](out.reshape(1, -1, NUM_HEADS * HEAD_DIM))[0]

    return kept[..., :n_tiles], output


# The A/B case times captured traces, which need a trace region; GALAXY_RING's 4x8 row has none.
FINE_RING = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    [
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**_ring_8k, "trace_region_size": AB_TRACE_REGION_BYTES},
            ttnn.Topology.Ring,
            False,
            id="4x8sp1tp0nl2_ring_is_fsdp0",
            marks=_BH_ONLY,
        ),
    ],
    indirect=["mesh_device", "device_params"],
)


def _lowest_l1(mesh_device) -> int:
    """The lowest occupied L1 address: the allocator's base plus the lowest allocated block's offset."""
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1)
    offset = min(int(b["address"]) for b in view.block_table if b["allocated"] == "yes")
    return ttnn.get_allocator_base_address(mesh_device, ttnn.BufferType.L1) + offset


def _pin_l1_top(mesh_device, top: int) -> ttnn.Tensor | None:
    """One L1 buffer per core, height-sharded over the grid, that brings the lowest occupied L1 address down to
    `top`; None if it is there already."""
    size = _lowest_l1(mesh_device) - top
    assert size >= 0 and size % 16 == 0, f"cannot pin the L1 top at {top} from {_lowest_l1(mesh_device)}"
    if size == 0:
        return None
    grid = mesh_device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    filler = ttnn.from_torch(
        torch.zeros(grid.x * grid.y, size // 4, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, [1, size // 4], ttnn.ShardOrientation.ROW_MAJOR),
        ),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    assert _lowest_l1(mesh_device) == top, f"the filler did not land below the lowest buffer: {_lowest_l1(mesh_device)}"
    return filler


# The omni pipeline's device: ref2va's L1_SMALL puts the L1 top where the sweep's clash was.
OMNI_RING = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    [
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**_ring_8k, "l1_small_size": _REF2VA_L1_SMALL},
            ttnn.Topology.Ring,
            False,
            id="4x8sp1tp0nl2_ring_is_fsdp0",
            marks=_BH_ONLY,
        ),
    ],
    indirect=["mesh_device", "device_params"],
)


def _traced_replay_ms(mesh_device, fn) -> list[float]:
    """One trace capture of `fn` (already warm), AB_REPS timed replays: the replay times in ms."""
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.synchronize_device(mesh_device)
    times = []
    for _ in range(AB_REPS):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        times.append((time.perf_counter() - t0) * 1e3)
    ttnn.release_trace(mesh_device, trace_id)
    ttnn.deallocate(out)
    return times


@FINE_RING
@pytest.mark.parametrize(
    ("segments", "rung"),
    [
        pytest.param((512, 0, 0, (8, 16, 16)), 18944, id="quick-aligned"),
        pytest.param((70, 5, 130, (9, 10, 13)), 20224, id="quick-ragged-straggler"),
        pytest.param(QUICK_REGIONS, 20224, id="quick-regions"),
        pytest.param((39, 0, 414, (37, 24, 42)), 45312, id="5s-1344x768"),
        pytest.param((*REF2VA_M_10S_SEGMENTS, (72, 24, 42)), 147712, id="ref2va-m-10s"),
        pytest.param(REF2VA_M_10S_REGIONS, 147712, id="ref2va-m-10s-regions"),
        pytest.param((*REF2VA_H_15S_SEGMENTS, (107, 24, 42)), 240640, id="ref2va-h-15s"),
        pytest.param(REF2VA_H_15S_REGIONS, 240640, id="ref2va-h-15s-regions"),
        pytest.param((*REF2VA_H_15S_SEGMENTS, (107, 24, 42)), 326656, id="ref2va-top"),
    ],
)
@pytest.mark.parametrize("tile_size", [64, 128])
@pytest.mark.parametrize("case", ["check", "logical_n_ab"])
def test_vsa_fine_attention(
    mesh_device,
    sp_axis,
    tp_axis,
    num_links,
    topology,
    is_fsdp,
    segments,
    rung,
    tile_size,
    case,
    reset_seeds,
) -> None:
    ab = case == "logical_n_ab"
    if ab and (rung not in (20224, 45312) or segments == QUICK_REGIONS):
        pytest.skip("the A/B shapes are the ragged straggler and 5 s")
    if not ab and rung == 45312:
        pytest.skip("5 s runs the A/B case only")
    sp = tuple(mesh_device.shape)[sp_axis]
    heads = NUM_HEADS // tuple(mesh_device.shape)[tp_axis] if ab else FINE_NUM_HEADS
    assert rung in MINIMAX_H3_BUCKET_LADDER_4X8 + MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8
    rung = _fitting_rung(rung, segments, sp, tile_size)
    geometry = build_vsa_geometry(segments, sp_factor=sp, padded_len=rung, tile_size=tile_size)
    ragged = bool((geometry.valid_counts[geometry.valid_counts > 0] < VSA_BLOCK_ROWS).any())
    logger.info(
        f"{geometry.n_regions} regions, {geometry.n_real_tiles} {tile_size}-token tiles in {geometry.n_blocks} blocks "
        f"at rung {rung} ({geometry.rows_per_shard} rows/device), ragged={ragged}, {heads} heads"
    )

    torch.manual_seed(0)
    packed = [torch.randn(geometry.seq_len, heads, FINE_HEAD_DIM).bfloat16().float() for _ in range(3)]
    # Packed [S, H, D] -> [1, H, rung, D] in device row order.
    q, k, v = (geometry.permute_metadata(x).permute(1, 0, 2).unsqueeze(0) for x in packed)

    rows = geometry.rows_per_shard
    to_shards = lambda x: x[0].reshape(heads, sp, rows, FINE_HEAD_DIM).permute(1, 0, 2, 3).contiguous()
    upload = lambda x: from_torch(
        to_shards(x), device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[sp_axis, None, None, None]
    )
    tq, tk, tv = upload(q), upload(k), upload(v)

    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)

    def new_prepass() -> VSAPrepass:
        return VSAPrepass(
            rung=rung,
            sp_factor=sp,
            config=_config(tile_size),
            num_heads=heads,
            head_dim=FINE_HEAD_DIM,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
        )

    prepass = new_prepass()
    logger.info(f"lowest occupied L1 address with the pre-pass built: {_lowest_l1(mesh_device)}")
    prepass.update(geometry, traced=False)
    routing = prepass(tq, tk, tv, coarse=False)

    grid_size = mesh_device.compute_with_storage_grid_size()
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(grid_size.x - 1, grid_size.y),
        q_chunk_size=VSA_BLOCK_ROWS,
        k_chunk_size=None,
        exp_approx_mode=False,
    )
    compute_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
    )
    dims = [None, None]
    dims[sp_axis] = 2
    dims[tp_axis] = 1
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=dims, mesh_shape=tuple(mesh_device.shape))

    def op(logical_n: int, with_counts: bool = True) -> ttnn.Tensor:
        return ttnn.transformer.sparse_ring_sdpa(
            tq,
            tk,
            tv,
            routing["block_mask"],
            persistent_output_buffer_k=ccl_manager.get_ag_ping_pong_buffer(tk.shape, 2, sp_axis, dtype=ttnn.bfloat16),
            persistent_output_buffer_v=ccl_manager.get_ag_ping_pong_buffer(tv.shape, 2, sp_axis, dtype=ttnn.bfloat16),
            logical_n=logical_n,
            program_config=program_config,
            compute_kernel_config=compute_config,
            dim=2,
            multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
            num_links=num_links,
            cluster_axis=sp_axis,
            mesh_device=mesh_device,
            topology=topology,
            subdevice_id=ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(grid_size.x - 1, 0),
            use_column_major_ccl=True,
            block_counts=routing["block_counts"] if with_counts else None,
            mask_block_factor=geometry.blocks_per_tile,
        )

    def run(logical_n: int = rung, with_counts: bool = True) -> torch.Tensor:
        out = op(logical_n, with_counts)
        ttnn.synchronize_device(mesh_device)
        return ttnn.to_torch(out, mesh_composer=composer)[:, :heads].float()

    real_rows = geometry.gather_index >= 0
    if ab:
        _logical_n_ab(mesh_device, op, run, geometry, real_rows)
        return

    # The TP replicas of the mask are identical; keep the first.
    mask = ttnn.to_torch(routing["block_mask"], mesh_composer=composer)[0, :heads]
    indices = kept_to_indices(mask_to_kept(mask, geometry, prepass.nb_pad))
    reference = fine_attention_batched(q, k, v, indices, geometry)

    out = run()
    assert torch.equal(out, run()), "the cached program (rebound buffers) must reproduce the first call"
    pcc = _pcc(out[:, :, real_rows], reference[:, :, real_rows])
    density = (indices[0] != VSA_INDEX_SENTINEL).sum().item() / (heads * geometry.n_tiles**2)
    target = geometry.region_of_tile == geometry.n_regions - 1
    k = compute_topk(SPARSITY, int(target.sum()))
    # The prefix rows are dense rows of the op and a few percent of all rows, so they get their own PCC.
    prefix_rows = real_rows & geometry.is_exempt[geometry.tile_of_row]
    pcc_prefix = _pcc(out[:, :, prefix_rows], reference[:, :, prefix_rows])
    logger.info(
        f"kept density {density:.3f}, k={k} of top-k width {prepass.k_max}: PCC with block counts {pcc:.6f}, "
        f"prefix rows only {pcc_prefix:.6f} ({int(prefix_rows.sum())} rows)"
    )
    assert pcc >= FINE_MIN_PCC, pcc
    assert pcc_prefix >= FINE_MIN_PCC, pcc_prefix

    if ragged:
        pcc_without = _pcc(run(with_counts=False)[:, :, real_rows], reference[:, :, real_rows])
        logger.info(f"PCC without block counts {pcc_without:.6f}")
        assert pcc_without < FINE_MIN_PCC, "pad rows of ragged tiles are attended without counts, so this must miss"

    # The pipeline rewrites a rung's pre-pass in place for each request; it must route exactly as a fresh one.
    def routed_mask(p: VSAPrepass, qkv: tuple) -> torch.Tensor:
        r = p(*qkv, coarse=False)
        out = ttnn.to_torch(r["block_mask"], mesh_composer=composer)
        ttnn.deallocate(r["block_mask"])
        return out

    first = routed_mask(prepass, (tq, tk, tv))
    other = build_vsa_geometry(SWAPPED_IN[geometry.n_regions], sp_factor=sp, padded_len=rung, tile_size=tile_size)
    other_ks = [
        compute_topk(s, int((other.region_of_tile == r).sum()))
        for r, s in enumerate(region_sparsities(other.n_regions, SPARSITY, REF_KEEP_RATE))
    ]
    assert other_ks[-1] != k, "the swapped-in request must change the routing"
    # Its own Q/K/V in its own layout, as a real request has: distinct pooled keys, so no ties at the threshold.
    other_qkv = tuple(
        upload(other.permute_metadata(torch.randn(other.seq_len, heads, FINE_HEAD_DIM)).permute(1, 0, 2).unsqueeze(0))
        for _ in range(3)
    )
    fresh = new_prepass()
    fresh.update(other, traced=False)
    prepass.update(other, traced=True)
    other_mask = routed_mask(prepass, other_qkv)
    assert torch.equal(other_mask, routed_mask(fresh, other_qkv)), "an in-place update must route as a fresh pre-pass"
    assert not torch.equal(other_mask, first), "the other geometry must change the routing"
    other_kept = mask_to_kept(other_mask[0, :heads], other, prepass.nb_pad)
    scored_rows = (other.tile_counts > 0) & ~other.is_exempt
    for r, other_k in enumerate(other_ks):
        kept_candidates = other_kept[:, scored_rows][:, :, other.region_of_tile == r].sum(dim=-1)
        assert bool((kept_candidates == other_k).all()), f"each scored row keeps exactly region {r}'s k candidates"
    prepass.update(geometry, traced=True)
    assert torch.equal(routed_mask(prepass, (tq, tk, tv)), first), "updating back in place must restore the routing"

    # One capture of the pre-pass, replayed for this request and then for the other one written in place.
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = prepass(tq, tk, tv, coarse=False)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    assert torch.equal(ttnn.to_torch(traced["block_mask"], mesh_composer=composer), first), "traced replay differs"
    prepass.update(other, traced=True)
    for src, dst in zip(other_qkv, (tq, tk, tv)):
        ttnn.copy(src, dst)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    replayed = ttnn.to_torch(traced["block_mask"], mesh_composer=composer)
    assert torch.equal(replayed, other_mask), "a replay with the other request written in place must route as eager"
    ttnn.release_trace(mesh_device, trace_id)


@OMNI_RING
@pytest.mark.parametrize(
    ("segments", "rung"),
    [
        pytest.param((*REF2VA_M_10S_SEGMENTS, (37, 24, 42)), 106496, id="ref2va-m-5s"),
        pytest.param((*REF2VA_M_10S_SEGMENTS, (72, 24, 42)), 147712, id="ref2va-m-10s"),
        pytest.param((*REF2VA_M_10S_SEGMENTS, (107, 24, 42)), 204544, id="ref2va-m-15s"),
        pytest.param((*REF2VA_H_15S_SEGMENTS, (107, 24, 42)), 240640, id="ref2va-h-15s"),
        pytest.param((*REF2VA_H_15S_SEGMENTS, (107, 24, 42)), 326656, id="ref2va-top"),
    ],
)
def test_sparse_ring_sdpa_l1_top(
    mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, segments, rung, reset_seeds
) -> None:
    """`sparse_ring_sdpa` sizes its Q-block slots to the L1 top it is built under, and the top is not in the program
    hash. Part 1 (rung 147712): built fresh at each top around the omni pipeline's clash, the CBs must fit. Part 2:
    built at the pipeline's CB end, then launched with the top lowered by the op's headroom, the cached program must
    still fit. The pipeline's heads per device; Q/K/V values do not matter here."""
    sp = tuple(mesh_device.shape)[sp_axis]
    heads = NUM_HEADS // tuple(mesh_device.shape)[tp_axis]
    geometry = build_vsa_geometry(segments, sp_factor=sp, padded_len=rung)
    rows = geometry.rows_per_shard
    tq, tk, tv = (
        from_torch(
            torch.randn(sp, heads, rows, HEAD_DIM),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            mesh_axes=[sp_axis, None, None, None],
        )
        for _ in range(3)
    )
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    prepass = VSAPrepass(
        rung=rung,
        sp_factor=sp,
        config=MiniMaxH3VSAConfig(sparsity=SPARSITY),
        num_heads=heads,
        head_dim=HEAD_DIM,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        sp_axis=sp_axis,
    )
    prepass.update(geometry, traced=False)
    routing = prepass(tq, tk, tv, coarse=False)
    logger.info(f"rung {rung}: lowest occupied L1 address with the pre-pass built {_lowest_l1(mesh_device)}")

    grid_size = mesh_device.compute_with_storage_grid_size()
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(grid_size.x - 1, grid_size.y),
        q_chunk_size=VSA_BLOCK_ROWS,
        k_chunk_size=None,
        exp_approx_mode=False,
    )
    compute_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
    )

    def clash_at(top: int, *, fresh: bool) -> str | None:
        """One forward with the L1 top pinned at `top` (after dropping every cached program if `fresh`): the clash
        message, or None if it ran."""
        if fresh:
            mesh_device.clear_program_cache()
        filler = _pin_l1_top(mesh_device, top)
        try:
            out = ttnn.transformer.sparse_ring_sdpa(
                tq,
                tk,
                tv,
                routing["block_mask"],
                persistent_output_buffer_k=ccl_manager.get_ag_ping_pong_buffer(
                    tk.shape, 2, sp_axis, dtype=ttnn.bfloat16
                ),
                persistent_output_buffer_v=ccl_manager.get_ag_ping_pong_buffer(
                    tv.shape, 2, sp_axis, dtype=ttnn.bfloat16
                ),
                logical_n=rung,
                program_config=program_config,
                compute_kernel_config=compute_config,
                dim=2,
                multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
                num_links=num_links,
                cluster_axis=sp_axis,
                mesh_device=mesh_device,
                topology=topology,
                subdevice_id=ccl_manager.ccl_sub_device_id,
                ccl_core_grid_offset=(grid_size.x - 1, 0),
                use_column_major_ccl=True,
                block_counts=routing["block_counts"],
            )
            ttnn.synchronize_device(mesh_device)
            ttnn.deallocate(out)
            return None
        except RuntimeError as e:
            if "clash with L1 buffers" not in str(e):
                raise
            assert f"L1 buffer allocated at {top} " in str(e), f"the clash names another L1 top than {top}: {e}"
            return next(line for line in str(e).splitlines() if "clash with L1 buffers" in line)
        finally:
            if filler is not None:
                ttnn.deallocate(filler)

    clashes = {}
    if rung == 147712:
        tops = range(OMNI_CLASH_L1_TOP - 512, OMNI_CLASH_L1_TOP + 1536 + 1, 64)
        clashes = {top: msg for top in tops if (msg := clash_at(top, fresh=True)) is not None}
        logger.info(f"part 1: {len(clashes)} of {len(tops)} tops clash" + "".join(f"\n{m}" for m in clashes.values()))

    built = clash_at(OMNI_CLASH_CB_END, fresh=True)
    lowered = clash_at(OMNI_CLASH_CB_END - SDPA_L1_HEADROOM, fresh=False)
    logger.info(
        f"part 2: built at {OMNI_CLASH_CB_END}: {built or 'ran'}; {SDPA_L1_HEADROOM} B lower: {lowered or 'ran'}"
    )
    assert not clashes, "a program built fresh at its own L1 top clashes"
    assert built is None and lowered is None, "the cached program does not survive the headroom"


def _logical_n_ab(mesh_device, op, run, geometry, compared_rows: torch.Tensor) -> None:
    """Call A at `logical_n` = rung, call B at the geometry's real length; same mask, counts and inputs."""
    calls = {"A": geometry.padded_len, "B": geometry.logical_n}
    outputs = {}
    for name, logical_n in calls.items():
        run(logical_n)
        before = mesh_device.num_program_cache_entries()
        outputs[name] = run(logical_n)
        misses = mesh_device.num_program_cache_entries() - before
        assert misses == 0, f"call {name} (logical_n {logical_n}) compiled {misses} programs on its warm call"

    a, b = outputs["A"][:, :, compared_rows], outputs["B"][:, :, compared_rows]
    pcc = _pcc(a, b)
    # bf16 keeps 8 significant bits: allow two units in the last place of each row's largest magnitude.
    row_scale = a.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    worst = ((a - b).abs() / row_scale).max().item()
    logger.info(
        f"A/B logical_n {calls['A']} vs {calls['B']}: PCC {pcc:.6f}, max |A-B| / row max {worst:.3e} "
        f"(bit-exact {torch.equal(a, b)})"
    )

    medians = {}
    for name, logical_n in calls.items():
        times = _traced_replay_ms(mesh_device, lambda: op(logical_n))
        medians[name] = statistics.median(times)
        logger.info(f"A/B call {name}: median {medians[name]:.3f} ms (all {' '.join(f'{t:.3f}' for t in times)})")
    logger.info(f"A/B time ratio A/B {medians['A'] / medians['B']:.4f}")

    assert pcc >= 0.9999, pcc
    assert worst <= 2.0**-7, worst


# The cases where VSA must beat dense, per (arch, mesh shape), keyed by the case's segments parameter: the
# minimum speedup 1 - VSA / dense that `test_vsa_attention[vsa_vs_dense]` checks. Set well under the measured margins
# (BH 4x8, one node, 130 W / 160 W: 15s-1344x768 -59 % / -53 %, ref2va-l-15s -39 % / -31 %), so only a regression in
# the sparse path trips them. VSA_ATTENTION_MIN_SPEEDUP overrides the bar.
VSA_MIN_SPEEDUP = {
    ("blackhole", (4, 8)): {
        (39, 0, 1206, (107, 24, 42)): 0.15,  # 15s-1344x768
        CampaignCase("REF2VA-L", 15): 0.15,  # ref2va-l-15s
    },
}


@GALAXY_RING
@pytest.mark.parametrize(
    ("segments", "rung"),
    [
        pytest.param((512, 0, 0, (8, 16, 16)), 18944, id="quick-aligned"),
        pytest.param((70, 5, 130, (9, 10, 13)), 20224, id="quick-ragged-straggler"),
        pytest.param(QUICK_REGIONS, 20224, id="quick-regions"),
        pytest.param((39, 0, 414, (37, 24, 42)), 45312, id="5s-1344x768"),
        pytest.param((39, 0, 1206, (107, 24, 42)), 120320, id="15s-1344x768"),
        # The FastH3-Omni campaign: every H3 benchmark request at 5 / 10 / 15 s, its layout rebuilt from the request's
        # input files (vsa_campaign.campaign_layout) and each arm padded as the pipeline pads it.
        *[pytest.param(case, None, id=f"{case.name.lower()}-{case.seconds}s") for case in CAMPAIGN_CASES],
    ],
)
@pytest.mark.parametrize("tile_size", [64, 128])
@pytest.mark.parametrize("perf_only", [False, True], ids=["check", "perf_only"])
@pytest.mark.parametrize("attention", ["dense", "vsa", "vsa_vs_dense"])
def test_vsa_attention(
    mesh_device,
    sp_axis,
    tp_axis,
    num_links,
    topology,
    is_fsdp,
    segments,
    rung,
    tile_size,
    attention,
    perf_only,
    reset_seeds,
    monkeypatch,
    request,
) -> None:
    """One attention arm of one case (`_time_attention`); `vsa_vs_dense` times both arms of a case in VSA_MIN_SPEEDUP
    on one node and fails when VSA is not faster than dense by at least that margin."""
    run = functools.partial(
        _time_attention,
        mesh_device,
        sp_axis,
        tp_axis,
        num_links,
        topology,
        is_fsdp,
        segments,
        rung,
        tile_size=tile_size,
        perf_only=perf_only,
        monkeypatch=monkeypatch,
        request=request,
    )
    if attention != "vsa_vs_dense":
        run(attention=attention)
        return
    arch = str(mesh_device.arch()).split(".")[-1].lower()
    min_speedup = VSA_MIN_SPEEDUP.get((arch, tuple(mesh_device.shape)), {}).get(segments)
    if not perf_only or min_speedup is None:
        pytest.skip("vsa_vs_dense runs perf only, on the cases VSA_MIN_SPEEDUP lists for this arch and mesh")
    min_speedup = float(os.environ.get("VSA_ATTENTION_MIN_SPEEDUP") or min_speedup)
    dense, vsa = run(attention="dense"), run(attention="vsa")
    speedup = 1 - vsa / dense
    logger.info(
        f"VSA {vsa:.2f} ms vs dense {dense:.2f} ms: {100 * speedup:.1f} % faster (min {100 * min_speedup:.0f} %)"
    )
    assert speedup >= min_speedup, (
        f"VSA {vsa:.2f} ms vs dense {dense:.2f} ms is {100 * speedup:.1f} % faster, "
        f"under the {100 * min_speedup:.0f} % this case must clear"
    )


def _time_attention(
    mesh_device,
    sp_axis,
    tp_axis,
    num_links,
    topology,
    is_fsdp,
    segments,
    rung,
    *,
    tile_size,
    attention,
    perf_only,
    monkeypatch,
    request,
) -> float | None:
    """`dense` runs the same request at the same rung without VSA, for comparison; it has no oracle, so perf only.
    Returns the warm-run median (perf only).

    Every run logs one ``VSA_ATTENTION_RESULT`` line (arch, mesh, test id, arm, rows, prefix share, padded length, the
    requested TDP limit, warm-run timing, and for VSA perf runs the prepass / sparse op times on their own), so one parser turns
    any set of runs, on either arch, into the VSA vs dense table. ``VSA_ATTENTION_REPEATS=N`` times N more warm runs.
    """
    if attention == "dense" and not perf_only:
        pytest.skip("the oracle is VSA; dense attention correctness is test_minimax_h3_attention")
    vsa = attention == "vsa"
    sp = tuple(mesh_device.shape)[sp_axis]
    tp = tuple(mesh_device.shape)[tp_axis]
    if isinstance(segments, CampaignCase):
        case = segments
        if not perf_only:
            pytest.skip("campaign cases are perf only; test_vsa_fine_attention checks correctness at these lengths")
        assets, weights = os.environ.get("H3BENCH_ASSETS"), os.environ.get("MINIMAX_H3_MODEL_PATH")
        if assets and weights:
            if (rejection := campaign_request_rejection(case.name, assets=assets, weights=weights)) is not None:
                pytest.skip(f"the pipeline rejects {case.name}: {rejection}")
            segments, _ = campaign_layout(case.name, case.seconds, assets=assets, weights=weights)
        else:
            prefix, grid = LOGGED_LAYOUTS[(case.name, case.seconds)]
            segments = (*prefix, grid)
    if not vsa and tile_size != 64:
        pytest.skip("dense attention has no tiles")
    seq_len = _rows(segments)
    prefix_rows = seq_len - math.prod(segments[-1])
    if rung is None:  # campaign case: the pipeline pads VSA to its tiles' minimum, dense to the packed length
        rung = padded_sequence_length(vsa_min_padded_len(segments, sp, tile_size) if vsa else seq_len, sp)
    else:
        assert rung in MINIMAX_H3_BUCKET_LADDER_4X8
        rung = _fitting_rung(rung, segments, sp, tile_size)
    logger.info(
        f"case: {seq_len} rows, {prefix_rows} prefix ({100 * prefix_rows / seq_len:.1f} %), "
        f"{attention} padded to {rung}" + (f" in {tile_size}-token tiles" if vsa else "")
    )

    torch.manual_seed(0)
    torch_model = TorchMiniMaxH3Attention(
        hidden_size=HIDDEN_SIZE, heads=NUM_HEADS, dim_head=HEAD_DIM, qk_norm_eps=QK_NORM_EPS
    ).to(torch.float32)
    randomize_norm_weights(torch_model)
    torch_model.eval()
    gate_weight = 0.02 * torch.randn(NUM_HEADS * HEAD_DIM, HIDDEN_SIZE)
    state = dict(torch_model.state_dict())
    if vsa:
        state["to_gate_compress.weight"] = gate_weight

    rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)
    rope_cos, rope_sin = rope(grid_position_ids(seq_len))
    x = torch.randn(1, seq_len, HIDDEN_SIZE)
    vsa_config = _config(tile_size)

    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp),
        cfg_parallel=None,
    )
    tt_model = MiniMaxH3Attention(
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        rotary_dim=rope_cos.shape[-1],
        qk_norm_eps=QK_NORM_EPS,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=is_fsdp,
        vsa_config=vsa_config if vsa else None,
    )
    tt_model.load_torch_state_dict(state)

    host_ms = {}
    if vsa:
        geometry = build_vsa_geometry(segments, sp_factor=sp, padded_len=rung, tile_size=tile_size)
        prepass = VSAPrepass(
            rung=rung,
            sp_factor=sp,
            config=vsa_config,
            num_heads=NUM_HEADS // tp,
            head_dim=HEAD_DIM,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
        )
        prepass.update(geometry, traced=False)
        tt_model.set_vsa_prepass(prepass)

        if not perf_only:
            oracle_kept, reference = _torch_reference(torch_model, x, rope_cos, rope_sin, geometry, gate_weight)
            mask_dims = [None, None]
            mask_dims[sp_axis] = 2
            mask_dims[tp_axis] = 1
            mask_composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=mask_dims, mesh_shape=tuple(mesh_device.shape))
            device_masks = []
            sparse_attention = tt_model._sparse_attention

            # The forward deallocates the mask after the fine op, so copy it to host on the way in.
            def capture_mask(q, k, v, routing, logical_n):
                device_masks.append(ttnn.to_torch(routing["block_mask"], mesh_composer=mask_composer))
                return sparse_attention(q, k, v, routing, logical_n)

            monkeypatch.setattr(tt_model, "_sparse_attention", capture_mask)

        # Timed again once warm.
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        geometry = build_vsa_geometry(segments, sp_factor=sp, padded_len=rung, tile_size=tile_size)
        host_ms["build_vsa_geometry"] = (time.perf_counter() - t0) * 1e3
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        prepass.update(geometry, traced=False)
        host_ms["prepass.update"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        tt_model.set_vsa_prepass(prepass)
        host_ms["set_vsa_prepass"] = (time.perf_counter() - t0) * 1e3

        # Device row order: pad rows repeat a real row of their tile, for the input and the rotary tables alike.
        to_rows = geometry.permute_metadata
        logical_n = geometry.logical_n
    else:
        # Packed order, padded to the rung with copies of row 0; the op masks rows past `logical_n`.
        def to_rows(t: torch.Tensor) -> torch.Tensor:
            return torch.cat([t, t[:1].expand(rung - seq_len, *t.shape[1:])])

        logical_n = seq_len

    cos_t, sin_t = prepare_rope_tables(to_rows(rope_cos), to_rows(rope_sin), HEAD_DIM)
    tt_cos, tt_sin = upload_rope(cos_t, sin_t, mesh_device=mesh_device, sp_axis=sp_axis)
    tt_x = bf16_tensor_2dshard(
        to_rows(x[0]).reshape(1, 1, rung, HIDDEN_SIZE),
        device=mesh_device,
        shard_mapping={sp_axis: 2, tp_axis: 3},
    )
    tt_logical_n = logical_length_tensor(mesh_device, logical_n)

    def run_attention() -> ttnn.Tensor:
        out = tt_model(tt_x, logical_n=tt_logical_n, rope_cos=tt_cos, rope_sin=tt_sin)
        ttnn.synchronize_device(mesh_device)
        return out

    ttnn.deallocate(run_attention())
    ttnn.synchronize_device(mesh_device)
    # Warm run only, so the profile excludes setup and kernel compilation.
    signpost("start")
    t0 = time.perf_counter()
    tt_out = run_attention()
    host_ms["warm run"] = (time.perf_counter() - t0) * 1e3
    signpost("stop")
    repeats = int(os.environ.get("VSA_ATTENTION_REPEATS", "0"))
    times = [host_ms["warm run"]]
    if repeats:  # N more warm runs for a median / min / max
        times = []
        for _ in range(repeats):
            ttnn.deallocate(tt_out)
            t0 = time.perf_counter()
            tt_out = run_attention()
            times.append((time.perf_counter() - t0) * 1e3)

    def timed(fn) -> float:
        """Median host time of `fn` (already warm), over the same number of runs as the layer."""
        samples = []
        for _ in range(max(repeats, 1)):
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            out = fn()
            ttnn.synchronize_device(mesh_device)
            samples.append((time.perf_counter() - t0) * 1e3)
            ttnn.deallocate(out)
        return statistics.median(samples)

    breakdown = ""
    if vsa and perf_only:  # check mode wraps _sparse_attention to capture the mask, so time the pieces in perf only
        # The two VSA pieces on their own, on Q / K / V sharded as the module shards them: the pre-pass (pooling,
        # coarse attention, top-k block mask) and the sparse op (fine attention over the kept blocks and the exempt
        # rows). The rest of the layer (projections, norms, RoPE, gate, to_out) is what is left of the layer time.
        qkv = [
            bf16_tensor_2dshard(
                torch.randn(1, NUM_HEADS, rung, HEAD_DIM), device=mesh_device, shard_mapping={sp_axis: 2, tp_axis: 1}
            )
            for _ in range(3)
        ]

        def prepass_only() -> ttnn.Tensor:
            routing = tt_model.vsa_prepass(*qkv)
            ttnn.deallocate(routing["coarse_out"])
            return routing["block_mask"]

        routing = tt_model.vsa_prepass(*qkv)
        ttnn.deallocate(prepass_only())
        ttnn.deallocate(tt_model._sparse_attention(*qkv, routing, tt_logical_n))
        breakdown = (
            f" prepass_ms={timed(prepass_only):.3f}"
            f" sparse_op_ms={timed(lambda: tt_model._sparse_attention(*qkv, routing, tt_logical_n)):.3f}"
        )
        for tensor in (*qkv, routing["block_mask"], routing["coarse_out"]):
            ttnn.deallocate(tensor)

    mesh = f"{'x'.join(map(str, tuple(mesh_device.shape)))}_sp{sp_axis}_tp{tp_axis}_nl{num_links}_fsdp{int(is_fsdp)}"
    logger.info(
        f"VSA_ATTENTION_RESULT arch={str(mesh_device.arch()).split('.')[-1].lower()} mesh={mesh} "
        f"id={request.node.callspec.id} arm={attention} rows={seq_len} prefix_rows={prefix_rows} "
        f"prefix_pct={100 * prefix_rows / seq_len:.1f} padded={rung} "
        f"tdp_w={os.environ.get('TT_METAL_TDP_LIMIT_WATTS', 'default')} n={len(times)} "
        f"median_ms={statistics.median(times):.3f} min_ms={min(times):.3f} max_ms={max(times):.3f}{breakdown}"
    )
    logger.info(f"{attention} host times:\n" + format_host_times(host_ms))
    if perf_only:
        return statistics.median(times)

    dims = [None, None]
    dims[sp_axis] = 2
    dims[tp_axis] = 3
    out = ttnn.to_torch(
        tt_out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=dims, mesh_shape=tuple(mesh_device.shape))
    )
    out = geometry.unpack_rows(out.reshape(geometry.padded_len, HIDDEN_SIZE).float())

    device_kept = mask_to_kept(device_masks[-1][0], geometry, prepass.nb_pad)
    scored_rows = (geometry.tile_counts > 0) & ~geometry.is_exempt
    # Unscored rows (exempt and pad query blocks) keep the oracle's dense rows; the module computes the exempt rows
    # densely outside the fine op.
    given_kept = oracle_kept.clone()
    given_kept[:, scored_rows] = device_kept[:, scored_rows]
    pcc_given_mask = _pcc(out, reference(given_kept))
    pcc_independent = _pcc(out, reference(oracle_kept))

    device_scored = device_kept[:, scored_rows][:, :, geometry.is_candidate]
    oracle_scored = oracle_kept[:, scored_rows][:, :, geometry.is_candidate]
    flips = device_scored != oracle_scored
    selection_agreement = 1.0 - flips.float().mean().item()
    flipped_rows = int(flips.any(dim=-1).sum())
    n_rows = flips.shape[0] * flips.shape[1]
    logger.info(
        f"{geometry.n_real_tiles} tiles at rung {rung}: pcc_given_mask {pcc_given_mask:.6f}, "
        f"selection_agreement {selection_agreement:.6f} ({int(flips.sum())} of {flips.numel()} entries differ, "
        f"{flipped_rows} of {n_rows} scored rows have a flip), pcc_independent {pcc_independent:.6f}"
    )
    assert pcc_given_mask >= MIN_PCC_GIVEN_MASK, pcc_given_mask
    assert selection_agreement >= MIN_SELECTION_AGREEMENT, selection_agreement


@pytest.mark.parametrize(("case", "seconds"), list(LOGGED_LAYOUTS), ids=[f"{c}-{s}s" for c, s in LOGGED_LAYOUTS])
def test_campaign_layout_from_inputs(case, seconds) -> None:
    """A benchmark request's layout rebuilt from its input files equals what the pipeline packed for it. Host only."""
    assets, weights = os.environ.get("H3BENCH_ASSETS"), os.environ.get("MINIMAX_H3_MODEL_PATH")
    if not assets or not weights:
        pytest.skip("set H3BENCH_ASSETS and MINIMAX_H3_MODEL_PATH")
    if (rejection := campaign_request_rejection(case, assets=assets, weights=weights)) is not None:
        pytest.skip(f"the pipeline rejects {case}: {rejection}")
    segments, grid = campaign_layout(case, seconds, assets=assets, weights=weights)
    want_segments, want_grid = LOGGED_LAYOUTS[(case, seconds)]
    assert grid == want_grid == segments[-1], (grid, want_grid, segments[-1])
    # The pipeline logged reference videos as plain runs; each is now a region of its own.
    regions = [s for s in segments[:-1] if isinstance(s, tuple)]
    flat = tuple(math.prod(s) if isinstance(s, tuple) else s for s in segments[:-1])
    assert all(s[1:] == grid[1:] for s in regions), regions
    assert (
        flat == want_segments
    ), f"{len(flat)} segments summing to {sum(flat)}, logged {len(want_segments)} / {sum(want_segments)}"


# Three requests of the short length class, each padded to its own VSA length, served at a 5 s capacity. The
# two-region request goes first: its extra route pass is a program of its own, compiled on first use.
DYNAMIC_REQUESTS = [QUICK_REGIONS, (512, 0, 0, (8, 16, 16)), (70, 5, 130, (9, 10, 13))]
DYNAMIC_CAPACITY = 45312


@GALAXY_RING
@pytest.mark.parametrize("tile_size", [64, 128])
def test_vsa_attention_dynamic_length(
    mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, tile_size, reset_seeds, monkeypatch
) -> None:
    """dynamic_length VSA: one MiniMaxH3Attention and one VSAPrepass built at DYNAMIC_CAPACITY serve two requests
    of different padded lengths. Each is checked as test_vsa_attention's check case (the module against the oracle
    driven by the device's own selection, and the selection against the oracle's); the second request's calls
    compile no program."""
    sp = tuple(mesh_device.shape)[sp_axis]
    tp = tuple(mesh_device.shape)[tp_axis]
    lengths = [vsa_min_padded_len(segments, sp, tile_size) for segments in DYNAMIC_REQUESTS]
    assert max(lengths) <= DYNAMIC_CAPACITY, lengths

    torch.manual_seed(0)
    torch_model = TorchMiniMaxH3Attention(
        hidden_size=HIDDEN_SIZE, heads=NUM_HEADS, dim_head=HEAD_DIM, qk_norm_eps=QK_NORM_EPS
    ).to(torch.float32)
    randomize_norm_weights(torch_model)
    torch_model.eval()
    gate_weight = 0.02 * torch.randn(NUM_HEADS * HEAD_DIM, HIDDEN_SIZE)
    state = dict(torch_model.state_dict())
    state["to_gate_compress.weight"] = gate_weight

    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp),
        cfg_parallel=None,
    )
    rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)
    rotary_dim = rope(grid_position_ids(1))[0].shape[-1]
    tt_model = MiniMaxH3Attention(
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        rotary_dim=rotary_dim,
        qk_norm_eps=QK_NORM_EPS,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=is_fsdp,
        kv_gather_capacity=DYNAMIC_CAPACITY,
        dynamic_length=True,
        norm_row_capacity=DYNAMIC_CAPACITY // sp,
        vsa_config=_config(tile_size),
    )
    tt_model.load_torch_state_dict(state)
    prepass = VSAPrepass(
        rung=DYNAMIC_CAPACITY,
        sp_factor=sp,
        config=_config(tile_size),
        num_heads=NUM_HEADS // tp,
        head_dim=HEAD_DIM,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        sp_axis=sp_axis,
    )
    tt_model.set_vsa_prepass(prepass)

    mask_dims = [None, None]
    mask_dims[sp_axis] = 2
    mask_dims[tp_axis] = 1
    mask_composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=mask_dims, mesh_shape=tuple(mesh_device.shape))
    device_masks = []
    sparse_attention = tt_model._sparse_attention

    def capture_mask(q, k, v, routing, logical_n):
        device_masks.append(ttnn.to_torch(routing["block_mask"], mesh_composer=mask_composer))
        return sparse_attention(q, k, v, routing, logical_n)

    monkeypatch.setattr(tt_model, "_sparse_attention", capture_mask)
    out_dims = [None, None]
    out_dims[sp_axis] = 2
    out_dims[tp_axis] = 3
    out_composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=out_dims, mesh_shape=tuple(mesh_device.shape))

    for i, (segments, padded_len) in enumerate(zip(DYNAMIC_REQUESTS, lengths)):
        seq_len = _rows(segments)
        geometry = build_vsa_geometry(segments, sp_factor=sp, padded_len=padded_len, tile_size=tile_size)
        prepass.update(geometry, traced=False)
        rope_cos, rope_sin = rope(grid_position_ids(seq_len))
        x = torch.randn(1, seq_len, HIDDEN_SIZE)
        oracle_kept, reference = _torch_reference(torch_model, x, rope_cos, rope_sin, geometry, gate_weight)

        to_rows = geometry.permute_metadata
        cos_t, sin_t = prepare_rope_tables(to_rows(rope_cos), to_rows(rope_sin), HEAD_DIM)
        tt_cos, tt_sin = upload_rope(cos_t, sin_t, mesh_device=mesh_device, sp_axis=sp_axis)
        tt_x = bf16_tensor_2dshard(
            to_rows(x[0]).reshape(1, 1, padded_len, HIDDEN_SIZE),
            device=mesh_device,
            shard_mapping={sp_axis: 2, tp_axis: 3},
        )
        tt_logical_n = logical_length_tensor(mesh_device, geometry.logical_n)
        ttnn.synchronize_device(mesh_device)
        before = mesh_device.num_program_cache_entries()
        tt_out = tt_model(tt_x, logical_n=tt_logical_n, rope_cos=tt_cos, rope_sin=tt_sin)
        ttnn.synchronize_device(mesh_device)
        compiled = mesh_device.num_program_cache_entries() - before
        label = (
            f"request {i} ({geometry.n_regions} regions) at padded length {padded_len} ({padded_len // sp} rows/device)"
        )
        logger.info(f"{label}: {compiled} programs compiled")

        out = ttnn.to_torch(tt_out, mesh_composer=out_composer)
        out = geometry.unpack_rows(out.reshape(padded_len, HIDDEN_SIZE).float())
        device_kept = mask_to_kept(device_masks[-1][0], geometry, prepass.nb_pad)
        scored_rows = (geometry.tile_counts > 0) & ~geometry.is_exempt
        given_kept = oracle_kept.clone()
        given_kept[:, scored_rows] = device_kept[:, scored_rows]
        pcc_given_mask = _pcc(out, reference(given_kept))
        flips = (
            device_kept[:, scored_rows][:, :, geometry.is_candidate]
            != oracle_kept[:, scored_rows][:, :, geometry.is_candidate]
        )
        selection_agreement = 1.0 - flips.float().mean().item()
        logger.info(
            f"{label}: pcc_given_mask {pcc_given_mask:.6f}, selection_agreement {selection_agreement:.6f}, "
            f"pcc_independent {_pcc(out, reference(oracle_kept)):.6f}"
        )
        assert pcc_given_mask >= MIN_PCC_GIVEN_MASK, pcc_given_mask
        assert selection_agreement >= MIN_SELECTION_AGREEMENT, selection_agreement
        assert i == 0 or compiled == 0, f"{label}: compiled {compiled} programs on the dynamic-length path"


# A REF2VA-M 15 s request (21824 rows/device) and a REF2VA-H one with a 131-frame target (33024), on either side of
# 32768 rows/device, whose derived K chunks differ (256, 320), at the top rung's capacity of 40832 rows/device (ceiling
# 320).
K_SPLIT_REQUESTS = [(*REF2VA_M_10S_SEGMENTS, (107, 24, 42)), (*REF2VA_H_15S_SEGMENTS, (131, 24, 42))]
K_SPLIT_CAPACITY = 326656
MIN_PCC_LADDER = 0.999


def _derived_k_chunk(rows_per_device: int) -> int:
    """The op's K chunk for unset k_chunk_size (sparse_ring_k_chunk.hpp): 128 pieces per shard, 64-row blocks,
    >= 256."""
    return max(256, -(-rows_per_device // (128 * VSA_BLOCK_ROWS)) * VSA_BLOCK_ROWS)


@GALAXY_RING
def test_vsa_attention_k_chunk_split(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, reset_seeds) -> None:
    """dynamic_length VSA, device only (the torch oracle is too slow at these lengths): one module built at
    K_SPLIT_CAPACITY serves two requests whose derived K chunks differ on one sparse-attention program. Only the first
    request's first call compiles; each output matches the ladder module (no dynamic_length, its own program per
    padded length) at MIN_PCC_LADDER."""
    sp = tuple(mesh_device.shape)[sp_axis]
    tp = tuple(mesh_device.shape)[tp_axis]
    lengths = [vsa_min_padded_len(segments, sp) for segments in K_SPLIT_REQUESTS]
    assert lengths[1] <= K_SPLIT_CAPACITY, lengths
    expected_k_chunks = [_derived_k_chunk(n // sp) for n in lengths]
    assert expected_k_chunks[0] != expected_k_chunks[1], expected_k_chunks

    torch.manual_seed(0)
    torch_model = TorchMiniMaxH3Attention(
        hidden_size=HIDDEN_SIZE, heads=NUM_HEADS, dim_head=HEAD_DIM, qk_norm_eps=QK_NORM_EPS
    ).to(torch.float32)
    randomize_norm_weights(torch_model)
    state = dict(torch_model.state_dict())
    state["to_gate_compress.weight"] = 0.02 * torch.randn(NUM_HEADS * HEAD_DIM, HIDDEN_SIZE)

    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp),
        cfg_parallel=None,
    )
    rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)
    dynamic_kwargs = dict(
        kv_gather_capacity=K_SPLIT_CAPACITY, dynamic_length=True, norm_row_capacity=K_SPLIT_CAPACITY // sp
    )

    def attention(dynamic: bool) -> MiniMaxH3Attention:
        model = MiniMaxH3Attention(
            hidden_size=HIDDEN_SIZE,
            num_heads=NUM_HEADS,
            head_dim=HEAD_DIM,
            rotary_dim=rope(grid_position_ids(1))[0].shape[-1],
            qk_norm_eps=QK_NORM_EPS,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            is_fsdp=is_fsdp,
            vsa_config=MiniMaxH3VSAConfig(sparsity=SPARSITY),
            **(dynamic_kwargs if dynamic else {}),
        )
        model.load_torch_state_dict(state)
        return model

    def prepass_at(rung: int) -> VSAPrepass:
        return VSAPrepass(
            rung=rung,
            sp_factor=sp,
            config=MiniMaxH3VSAConfig(sparsity=SPARSITY),
            num_heads=NUM_HEADS // tp,
            head_dim=HEAD_DIM,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
        )

    dynamic, ladder = attention(True), attention(False)
    dynamic_prepass = prepass_at(K_SPLIT_CAPACITY)
    dynamic.set_vsa_prepass(dynamic_prepass)
    out_dims = [None, None]
    out_dims[sp_axis] = 2
    out_dims[tp_axis] = 3
    out_composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=out_dims, mesh_shape=tuple(mesh_device.shape))

    assert dynamic._vsa_program_config().k_chunk_size == 0, "k_chunk_size unset: the op derives it"
    for request, (segments, padded_len, k_chunk) in enumerate(zip(K_SPLIT_REQUESTS, lengths, expected_k_chunks)):
        rows = padded_len // sp
        seq_len = _rows(segments)
        geometry = build_vsa_geometry(segments, sp_factor=sp, padded_len=padded_len)
        rope_cos, rope_sin = rope(grid_position_ids(seq_len))
        to_rows = geometry.permute_metadata
        cos_t, sin_t = prepare_rope_tables(to_rows(rope_cos), to_rows(rope_sin), HEAD_DIM)
        tt_cos, tt_sin = upload_rope(cos_t, sin_t, mesh_device=mesh_device, sp_axis=sp_axis)
        tt_x = bf16_tensor_2dshard(
            to_rows(torch.randn(seq_len, HIDDEN_SIZE)).reshape(1, 1, padded_len, HIDDEN_SIZE),
            device=mesh_device,
            shard_mapping={sp_axis: 2, tp_axis: 3},
        )
        tt_logical_n = logical_length_tensor(mesh_device, geometry.logical_n)

        dynamic_prepass.update(geometry, traced=False)
        compiled = []
        for call in range(2):
            ttnn.synchronize_device(mesh_device)
            before = mesh_device.num_program_cache_entries()
            tt_out = dynamic(tt_x, logical_n=tt_logical_n, rope_cos=tt_cos, rope_sin=tt_sin)
            ttnn.synchronize_device(mesh_device)
            compiled.append(mesh_device.num_program_cache_entries() - before)
            if call == 0:
                ttnn.deallocate(tt_out)
        out = ttnn.to_torch(tt_out, mesh_composer=out_composer).float()
        ttnn.deallocate(tt_out)

        ladder_prepass = prepass_at(padded_len)
        ladder_prepass.update(geometry, traced=False)
        ladder.set_vsa_prepass(ladder_prepass)
        tt_ladder = ladder(tt_x, logical_n=tt_logical_n, rope_cos=tt_cos, rope_sin=tt_sin)
        ladder_out = ttnn.to_torch(tt_ladder, mesh_composer=out_composer).float()
        ttnn.deallocate(tt_ladder)

        real = geometry.unpack_rows(out.reshape(padded_len, HIDDEN_SIZE))
        pcc = _pcc(real, geometry.unpack_rows(ladder_out.reshape(padded_len, HIDDEN_SIZE)))
        label = f"request at padded length {padded_len} ({rows} rows/device, k_chunk {k_chunk})"
        logger.info(
            f"{label}: {compiled} programs compiled per call, pcc vs ladder {pcc:.6f}, output std {real.std():.4f}"
        )
        assert torch.isfinite(real).all() and real.std() > 0, label
        assert compiled[1] == 0, f"{label}: compiled {compiled} programs on the dynamic-length path"
        assert request == 0 or compiled[0] == 0, f"{label}: compiled {compiled}: expected one program for both chunks"
        assert pcc >= MIN_PCC_LADDER, f"{label}: pcc vs ladder {pcc}"
