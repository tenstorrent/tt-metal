# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The accuracy gate for splitting Kimi-K3 across pipeline ranks.

`test_transformer_depth.py`'s L24 rung says what 24 layers of this model produce. This says the
same 24 layers produce it when the stack is cut in half at layer 12 and the halves only communicate
through the payload a rank boundary carries. Two `TtKimiK3Transformer`s, built exactly as the runner
builds them (`first_layer_idx` / `is_first_rank` / `is_last_rank`), on ONE mesh and in one process —
so what is measured is the handoff, not the socket.

Why a split can be wrong while every layer looks right: AttnRes reads score the live stream against
every sealed snapshot, and the snapshots for layers before the boundary are produced on the other
rank. A rank that starts with an empty sealed set still runs, still writes plausible KV, and still
produces a smooth per-layer curve — it is simply a different model. The signature is in the SHAPE:

  L24 measured, undivided: step at the layer-12 seal, minimum 0.9864 at layer 19, back to 0.9980
  by layer 23. The climb is the live sum regrowing until it dominates the softmax mixture again.

An inherited-set failure has no such climb — the second block never sees the first block's
snapshot, so error accumulates monotonically to the end of the rank. So the assertion here is not
only "PCC above a bar" but "recovers by layer 23", which a floor-only check would miss.

Layers 12-23 are the load-bearing half. Layers 0-11 run on the first rank and would pass unchanged
with the handoff entirely broken.
"""

from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config, kimi_k3_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.kda.checkpoint_utils import resolve_model_root
from models.demos.deepseek_v3_d_p.tests.kimi_k3.golden import TRACE_1M, resolve_checkpoint, resolve_trace
from models.demos.deepseek_v3_d_p.tests.kimi_k3.kda_slabs import attach_kda_states
from models.demos.deepseek_v3_d_p.tests.kimi_k3.synthetic import (
    build_stack,
    cache_rows,
    compose,
    placements,
    release,
    stage_layout,
    synthetic_state_dict,
    token_ids,
    upload_tokens,
    window,
)
from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer
from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import cache_root
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_device_params
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import prepare_prefill_input_tensor
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import allocate_mla_kvpe_cache
from models.demos.deepseek_v3_d_p.utils.test_utils import cache_half_pccs, gather_cache_tp0, unrotate_cache_layer

SEQ_LEN = 5120
NUM_LAYERS = 24
BOUNDARY = 12

# Same bars as the depth ladder's L24 rung, for the same reasons documented there.
LAYER_PCC = 0.98
KV_CACHE_PCC = 0.96
# The undivided L24 run recovers to ~0.998 by the last layer. Requiring recovery is what separates
# "error accumulates, as it does undivided" from "the sealed set never arrived".
RECOVERY_PCC = 0.99
RECOVERY_FROM = 22

PLACEMENTS = [
    pytest.param(
        (8, 4),
        moe_block_device_params(
            KimiK3Config,
            {"fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "l1_small_size": KimiK3Config.L1_SMALL_SIZE},
        ),
        0,
        1,
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
        id="torus-xy-8x4",
    ),
    # Two 4x4 stages (SP=4 on the axis-0 line, TP=4 on the axis-1 ring) run back to back on one
    # tray half: the boundary is the one between a Galaxy's top and bottom stages. Needs the Galaxy
    # narrowed to one tray half (TT_VISIBLE_DEVICES and the 4x4 descriptor, set by
    # tests/run_4x4_stage_tests.sh); unnarrowed, the system mesh is 8x4 and requires_mesh_topology skips it.
    pytest.param(
        (4, 4),
        moe_block_device_params(KimiK3Config, torus_x_device_params(l1_small_size=KimiK3Config.L1_SMALL_SIZE)),
        0,
        1,
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
        id="4x4",
    ),
    pytest.param(
        (4, 4),
        torus_xy_device_params(l1_small_size=KimiK3Config.L1_SMALL_SIZE),
        0,
        1,
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
        id="xy4",
    ),
]


def _compose(mesh_device, tensor, sp_axis, tp_axis):
    dims = [0, 0]
    dims[sp_axis], dims[tp_axis] = 2, 3
    return ttnn.to_torch(
        tensor,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(dims), mesh_shape=tuple(mesh_device.shape)),
    ).reshape(-1, KimiK3Config.EMB_SIZE)[:SEQ_LEN]


def _build_rank(
    mesh_device, config, cache, first_layer_idx, num_layers, *, is_first, is_last, sp_axis, tp_axis, kv_only=False
):
    """One rank's slice, built the way the runner builds it.

    `state_dict={}` is the production path: every weight comes from the TTNN cache, which is keyed
    by GLOBAL layer index. That is deliberate here rather than incidental — a rank asking the cache
    for the wrong window is one of the failure modes under test, and passing a checkpoint-derived
    state_dict would paper over it.
    """
    return TtKimiK3Transformer(
        mesh_device,
        config,
        KimiK3Config,
        {},
        num_layers=num_layers,
        seq_len=SEQ_LEN,
        first_layer_idx=first_layer_idx,
        is_first_rank=is_first,
        is_last_rank=is_last,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        max_seq_len=SEQ_LEN,
        weight_cache_path=cache,
        kv_only_last_layer=kv_only,
        moe_impl="ttmoe",  # (TtMoe: this test opens its mesh without the MoE block's L1_SMALL / payload)
    )


# Two 12-layer stacks get built and run before anything is scored, which is past the suite's
# 300s default. The measurement itself is quick; the model build is not.
@pytest.mark.timeout(2400)
@pytest.mark.parametrize(
    "mesh_device, device_params, sp_axis, tp_axis", PLACEMENTS, indirect=["mesh_device", "device_params"]
)
# kv-only: the last rank's last layer built as the runner builds it (`kv_only_last_layer`), attention and
# KV write only. Its decoder output does not exist, so only its KV slab is scored.
@pytest.mark.parametrize("kv_only", [False, True], ids=["full", "kv-only"])
def test_pipeline_split_matches_golden(mesh_device, device_params, sp_axis, tp_axis, kv_only):
    checkpoint = resolve_checkpoint()
    trace = resolve_trace(TRACE_1M)
    if checkpoint is None or trace is None:
        pytest.skip("needs KIMI_K3_HF_MODEL and the 1M golden trace")

    checkpoint = Path(checkpoint)
    resolve_model_root(checkpoint)
    config = kimi_k3_hf_config(max_seq=SEQ_LEN)
    cache = cache_root(checkpoint, tuple(mesh_device.shape), tp_axis)

    axes = dict(sp_axis=sp_axis, tp_axis=tp_axis)
    rank0 = _build_rank(mesh_device, config, cache, 0, BOUNDARY, is_first=True, is_last=False, **axes)
    rank1 = _build_rank(
        mesh_device,
        config,
        cache,
        BOUNDARY,
        NUM_LAYERS - BOUNDARY,
        is_first=False,
        is_last=True,
        kv_only=kv_only,
        **axes,
    )

    # The plane counts the runner would size the socket with. Asserted here so a mismatch is a
    # readable failure in-process rather than a rendezvous TT_FATAL on two machines.
    assert (
        rank0.outbound_planes == rank1.inbound_planes
    ), f"rank 0 sends {rank0.outbound_planes} planes, rank 1 expects {rank1.inbound_planes}"
    assert rank1.inbound_planes == 1 + BOUNDARY // KimiK3Config.ATTN_RES_BLOCK_SIZE

    slabs = {
        name: attach_kda_states(mesh_device, model, sp_axis=sp_axis, tp_axis=tp_axis)
        for name, model in (("rank0", rank0), ("rank1", rank1))
    }
    # A KV cache per rank: `schedule.kv_slot` is rank-local, so rank 1's MLA layers (15, 19, 23)
    # occupy slots 0..2 of its own cache, not slots 3..5 of a shared one.
    caches = {}
    for name, model in (("rank0", rank0), ("rank1", rank1)):
        caches[name] = (
            allocate_mla_kvpe_cache(
                mesh_device=mesh_device,
                hf_config=config,
                max_seq_len=SEQ_LEN,
                mesh_shape=tuple(mesh_device.shape),
                sp_axis=sp_axis,
                num_layers=model.schedule.num_mla_layers,
                num_users=1,
            )
            if model.schedule.num_mla_layers
            else None
        )

    tokens_tt = prepare_prefill_input_tensor(
        trace.token_ids(SEQ_LEN)[0].tolist(),
        mesh_device,
        tuple(mesh_device.shape)[sp_axis],
        False,
        tuple(mesh_device.shape),
        sp_axis,
    )

    per_layer = {}

    def tap_for(first_layer_idx):
        def tap(local_idx, hidden):
            per_layer[first_layer_idx + local_idx] = _compose(mesh_device, hidden, sp_axis, tp_axis)

        return tap

    try:
        # The handoff, with nothing in between: rank 0's packed [live | sealed] goes straight into
        # rank 1. Over a real pipeline the same tensor crosses a D2D socket, which is a lossless
        # bf16 transfer of a tensor that is already bf16 — so any runner-level difference from this
        # result is a transport bug, not an AttnRes one.
        packed = rank0.forward(tokens_tt, kvpe_cache=caches["rank0"], layer_tap=tap_for(0))
        assert (
            packed.shape[1] == rank0.outbound_planes
        ), f"rank 0 handed off {packed.shape[1]} planes, declared {rank0.outbound_planes}"
        rank1.forward(packed, kvpe_cache=caches["rank1"], layer_tap=tap_for(BOUNDARY))
    finally:
        for states in slabs.values():
            if states is not None:
                states.deallocate()

    # KV first: it is the one oracle a residual-shaped self-consistency cannot fake. Rank 1's slabs
    # are written from reads that exist only if the inherited sealed set arrived.
    kv_bad = []
    for name, model in (("rank0", rank0), ("rank1", rank1)):
        kvpe = caches[name]
        if kvpe is None:
            continue
        # slot -> GLOBAL layer, via the schedule rather than `mla_layer_ids[:num_mla_layers]`.
        # `mla_layer_ids` is the whole MODEL's list, so slicing its head gives 3/7/11 for every
        # rank — right only for a rank starting at layer 0, and silently wrong for any other
        # (it would score rank 1's layer-15 slab against layer 3's golden). Same local/global
        # confusion as #54843.
        slot_to_global = {
            slot: model.schedule.global_index(local)
            for local, slot in enumerate(model.schedule.kv_slot_of_local)
            if slot is not None
        }
        gathered = gather_cache_tp0(kvpe.storage, mesh_device, sp_axis)
        positions = blockcyclic_positions(tuple(mesh_device.shape)[sp_axis], SEQ_LEN, SEQ_LEN)
        for slot, model_layer in sorted(slot_to_global.items()):
            if not trace.has_kv_cache(model_layer):
                continue
            device_rows = unrotate_cache_layer(gathered[slot], positions, SEQ_LEN)
            golden_rows = trace.kv_cache(model_layer, 0, SEQ_LEN)
            pcc_nope, pcc_pe = cache_half_pccs(golden_rows, device_rows, KimiK3Config.KV_LORA_RANK, pe_interleave=False)
            logger.info(
                f"split KV {name} slot {slot} (model layer {model_layer}): lora={pcc_nope:.6f} rope={pcc_pe:.6f}"
            )
            if min(pcc_nope, pcc_pe) < KV_CACHE_PCC:
                kv_bad.append(f"{name} slot {slot} (model layer {model_layer}): lora={pcc_nope:.6f} rope={pcc_pe:.6f}")
    assert not kv_bad, "KV cache diverged: " + "; ".join(kv_bad)

    # Score everything before asserting: the shape of the curve is the diagnosis, and stopping at
    # the first shortfall hides it.
    scores = {}
    for idx in sorted(per_layer):
        want = trace.decoder_output(idx, 0, SEQ_LEN)
        _, message = comp_pcc(want, per_layer[idx], LAYER_PCC)
        scores[idx] = float(str(message).split()[-1])
        marks = []
        if idx % KimiK3Config.ATTN_RES_BLOCK_SIZE == 0:
            marks.append("seal")
        if idx == BOUNDARY:
            marks.append("RANK BOUNDARY")
        suffix = f"  <- {', '.join(marks)}" if marks else ""
        logger.info(f"split layer {idx} vs decoder_output_layer_{idx}: {scores[idx]:.7f}{suffix}")

    worst = min(scores, key=scores.get)
    logger.info(f"split worst layer {worst}: {scores[worst]:.7f} (bar {LAYER_PCC})")
    below = {i: s for i, s in scores.items() if s < LAYER_PCC}
    assert not below, f"layers below {LAYER_PCC}: " + ", ".join(f"{i}:{s:.6f}" for i, s in sorted(below.items()))

    # The shape assertion. An empty inherited set degrades monotonically through the second block
    # instead of recovering, and would clear a floor-only check on the strength of its early layers.
    tail = min(scores[i] for i in range(RECOVERY_FROM, NUM_LAYERS) if i in scores)
    assert tail >= RECOVERY_PCC, (
        f"no recovery by layer {RECOVERY_FROM}+ (min {tail:.6f} < {RECOVERY_PCC}); the second block "
        f"is not reading the first block's sealed snapshot"
    )


# --- Synthetic weights: split against undivided (K3.1) ----------------------------------------------
#
# The split's oracle is the undivided stack on the same weights, cut at the layer-12 seal (on 4x4, the runner's
# boundary between stages 0 and 1; on real weights against the trace that cut is test_transformer_depth.py's
# K3.1 ladder at 4x4). One chunk of the layout (`stage_layout`): 5120 tokens on 8x4, 2560 on 4x4.
# The handoff is a lossless bf16 concat/slice, so everything produced before the cut -- layers 0-11 and their
# caches -- must be bit-identical. After the cut it is not: main's AttnRes takes the read that straddles the
# rank boundary as a closed site of the next block's batch, after the seal, while the undivided walk takes it
# as an open site before the seal. That is the same mixture by a different reduction order; it moves about
# half of that read's elements by 1-3 bf16 ulps, and the difference carries through rank 1. The exact
# boundary read is pending in #65539; until then rank 1 is held to a per-SP-shard PCC bar (see the assertion).
#
# Layers 0-15: the boundary at 12 gives rank 1 one inherited sealed block, and layer 15 is its one
# full-attention layer (slot 0 of rank 1's kvpe and index caches, slot 3 of the undivided ones).
def _worst_shard_pcc(want, got, sp_shards: int) -> float:
    """The lowest PCC over the SP shards' token rows (tokens are contiguous per SP rank: 8 x 640 on 8x4,
    4 x 640 on 4x4), so a fault confined to one rank's tokens shows under the aggregate."""
    shards = zip(want.float().chunk(sp_shards), got.float().chunk(sp_shards))
    return min(float(str(comp_pcc(w, g)[1]).split()[-1]) for w, g in shards)


# Bar for everything rank 1 produces (layers 12-15, the layer-15 caches, the final output). Measured on 8x4
# (bh-glx-120-b08u02, 2026-11-16): worst shard 0.99949 (kvpe cache of layer 15), layers 0.99956-0.99967.
# Re-measured on 4x4 with SP on mesh axis 1, before the stage moved SP to axis 0 (2560-token chunk, 4 shards of 640;
# top tray half of a Blackhole Galaxy, 2026-11-18):
# worst shard 0.99950 (kvpe cache of layer 15), layers 0.99957-0.99968, index cache 0.99971, output 0.99981;
# the same margin as 8x4, so one bar serves both. The test is deterministic, so the bar's margin is for numerics moving, not noise: 0.998 admits ~4x the measured
# 1 - PCC. A rank that lost the inherited sealed set is expected, not measured on these weights, to land far
# lower.
POST_CUT_SHARD_PCC = 0.998


SYNTHETIC_LAYERS = 16


def _run_window(mesh_device, state_dict, ids):
    """The undivided stack, then the two ranks, over one chunk of `ids`: per-GLOBAL-layer outputs, final output,
    caches by global layer."""
    seq = len(ids)

    def run(ranks):
        per_layer, kv, hidden = {}, {}, None
        for first, num, is_first, is_last in ranks:
            stack, caches = build_stack(
                mesh_device,
                window(state_dict, first, num),
                first,
                num,
                is_first_rank=is_first,
                is_last_rank=is_last,
            )
            if not is_first:
                assert hidden.shape[1] == stack.inbound_planes == 1 + first // KimiK3Config.ATTN_RES_BLOCK_SIZE
            try:
                inputs = upload_tokens(mesh_device, ids) if is_first else hidden
                hidden = stack.forward(
                    inputs,
                    kvpe_cache=caches.kvpe,
                    index_kv_cache=caches.index,
                    actual_start=0,
                    actual_end=seq,
                    layer_tap=lambda idx, h: per_layer.__setitem__(first + idx, compose(mesh_device, h, seq)),
                )
                ttnn.deallocate(inputs)
                slots = {
                    slot: stack.schedule.global_index(local)
                    for local, slot in enumerate(stack.schedule.kv_slot_of_local)
                    if slot is not None
                }
                for name, cache in (("kvpe", caches.kvpe), ("index", caches.index)):
                    if cache is not None:
                        natural = cache_rows(mesh_device, cache, seq, seq)
                        kv.update({(name, layer): natural[slot] for slot, layer in slots.items()})
            finally:
                release(stack, caches)
        output = compose(mesh_device, hidden, seq)
        ttnn.deallocate(hidden)
        return per_layer, output, kv

    whole = run([(0, SYNTHETIC_LAYERS, True, True)])
    split = run([(0, BOUNDARY, True, False), (BOUNDARY, SYNTHETIC_LAYERS - BOUNDARY, False, True)])
    return whole, split


# This test builds three stacks in one process (undivided, then the two ranks), and a released stack does not
# return all its L1_SMALL: about 3.7 KB/bank once, then +128 B/bank per further stack (3776 / 3904 / 4032 B
# after each release at 8192 B), so K3.1's L1_SMALL_SIZE before the MoE block (2048 B) ran out building the
# split's first stack. The fix is PR #65843 (TT_CCL keeps the sparse-MLA overlap semaphores for the mesh's lifetime); this
# test-local size goes away once it lands. The runner's constant stays.
SPLIT_L1_SMALL_SIZE = 8192


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    placements(l1_small_size=SPLIT_L1_SMALL_SIZE),
    indirect=["mesh_device", "device_params"],
)
def test_synthetic_split_matches_undivided(mesh_device, device_params):
    layout = stage_layout(mesh_device)
    seq, sp_shards = layout.chunk, mesh_device.shape[layout.sp_axis]
    state_dict = synthetic_state_dict(0, SYNTHETIC_LAYERS)
    (whole_layers, whole_out, whole_kv), (split_layers, split_out, split_kv) = _run_window(
        mesh_device, state_dict, token_ids(seq)
    )

    failures = []
    post_cut = {}

    def check(what, layer, want, got):
        if layer < BOUNDARY:
            if not torch.equal(want, got):
                failures.append(
                    f"{what} differs before the cut (worst SP-shard pcc {_worst_shard_pcc(want, got, sp_shards):.6f})"
                )
            return
        # Rank 1 is not bit-exact on main: its first AttnRes read takes the boundary site as a closed site
        # (a different reduction order than the undivided walk's open-site read, 1-3 bf16 ulps on about half
        # its elements). The exact boundary read is pending in #65539; until then a per-SP-shard PCC bar.
        pcc = 1.0 if torch.equal(want, got) else _worst_shard_pcc(want, got, sp_shards)
        post_cut[what] = pcc
        if pcc < POST_CUT_SHARD_PCC:
            failures.append(f"{what}: worst SP-shard pcc {pcc:.6f} < {POST_CUT_SHARD_PCC}")

    for idx in range(SYNTHETIC_LAYERS):
        assert torch.isfinite(split_layers[idx]).all(), f"layer {idx}: non-finite split output"
        check(f"layer {idx}", idx, whole_layers[idx], split_layers[idx])
    check("final output", SYNTHETIC_LAYERS - 1, whole_out, split_out)

    assert set(split_kv) == set(whole_kv), f"split wrote {sorted(split_kv)}, undivided {sorted(whole_kv)}"
    for (name, layer), want in sorted(whole_kv.items()):
        assert want[:seq].abs().amax(dim=-1).gt(0).all(), f"{name} cache of layer {layer}: a row is unwritten"
        check(f"{name} cache of layer {layer}", layer, want, split_kv[(name, layer)])
    for what, pcc in post_cut.items():
        logger.info(f"  after the cut, {what}: worst SP-shard pcc {pcc:.7f} (bar {POST_CUT_SHARD_PCC})")
    logger.info(f"  split vs undivided: {len(failures)} failures")
    assert not failures, "split diverged from undivided: " + "; ".join(failures)
