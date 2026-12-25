# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shared Blaze block on Flash's 4x4 stage."""
import os
from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import flat_weights_module
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.operation_cost import operation_costs
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import (
    check_placement,
    check_routed_traffic,
    stored_routed,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import BOUNDARY_LENGTHS
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE, moe_forward_kwargs
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


@pytest.fixture
def flash_moe(mesh_device, request):
    layer, routed_bf8 = request.param
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[layer]
    )
    try:
        yield ref, FlashMoE(mesh_device, layer, ref.w[layer], routed_bf8=routed_bf8)
    finally:
        release_blocks(mesh_device)
        ref.ckpt.close()


@stage_mesh
@pytest.mark.parametrize("flash_moe", [(5, False), (5, True)], indirect=True, ids=["bf4", "bf8"])
@pytest.mark.parametrize("chunks", [1, 4])
def test_flash_moe_plan(mesh_device, device_params, flash_moe, chunks):
    ref, op = flash_moe
    b = op._block(2560 * chunks, chunks)
    layout = op._routed_layout(b)
    print("Flash MoE", chunks, b.splits, b.row_blocks, layout["down_core_count"])
    assert layout["nongated"] and op.dims.top_k == ref.top_k
    assert b.resources.config.forward_chunks == chunks
    plan = b.head_fit.planned[0]
    print(
        "Flash MoE head",
        chunks,
        plan.layout,
        plan.predicted_us,
        plan.parts,
        b.dtypes.shared_weights,
        b.dtypes.shared_fidelity,
    )
    assert b.dtypes.shared_weights == ttnn.bfloat8_b and b.dtypes.shared_fidelity == ttnn.MathFidelity.HiFi2
    assert b.dtypes.routed_weights == (ttnn.bfloat8_b if op.options.routed_bf8 else ttnn.bfloat4_b)
    assert plan.parts["engine_weight_bytes"] == (176 * (2 * 56 + 12)) * 1088
    # HeadCost counts one block. The packed head loops over four blocks
    # while dispatch and the two routed matrices still run once.
    assert b.splits == 1 and b.row_blocks == chunks
    assert plan.layout.row_chunks == plan.parts["engine_weight_reads"] == 1
    # Only F1 borrows the gathered H buffer for one step per sender.
    assert plan.parts["shared_input_step_bytes"] == (2 * 11 * 2048 if chunks == 1 else 0)
    # HeadCost uses its own fitted DRAM rate for layout selection. This
    # catches charging an additional gate matrix to this nongated model.
    assert plan.parts["w"] == round(plan.parts["engine_weight_bytes"] * plan.parts["engine_weight_reads"] / 244500)
    if chunks == 1:
        assert (
            plan.layout.engine_columns,
            plan.layout.engine_rows,
            plan.layout.row_tiles_per_core,
            plan.layout.k_step_tiles,
        ) == (11, 10, 2, 11)
        costs = operation_costs(1.35, moe_shared_reuse=bool(plan.parts["shared_input_step_bytes"]))
        head = next(c for c in costs if c["region"] == "head")
        assert head["input_bytes"] == 640 * (5632 + 1408) * 2
        for phase, count in head["peak_tile_products"].items():
            assert count == plan.parts[phase + "_tile_products"]
        assert head["weight_bytes"] == plan.parts["engine_weight_bytes"] + (5632 // 4) * 512 * 2
    split = not op.options.routed_bf8
    assert layout["down_ksplit"] == (8 if split else 1)
    if split:
        check_routed_traffic(layout)
        assert (layout["row_tiles_per_sub_block"], layout["down_h_buffers"]) == (4, 4)
        assert layout["down_k_tiles"] == 28 and layout["down_columns_per_core"] == [8] * 48
        # Physical placement differs across tray halves. Every K stripe
        # feeds all six teams, with exactly 24 disjoint two-column writers.
        starts = layout["down_k_first"]
        assert sorted(zip(starts, layout["down_first_columns"], strict=True)) == [
            (k, c) for k in range(0, 224, 28) for c in range(0, 48, 8)
        ]
        assert sorted(c for k, c in zip(starts, layout["down_out_first"], strict=True) if k < 112) == list(
            range(0, 48, 2)
        )


@stage_mesh
@pytest.mark.parametrize("flash_moe", [(5, False)], indirect=True)
@pytest.mark.parametrize("width", [1, 4])
def test_flash_moe_live_arena(mesh_device, device_params, flash_moe, width):
    """A layer's first use of a new correction count can follow dispatch in the live arena."""
    _, op = flash_moe
    fw = flat_weights_module()
    op.options = replace(op.options, up_residual_experts=8)
    block = op._block(width * CHUNK, width)
    assert block.expert_kw["layout"].up_residual_experts == 8
    arena = ttnn.allocate_tensor_on_device(block.arena_spec, mesh_device)

    def usage():
        return tuple(
            ttnn.get_memory_view(mesh_device, kind).total_bytes_allocated_per_bank
            for kind in (ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL, ttnn.BufferType.DRAM)
        )

    try:
        before = usage()
        for k in (12, 4, 1, 32, 8, 12):
            layout = fw.flat_layout(block.expert_kw["layout"], up_residual_experts=k)
            spec = fw.moe_block_utils.moe_block_arena_spec(
                block.resources,
                dtypes=block.dtypes,
                accumulators=block.accumulators,
                **{**block.expert_kw, "layout": layout},
            )
            assert spec.memory_config.shard_spec.shape == block.arena_spec.memory_config.shard_spec.shape
            assert usage() == before
    finally:
        ttnn.deallocate(arena)


@stage_mesh
@pytest.mark.parametrize("flash_moe", [(5, False)], indirect=True)
def test_flash_moe_pin_two_plan(mesh_device, device_params, flash_moe, expect_error):
    """Separate the program cache choices without changing the bank layout."""
    ref, single = flash_moe
    paired = FlashMoE(mesh_device, 5, ref.w[5], pin_two_experts=True)
    a, b = single._block(CHUNK), paired._block(CHUNK)
    assert a is not b and a is single._block(CHUNK) and b is paired._block(CHUNK)
    base, candidate = single._routed_layout(a), paired._routed_layout(b)
    assert not base["pin_two_experts"] and candidate["pin_two_experts"]
    check_routed_traffic(candidate)
    assert single._routed_key(base) == paired._routed_key(candidate)
    assert torch.equal(single.checkpoint_ids, paired.checkpoint_ids)
    with expect_error(ValueError, "requires the Flash BFP4_B"):
        FlashMoE(mesh_device, 5, ref.w[5], routed_bf8=True, pin_two_experts=True)._block(CHUNK)


@stage_mesh
@pytest.mark.parametrize("flash_moe", [(5, False)], indirect=True)
def test_flash_moe_placement_plan(mesh_device, device_params, flash_moe):
    """Reserve a permutation tile only in the remapping plan and share that plan between layers."""
    ref, original = flash_moe
    gate = ref.w[5]["gate.weight"]
    first = FlashMoE(mesh_device, 5, ref.w[5], balance_experts=True)
    second = FlashMoE(mesh_device, 5, {**ref.w[5], "gate.weight": gate.flip(0)}, balance_experts=True)
    assert not torch.equal(first.checkpoint_ids, second.checkpoint_ids)
    base, trial = original._block(CHUNK), first._block(CHUNK)
    assert base is not trial
    assert original._block(CHUNK) is base and second._block(CHUNK) is trial
    for layer in (first, second):
        assert torch.equal(layer.checkpoint_ids[layer.host_sd["router_to_expert"]], original.checkpoint_ids)
        assert layer._routed_key(layer._routed_layout(trial)) == original._routed_key(original._routed_layout(base))


def _check(name, actual, expected):
    assert actual.isfinite().all()
    pcc = torch.corrcoef(torch.stack([actual.flatten(), expected.flatten()]))[0, 1].item()
    error = ((actual - expected).norm() / expected.norm()).item()
    print(f"Flash MoE {name} PCC={pcc:.7f} NRMSE={error:.7f}")
    assert pcc >= 0.99 and error <= 0.10


def _prefix_inputs(layer):
    tokens = [1, 1723, 123, 451, 897, 612, 1111, 7]
    probe = {}

    def collect(name, tensor):
        if name in (f"L{layer}.shortcut", f"L{layer}.ffn_norm"):
            probe[name] = tensor.bfloat16()

    # The two normalized inputs are produced on CPU to isolate the device MoE.
    source = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=list(range(layer + 1))
    )
    try:
        source.forward_chunk(tokens, 0, source.new_state(CHUNK), rec=collect)
    finally:
        source.ckpt.close()
    return probe[f"L{layer}.shortcut"], probe[f"L{layer}.ffn_norm"]


def _mesh_io(mesh):
    shape = tuple(mesh.shape)

    def upload(x):
        return ttnn.from_torch(
            x[None, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(2, 3)),
        )

    def read(t, *, live=None):
        host = (
            ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=shape, dims=(2, 3)))
            .reshape(-1, 5632)
            .float()
        )
        host = host[:live]
        assert host.isfinite().all()
        return host

    return upload, read


@stage_mesh
@pytest.mark.parametrize("flash_moe", [(5, False), (5, True)], indirect=True, ids=["bf4", "bf8"])
def test_flash_moe_forward(mesh_device, device_params, flash_moe):
    ref, op = flash_moe
    mesh = mesh_device
    layer = 5
    shortcut, shared = _prefix_inputs(layer)
    live = len(shortcut)
    upload, read = _mesh_io(mesh)

    def run(key, *args):
        return ref.component(layer, key)(None, *args)

    sc = shortcut.float()
    routes = run("router", sc)
    routed = run("latent_up", run("experts", run("latent_down", sc), routes))
    sh = run("shared_mlp", shared.float())
    x = upload(shortcut.repeat(2560 // live, 1))
    y = upload(shared.repeat(2560 // live, 1))
    zero = upload(torch.zeros(2560, 5632, dtype=torch.bfloat16))
    joint = read(op(x, y, actual_isl=live))[:live]
    head = op._block(2560).last_head
    words = ttnn.to_torch(ttnn.get_device_tensors(head.routing_rows)[0]).reshape(-1, 20)[:live].to(torch.int32)
    block_ids = words[:, :10].long() & 65535
    ids = op.checkpoint_ids[block_ids]
    picks = words[:, 10:].to(torch.int16).view(torch.bfloat16).float()
    print("Flash overlap", (routes.gather(1, ids) > 0).float().mean().item())
    # A dominant shared expert can hide a broken dispatch, so test both branches alone.
    only_routed = read(op(x, zero, actual_isl=live))[:live]
    only_shared = read(op(zero, y, actual_isl=live))[:live]
    _check("combined", joint, routed + sh)
    _check("shared", only_shared, sh)
    if op.options.routed_bf8:
        _check("routed vs checkpoint", only_routed, routed)
    else:
        # The same reference graph with the exact TT storage conversion isolates
        # routing, dispatch, combine and tail error from the checkpoint conversion.
        packed = stored_routed(ref, layer, sc, routes)
        print("Flash MoE routed storage loss", ((packed - routed).norm() / routed.norm()).item())
        print("Flash MoE routed native loss", ((only_routed - routed).norm() / routed.norm()).item())
        _check("routed vs stored weights", only_routed, packed)
    assert (routes.gather(1, ids) > 0).all()
    torch.testing.assert_close(picks, routes.gather(1, ids), atol=0.003, rtol=0.005)

    if not op.options.routed_bf8:
        # A single token repeated on every owner forces one route per selected expert per row.
        # Cross the planner's source-split threshold with no padding in the active prefix.
        hot_x = upload(shortcut[:1].repeat(2560, 1))
        hot_y = upload(shared[:1].repeat(2560, 1))
        for count in (1023, 1024, 1025, 2560):
            actual = read(op(hot_x, hot_y, actual_isl=count))[:count]
            picks = check_placement(op._block(2560).last_head, live=count)
            assert torch.equal(picks, block_ids[:1].expand(count, -1))
            torch.testing.assert_close(actual, joint[:1].expand(count, -1), rtol=0, atol=0)
        ttnn.deallocate(hot_x)
        ttnn.deallocate(hot_y)

    # Rotate four partial chunks to distinct SP rows. The final one starts in the last tile of the slab.
    starts = [0, 672, 1536, 2528]
    chunks = [PrefillChunk(i, s, s + live) for i, s in enumerate(starts)]
    order = pack_forward_tokens([list(range(i * 2560, (i + 1) * 2560)) for i in range(4)], starts, 4)
    order = torch.tensor(order)
    selected = torch.argsort(order).reshape(4, -1)[:, :live].flatten()

    def pack(t):
        rows = torch.cat([t.roll(i, 0).repeat(2560 // live, 1) for i in range(4)])
        return upload(rows[order])

    packed = read(op(pack(shortcut), pack(shared), chunks=chunks))[selected]
    expected = torch.cat([joint.roll(i, 0) for i in range(4)])
    _check("packed versus single", packed, expected)

    # Identical lanes at the same depth exercise both directions of the TP
    # ring. Changing the shared expert reduction order by token row used to
    # perturb lanes 1 and 3 even when the router selected identical experts.
    repeated = [PrefillChunk(i, 0, live) for i in range(4)]
    batch = [ttnn.concat([t] * 4, dim=2) for t in (x, y, zero)]
    for a, b, want in ((0, 1, joint), (2, 1, only_shared), (0, 2, only_routed)):
        rows = read(op(batch[a], batch[b], chunks=repeated)).reshape(4, 4, 640, -1)
        torch.testing.assert_close(rows[0, :, :live], want.expand(4, -1, -1), rtol=0, atol=0)


@stage_mesh
@pytest.mark.parametrize("flash_moe", [(5, False)], indirect=True, ids=["bf4"])
def test_shared_input_steps_match_uncached_head(mesh_device, device_params, flash_moe):
    """Compare the shared expert before the tail, with distinct rows on every sender."""
    _, op = flash_moe
    upload, read = _mesh_io(mesh_device)
    generator = torch.Generator().manual_seed(114)
    shortcut, shared = [torch.randn((4 * CHUNK, 5632), generator=generator, dtype=torch.bfloat16) for _ in range(2)]
    chunks = [PrefillChunk(i, 0, CHUNK) for i in range(4)]
    order = torch.tensor(pack_forward_tokens([list(range(i * CHUNK, (i + 1) * CHUNK)) for i in range(4)], [0] * 4, 4))

    def observe(x, y, width):
        block = op._block(width * CHUNK, width)
        assert bool(block.head_fit.planned[0].parts["shared_input_step_bytes"]) == (width == 1)
        op(upload(x), upload(y), **({"chunks": chunks} if width == 4 else {}))
        return read(block.last_head.shared_expert_output)

    # F4 uses two row chunks and reads the shared activation separately for both
    # passes. Exercise F1 address updates and all four K shards on four calls.
    expected = observe(shortcut[order], shared[order], 4)[torch.argsort(order)]
    assert expected.abs().amax() > 0
    for start in range(0, 4 * CHUNK, CHUNK):
        span = slice(start, start + CHUNK)
        torch.testing.assert_close(observe(shortcut[span], shared[span], 1), expected[span], rtol=0, atol=0)


@stage_mesh(trace_region_size=128 << 20)
@pytest.mark.parametrize("flash_moe", [(5, False), (41, False)], indirect=True, ids=["L5-bf4", "L41-bf4"])
def test_two_input_head_matches_separate_gather(mesh_device, device_params, flash_moe, monkeypatch):
    """Keep each shortcut's routes while gathering distinct shared activations on the same links."""
    _, op = flash_moe
    upload, read = _mesh_io(mesh_device)
    block = op._block(CHUNK)
    generator = torch.Generator().manual_seed(57)
    x, y, replacement = [
        upload(torch.randn((CHUNK, 5632), generator=generator, dtype=torch.bfloat16)) for _ in range(3)
    ]

    def snapshot(output, live):
        head = block.last_head
        check_placement(head, live=live)
        rows = torch.cat([ttnn.to_torch(t).reshape(-1, 20) for t in ttnn.get_device_tensors(head.routing_rows)])
        # Include the BF16 routing weights. The table's port assignments may differ.
        routes = rows[:live].long() & 0xFFFF
        return routes, read(head.shared_expert_output, live=live), read(output, live=live)

    def run(gather, source, live):
        monkeypatch.setattr(block, "gather_shared_input", gather)
        kwargs = {} if live == CHUNK else {"chunks": [PrefillChunk(3, 0, live)]}
        return snapshot(op(x, source, **kwargs), live)

    def exact(actual, expected):
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    for live in (1, 641, CHUNK - 1, CHUNK):
        expected = run(False, y, live)
        exact(run(True, y, live), expected)

    changed = run(False, replacement, CHUNK)
    assert torch.equal(expected[0], changed[0])
    assert not torch.equal(expected[1], changed[1])
    assert not torch.equal(expected[2], changed[2])
    monkeypatch.setattr(block, "gather_shared_input", True)
    with TracedStep(mesh_device, lambda: op(x, y)) as trace:
        trace.capture()
        trace.replay()
        exact(snapshot(trace.output, CHUNK), expected)
        ttnn.copy(replacement, y)
        trace.replay()
        exact(snapshot(trace.output, CHUNK), changed)


@stage_mesh(trace_region_size=128 << 20)
@pytest.mark.parametrize("flash_moe", [(3, False)], indirect=True, ids=["L3-bf4"])
@pytest.mark.parametrize("lengths", [BOUNDARY_LENGTHS, (CHUNK,) * 16], ids=["mixed", "full"])
def test_flash_moe_partial_after_full_trace(mesh_device, device_params, flash_moe, lengths):
    """Compare the mixed worker sequence and an all-full control before returning to a partial call."""
    mesh = mesh_device
    ref, op = flash_moe
    upload, read = _mesh_io(mesh)
    shortcut, shared = _prefix_inputs(3)
    x, y = (upload(t.repeat(CHUNK // len(t), 1)) for t in (shortcut, shared))
    record = _metadata_msg(mesh, (0, 0, CHUNK))
    full = PrefillChunk(0, 0, CHUNK)
    assert not moe_forward_kwargs([full], record)
    assert not op.options.routed_bf8 and ref.top_k == 10

    def stage(chunk):
        ttnn.copy(_metadata_msg(mesh, forward_metadata_words([chunk], 1)), record)

    # Warm the padded head before capture, including the fallback's own
    # metadata page. The full trace does not use a padding record.
    op(x, y, chunks=[PrefillChunk(0, 0, CHUNK - 1)])
    with TracedStep(mesh, lambda: op(x, y)) as trace:
        trace.capture()
        captured_head = op._block(CHUNK).last_head
        for slot, n in enumerate(lengths):
            chunk = PrefillChunk(slot, 0, min(n, CHUNK))
            stage(chunk)
            if n < CHUNK:
                op(x, y, **moe_forward_kwargs([chunk], record))
            else:
                trace.replay(sync=False)

        # Queue the continuation before any readback. Exercise token, tile,
        # TP (160), SP (640) and chunk boundaries with the same DRAM page.
        first = None
        for slot, count in ((12, 1), (4, 32), (7, 160), (1, 161), (10, 640), (0, 641), (15, 2559), (12, 1)):
            partial = PrefillChunk(slot, CHUNK, CHUNK + count)
            stage(partial)
            kwargs = moe_forward_kwargs([partial], record)
            assert kwargs["forward_metadata"] is record
            print(f"Flash MoE handoff L3 slot={slot} live={count}", flush=True)
            actual = read(op(x, y, **kwargs), live=count)
            picks = check_placement(op._block(CHUNK).last_head, live=count)
            # The fallback creates its own CPU-packed metadata. Both paths
            # must select the same routes and produce the same live rows.
            expected = read(op(x, y, chunks=[partial]), live=count)
            fallback = check_placement(op._block(CHUNK).last_head, live=count)
            torch.testing.assert_close(picks, fallback, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if slot == 12:
                if first is None:
                    first = actual.clone()
                else:
                    torch.testing.assert_close(actual, first, rtol=0, atol=0)
        original = read(trace.output).clone()
        stage(full)
        trace.replay()
        torch.testing.assert_close(read(trace.output), original, rtol=0, atol=0)
        check_placement(captured_head)
