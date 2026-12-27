# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shared Blaze block on Flash's 4x4 stage."""
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import load_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.operation_cost import operation_costs
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import check_block, routed_cache, stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import (
    check_placement,
    check_routed_traffic,
    stored_routed,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import STAGE_LENGTHS
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE, moe_forward_kwargs
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


@pytest.fixture
def flash_moe(mesh_device, request, layer_reference):
    layer = request.param
    ref = layer_reference(layer)
    try:
        op = FlashMoE(mesh_device, layer, ref.w[layer], cache_path=routed_cache(mesh_device, ref.ckpt))
        yield ref, op
    finally:
        release_blocks(mesh_device)


@stage_mesh
@pytest.mark.parametrize("flash_moe", [5], indirect=True)
def test_flash_moe_placement_plan(mesh_device, device_params, flash_moe):
    """Check real remapped plans against the Flash roofline. The shared test covers model packing and dtypes."""
    ref, first = flash_moe
    assert first.dims.top_k == ref.top_k
    gate = ref.w[5]["gate.weight"]
    second = FlashMoE(mesh_device, 5, {**ref.w[5], "gate.weight": gate.flip(0)})
    assert not torch.equal(first.checkpoint_ids, second.checkpoint_ids)
    assert torch.equal(*(op.checkpoint_ids[op.host_sd["router_to_expert"]] for op in (first, second)))
    for width in (1, 4):
        block = first._block(CHUNK * width, width)
        assert block is second._block(CHUNK * width, width)
        assert block.row_blocks == width
        layout = first._routed_layout(block)
        check_routed_traffic(layout)
        assert (layout["row_tiles_per_sub_block"], layout["down_h_buffers"]) == (4, 4)
        assert (
            layout["down_ksplit"] == 8 and layout["down_k_tiles"] == 28 and layout["down_columns_per_core"] == [8] * 48
        )
        # Physical cores differ across tray halves. Every K stripe feeds six teams with 24 disjoint writers.
        starts = layout["down_k_first"]
        assert sorted(zip(starts, layout["down_first_columns"], strict=True)) == [
            (k, c) for k in range(0, 224, 28) for c in range(0, 48, 8)
        ]
        writers = [c for k, c in zip(starts, layout["down_out_first"], strict=True) if k < 112]
        assert sorted(writers) == list(range(0, 48, 2))

    plan = first._block(CHUNK).head_fit.planned[0]
    engine = plan.layout
    assert (engine.engine_columns, engine.engine_rows, engine.row_tiles_per_core, engine.k_step_tiles) == (
        11,
        10,
        2,
        11,
    )
    head = next(c for c in operation_costs(1.35) if c["region"] == "head")
    assert head["input_bytes"] == 640 * (5632 + 1408) * 2
    for phase, count in head["peak_tile_products"].items():
        assert count == plan.parts[phase + "_tile_products"]
    assert head["weight_bytes"] == plan.parts["engine_weight_bytes"] + (5632 // 4) * 512 * 2


@pytest.fixture(scope="module")
def moe_prefix():
    """Reuse the perf fixtures, or retain just the two host inputs per reference layer."""
    checkpoint = Path(os.environ["M5_CHECKPOINT"])
    probe = {}

    def collect(name, tensor):
        if name.endswith((".shortcut", ".ffn_norm")):
            probe[name] = tensor.bfloat16()

    def inputs(layer):
        file = f"0-L{layer}.safetensors"
        if (folder := os.getenv("M5_BLOCK_INPUTS")) and (Path(folder) / file).is_file():
            record, _ = load_inputs(Path(folder), checkpoint, layer)
            return record["shortcut"][:8].bfloat16(), record["ffn_norm"][:8].bfloat16()
        if folder := os.getenv("M5_GOLDEN"):
            record = load_file(Path(folder) / file)
            if "shortcut" in record and "ffn_norm" in record:
                return record["shortcut"][:8].bfloat16(), record["ffn_norm"][:8].bfloat16()

        if f"L{layer}.shortcut" not in probe:
            source = NemoChonkReference(checkpoint, layers=list(range(layer + 1)))
            try:
                tokens = [1, 1723, 123, 451, 897, 612, 1111, 7]
                source.forward_chunk(tokens, 0, source.new_state(CHUNK), rec=collect)
            finally:
                source.ckpt.close()
        return probe[f"L{layer}.shortcut"], probe[f"L{layer}.ffn_norm"]

    return inputs


def _mesh_io(mesh):
    shape = tuple(mesh.shape)

    def upload(x):
        return chunk_to_device(mesh, x[None, None], (2, 3))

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
@pytest.mark.parametrize("flash_moe", [5], indirect=True)
def test_flash_moe_forward(mesh_device, device_params, moe_prefix, flash_moe):
    ref, op = flash_moe
    mesh = mesh_device
    layer = 5
    shortcut, shared = moe_prefix(layer)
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
    check_block("combined", joint, routed + sh)
    check_block("shared", only_shared, sh)
    # The same reference graph with the exact TT storage conversion isolates
    # routing, dispatch, combine and tail error from the checkpoint conversion.
    packed = stored_routed(ref, layer, sc, routes, cache=op.cache)
    print("Flash MoE routed storage loss", ((packed - routed).norm() / routed.norm()).item())
    print("Flash MoE routed native loss", ((only_routed - routed).norm() / routed.norm()).item())
    check_block("routed vs stored weights", only_routed, packed)
    assert (routes.gather(1, ids) > 0).all()
    torch.testing.assert_close(picks, routes.gather(1, ids), atol=0.003, rtol=0.005)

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
    check_block("packed versus single", packed, expected)

    # Identical lanes at the same depth exercise both directions of the TP
    # ring. Changing the shared expert reduction order by token row used to
    # perturb lanes 1 and 3 even when the router selected identical experts.
    repeated = [PrefillChunk(i, 0, live) for i in range(4)]
    batch = [ttnn.concat([t] * 4, dim=2) for t in (x, y, zero)]
    for a, b, want in ((0, 1, joint), (2, 1, only_shared), (0, 2, only_routed)):
        rows = read(op(batch[a], batch[b], chunks=repeated)).reshape(4, 4, 640, -1)
        torch.testing.assert_close(rows[0, :, :live], want.expand(4, -1, -1), rtol=0, atol=0)


@stage_mesh
@pytest.mark.parametrize("flash_moe", [5], indirect=True)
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

    # F4 reads the shared activation separately for each row block.
    # Exercise F1 address updates and all four K shards on four calls.
    expected = observe(shortcut[order], shared[order], 4)[torch.argsort(order)]
    assert expected.abs().amax() > 0
    for start in range(0, 4 * CHUNK, CHUNK):
        span = slice(start, start + CHUNK)
        torch.testing.assert_close(observe(shortcut[span], shared[span], 1), expected[span], rtol=0, atol=0)


@stage_mesh(trace_region_size=128 << 20)
@pytest.mark.parametrize("flash_moe", [3], indirect=True)
@pytest.mark.parametrize("lengths", [STAGE_LENGTHS, (CHUNK,) * 16], ids=["mixed", "full"])
def test_flash_moe_partial_after_full_trace(mesh_device, device_params, moe_prefix, flash_moe, lengths):
    """Compare the mixed worker sequence and an all-full control before returning to a partial call."""
    mesh = mesh_device
    ref, op = flash_moe
    upload, read = _mesh_io(mesh)
    shortcut, shared = moe_prefix(3)
    x, y = (upload(t.repeat(CHUNK // len(t), 1)) for t in (shortcut, shared))
    record = _metadata_msg(mesh, (0, 0, CHUNK))
    full = PrefillChunk(0, 0, CHUNK)
    assert not moe_forward_kwargs([full], record)
    assert ref.top_k == 10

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
