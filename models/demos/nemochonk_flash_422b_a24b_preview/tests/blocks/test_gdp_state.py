# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single-owner KDA slabs under scalar addressing and device record replay."""

import os
from pathlib import Path

import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.common.prefill.prefill_chunk import INVALID_SLOT
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.gdp_block import STEPS, FlashGDP
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage


@stage_mesh(trace_region_size=16 << 20)
def test_gdp_dynamic_state(mesh_device, device_params):
    mesh = mesh_device
    cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
    stage = FlashStage.build(cfg, 0, forward_chunks=1, users=3)
    state = StageState.allocate(mesh, stage)
    op = state.gdp
    generator = torch.Generator().manual_seed(590)
    true = torch.randn(4, 4, 384, 64, generator=generator)
    taps = torch.randn(4, 4, 33, 192, generator=generator, dtype=torch.bfloat16)

    def put(x, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(
            x.contiguous(),
            device=mesh,
            layout=layout,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(0, 1)),
        )

    def device_state(c, h):
        return ttnn.reshape(put(c), (1, 3, 128, 64)), ttnn.reshape(put(h, ttnn.ROW_MAJOR_LAYOUT), (1, 33, 192))

    carry, conv = device_state(true, taps)
    guard = device_state(-true, -taps)

    def get(x):
        return torch.stack([ttnn.to_torch(t).contiguous() for t in ttnn.get_device_tensors(x)])

    def check(data, reset=False, expected=(taps, true)):
        for y, want in zip(data, expected, strict=True):
            actual = get(y)
            target = torch.zeros_like(want) if reset else want
            torch.testing.assert_close(actual.reshape_as(target), target, rtol=0, atol=0)

    def snapshot(layer, slot):
        return [get(x).view(torch.uint8) for x in op.read(layer, slot, 2560)]

    op.publish_taps(0, 0, carry, conv)
    check(op.read(0, 0, 2560), False)
    expected = snapshot(0, 0)
    for layer in (0, 19):
        op.publish_taps(layer, 1, carry, conv)
        check(op.read(layer, 1, 2560), False)
        check(op.read(layer, 1, 0), True)
        assert all(torch.equal(a, b) for a, b in zip(snapshot(layer, 1), expected, strict=True))

    metadata = _metadata_msg(mesh, (1, 0, 2560))

    def call():
        value = op.read_for_relay(19, 0, 0, 2560, metadata)
        op.publish_taps(19, 0, carry, conv, metadata)
        return value

    check(call()[:2], True)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    initial = call()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    try:
        for slot, start in ((1, 2560), (2, 0), (2, 2560), (1, 0), (1, 2560)):
            ttnn.copy(_metadata_msg(mesh, (slot, start, start + 2560)), metadata)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            check(initial[:2], start == 0)
            for bound, want in zip(
                initial[2:], (start, start + 2560, start * STEPS, (start + 2560) * STEPS), strict=True
            ):
                assert (get(bound).long() == want).all()
            assert all(torch.equal(a, b) for a, b in zip(snapshot(19, slot), expected, strict=True))
        # The opposite sign detects both an accidental clear and a publish by an empty F4 lane.
        for slot in range(3):
            op.publish_taps(19, slot, *guard)
        ttnn.copy(_metadata_msg(mesh, (INVALID_SLOT, 0, 0)), metadata)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        check(initial[:2], True)
        for bound, want in zip(initial[2:], (0, CHUNK, 0, CHUNK * STEPS), strict=True):
            assert (get(bound).long() == want).all()
        for slot in range(3):
            check(op.read(19, slot, CHUNK), expected=(-taps, -true))
        assert all(torch.equal(a, b) for a, b in zip(snapshot(0, 0), expected, strict=True))
    finally:
        ttnn.release_trace(mesh, tid)


@stage_mesh(trace_region_size=128 << 20)
def test_gdp_relay_trace(mesh_device, device_params, request):
    """A single capture follows alternating slots, a split rank, new prompts and short continuations."""
    mesh = mesh_device
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[0]
    )
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage.build(ref.cfg, 0, forward_chunks=1, users=2)
    state = StageState.allocate(mesh, stage)
    block = FlashGDP(mesh, ref.w[0], stage.layout, eps=ref.eps)
    generator = torch.Generator().manual_seed(438)
    chunks = (
        (0, 0, 1600),
        (1, 0, CHUNK),
        (0, 1600, CHUNK),
        (1, CHUNK, 1),
        (0, 4160, 2),
        (1, 0, CHUNK),
        (0, 0, CHUNK),
        (1, CHUNK, CHUNK),
    )

    def live(y, start, length):
        order = rotate_chunk_tokens(list(range(CHUNK)), start, 4)
        out = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
        return out.reshape(CHUNK, -1)[torch.tensor(order).argsort()[:length]].clone()

    def snapshot(slot):
        return tuple(
            torch.stack([ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(x)])
            for x in state.gdp.read(0, slot, CHUNK)
        )

    cases = []
    active = set()
    # Compare the production parallel scan against the serial K3.1 path
    # with all preparation results in DRAM and the same incoming state.
    chosen = block.scan.preparation_l1_mask
    block.scan.parallel_summary_paths = False
    block.scan.preparation_l1_mask = 0
    for slot, start, length in chunks:
        x = ttnn.from_torch(
            torch.randn(1, 1, CHUNK, 5632, dtype=torch.bfloat16, generator=generator),
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
        )
        value = block.forward_slot(x, state, layer=0, slot=slot, start=start, length=length)
        active.add(slot)
        cases.append((x, live(value, start, length), {s: snapshot(s) for s in active}))
        ttnn.deallocate(value)

    block.scan.preparation_l1_mask = chosen
    block.scan.parallel_summary_paths = True
    assert block.scan._affine_relay.cores_per_head == 6
    metadata = _metadata_msg(mesh, (0, 0, CHUNK))
    staged = ttnn.clone(cases[0][0])

    def run():
        return block.forward_slot(staged, state, layer=0, slot=0, start=0, record=metadata)

    ttnn.deallocate(run())
    with TracedStep(mesh, run) as trace:
        trace.capture()
        for (slot, start, length), (x, want, slots) in zip(chunks, cases, strict=True):
            ttnn.copy(_metadata_msg(mesh, (slot, start, start + length)), metadata)
            ttnn.copy(x, staged)
            trace.replay()
            torch.testing.assert_close(live(trace.output, start, length), want, atol=0, rtol=0)
            for s, prior in slots.items():
                torch.testing.assert_close(snapshot(s), prior, atol=0, rtol=0)
            print("Flash GDP relay replay", slot, start, length, flush=True)
