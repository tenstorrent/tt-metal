# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""spec_ring_fixup against a torch reference: restore the rejected rows of the span, snapshot the rest of it."""

import pytest
import torch
import ttnn


def _reference(rings, shadows, start, rows, rejected):
    rings = [r.clone() for r in rings]
    shadows = [s.clone() for s in shadows]
    rej = set(rejected)
    for ring, shadow in zip(rings, shadows):
        for r in range(start, start + rows):
            if r in rej:
                ring[..., r, :] = shadow[..., r, :]
            else:
                shadow[..., r, :] = ring[..., r, :]
    return rings, shadows


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(
    "layers, shadow_rows, ring_extra, start, rows, rejected",
    [
        (40, 128, 0, 0, 128, [5, 6, 7]),  # one session, 3 rejected in one tile row
        (40, 128, 0, 0, 128, [30, 31, 32]),  # rejected rows straddle two tile rows
        (40, 128, 0, 0, 128, []),  # snapshot only
        (12, 640, 64, 256, 128, [300, 383, 256]),  # 5 sessions, the third slot only; rings taller than shadows
        (12, 640, 0, 0, 640, [127, 0]),  # every slot
    ],
)
def test_ring_fixup(mesh_device, layers, shadow_rows, ring_extra, start, rows, rejected):
    dev = mesh_device
    torch.manual_seed(0)
    d = 512
    rings_t = [torch.randn(1, 1, shadow_rows + ring_extra, d).bfloat16() for _ in range(layers)]
    shadows_t = [torch.randn(1, 1, shadow_rows, d).bfloat16() for _ in range(layers)]
    kw = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    rings = [ttnn.from_torch(t, **kw) for t in rings_t]
    shadows = [ttnn.from_torch(t, **kw) for t in shadows_t]
    info_t = torch.full((1, 1, 1, 48), -1, dtype=torch.int32)
    info_t[0, 0, 0, :2] = torch.tensor([start, rows])
    info_t[0, 0, 0, 2 : 2 + len(rejected)] = torch.tensor(rejected, dtype=torch.int32)
    info = ttnn.from_torch(
        info_t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    ttnn.experimental.deepseek.spec_ring_fixup(rings, shadows, info)
    want_r, want_s = _reference(rings_t, shadows_t, start, rows, rejected)
    to = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
    for i in range(layers):
        assert torch.equal(to(rings[i]), want_r[i]), f"ring {i}"
        assert torch.equal(to(shadows[i]), want_s[i]), f"shadow {i}"


def _timed(device, fn, reps=50):
    import time

    fn()
    ttnn.synchronize_device(device)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    fn()
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    ttnn.release_trace(device, tid)
    return 1e3 * (time.perf_counter() - t0) / reps


@pytest.mark.parametrize("device_params", [{"trace_region_size": 16 << 20}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("sessions", [1, 5])
def test_ring_fixup_perf(mesh_device, sessions):
    """The 40-layer fixup trace: the eltwise ops (model._spec_fixup's fallback) vs one spec_ring_fixup."""
    dev, layers, window, d = mesh_device, 40, 128, 512
    ring_rows = sessions * window
    kw = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    rings = [ttnn.from_torch(torch.randn(1, 1, ring_rows, d), **kw) for _ in range(layers)]
    shadows = [ttnn.from_torch(torch.randn(1, 1, ring_rows, d), **kw) for _ in range(layers)]
    f32 = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    ring_idx = ttnn.from_torch(torch.arange(ring_rows, dtype=torch.float32).reshape(1, 1, ring_rows, 1), **f32)
    fix_rows = torch.full((1, 1, 1, 32), -1.0)
    fix_rows[..., :3] = torch.tensor([5.0, 6.0, 7.0])
    fix_rows = ttnn.from_torch(fix_rows, **f32)
    info_t = torch.full((1, 1, 1, 48), -1, dtype=torch.int32)
    info_t[0, 0, 0, :5] = torch.tensor([0, ring_rows, 5, 6, 7])
    info = ttnn.from_torch(
        info_t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    info_slot_t = info_t.clone()
    info_slot_t[0, 0, 0, :2] = torch.tensor([0, window])
    info_slot = ttnn.from_torch(
        info_slot_t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    def eltwise():
        hit = ttnn.eq(ring_idx, fix_rows)
        mask = ttnn.typecast(ttnn.max(hit, dim=-1, keepdim=True), ttnn.bfloat16)
        keep = ttnn.add(ttnn.neg(mask), 1.0)
        for ring, shadow in zip(rings, shadows):
            ttnn.copy(ttnn.add(ttnn.multiply(ring, keep), ttnn.multiply(shadow, mask)), ring)
            ttnn.copy(ring, shadow)

    res = {
        "eltwise": _timed(dev, eltwise),
        "fused_all_slots": _timed(dev, lambda: ttnn.experimental.deepseek.spec_ring_fixup(rings, shadows, info)),
        "fused_one_slot": _timed(dev, lambda: ttnn.experimental.deepseek.spec_ring_fixup(rings, shadows, info_slot)),
    }
    for k, v in res.items():
        print(f"FIXUP sessions={sessions} {k}: {v * 1000:.1f} us")
