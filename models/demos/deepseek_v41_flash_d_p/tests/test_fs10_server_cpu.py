# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device; recording fakes): the P-side F-S10 sites of sched's Phase B server tracker (g4b_b8_44f: device programs built after the
captures while serving).

1. PTraceSet.capture marks the capture (p_trace_set.capturing) while the device half runs, and clears it after (an exception too).
2. TtWindowCache._ring_carry takes the fixed-shape read whenever no P trace is being captured (the gather-run path behind the page copies
   built owner-run slices / concat at eager resume chunks and APC halo taps); a capture keeps the captured path.
3. WindowRing.warm_slices builds every slice_write (ring slot, rows) a 160-row put can take (put via _pin_put / write_own): no put of any
   position / piece writes with an unwarmed signature.
4. VisionP.attach_tower warms the device path (wave_sink for every aligner bucket, _override_dev with every slice of the fused index).
5. rel7 DSV41Vision.aligner_pairs covers warm_pairs and the thinnest image of each patch bucket.
"""

import types

import pytest
import torch

from models.demos.deepseek_v41_flash_d_p.tt import attention as A
from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT
from models.demos.deepseek_v41_flash_d_p.tt import vision_p as VP


def test_capture_flag_set_only_inside_the_device_half():
    seen = []
    fake = types.SimpleNamespace(
        begin_trace_capture=lambda mesh, cq_id: 7,
        end_trace_capture=lambda mesh, tid, cq_id: seen.append(("end", PT.capturing())),
    )
    ts = PT.PTraceSet("mesh", ttnn=fake, cs=types.SimpleNamespace(frozen=False), log=lambda *_: None)
    assert PT.capturing() is False
    ts.capture(
        PT.TraceKey(5120, "cont", False, -1), lambda: None, lambda: seen.append(PT.capturing()), graph_check=False
    )
    assert seen == [True, ("end", False)] and PT.capturing() is False

    def boom():
        raise RuntimeError("device half failed")

    with pytest.raises(RuntimeError, match="device half failed"):  # allow-pytest.raises: host error, G0
        ts.capture(PT.TraceKey(2048, "cold", False, 0), lambda: None, boom, graph_check=False)
    assert PT.capturing() is False


def test_ring_carry_fixed_outside_a_capture(monkeypatch):
    class Old(Exception):
        pass

    def old(*a, **k):
        raise Old()

    monkeypatch.setattr(A, "_ring_carry_ind", old)
    wc = object.__new__(A.TtWindowCache)
    ring = types.SimpleNamespace(holds=lambda a, b: True, writer=None)
    wc.geo, wc.keep, wc.mesh, wc.WIDTH = types.SimpleNamespace(tp=8, sp=4), "ring", None, 512
    wc._carry_ring = lambda start: ring
    monkeypatch.setattr(
        A.TtWindowCache, "_ring_carry_fixed", lambda self, r, start, lo, warm=False: ("FIXED", start, lo)
    )
    monkeypatch.setattr(A, "_capturing", lambda: False)
    assert wc._ring_carry(4096) == ("FIXED", 4096, 0) and wc._ring_carry(160, lo=64) == ("FIXED", 160, 64)
    monkeypatch.setattr(A, "_capturing", lambda: True)
    with pytest.raises(Old):  # allow-pytest.raises: the captured path is the old one, G0
        wc._ring_carry(4096)
    monkeypatch.setattr(A, "_capturing", lambda: False)
    monkeypatch.setenv("DS41_RING_CARRY_FIXED", "0")
    with pytest.raises(Old):  # allow-pytest.raises: switch off, G0
        wc._ring_carry(4096)


class _T:
    def __init__(self, shape):
        self.shape = tuple(shape)


def test_slice_write_warm_covers_every_put(monkeypatch):
    calls = []

    def slice_(x, a, b, *s, **k):
        calls.append(("slice", x.shape, tuple(a), tuple(b)))
        return _T([1, 1, b[2] - a[2], b[3] - a[3]])

    fake = types.SimpleNamespace(
        slice=slice_, bfloat16="bf16", ROW_MAJOR_LAYOUT="RM", Shape=lambda s: tuple(s),
        allocate_tensor_on_device=lambda shape, *a, **k: _T(shape),
        bringup=types.SimpleNamespace(slice_write=lambda p, t, a, b, s, **k: calls.append(("slice_write", p.shape, tuple(a), tuple(b)))),
    )  # fmt: skip
    monkeypatch.setattr(A, "ttnn", fake)
    monkeypatch.setattr(A, "dealloc", lambda t: None)
    monkeypatch.setattr(A.WindowRing, "_WARMED", set())
    r = object.__new__(A.WindowRing)
    r.mesh, r.width, r.grid, r.cores, r.t = None, 512, None, "cores", _T([1, 1, A.RING, 512])
    r.reset()
    assert len(A.WindowRing.write_pieces(160)) == 20
    assert r.warm_slices(160) == 14 + 20
    warmed = {c for c in calls if c[0] == "slice_write"}
    for b, e in ((0, 96), (0, 128)):  # (the tracker's two: slot 0, 96 / 128 rows)
        assert ("slice_write", (1, 1, e - b, 512), (0, 0, b, 0), (1, 1, e, 512)) in warmed
    g = torch.Generator().manual_seed(2)
    for _ in range(3000):
        row0 = 32 * int(torch.randint(0, 5, (1,), generator=g))
        n = 32 * int(torch.randint(1, (160 - row0) // 32 + 1, (1,), generator=g))
        p0 = 32 * int(torch.randint(0, 50000, (1,), generator=g))
        calls.clear()
        r.put(_T([1, 1, 160, 512]), row0, p0, n, p0 + n, 5)
        for c in calls:
            if c[0] == "slice_write":
                assert c in warmed, (row0, p0, n, c)


def test_vision_device_path_warmed_at_attach(monkeypatch):
    V = object.__new__(VP.VisionP)
    rec = []
    fake = types.SimpleNamespace(
        bfloat16="bf16", ROW_MAJOR_LAYOUT="RM", TILE_LAYOUT="TILE", DRAM_MEMORY_CONFIG="dram", Shape=lambda s: tuple(s),
        from_torch=lambda t, **k: _T(t.shape), deallocate=lambda t: None, synchronize_device=lambda m: rec.append("sync"),
        allocate_tensor_on_device=lambda shape, *a, **k: _T(shape), ShardTensor2dMesh=lambda *a, **k: None,
    )  # fmt: skip
    V.ttnn, V.mesh, V.sp, V.tp, V.dim, V.log = fake, types.SimpleNamespace(shape=(4, 8)), 4, 8, 64, lambda *a: None
    V.dov = {1280: _T([4, 5 * 1280])}
    V._rows_of, V._slot_keys, V._waves, V._rows_ver, V.stats = {}, [], {}, 0, {"wave_slot_used": 0}
    monkeypatch.setattr(V, "_dev", lambda t, *a: _T(t.shape))

    def sink(out, metas, nt_pad):
        rec.append(("wave", int(nt_pad), out.shape))
        V._rows_of[metas[0][1]] = (0, 4)
        V._slot_keys[0].add(metas[0][1])

    monkeypatch.setattr(V, "wave_sink", sink)
    monkeypatch.setattr(
        V, "_override_dev", lambda e, W, pairs: (rec.append(("override", W, tuple(k for _, k in pairs))), _T([1]))[1]
    )
    vision = types.SimpleNamespace(delim={k: torch.zeros(64) for k in ("image_start", "image_end", "image_newline")})
    V.attach_tower(vision)
    from models.demos.blackhole.deepseek_v41_flash.tt.vision import AL_BUCKETS

    waves = [r[1] for r in rec if r[0] == "wave"]
    assert waves == list(AL_BUCKETS)  # (every aligner bucket's pad + the fixed ops)
    assert all(r == ("override", 1280, tuple(range(1, VP.MAX_WAVES + 1))) for r in rec if r[0] == "override")
    assert sum(1 for r in rec if r[0] == "override") == len(AL_BUCKETS) and not any(V._slot_keys)  # (slots freed)
    assert vision.wave_sink == V.wave_sink


def test_rel7_aligner_pairs_cover_the_warm_pairs_and_thin_images():
    from models.demos.blackhole.deepseek_v41_flash.tt import vision as V7

    v = object.__new__(V7.DSV41Vision)
    v.a = types.SimpleNamespace(ratio=3)
    pairs = set(v.aligner_pairs())
    for n_pad in V7.VIT_BUCKETS:
        assert {(n_pad, b) for b in v.warm_pairs(n_pad)} <= pairs, n_pad
        thin = V7._bucket(
            min(V7.AL_BUCKETS[-1], -(-(n_pad - 1) // 3)), V7.AL_BUCKETS, V7.TILE
        )  # (1 x (n_pad - 1) patches)
        assert (n_pad, thin) in pairs
    assert len(pairs) <= len(V7.VIT_BUCKETS) * len(V7.AL_BUCKETS)
