# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the host side of an image request (V2 prep, D-326 / D-329), no device.

* ``vision.py``: 3-D position ids + rope shift == transformers' Qwen3-VL ``get_rope_index``; composed cos / sin rows; feature rows == ``masked_scatter``;
* the lane tables of the host feed with a per-lane shift S (``StepInputs.host_lanes`` / ``LaneTables`` / ``QsaShard`` / ``MtpV2Model.set_rope_shifts``): the RoPE rows are read at ``P - S``
  and ``(P & ~3) - S``, EVERY other table stays on ``P``, dead lanes keep S = 0, and S = 0 / None is the text path byte for byte (digest of the frozen decode, ``s0_identity.py``);
* the prefill entry / driver / SP4 chunk plumbing (features, ``vision`` argument, never the old feed, PLE ids = raw ids), the SP4 geometry of the feature injection on a toy.

    env -u TT_VISIBLE_DEVICES python -m pytest --confcutdir=models/demos/blackhole/qwen4_35b_a3b/tests models/demos/blackhole/qwen4_35b_a3b/tests/test_vision_no_device.py
"""

import hashlib
import os
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

os.environ.pop("TT_VISIBLE_DEVICES", None)

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import vision  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests import test_sp4_no_device as t4  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.test_host_feed_no_device import (  # noqa: E402
    assert_same,
    host_view,
    shape,
    tables,
)
from models.demos.blackhole.qwen4_35b_a3b.tests.test_prefill_driver_no_device import (  # noqa: E402,F401
    FakeBackend,
    FakePle,
    _driver,
    layer_types,
)
from models.demos.blackhole.qwen4_35b_a3b.tests.test_prefill_entry_no_device import (  # noqa: E402
    USERS,
    FakeDriver,
    FakeModel,
    FakeV2,
)
from models.demos.blackhole.qwen4_35b_a3b.tests.test_sp4_persist_no_device import fake_io, ops_with  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mb  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.host_feed import SUPPORTED, LaneTables  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as d  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry, lockstep, persist_guard, sp4, sp4_dev  # noqa: E402
from models.demos.blackhole.qwen38_flash_next import mrope as mr  # noqa: E402

IMG, BF, CTX = vision.IMAGE_TOKEN_ID, torch.bfloat16, 8320
ROPE = {"cos", "sin", "cosb", "sinb", "cosb32", "sinb32"}


def req(head=5, grids=((1, 8, 8),), tail=20, gap=3, seed=0):
    """Token ids with the pads expanded (one per merged patch), the processor's grids and random bf16 feature rows."""
    g = torch.Generator().manual_seed(seed)
    ids, nf = list(range(100, 100 + head)), 0
    for t, h, w in grids:
        k = t * (h // 2) * (w // 2)
        ids += [IMG] * k + list(range(200, 200 + gap))
        nf += k
    ids += list(range(300, 300 + tail))
    return ids, [list(x) for x in grids], torch.randn(nf, vision.HID, generator=g).to(BF)


def vp_of(**kw):
    ids, grids, feats = req(**kw)
    return ids, vision.build(ids, grids, feats)


VS, VE, VID = 248_053, 248_054, vision.VIDEO_TOKEN_ID


def vreq(head=5, video=(3, 8, 4), tail=20, seed=0):
    """Token ids with a video's per-frame pads expanded (the processor's placeholder: a timestamp text, then
    every frame wrapped in its own vision_start / pads / vision_end), the video grid and random bf16 rows."""
    g = torch.Generator().manual_seed(seed)
    t, h, w = video
    k = h * w // 4  # pads per frame
    ids = list(range(100, 100 + head))
    for f in range(t):
        ids += [900 + f, 950 + f]  # the frame's timestamp text
        ids += [VS] + [VID] * k + [VE]
    ids += list(range(300, 300 + tail))
    feats = torch.randn(t * k, vision.HID, generator=g).to(BF)
    return ids, (t, h, w), feats


def mreq(head=5, image=(1, 8, 8), video=(2, 4, 6), tail=20, seed=0):
    """A mixed prompt: one image run, then a video's per-frame runs, then text."""
    g = torch.Generator().manual_seed(seed)
    t, h, w = video
    ik, k = image[1] * image[2] // 4, h * w // 4
    ids = list(range(100, 100 + head)) + [IMG] * ik + [901, 902]
    for f in range(t):
        ids += [900 + f, 950 + f, VS] + [VID] * k + [VE]
    ids += list(range(300, 300 + tail))
    feats = torch.randn(ik + t * k, vision.HID, generator=g).to(BF)
    return ids, image, video, feats


# ---- positions, shift --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def hf_rope_index(ids, grids):
    m = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    fake = types.SimpleNamespace(
        config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2))
    )
    fake.get_vision_position_ids = lambda *a, **k: m.Qwen3VLModel.get_vision_position_ids(fake, *a, **k)
    t = torch.tensor([ids])
    pid, delta = m.Qwen3VLModel.get_rope_index(fake, t, (t == IMG).int(), torch.tensor(grids))
    return pid[:, 0], int(delta)


def hf_rope_index_mixed(ids, image_grids, video_grids):
    """``get_rope_index`` with both modalities: image pads are type 1, video pads type 2."""
    m = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    fake = types.SimpleNamespace(
        config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2))
    )
    fake.get_vision_position_ids = lambda *a, **k: m.Qwen3VLModel.get_vision_position_ids(fake, *a, **k)
    t = torch.tensor([ids])
    types_ids = (t == IMG).int() + 2 * (t == VID).int()
    pid, delta = m.Qwen3VLModel.get_rope_index(fake, t, types_ids, torch.tensor(image_grids), torch.tensor(video_grids))
    return pid[:, 0], int(delta)


@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(head=0),
        dict(grids=((1, 4, 6), (1, 8, 4))),
        dict(grids=((1, 6, 10),), head=9, tail=33),
        dict(grids=((1, 4, 4), (1, 4, 4), (1, 8, 8)), gap=1),
    ],
)
def test_positions_and_delta_equal_transformers_get_rope_index(kw):
    ids, vp = vp_of(**kw)
    pid, delta = hf_rope_index(ids, req(**kw)[1])
    assert torch.equal(pid, torch.from_numpy(vp.axes))
    assert delta == vp.delta == -vp.shift and vp.shift > 0 and vp.shift == vp.n - (int(vp.axes.max()) + 1)
    assert vp.lanes.tolist() == [i for i, t in enumerate(ids) if t == IMG] and vp.n == len(ids)


def test_text_only_prompt_has_no_shift():
    ids = list(range(100, 140))
    vp = vision.build(ids, [], torch.zeros(0, vision.HID, dtype=BF))
    assert vp.shift == 0 and vp.axes.tolist() == [list(range(40))] * 3 and vp.lanes.size == 0


def test_build_refuses(expect_error):
    ids, grids, feats = req()
    for bad in (feats.float(), feats[:-1], feats[:, :-1]):
        with expect_error(ValueError, match="bf16 features"):
            vision.build(ids, grids, bad)
    with expect_error(ValueError, match="last index block"):  # the prompt ends inside the image
        vision.build(ids[:21], grids, feats)
    with expect_error(ValueError, match="exceeds the context"):
        vision.build(ids, grids, feats, context=10)
    with expect_error(ValueError):  # the grid does not match the pad run
        vision.build(ids, [[1, 8, 4]], feats)


@pytest.mark.parametrize("video", [(1, 8, 4), (3, 8, 4), (2, 6, 10), (4, 4, 4)])
def test_video_positions_equal_transformers_get_rope_index(video):
    """A video's per-frame runs get the same positions as HF's get_rope_index with the video grid split per frame."""
    ids, (t, h, w), feats = vreq(video=video)
    vp = vision.build(ids, [(1, h, w)] * t, feats)
    pid, delta = hf_rope_index_mixed(ids, [], [list(video)])
    assert torch.equal(pid, torch.from_numpy(vp.axes))
    assert delta == vp.delta == -vp.shift
    assert vp.lanes.tolist() == [i for i, tok in enumerate(ids) if tok == VID] and vp.n == len(ids)


def test_mixed_image_and_video_positions_equal_transformers_get_rope_index():
    ids, image, video, feats = mreq()
    t, h, w = video
    plan = vision.media_runs(ids, [list(image)], [list(video)])
    vp = vision.build(ids, plan.run_grids, feats[plan.rows], context=8192)
    pid, delta = hf_rope_index_mixed(ids, [list(image)], [list(video)])
    assert torch.equal(pid, torch.from_numpy(vp.axes))
    assert delta == vp.delta
    # the plan: the image run is item 0, the video's frames are item 1's rows
    assert plan.item_of_run == [0] + [1] * video[0]
    assert plan.rows[: image[1] * image[2] // 4] == list(range(image[1] * image[2] // 4))
    assert plan.rows[image[1] * image[2] // 4 :] == list(
        range(image[1] * image[2] // 4, image[1] * image[2] // 4 + video[0] * video[1] * video[2] // 4)
    )


def test_media_runs_maps_items_to_runs_and_refuses_a_mismatch():
    ids, image, video, feats = mreq()
    plan = vision.media_runs(ids, [list(image)], [list(video)])
    assert plan.run_grids == [tuple(image)] + [(1, video[1], video[2])] * video[0]
    assert len(plan.rows) == sum(stop - start for start, stop in plan.spans)
    # a video grid whose frames do not cover its runs is a client error
    with pytest.raises(ValueError, match="feature rows"):
        vision.media_runs(ids, [list(image)], [[video[0] + 1, video[1], video[2]]])
    with pytest.raises(ValueError, match="image item left"):
        vision.media_runs(ids, [], [list(video)])


# ---- rope rows -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_rope_rows_are_3d_inside_the_prompt_and_plain_at_index_minus_S_beyond():
    ids, vp = vp_of(grids=((1, 8, 8), (1, 6, 4)))
    cos_t, sin_t = mr.rope_table(256, mr.rope_inverse_frequency())
    idx = torch.arange(0, vp.n + 40)  # runs past the prompt: padding rows, block starts of the last block
    c, s = vision.rope_rows(cos_t, sin_t, idx, vp)
    for i in range(idx.numel()):
        pos = vp.axes[:, i] if i < vp.n else [i - vp.shift] * 3
        for col in range(64):
            axis = (col % 32) % 3  # interleaved mRoPE: pair j reads t, h, w for j % 3 = 0, 1, 2 (sections 11, 11, 10)
            assert c[i, col] == cos_t[int(pos[axis]), col] and s[i, col] == sin_t[int(pos[axis]), col], (i, col)
    # text rows after the last image: the plain table at index - S (what the decode continues with)
    assert torch.equal(c[vp.n - 8 : vp.n], cos_t[vp.n - 8 - vp.shift : vp.n - vp.shift])


def test_rope_rows_equal_the_transformers_interleave():
    m = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    _, vp = vp_of(grids=((1, 8, 8), (1, 6, 4)))
    inv = mr.rope_inverse_frequency()
    cos_t, sin_t = mr.rope_table(256, inv)
    freqs = torch.from_numpy(vp.axes).float()[:, None, :, None] * inv  # [3, 1, n, 32]
    f = m.Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope(SimpleNamespace(), freqs, list(mr.MROPE_SECTION))[0]
    emb = torch.cat((f, f), dim=-1)
    c, s = vision.rope_rows(cos_t, sin_t, torch.arange(vp.n), vp)
    assert torch.allclose(c.float(), emb.cos(), atol=1e-2) and torch.allclose(s.float(), emb.sin(), atol=1e-2)


def test_rope_rows_of_a_text_prompt_are_the_plain_table():
    vp = vision.build(list(range(100, 140)), [], torch.zeros(0, vision.HID, dtype=BF))
    cos_t, sin_t = mr.rope_table(128, mr.rope_inverse_frequency())
    idx = torch.arange(0, 70)
    c, s = vision.rope_rows(cos_t, sin_t, idx, vp)
    assert torch.equal(c, cos_t[idx]) and torch.equal(s, sin_t[idx])


# ---- features: masked_scatter ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("chunk", [128, 256])
def test_chunked_feature_injection_equals_masked_scatter(chunk):
    ids, vp = vp_of(head=70, grids=((1, 16, 16),), tail=300)  # 64 pads at 70..133: straddles the first chunk boundary
    n, g = len(ids), torch.Generator().manual_seed(1)
    emb = torch.randn(n, vision.HID, generator=g).to(BF)  # the embedding lookup of the RAW ids (pads included)
    mask = (torch.tensor(ids) == IMG)[:, None].expand(-1, vision.HID)
    ref = emb.clone().masked_scatter(mask, vp.features)  # what HF Qwen3VLModel does
    out = []
    for c in d.plan_chunks(n, chunk):
        pad = torch.zeros(c.n_pad, vision.HID, dtype=BF)
        pad[: c.n_real] = emb[c.start : c.end]
        feat, img = vision.chunk_features(vp, c.start, c.n_real, c.n_pad)
        assert not img[c.n_real :].any() and not feat[c.n_real :].any()
        out.append(vision.embed_rows(pad, torch.from_numpy(feat), torch.from_numpy(img))[: c.n_real])
    assert torch.equal(torch.cat(out), ref)
    assert (torch.cat(out)[torch.tensor(ids) != IMG] == emb[torch.tensor(ids) != IMG]).all()


# ---- lane tables with a shift ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
CONFIGS = [(8, 2, 0, 2), (8, 4, 0, 2), (16, 8, 0, 2), (8, 4, 16, 2), (4, 3, 0, 1)]  # users, live, row0, rpu


def _case(users, live, row0, rpu, seed):
    cos, sin = tables(CTX, seed)
    si = qs.StepInputs(shape(users, CTX), row0, cos, sin, live, rpu)
    return si, LaneTables(si, SUPPORTED), np.random.default_rng(seed)


@pytest.mark.parametrize("users,live,row0,rpu", CONFIGS)
def test_host_lanes_and_lane_tables_read_the_rope_rows_at_P_minus_S(users, live, row0, rpu):
    si, fast, rng = _case(users, live, row0, rpu, users * 10 + live)
    n, cos16, sin16 = live * rpu, si.cos.bfloat16(), si.sin.bfloat16()
    for _ in range(6):
        lp = rng.integers(64, CTX - 1, size=n)
        S = rng.integers(0, 61, size=n)
        S[rng.integers(n)] = 0  # a text lane next to image lanes
        ref, got = si.host_lanes(lp.tolist()), si.host_lanes(lp.tolist(), rope_shift=S.tolist())
        assert set(ref) == set(got)
        for name in got:  # every table that is not a RoPE row is structural: P, not P - S
            if name not in ROPE:
                assert torch.equal(host_view(got[name]), host_view(ref[name])), name
        Pt, St = np.zeros(32, dtype=np.int64), np.zeros(32, dtype=np.int64)  # dead lanes: position 0, S 0
        Pt[row0 : row0 + n], St[row0 : row0 + n] = lp, S
        Pr, Pbr = Pt - St, (Pt // 4) * 4 - St
        for name, rows, tab in (("cos", Pr, cos16), ("sin", Pr, sin16), ("cosb32", Pbr, cos16), ("sinb32", Pbr, sin16)):
            assert torch.equal(host_view(got[name]).reshape(32, -1), tab[torch.from_numpy(rows)]), name
        assert torch.equal(host_view(got["cosb"]).reshape(1, -1), cos16[Pbr[:1]]) and torch.equal(
            host_view(got["sinb"]).reshape(1, -1), sin16[Pbr[:1]]
        )
        assert_same(
            got, fast(lp.tolist(), rope_shift=S.tolist())
        )  # the vectorised tables == the reference, bit for bit
        zero = [0] * n
        assert_same(ref, si.host_lanes(lp.tolist(), rope_shift=zero))  # S = 0 == no shift
        assert_same(ref, fast(lp.tolist(), rope_shift=zero))
        assert_same(ref, fast(lp.tolist()))


@pytest.mark.parametrize("users,live,row0,rpu", CONFIGS[:2])
def test_a_shift_beyond_the_block_start_or_negative_is_refused(users, live, row0, rpu, expect_error):
    si, fast, _ = _case(users, live, row0, rpu, 5)
    n = live * rpu
    lp = [5] * n  # block start 4
    for f in (si.host_lanes, fast):
        f(lp, rope_shift=[4] * n)  # S == block start: row 0 is still a row
        for bad in ([5] * n, [-1] * n, [0] * (n - 1) + [5]):
            with expect_error(ValueError, match="rope shift"):
                f(lp, rope_shift=bad)


def test_dead_lane_shifts_are_not_applied():
    """Shifts are given for the live lanes only; the tile rows outside them (dead lanes, P = 0) read row 0 whatever the live shifts are."""
    si, _, _ = _case(8, 2, 0, 2, 7)
    got = si.host_lanes([100, 101, 200, 201], rope_shift=[20] * 4)
    c = host_view(got["cos"]).reshape(32, -1)
    assert torch.equal(c[4:], si.cos.bfloat16()[[0] * 28])


# ---- QsaShard / layer wrapper / model --------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _shard(row0=0, global_row0=0, live=4, rpu=2, users=8):
    sh = object.__new__(L.QsaShard)
    sh.shape, sh.row0, sh.global_row0, sh.live, sh.rpu, sh.block, sh.perm_in = (
        shape(users, CTX),
        row0,
        global_row0,
        live,
        rpu,
        16,
        object(),
    )
    return sh


def test_qsa_shard_feeds_each_pair_its_own_lane_shifts():
    sh, (cos, sin) = _shard(), tables(CTX)
    lp = [0] * 32
    ls = [0] * 32
    for p in (0, 1):
        for i in range(8):
            lp[16 * p + i], ls[16 * p + i] = 300 + 50 * p + i, (7 + 11 * p) if i % 3 else 0
    assert sh.rope_shift is None and L._shift_kw(sh.rope_shift, 0, 8) == {}
    sh.set_rope_shift([0] * 32)
    assert sh.rope_shift is None  # all zero = the text path
    ref0 = sh._lane_hosts(lp, cos, sin, [0, 0, 1, 1])
    sh.set_rope_shift(ls)
    assert sh.rope_shift == ls
    hosts = sh._lane_hosts(lp, cos, sin, [0, 0, 1, 1])
    si = qs.StepInputs(shape(8, CTX), 0, cos, sin, 4, 2)
    for dev, p in enumerate([0, 0, 1, 1]):
        assert_same(si.host_lanes(lp[16 * p : 16 * p + 8], rope_shift=ls[16 * p : 16 * p + 8]), hosts[dev])
    assert hosts[0] is hosts[1] and hosts[2] is hosts[3] and hosts[0] is not hosts[2]
    assert not torch.equal(host_view(hosts[0]["cos"]), host_view(ref0[0]["cos"]))
    sh.set_rope_shift(None)
    assert sh.rope_shift is None and L._shift_kw(sh.rope_shift, 0, 8) == {}
    assert_same(ref0[0], sh._lane_hosts(lp, cos, sin, [0])[0])


def test_qsa_shard_single_chip_path_and_the_paths_that_cannot_carry_a_shift(expect_error):
    sh, (cos, sin) = _shard(row0=16, global_row0=16), tables(CTX)
    got = []
    sh.chain = SimpleNamespace(set_inputs=got.append)
    sh.perm_in = None
    lp = [0] * 16 + [400 + i for i in range(8)] + [0] * 8
    ls = [0] * 16 + [30 + i for i in range(8)] + [0] * 8
    sh.set_rope_shift(ls)
    sh.set_lane_pos(lp, cos, sin)
    si = qs.StepInputs(shape(8, CTX), 16, cos, sin, 4, 2)
    assert_same(si.host_lanes(lp[16:24], rope_shift=ls[16:24]), got[0])
    for call in (
        lambda: sh.set_pos(5, cos, sin),
        lambda: sh.set_pos2(5, cos, sin),
        lambda: sh.set_lane_pos_pass(1, lp, cos, sin),
    ):
        with expect_error(NotImplementedError, match="rope shifts"):
            call()
    sh.set_rope_shift(None)
    sh._tables_created = False  # (the fast tables need a real chain: the reference ``host_lanes`` is the check)
    sh.set_lane_pos(lp, cos, sin)  # no shift: the text path again
    assert_same(si.host_lanes(lp[16:24]), got[1])


def test_layer_wrapper_forwards_the_shift_only_to_the_qsa_layer_that_owns_the_inputs():
    got = []
    for kind, owns in (("qsa", True), ("qsa", False), ("gdn", True)):
        w = object.__new__(mb.ConverterLayer)
        w.kind, w.owns_inputs, w.mix = kind, owns, SimpleNamespace(set_rope_shift=got.append)
        w.set_rope_shift([1, 2])
    assert got == [[1, 2]]


class Rec:
    def __init__(self):
        self.calls = []

    def set_rope_shift(self, ls):
        self.calls.append(ls)

    def reset(self):
        pass


class Shell(mtp_v2.MtpV2Model):
    def __init__(self, B=8):
        self.B, self.h, self.uses_ple, self.ple_lane = B, B // 2, False, None
        self.layers, self.draft = [Rec(), Rec()], SimpleNamespace(layer=Rec(), reset=lambda: None)


def test_lane_shifts_follow_the_lane_positions_layout():
    for B, h in ((4, 2), (8, 4), (16, 8), (5, 3)):
        S = [3 + 5 * u for u in range(B)]
        lp, ls = mtp_v2.lane_positions([1000 + 10 * u for u in range(B)], B, h), mtp_v2.lane_shifts(S, B, h)
        assert len(ls) == 32
        for i, p in enumerate(lp):
            if p == 0:
                assert ls[i] == 0  # dead lane
            else:
                u = (p - 1000) // 10
                assert ls[i] == S[u], (i, p)  # both rows of the user (position p and p + 1)


def test_model_set_rope_shifts_validates_clears_and_keys_the_feed(monkeypatch, expect_error):
    monkeypatch.setattr(M.Qwen4Model, "reset_state", lambda self: None)
    m = Shell(8)
    x, dd, pos = torch.arange(8), torch.zeros(8, dtype=torch.int64), np.arange(8) + 100
    key0 = m._feed_key(x, dd, pos)
    assert m.rope_shifts is None and m._rope_shift_refusal() is None
    m.set_rope_shifts(np.zeros(8, dtype=np.int64))  # all zero = text
    assert m.rope_shifts is None and m._feed_key(x, dd, pos) == key0 and m._rope_shift_refusal() is None
    assert all(c is None for r in (*m.layers, m.draft.layer) for c in r.calls)
    S = np.array([0, 12, 0, 0, 9, 0, 0, 0])
    m.set_rope_shifts(S)
    assert m.rope_shifts.tolist() == S.tolist() and "D-329" in m._rope_shift_refusal()
    for r in (*m.layers, m.draft.layer):  # every QSA layer incl. the draft layer got the 32 lane shifts
        assert r.calls[-1] == mtp_v2.lane_shifts(S, 8, 4)
    key1 = m._feed_key(x, dd, pos)
    assert key1 != key0 and key1[:4] == key0  # a prefetch built for the text shifts is not reused
    m.set_rope_shifts(S + 1)
    assert m._feed_key(x, dd, pos) != key1
    for bad in ([1] * 7, [-1] + [0] * 7):
        with expect_error(ValueError, match="rope shifts"):
            m.set_rope_shifts(bad)
    m._va_active = m._va_seeded = True
    with expect_error(RuntimeError, match="device-advanced"):
        m.set_rope_shifts(S)
    m._va_active = m._va_seeded = False
    m.reset_state()  # the next request starts clean
    assert m.rope_shifts is None and m._feed_key(x, dd, pos) == key0
    assert all(r.calls[-1] is None for r in (*m.layers, m.draft.layer))


# ---- driver / entry / SP4 plumbing -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_driver_hands_the_vision_prompt_to_every_chunk_and_the_ple_rows_use_the_raw_ids(layer_types):
    ids, vp = vp_of(head=70, grids=((1, 16, 16),), tail=300)
    seen = []

    class Be(FakeBackend):
        def run_chunk(self, b, inp):
            seen.append(
                (inp.vision, inp.tokens.copy(), None if inp.ple_rows is None else inp.ple_rows.copy(), inp.chunk)
            )
            super().run_chunk(b, inp)

    be = Be(layer_types)
    drv = _driver(layer_types, be)
    drv.prefill_forward(ids, "a", vision=vp)
    assert len(seen) == 4 and all(v is vp for v, *_ in seen)
    for (
        v,
        toks,
        rows,
        c,
    ) in seen:  # the ids of the chunk are the raw ids (placeholders included), the PLE rows are those of the raw ids
        assert toks[: c.n_real].tolist() == ids[c.start : c.end]
        assert (rows[: c.n_real, 0] == np.asarray(ids[c.start : c.end]).astype(np.int16)).all()
    assert (np.asarray(ids)[70:134] == IMG).all() and (seen[0][2][70:128, 0] == np.int16(IMG)).all()
    drv.release("a")
    be2 = Be(layer_types)
    seen.clear()
    _driver(layer_types, be2).prefill_forward(ids, "b")  # a text request: the chunk inputs are the 3-field ones
    assert all(v is None for v, *_ in seen)


def test_driver_refuses_a_vision_prompt_of_another_length_without_binding_a_lane(layer_types, expect_error):
    ids, vp = vp_of()
    drv = _driver(layer_types, FakeBackend(layer_types), ple=False)
    with expect_error(ValueError, match="vision prompt covers"):
        drv.prefill_forward(ids[:-1], "a", vision=vp)
    assert drv.slots.bound == {}


class VisDriver(FakeDriver):
    pages = None  # entry.prefill_batch's paged-pool reserve reads driver.pages (None = the default whole-slot plan)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.events, self.visions = [], {}

    def prefill_forward(self, tokens, rid, *, user, vision=None, reserve_rows=None, on_chunk=None):
        self.visions[user] = vision
        self.events.append(("prefill", user))
        return super().prefill_forward(tokens, rid, user=user)


class ShiftV2(FakeV2):
    def __init__(self):
        super().__init__()
        self.events, self.shifts = [], None

    def reset_state(self):
        self.events.append(("reset",))
        super().reset_state()

    def set_rope_shifts(self, s):
        self.events.append(("shifts", None if s is None else np.asarray(s).tolist()))
        self.shifts = s

    _generate_loop = mtp_v2.MtpV2Model._generate_loop


def _batch(n_img_lanes=(1, 3), tail=20):
    rng = np.random.default_rng(0)
    prompts, vision_ = [], []
    for u in range(USERS):
        if u in n_img_lanes:
            ids, vp = vp_of(head=5 + u, tail=tail + u)
            prompts.append(ids), vision_.append(vp)
        else:
            prompts.append(rng.integers(1000, 5000, 30 + u).tolist()), vision_.append(None)
    return prompts, vision_


def test_entry_hands_the_image_lanes_their_shifts_after_the_prefills():
    prompts, vis = _batch()
    m = ShiftV2()
    drv = VisDriver(m)
    drv.events = m.events
    pf = entry.prefill_batch(m, prompts, driver=drv, mode_="sp4", vision=vis)
    want = [0 if v is None else v.shift for v in vis]
    assert pf.rope_shift.tolist() == want and any(want) and want[0] == 0
    assert m.events[0] == ("reset",) and m.events[-1] == (
        "shifts",
        want,
    )  # the shifts are set after the lanes are prefilled (reset_state clears the previous batch's)
    assert [e for e in m.events if e[0] == "prefill"] == [("prefill", u) for u in range(USERS)]
    assert [u for u, v in drv.visions.items() if v is not None] == [1, 3] and pf.pos.tolist() == [
        len(p) for p in prompts
    ]
    assert pf.p == min(len(p) for p in prompts)


def test_entry_text_batches_are_unchanged_with_or_without_an_all_none_vision():
    rng = np.random.default_rng(1)
    prompts = [rng.integers(1000, 5000, 20 + u).tolist() for u in range(USERS)]
    for vis in (None, [None] * USERS):
        m = ShiftV2()
        drv = FakeDriver(m)  # NO ``vision`` parameter: the text path must not pass one
        pf = entry.prefill_batch(m, prompts, driver=drv, mode_="sp4", vision=vis)
        assert pf.rope_shift is None and m.shifts is None and [e for e in m.events if e[0] == "shifts"] == []
    assert entry.Prefilled("sp4").rope_shift is None


def test_entry_refuses_what_an_image_cannot_run_on(monkeypatch, expect_error):
    prompts, vis = _batch()
    m = ShiftV2()
    with expect_error(ValueError, match="V2"):  # plain lockstep decode shares ONE rope row
        entry.prefill_batch(FakeModel(), prompts, driver=FakeDriver(FakeModel()), mode_="sp4", vision=vis)
    with expect_error(ValueError, match="SP4 prefill"):
        entry.prefill_batch(
            m, prompts, driver=VisDriver(m), mode_="decode", vision=vis
        )  # the old feed cannot inject features
    monkeypatch.delenv(entry.PREFILL_ENV, raising=False)
    with expect_error(ValueError, match="SP4 prefill"):
        entry.prefill_batch(m, prompts, driver=VisDriver(m), vision=vis)  # default = decode
    with expect_error(ValueError, match="SP4 prefill"):
        entry.prefill_batch(m, prompts, driver=None, mode_="sp4", vision=vis)
    with expect_error(ValueError, match="another length"):
        entry.prefill_batch(m, [p[:-1] for p in prompts], driver=VisDriver(m), mode_="sp4", vision=vis)
    with expect_error(ValueError, match="entries"):
        entry.prefill_batch(m, prompts, driver=VisDriver(m), mode_="sp4", vision=vis[:-1])


def test_entry_image_batches_never_fall_back_to_the_old_feed(expect_error):
    prompts, vis = _batch()
    m = ShiftV2()
    drv = VisDriver(m, fail_at=3)
    with expect_error(
        RuntimeError, match="boom"
    ):  # whatever QWEN4_PREFILL_STRICT says: the old feed would drop the image
        entry.prefill_batch(m, prompts, driver=drv, mode_="sp4", vision=vis, strict=False)
    assert drv.rids == {} and not any(e[0] == "shifts" for e in m.events)
    pm = FakeModel()  # a text batch still falls back to the old feed (strict off)
    assert entry.prefill_batch(
        pm, [[1, 2, 3, 4, 5]] * USERS, driver=FakeDriver(pm, fail_at=3), mode_="sp4", strict=False
    ).fell_back


def test_generate_mtp_takes_the_shifts_of_the_prefilled_batch():
    prompts, vis = _batch()
    m = ShiftV2()
    drv = VisDriver(m)
    drv.events = m.events
    pf = entry.prefill_batch(m, prompts, driver=drv, mode_="sp4", vision=vis)
    m.events.clear()
    mtp_v2.MtpV2Model.generate_mtp(m, prompts, 5, prefilled=pf)
    assert m.events == [("shifts", pf.rope_shift.tolist())]
    m2, m3 = ShiftV2(), ShiftV2()
    pf2 = entry.prefill_batch(m2, prompts, driver=FakeDriver(m2), mode_="sp4")
    mtp_v2.MtpV2Model.generate_mtp(m3, prompts, 5, prefilled=pf2)
    assert m3.events == []  # a text batch never touches the shift API


def test_sp4_chunk_body_carries_the_vision_prompt_to_every_layer_and_the_injection_equals_the_scatter(monkeypatch):
    """The SP4 toy pipeline (4 shards, chunks, pad rows, ring seams) with the feature rows added after the embedding lookup == the unchunked reference with the rows replaced."""
    monkeypatch.setattr(vision, "HID", t4.H)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        m, rng = t4.Model(), np.random.default_rng(2)
        ids = rng.integers(1, t4.V, 300)
        pads = np.arange(90, 160)
        ids[pads] = IMG % t4.V  # a pad id inside the toy vocabulary
        feats = (torch.randn(pads.size, t4.H, generator=torch.Generator().manual_seed(3)) * 0.5).to(BF)
        vp = vision.VisionPrompt(np.tile(np.arange(300), (3, 1)), feats, pads.astype(np.int64))
        ctxs = []

        class Layer(t4.ToyLayer):
            def mixer(self, x_full, ctx, carry):
                ctxs.append(ctx.vision)
                return super().mixer(x_full, ctx, carry)

        class Ops(t4.ToyOps):
            def __init__(self, k, store):
                super().__init__(m, k, store)
                self.layers = [Layer(m, i, k, store) for i in range(t4.LAYERS)]

            def stage(self, plan, ci):
                ids_, rows = super().stage(plan, ci)
                feat, img = vision.chunk_features(ci.vision, ci.chunk.start, ci.chunk.n_real, ci.chunk.n_pad)
                return ids_, rows, plan.split(feat)[self.k], plan.split(img)[self.k]

            def embed(self, staged):
                e = self.m.table[staged[0]]
                out = vision.embed_rows(e, torch.from_numpy(staged[2]), torch.from_numpy(staged[3]))
                return out.reshape(1, 1, -1, t4.H).repeat(1, 4, 1, 1)

        store = {}
        views = [Ops(k, store) for k in range(t4.K)]
        be = sp4.Sp4Backend(views, devices=t4.K, resolve_lockstep=t4.host_seams())
        drv = d.PrefillDriver(
            be, d.SlotTable(4, 1024, 2), layer_types=[t4.LINEAR] * t4.LAYERS, chunk=128, eos_token_id=0
        )
        res = drv.prefill_forward(ids.tolist(), "r0", vision=vp)
        assert len(ctxs) == 3 * t4.LAYERS * t4.K and all(v is vp for v in ctxs)
        m2 = t4.Model()  # the reference: same weights, the embedding rows of the pads replaced
        m2.__dict__.update(m.__dict__)
        tab = m.table
        m2.table = torch.cat([tab, torch.zeros(300, t4.H)])  # one private embedding row per position
        ids2 = np.arange(t4.V, t4.V + 300)
        m2.table[ids2] = tab[ids]
        m2.table[ids2[pads]] = feats.double()
        m2.rows = torch.cat([m.rows, torch.zeros(300, t4.H)])
        m2.rows[ids2] = m.rows[ids]  # the PLE rows follow the RAW ids
        row, tok, totals, win = t4.reference(m2, ids2)
        assert res.first_token == tok
        for k in range(t4.K):
            assert torch.allclose(store[("r_head_tap", k)], row, atol=1e-9) and torch.allclose(
                store[("ple_ring", k)], win, atol=1e-9
            )
        for i in range(t4.LAYERS):
            assert torch.allclose(
                sum(store[("gdn_state", i, k)] for k in range(t4.K)).reshape(1, 1, t4.H),
                totals[i].reshape(1, 1, t4.H),
                atol=1e-8,
            )
        plain = t4.reference(m, ids)  # the injection matters: without it the head tap differs
        assert not torch.allclose(plain[0], row, atol=1e-9)
    finally:
        torch.set_default_dtype(old)


def test_stage_uploads_the_feature_rows_in_the_4_hc_streams_and_marks_the_request(monkeypatch):
    ids, vp = vp_of(head=70, grids=((1, 16, 16),), tail=300)
    io = fake_io()
    shards = []
    io.shards = lambda vals, dtype, layout: shards.append([v.clone() for v in vals]) or ("t", len(shards) - 1)
    ops = ops_with(io, [])
    ops.ple, ops._tail, ops.t_stage = None, np.zeros(2, dtype=np.int64), 0.0
    ops.model = SimpleNamespace(pos=0, _pos_fed=1)
    n = len(ids)
    for c in d.plan_chunks(n, 128):
        plan = sp4.ShardPlan(c, 4)
        toks = np.full(c.n_pad, 0, dtype=np.int64)
        toks[: c.n_real] = ids[c.start : c.end]
        shards.clear()
        staged = ops.stage(plan, d.ChunkInputs(c, toks, None, vp))
        assert len(staged) == 4 and staged[3] == (("t", 1), ("t", 2)) and staged[2] == plan.m
        feat4, keep4 = shards[1], shards[2]
        feat, img = vision.chunk_features(vp, c.start, c.n_real, c.n_pad)
        for dev in range(4):
            assert feat4[dev].shape == (1, 4, plan.m, vision.HID) and keep4[dev].shape == feat4[dev].shape
            assert all(
                torch.equal(feat4[dev][:, 0], feat4[dev][:, s]) for s in range(4)
            )  # the 4 HC streams carry the same row
        got_feat = torch.cat([f[0, 0] for f in feat4])
        assert torch.equal(got_feat.view(torch.int16), torch.from_numpy(feat))
        assert (torch.cat([k[0, 0, :, 0] for k in keep4]) == torch.from_numpy(~img).to(BF)).all()
    assert ops._vision_req is True
    staged_text = ops.stage(
        sp4.ShardPlan(d.plan_chunks(128, 128)[0], 4),
        d.ChunkInputs(d.plan_chunks(128, 128)[0], np.zeros(128, dtype=np.int64), None),
    )
    assert len(staged_text) == 3  # a text chunk stages exactly what it staged before


def test_free_request_frees_the_image_tables_even_when_the_text_tables_are_kept(monkeypatch):
    calls = []
    qp = SimpleNamespace(free_prepared=lambda **kw: calls.append(kw))
    ops = ops_with(fake_io(), [SimpleNamespace(qp=None), SimpleNamespace(qp=qp)])
    monkeypatch.setenv(sp4_dev.KEEP_PREP_ENV, "1")
    ops.free_request()
    assert calls == []  # text request, tables kept: untouched
    ops._vision_req = True
    ops.free_request()
    assert calls == [{"vision_only": True}] and ops._vision_req is False
    monkeypatch.delenv(sp4_dev.KEEP_PREP_ENV)
    ops._vision_req = True
    ops.free_request()
    assert calls[-1] == {}  # not kept: everything is freed (the call the text path always made)


def test_qsa_prefill_vision_tables_are_keyed_per_request_and_freed_with_it():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import QsaPrefill

    qp = object.__new__(QsaPrefill)
    qp._prep, qp._expm = {(0, 128): {"a": 1}, (0, 128, 77): {"b": 2}, (128, 128, 77): {"c": 3}}, {}
    qp.free_prepared(vision_only=True)  # the request's tables go, the text tables stay
    assert list(qp._prep) == [(0, 128)]
    qp._prep[(0, 128, 5)] = {}
    qp.free_prepared()
    assert qp._prep == {}


def test_qsa_prefill_prepare_reads_3d_rows_for_an_image_request_and_the_plain_rows_for_text(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpm

    monkeypatch.setattr(
        qpm.ttnn, "from_torch", lambda x, **kw: x
    )  # the upload is the identity: the host tables are what is checked
    qp = object.__new__(qpm.QsaPrefill)
    qp.s, (qp.cos, qp.sin) = shape(8, CTX), tables(CTX)
    qp.dev, qp.sdpa_chunk, qp.sparse = None, 256, False
    qp._store = qpm.PrepStore()
    qp._prep = qp._store.prep
    ids, vp = vp_of(head=70, grids=((1, 16, 16),), tail=300)
    for p0, t in (
        (0, 128),
        (128, 128),
        (256, 181),
    ):  # the image straddles the first boundary; the last chunk holds the prompt end
        text, img = qp.prepare(p0, t), qp.prepare(p0, t, vision=vp)
        assert set(qp._prep) >= {(p0, t), (p0, t, id(vp))} and text is not img and qp.prepare(p0, t, vision=vp) is img
        tp = text["tp"]
        pos = torch.arange(p0, p0 + tp).clamp(max=CTX - 1)
        starts = ((p0 // 4) + torch.arange(text["nbp"])) * 4
        for name, idx, tab in (
            ("cos", pos, qp.cos),
            ("sin", pos, qp.sin),
            ("cosb", starts, qp.cos),
            ("sinb", starts, qp.sin),
        ):
            assert torch.equal(
                text[name].reshape(len(idx), -1), tab[idx].bfloat16()
            ), name  # text: the plain rows, as before
            c, s_ = vision.rope_rows(qp.cos, qp.sin, idx, vp)
            assert torch.equal(img[name].reshape(len(idx), -1), (c if name[:3] == "cos" else s_).bfloat16()), name
        assert (
            not torch.equal(img["cos"], text["cos"]) or p0 + t <= 70
        )  # the rows differ once the prompt carries an image / a shift
    n_before = len(qp._prep)
    qp.free_prepared(vision_only=True)
    assert list(qp._prep) == [(0, 128), (128, 128), (256, 181)] and n_before == 6


def test_qsa_prefill_prepare_sparse_regime_indexer_rows_follow_the_request(monkeypatch):
    """Past DENSE_CTX the indexer queries get their own rows (``cos_i`` / ``sin_i``, tile-aligned start): the 3-D rows of the request / the plain rows at index - S beyond the prompt."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpm

    monkeypatch.setattr(qpm.ttnn, "from_torch", lambda x, **kw: x)
    qp = object.__new__(qpm.QsaPrefill)
    qp.s, (qp.cos, qp.sin) = shape(8, CTX), tables(CTX)
    qp.dev, qp.sdpa_chunk, qp.sparse = None, 256, True
    qp._store = qpm.PrepStore()
    qp._prep = qp._store.prep
    _, vp = vp_of(head=70, grids=((1, 16, 16),), tail=300)
    p0, t = 2048, 128
    assert p0 + t > qpm.DENSE_CTX
    text, img = qp.prepare(p0, t), qp.prepare(p0, t, vision=vp)
    r0 = p0 % 32
    pos_i = (p0 - r0 + torch.arange(text["sq"])).clamp(max=CTX - 1)
    c, s_ = vision.rope_rows(qp.cos, qp.sin, pos_i, vp)
    assert torch.equal(text["cos_i"].reshape(len(pos_i), -1), qp.cos[pos_i].bfloat16())
    assert torch.equal(img["cos_i"].reshape(len(pos_i), -1), c.bfloat16()) and torch.equal(
        img["sin_i"].reshape(len(pos_i), -1), s_.bfloat16()
    )
    assert not torch.equal(img["cos_i"], text["cos_i"])  # S > 0: the rows moved


# ---- S = 0 identity --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
S0_DIGEST = "4cf504ebb62e3c9c8ed96b29053ad009ae9c1f9ce3d8cc04b79acd8cb29b7a0c"  # computed on wt/qwen4_base (tag qwen4-final-decode, 34ae7b63812) by b8-vision/s0_identity.py


def _s0_digest():
    h = hashlib.sha256()
    g = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    pos = [0, 1, 3, 4, 5, 1023, 2044, 2047, 2048, 4000, 6147, 8316]
    for users, live, row0, rpu in ((8, 2, 0, 2), (8, 4, 0, 2), (16, 8, 0, 2), (8, 4, 16, 2), (4, 3, 0, 1)):
        si = qs.StepInputs(qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, CTX), row0, cos, sin, live, rpu)
        fast = LaneTables(si, SUPPORTED)
        rng = np.random.default_rng(users * 100 + live)
        for _ in range(6):
            lp = rng.choice([p for p in pos if p < CTX - 1], size=live * rpu).tolist()
            for tabs in (si.host_lanes(lp), fast(lp)):
                for name in sorted(tabs):
                    t = host_view(tabs[name]).contiguous()
                    h.update(
                        name.encode() + str(tuple(t.shape)).encode() + t.view(torch.uint8).numpy().tobytes()
                        if t.dtype != torch.bfloat16
                        else name.encode() + t.view(torch.int16).numpy().tobytes()
                    )
    for B, hh in ((4, 2), (8, 4), (16, 8)):
        h.update(repr(mtp_v2.lane_positions(list(range(100, 100 + B)), B, hh)).encode())
    return h.hexdigest()


def test_text_path_lane_tables_are_byte_identical_to_the_frozen_decode():
    assert _s0_digest() == S0_DIGEST


def test_wide_k7_shifts_follow_the_wide_lane_layout_and_log_values():
    """Server crash 2026-12-16: B=4 W=8, image users S=117 / 400 at p=186 / 472; the K=2 layout put S on rows 0..3 only (rope shift must be 0 <= S <= block start)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I

    B, W, h = 4, 8, 2
    pos, S = [186, 472, 100, 100], [117, 400, 0, 0]
    cfg = I.Cfg(B, W - 1)
    assert cfg.h == h
    lp, ls = I.lane_positions(cfg, pos), mtp_v2.lane_shifts(S, B, h, W)
    for pair in (0, 1):
        for i, u in enumerate((2 * pair, 2 * pair + 1)):
            for j in range(W):
                r = 16 * pair + W * i + j
                assert lp[r] == pos[u] + j and ls[r] == S[u]
    # the check of host_feed.LaneTables: P - S >= 0 and block start - S >= 0 for every live lane
    assert all(lp[r] - ls[r] >= 0 and (lp[r] // 4) * 4 - ls[r] >= 0 for r in range(32) if lp[r])
