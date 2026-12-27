# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: the image path of b7's plugin adapter (PLUGIN_INTERFACE.md section 8): per-lane rope shift S across slot_remap, idle-lane gating, deltas cross-check, 4xx admission, driver call shape.
Built on b7's fakes (tests/server/fake_mtp.py).  Lives in tests/server/ of ssinghal/qwen4-serving-vis (the adapter there carries the vision path).  Run from the repo root:
  env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> python -m pytest --confcutdir=models/demos/blackhole/qwen4_35b_a3b/tests -p no:cacheprovider -q models/demos/blackhole/qwen4_35b_a3b/tests/server/test_adapter_vision_host.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402

fk.ensure_spec_decode()
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402

PAD = 990  # the toy image-pad id (vocab 997; outside the text ids 1..900 so no accidental pad runs)
VPAD = 991  # the toy video-pad id
S = 4  # 8 pads on a 2 x 4 merged grid advance the positions by max(h, w) = 4: delta -(8 - 4)


class ShiftMtp(fk.FakeMtp):
    """FakeMtp + the V2 model's shift surface (mtp_v2.MtpV2Model.set_rope_shifts / rope_shifts): every round must have P - S >= 0 on every lane (host_lanes raises otherwise)."""

    def __init__(self, B, context=8192):
        super().__init__(B, context)
        self.rope_shifts, self.shift_calls, self.round_shifts = None, [], []

    def set_rope_shifts(self, shifts):
        sh = np.asarray(shifts, dtype=np.int64).reshape(-1)
        assert sh.shape == (self.B,) and (sh >= 0).all()
        self.shift_calls.append(sh.copy())
        self.rope_shifts = sh.copy() if sh.any() else None

    def round(self, x, d, pos):
        sh = np.zeros(self.B, np.int64) if self.rope_shifts is None else self.rope_shifts
        assert (np.asarray(pos) - sh >= 0).all(), "rotary row P - S < 0 on a lane: a parked / idle lane kept a shift"
        self.round_shifts.append(sh.copy())
        return super().round(x, d, pos)

    def reset_state(self):
        super().reset_state()
        self.rope_shifts = None


class VisDriver(fk.FakeDriver):
    def __init__(self, model):
        super().__init__(model)
        self.vlog = []

    def prefill_forward(self, ids, tag, user=None, vision=None):
        self.vlog.append((user, vision))
        return super().prefill_forward(ids, tag, user=user)


class Vis:
    """The ``vision`` object of the adapter: encode(pixel_values, grid_thw) -> features, build(ids, grids, features, context=) -> VisionPrompt-like, runs(ids, image_grids, video_grids) -> MediaPlan-like."""

    def __init__(self, shift=S, fail_encode=False, fail_build=False, offset_error=0):
        self.shift, self.fail_encode, self.fail_build, self.offset_error = shift, fail_encode, fail_build, offset_error
        self.encoded, self.built = [], []

    def encode(self, pv, grids):
        if self.fail_encode:
            raise ValueError("encoder: bad shape")
        self.encoded.append((tuple(pv.shape), grids.tolist()))
        return torch.zeros(int(pv.shape[0]) // 4, 2048, dtype=torch.bfloat16)

    def runs(self, ids, image_grids, video_grids):
        from models.demos.blackhole.qwen4_35b_a3b import vision

        return vision.media_runs(ids, image_grids, video_grids, image_token_id=PAD, video_token_id=VPAD)

    def build(self, ids, grids, feats, context=None):
        if self.fail_build:
            raise ValueError("an image ends inside the last index block")
        lanes = [i for i, t in enumerate(ids) if t in (PAD, VPAD)]
        vp = SimpleNamespace(shift=self.shift, delta=-self.shift, lanes=lanes, features=feats, context=context)
        self.built.append((list(ids), grids, vp))
        return vp


def make(B=4, vision=None, model=None):
    model = model or ShiftMtp(B)
    drv = VisDriver(model)
    ms = type("MS", (), {"reset_programs": classmethod(lambda cls: None)})
    return ad.Qwen4MTPForCausalLM(model, drv, None, B, 8192, mrope=True, ms_cls=ms, vision=vision), model, drv


def img_prompt(n=30, start=6, pads=8):
    p = [1 + (i * 7) % 900 for i in range(n)]
    p[start : start + pads] = [PAD] * pads
    return p


def media(prompt, n_items=1):
    pads = [i for i, t in enumerate(prompt) if t == PAD]
    pv = [torch.zeros(4 * len(pads), 1536, dtype=torch.bfloat16) for _ in range(n_items)]
    return dict(
        pixel_values=[pv],
        image_grid_thw=[
            [torch.tensor([1, 4, len(pads)])] * n_items
        ],  # per-item 1-D [3], as vLLM hands it over (1 x 4 x 8 patches = 8 merged tokens)
        mm_placeholder_offsets=[[pads[0]]],
        mm_placeholder_lengths=[[len(pads)]],
        mm_identifiers=[["h0"]],
    )


def prefill_with(sim, prompt, max_new, **kw):
    r = fk.Req(prompt=list(prompt), max_new=max_new)
    r.slot = sim._slot_for_new()
    res = sim.a.prefill_forward(
        torch.tensor([prompt]),
        None,
        None,
        prompt_lens=np.array([len(prompt)]),
        start_pos=np.array([0]),
        empty_slots=[r.slot],
        **kw,
    )
    ids, deltas = res
    r.x, r.pos, r.out = int(ids[0, 0]), len(prompt), [int(ids[0, 0])]
    sim.reqs.append(r)
    return r, deltas


def test_image_prefill_returns_the_delta_and_calls_the_driver_with_the_vision_prompt():
    vis = Vis()
    a, model, drv = make(4, vis)
    sim = fk.PluginSim(a)
    p = img_prompt()
    r, deltas = prefill_with(sim, p, 20, **media(p))
    assert deltas.dtype == torch.int64 and deltas.tolist() == [-S]
    ((user, vp),) = drv.vlog
    assert vp is vis.built[0][2] and user == a.lanes.lane[r.slot] and vp.context == 8192
    assert vis.encoded[0][0] == (4 * 8, 1536) and vis.built[0][1] == [(1, 4, 8)]
    t, d2 = prefill_with(sim, [3, 4, 5, 6, 7], 5)  # a text row of the same engine: exactly the old driver call, delta 0
    assert d2.tolist() == [0] and drv.vlog[-1][1] is None


@pytest.mark.parametrize("B", [4, 8, 16])
def test_the_shift_follows_the_lane_across_slot_remaps_and_text_lanes_stay_zero(B):
    a, model, drv = make(B, Vis())
    sim = fk.PluginSim(a)
    t = sim.prefill([1, 2, 3, 7, 7, 7], 40)
    p = img_prompt()
    i, _ = prefill_with(sim, p, 40, **media(p))
    for step in range(12):
        sim.step(shuffle=(lambda rs: rs[::-1]) if step % 2 == 0 else None)
        lane_i = a.lanes.lane[i.slot]
        got = model.round_shifts[-1]
        assert got[lane_i] == S and got.sum() == S, (step, got.tolist(), lane_i)
    assert t.out == fk.chain(t.prompt, len(t.out)) and i.out == fk.chain(p, len(i.out))


@pytest.mark.parametrize("B", [4, 8, 16])
def test_a_full_mixed_batch_shifts_exactly_the_image_lanes_at_every_admitted_b(B):
    """The mixed wave of the b8 / b16 vision window on the CPU: B live lanes, B / 2 image + B / 2 text rows interleaved, rows reversed every other round (the plugin's batch order moves);
    every round the shift is S on exactly the image requests' lanes and 0 elsewhere, and every stream (image and text) is the fake's greedy chain.
    """
    a, model, drv = make(B, Vis())
    sim = fk.PluginSim(a)
    imgs, txts = [], []
    for k in range(B):
        if k % 2 == 0:
            p = img_prompt(n=30 + k)
            imgs.append((prefill_with(sim, p, 40, **media(p))[0], p))
        else:
            txts.append(sim.prefill([1 + k, 2, 3, 7, 7, 7], 40))
    assert len(sim.reqs) == B and len(drv.vlog) == B
    assert [vp is not None for _, vp in drv.vlog] == [k % 2 == 0 for k in range(B)]
    for step in range(12):
        sim.step(shuffle=(lambda rs: rs[::-1]) if step % 2 == 0 else None)
        got = model.round_shifts[-1]
        want = np.zeros(B, np.int64)
        for r, _ in imgs:
            want[a.lanes.lane[r.slot]] = S
        assert (got == want).all() and got.sum() == S * (B // 2), (step, got.tolist(), want.tolist())
    assert all(r.out == fk.chain(p, len(r.out)) for r, p in imgs)
    assert all(t.out == fk.chain(t.prompt, len(t.out)) for t in txts)


def test_idle_and_finished_lanes_never_carry_a_shift_and_the_text_path_returns():
    a, model, drv = make(4, Vis())
    sim = fk.PluginSim(a)
    p = img_prompt()
    i, _ = prefill_with(sim, p, 6, **media(p))
    sim.step()
    assert model.rope_shifts is not None
    while sim.reqs:
        sim.step()
    assert (
        not a._S_lane.any()
    )  # release_request zeroed the lane (the model still holds the stale array until the next round)
    t = sim.prefill([2, 3, 4, 5], 6)
    sim.step()
    assert model.rope_shifts is None and not model.round_shifts[-1].any() and not model.shift_calls[-1].any()
    n_calls = len(model.shift_calls)
    sim.step()
    assert len(model.shift_calls) == n_calls  # a text-only batch makes no further call
    # a request that finished but was not released yet: its row is dead (start_pos -1), the parked dummy round runs at PARK_POS = 0 and must not see S
    p2 = img_prompt()
    j, _ = prefill_with(sim, p2, 50, **media(p2))
    lane_j = a.lanes.lane[j.slot]
    tokens, sp = torch.zeros(4, 2, dtype=torch.int32), torch.full((4, 2), -1, dtype=torch.int32)
    nv, ac = torch.zeros(4, dtype=torch.int32), torch.ones(4, dtype=torch.int32)
    a.decode_forward(tokens, sp, spec_mode="argmax_ids", num_valid_drafts=nv, accepted_counts=ac)  # every row dead
    assert a._S_lane[lane_j] == S and not model.round_shifts[-1].any()


def test_a_text_only_engine_never_touches_the_shift_surface():
    model = fk.FakeMtp(4)  # no set_rope_shifts / rope_shifts at all
    a = ad.Qwen4MTPForCausalLM(model, fk.FakeDriver(model), None, 4, 8192, mrope=True, ms_cls=None)
    sim = fk.PluginSim(a)
    r = sim.prefill([5, 6, 7, 8, 9], 30)
    while sim.reqs:
        sim.step()
    assert r.out == fk.chain([5, 6, 7, 8, 9], 30)


def test_rope_deltas_all_users_is_a_cross_check_never_a_source(expect_error):
    a, model, drv = make(4, Vis())
    sim = fk.PluginSim(a)
    p = img_prompt()
    i, _ = prefill_with(sim, p, 40, **media(p))
    tokens, sp = torch.zeros(4, 2, dtype=torch.int32), torch.full((4, 2), -1, dtype=torch.int32)
    tokens[0, 0], sp[0, 0] = i.x, i.pos
    nv, ac = torch.zeros(4, dtype=torch.int32), torch.ones(4, dtype=torch.int32)
    kw = dict(spec_mode="argmax_ids", num_valid_drafts=nv, accepted_counts=ac)
    a.decode_forward(
        tokens, sp, rope_deltas_all_users=[-S], **kw
    )  # decode_forward flushes the previous pending round itself
    a.decode_forward(tokens, sp, rope_deltas_all_users=None, **kw)
    a.decode_forward(tokens, sp, rope_deltas_all_users=[None], **kw)
    with expect_error(ValueError, "rope delta"):
        a.decode_forward(tokens, sp, rope_deltas_all_users=[-100], **kw)


@pytest.mark.parametrize(
    "vision, extra, err",
    [
        (None, {}, ad.Qwen4RequestError),  # text entry: media refused
        (Vis(), {"pixel_values_videos": [[torch.zeros(4, 4)]]}, ad.Qwen4RequestError),  # video
        (Vis(), {"input_features": [[torch.zeros(4, 4)]]}, ad.Qwen4RequestError),  # audio
        (Vis(fail_encode=True), {}, ad.Qwen4RequestError),
        (Vis(fail_build=True), {}, ad.Qwen4RequestError),
    ],
)
def test_media_the_entry_cannot_serve_is_a_4xx_before_any_lane_is_touched(vision, extra, err, expect_error):
    a, model, drv = make(4, vision)
    sim = fk.PluginSim(a)
    p = img_prompt()
    kw = {**media(p), **extra}
    with expect_error(err, None):
        prefill_with(sim, p, 10, **kw)
    assert drv.vlog == [] and not drv.bound and not a._S_lane.any() and not a._tags


def test_two_images_in_one_row_and_a_placeholder_mismatch():
    """Two images in one row are served: the plan maps both runs to their items' features in prompt order."""
    a, model, drv = make(4, Vis())
    sim = fk.PluginSim(a)
    p = img_prompt(start=6, pads=8)  # run 1: 8 pads
    p = p[:20] + [PAD] * 6 + p[20:]  # run 2: 6 pads, later in the same prompt
    pads = [i for i, t in enumerate(p) if t == PAD]
    kw = dict(
        pixel_values=[[torch.zeros(4 * 8, 1536, dtype=torch.bfloat16), torch.zeros(4 * 6, 1536, dtype=torch.bfloat16)]],
        image_grid_thw=[[torch.tensor([1, 4, 8]), torch.tensor([1, 4, 6])]],
        mm_placeholder_offsets=[[pads[0], pads[8]]],
        mm_placeholder_lengths=[[8, 6]],
        mm_identifiers=[["h0", "h1"]],
    )
    r, deltas = prefill_with(sim, p, 10, **kw)
    assert deltas.tolist() == [-S]
    drv.vlog.clear()  # the success case above leaves its bind; the mismatch below must stop before any bind
    one = img_prompt()  # the placeholder mismatch is checked on a single-image prompt
    bad = media(one)
    bad["mm_placeholder_offsets"] = [
        [0]
    ]  # the processor and the encoder disagree: engine-state error (500), not a client fault
    try:
        prefill_with(sim, one, 10, **bad)
    except ValueError as e:
        assert not isinstance(e, ad.Qwen4RequestError) and drv.vlog == []
    else:
        raise AssertionError("a placeholder mismatch must raise")


VS_TOK, VE_TOK, VPAD = 980, 981, 991  # the toy vision_start / vision_end / video-pad ids (outside the text ids)


def test_a_video_request_is_served_with_its_frames_in_prompt_order():
    """A video item: per-frame pad runs, one tower call per item, features placed in prompt order."""
    a, model, drv = make(4, Vis())
    sim = fk.PluginSim(a)
    t, h, w = 3, 4, 4  # 3 frames of 4 merged tokens each
    k = h * w // 4
    p = [1 + (i * 7) % 900 for i in range(6)]
    for f in range(t):  # the processor's per-frame placeholder: timestamp text, vision_start, pads, vision_end
        p += [900 + f, VS_TOK] + [VPAD] * k + [VE_TOK]
    p += [1 + (i * 11) % 900 for i in range(8)]
    kw = dict(
        # The real runner always emits its base image fields; a video feature has no image payload.
        pixel_values=[[None]],
        image_grid_thw=[[None]],
        pixel_values_videos=[[torch.zeros(t * h * w, 1536, dtype=torch.bfloat16)]],
        video_grid_thw=[[torch.tensor([t, h, w])]],
        mm_placeholder_offsets=[[6]],
        mm_placeholder_lengths=[[len(p) - 6 - 8]],
        mm_identifiers=[["v0"]],
    )
    r, deltas = prefill_with(sim, p, 10, **kw)
    assert deltas.tolist() == [-S]
    ((user, vp),) = drv.vlog
    assert vp.lanes == [i for i, tok in enumerate(p) if tok == VPAD]
    # one tower call for the video item, its grid is the video grid
    assert len(a.vision.encoded) == 1 and a.vision.encoded[0][1] == [t, h, w]


def test_an_image_and_video_request_skips_the_runners_cross_modality_holes():
    """The runner aligns both modalities' fields with both features; only the real payload pairs are items."""
    a, model, drv = make(4, Vis())
    sim = fk.PluginSim(a)
    image = img_prompt()
    video = []
    for f in range(2):
        video += [900 + f, VS_TOK] + [VPAD] * 4 + [VE_TOK]
    p = image + video
    kw = dict(
        pixel_values=[[torch.zeros(4 * 8, 1536, dtype=torch.bfloat16), None]],
        image_grid_thw=[[torch.tensor([1, 4, 8]), None]],
        pixel_values_videos=[[None, torch.zeros(2 * 4 * 4, 1536, dtype=torch.bfloat16)]],
        video_grid_thw=[[None, torch.tensor([2, 4, 4])]],
        mm_placeholder_offsets=[[6, len(image)]],
        mm_placeholder_lengths=[[8, len(video)]],
        mm_identifiers=[["i0", "v0"]],
    )
    r, deltas = prefill_with(sim, p, 10, **kw)
    assert deltas.tolist() == [-S]
    assert [g for _, g in a.vision.encoded] == [[1, 4, 8], [2, 4, 4]]
    ((user, vp),) = drv.vlog
    assert vp.lanes == [i for i, tok in enumerate(p) if tok in (PAD, VPAD)]
    assert a.vision.built[0][1] == [(1, 4, 8), (1, 4, 4), (1, 4, 4)]


def test_a_bad_image_row_stops_the_whole_batch_before_the_text_row_is_prefilled(expect_error):
    a, model, drv = make(4, Vis(fail_build=True))
    p, t = img_prompt(), [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
    ]
    m = media(p)
    kw = {k: [v[0], None] for k, v in m.items()}  # row 0 image, row 1 text
    with expect_error(ad.Qwen4RequestError, None):
        a.prefill_forward(
            torch.tensor([p, t]),
            None,
            None,
            prompt_lens=np.array([30, 30]),
            start_pos=np.array([0, 0]),
            empty_slots=[0, 1],
            **kw,
        )
    assert drv.vlog == [] and not drv.bound


def test_a_failed_image_prefill_leaves_the_lane_unshifted(expect_error):
    a, model, drv = make(4, Vis())

    def boom(ids, tag, user=None, vision=None):
        raise RuntimeError("SP4 failure")

    drv.prefill_forward = boom
    p = img_prompt()
    with expect_error(RuntimeError, "SP4"):
        a.prefill_forward(
            torch.tensor([p]),
            None,
            None,
            prompt_lens=np.array([30]),
            start_pos=np.array([0]),
            empty_slots=[0],
            **media(p),
        )
    assert not a._S_lane.any() and not a._tags


def run_prefill(a, p, **kw):
    return a.prefill_forward(
        torch.tensor([p]), None, None, prompt_lens=np.array([len(p)]), start_pos=np.array([0]), empty_slots=[0], **kw
    )


def test_the_admission_check_runs_before_the_encoder_and_counts_the_placeholders(monkeypatch, caplog, expect_error):
    """D-348 / D-349 x vision: n of an image prompt is the EXPANDED length (placeholders included).  prefill_admissible and the 1..context-1 range run before ``_media``: an inadmissible prompt never reaches the (seconds-long) host tower."""
    vis = Vis()
    a, model, drv = make(4, vis)
    p = img_prompt(30)
    monkeypatch.setattr(
        ad, "prefill_admissible", lambda n, ctx, chunk=4096: "chunk 1: a device-op precondition" if n == 30 else None
    )
    with expect_error(ad.Qwen4RequestError, "prompt of 30 tokens cannot be prefilled: chunk 1"):
        run_prefill(a, p, **media(p))
    assert vis.encoded == [] and vis.built == [] and drv.vlog == [] and not a._S_lane.any()
    monkeypatch.undo()
    p = img_prompt(8192, start=100, pads=300)  # context - 1 is the last admissible n
    with expect_error(ad.Qwen4RequestError, "need 1..8191"):
        run_prefill(a, p, **media(p))
    assert vis.encoded == [] and drv.vlog == []


@pytest.mark.parametrize("n", [4097, 4098, 4099, 4100, 8191])
def test_long_image_prompts_are_admitted_by_the_real_planner_and_carry_their_shift(n, caplog):
    vis = Vis()
    a, model, drv = make(4, vis)
    p = img_prompt(n, start=100, pads=300)
    with caplog.at_level("INFO"):
        ids, deltas = run_prefill(a, p, **media(p))
    assert deltas.tolist() == [-S] and a._S_lane[a.lanes.lane[0]] == S and len(vis.built[0][0]) == n
    line = next(m for m in caplog.messages if m.startswith("[qwen4] vision "))
    assert (
        f"n={n} " in line
        and f"digest={ad.prompt_digest(p)}" in line
        and f"img_tokens={len(vis.built[0][2].lanes)} " in line
        and f"S={S} " in line
    )
    assert any(
        m.startswith("[qwen4] bind ") and f"n={n} " in m for m in caplog.messages
    )  # the bind line (pair, lane) of the same request


def test_a_text_only_prefill_logs_no_vision_line(caplog):
    a, model, drv = make(4, Vis())
    with caplog.at_level("INFO"):
        run_prefill(a, [3, 4, 5, 6, 7])
    assert not any("[qwen4] vision" in m for m in caplog.messages)
