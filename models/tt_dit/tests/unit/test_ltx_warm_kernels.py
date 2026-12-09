# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-only: warm_kernels compiles another shape's programs and leaves the warm shape exactly as it was.

The device is faked. The stages record whether compile-only and the trace prewarm were on, the scratch
modules record their loads, and a fake DiT lazy cache stands in for what a real run caches on live modules.
"""

from __future__ import annotations

import types

import pytest

import ttnn
from models.tt_dit.pipelines.events import DenoiseStep, SectionStart
from models.tt_dit.pipelines.ltx import pipeline_ltx_distilled as pld
from models.tt_dit.pipelines.ltx.pipeline_ltx_distilled import LTXDistilledPipeline
from models.tt_dit.utils import cache, scratch_state, tracing

WARM = (241, 704, 1280)  # the active (warm) shape
NEW = (145, 704, 1280)  # 6 s 720p: the scratch shape


class Stop(BaseException):
    """Like ltx-server's clean_stop.Yielded."""


class FakeTensor:
    def __init__(self, addr):
        self.addr = addr

    def buffer_address(self):
        return self.addr


class FakeModule:
    def __init__(self, name, children=()):
        self.name = name
        self._children = {c.name: c for c in children}
        self.loaded = False
        self.deallocated = 0
        self.cache = {}

    def named_children(self):
        yield from self._children.items()

    def is_loaded(self):
        return self.loaded

    def deallocate_weights(self):
        self.loaded = False
        self.deallocated += 1


class FakeTracer:
    def __init__(self):
        self.released = 0

    def release_trace(self):
        self.released += 1


@pytest.fixture
def device(monkeypatch):
    state = types.SimpleNamespace(compile_only=False, freed=[], released=[], tracers=[])
    monkeypatch.setattr(pld, "compile_only_supported", lambda: True)

    def set_compile_only(on):
        previous, state.compile_only = state.compile_only, on
        return previous

    monkeypatch.setattr(cache, "set_program_compile_only", set_compile_only)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: state.freed.append(t))
    monkeypatch.setattr(scratch_state, "_is_device_tensor", lambda v: isinstance(v, FakeTensor))
    monkeypatch.setattr(pld, "_dram_allocated", lambda mesh: 1000)
    monkeypatch.setattr(pld, "release_traced_functions", lambda m: state.released.append(m) or 0)
    monkeypatch.setattr(scratch_state, "Tracer", types.SimpleNamespace(_instances=state.tracers))
    monkeypatch.setattr(scratch_state, "_TRACED_WRAPPERS", [])
    monkeypatch.delenv("LTX_KF_TRACE_PAD", raising=False)
    monkeypatch.delenv("LTX_KF_APPEND_TOKEN", raising=False)
    return state


def _pipe(state, *, image_conditioning=False):
    pipe = object.__new__(LTXDistilledPipeline)
    pipe.mesh_device = object()
    pipe.dynamic_load = False
    pipe.in_channels = 4
    pipe.fps = 24.0
    pipe.gemma_encoder_pair = types.SimpleNamespace(sequence_length=4, video_dim=8, audio_dim=8)
    pipe.transformer = types.SimpleNamespace(image_conditioning=image_conditioning)
    block = FakeModule("block0")
    block.cache["kept"] = FakeTensor(7)
    pipe.transformer_states = [types.SimpleNamespace(model=FakeModule("dit", [block]))]
    pipe.ccl_manager = types.SimpleNamespace(_ping_pong_buffer_cache={}, _mm_progress_counters_buffer=None)
    pipe.vae_ccl_manager = pipe.audio_ccl_manager = None
    pipe.upsampler, pipe._upsampler_nf = FakeModule("live_up"), WARM[0]
    pipe.vae_decoder, pipe._vae_decoder_nf = FakeModule("live_vae"), WARM[0]
    pipe.upsampler.loaded = pipe.vae_decoder.loaded = True
    pipe._t12_io = {"io": object()}
    pipe._init_num_frames, pipe._init_height, pipe._init_width = WARM
    pipe._shape_suffix = ""
    # The records live off the pipeline: warm_kernels' snapshot puts the pipeline's own lists back.
    state.ran, state.scratch = [], []

    def new_module(kind):
        def make(nf):
            m = FakeModule(f"scratch_{kind}_{nf}")
            state.scratch.append(m)
            return m

        return make

    def load(attr):
        def run():
            assert not cache.device_dispatch_off() and not state.compile_only, "weights load with dispatch on"
            getattr(pipe, attr).loaded = True

        return run

    def stage(name):
        def run(*args, **kwargs):
            shape = (pipe._init_num_frames, pipe._init_height, pipe._init_width)
            state.ran.append((name, shape, state.compile_only, tracing._kernel_prewarm_capturing, kwargs))
            assert pipe._t12_io is None

        return run

    def denoise(*args, **kwargs):
        stage("denoise")(*args, **kwargs)
        # A lazy cache the run builds on a live module and on the CCL manager: undone afterwards.
        block.cache[f"lazy{len(state.ran)}"] = FakeTensor(100 + len(state.ran))
        pipe.ccl_manager._ping_pong_buffer_cache[len(state.ran)] = FakeTensor(200 + len(state.ran))
        pipe.ccl_manager._mm_progress_counters_buffer = FakeTensor(300)
        state.tracers.append(FakeTracer())
        for i in range(2):
            pipe._step_done(i + 1, 2, 0.5)

    pipe._new_upsampler = new_module("up")
    pipe._new_vae_decoder = new_module("vae")
    pipe._prepare_upsampler = load("upsampler")
    pipe._prepare_vae = load("vae_decoder")
    pipe._denoise_no_guidance = denoise
    pipe._warmup_upsample = stage("upsample")
    pipe._warmup_decode = stage("decode")
    return pipe, block


def _active(pipe):
    return {a: getattr(pipe, a) for a in pipe._SHAPE_SLOT_ATTRS}


def _assert_untouched(pipe, block, before, state):
    after = _active(pipe)
    assert all(after[a] is before[a] for a in before), {a: after[a] for a in before if after[a] is not before[a]}
    assert pipe.upsampler.loaded and pipe.vae_decoder.loaded
    assert pipe.upsampler.deallocated == pipe.vae_decoder.deallocated == 0
    assert set(block.cache) == {"kept"}
    assert pipe.ccl_manager._ping_pong_buffer_cache == {}
    assert pipe.ccl_manager._mm_progress_counters_buffer is None
    assert all(t.addr != 7 for t in state.freed), "a tensor the warm shape keeps was freed"
    assert all(m.deallocated == 1 and not m.loaded for m in state.scratch)
    assert state.released == state.scratch
    assert all(t.released == 1 for t in state.tracers)
    assert not state.compile_only and not cache.device_dispatch_off()
    assert tracing._kernel_prewarm_capturing is False


def test_warm_kernels_compiles_scratch_shape_and_leaves_warm_shape(device):
    pipe, block = _pipe(device)
    before = _active(pipe)
    out = pipe.warm_kernels(*NEW)
    _assert_untouched(pipe, block, before, device)
    assert out["shape"] == NEW and out["dram_delta"] == 0
    assert [m.name for m in device.scratch] == ["scratch_up_145", "scratch_vae_145"]
    # Every stage ran at the scratch shape, compile-only, with traced calls staging only.
    assert [r[0] for r in device.ran] == ["denoise", "upsample", "denoise", "decode"]
    assert all(r[1] == NEW and r[2] and r[3] for r in device.ran)
    s1, s2 = device.ran[0][4], device.ran[2][4]
    assert (s1["height"], s1["width"], s2["height"], s2["width"]) == (352, 640, 704, 1280)
    assert "initial_video_latent" in s2 and "initial_video_latent" not in s1
    assert not s1.get("traced") and not s2.get("traced")
    # The lazy caches' tensors were freed: two DiT entries, two CCL ping-pong buffers, one counters buffer.
    assert sorted(t.addr for t in device.freed) == [101, 103, 201, 203, 300]


def test_stop_between_steps_cleans_up(device):
    pipe, block = _pipe(device)
    before = _active(pipe)
    seen = []

    def on_event(ev):
        seen.append(ev)
        if isinstance(ev, DenoiseStep) and len([e for e in seen if isinstance(e, DenoiseStep)]) == 2:
            raise Stop(ev)

    with pytest.raises(Stop):
        pipe.warm_kernels(*NEW, on_event=on_event)
    assert isinstance(seen[0], SectionStart) and seen[0].name == "warm_kernels:s1:scalar"
    assert [r[0] for r in device.ran] == ["denoise"]
    _assert_untouched(pipe, block, before, device)
    assert pipe._on_event is None


def test_image_capable_pipeline_warms_frame0_family(device):
    pipe, block = _pipe(device, image_conditioning=True)
    pipe.warm_kernels(*NEW)
    conds = [r[4]["image_conds"] for r in device.ran if r[0] == "denoise"]
    assert [c is None for c in conds] == [True, False, True, False]
    assert conds[1][0][1].shape == (1, 4, 1, 11, 20)  # frame 0 at the stage-1 half-res latent grid (352x640 / 32)


def test_keyframe_worker_warms_its_padded_anchor_shape(device, monkeypatch):
    monkeypatch.setenv("LTX_KF_TRACE_PAD", "1")
    monkeypatch.setenv("LTX_KF_APPEND_TOKEN", "1")
    monkeypatch.setenv("LTX_KF_TRACE_ANCHORS", "18")
    pipe, block = _pipe(device, image_conditioning=True)
    out = pipe.warm_kernels(*NEW)
    assert out["shape"] == (NEW[0] + 8, NEW[1], NEW[2])
    denoises = [r for r in device.ran if r[0] == "denoise"]
    assert len(denoises) == 2  # the keyframe family only; no separate frame-0 family
    assert all(r[4]["image_conds"][0][0] == 18 for r in denoises)


def test_warm_shape_is_skipped(device):
    pipe, block = _pipe(device)
    assert pipe.warm_kernels(*WARM)["skipped"] == "warm shape"
    assert device.ran == [] and device.scratch == []


@pytest.mark.parametrize("why", ["no_runtime", "dynamic_load", "exclusive_vae", "diffusion_decoder"])
def test_refuses_what_it_cannot_do_safely(device, monkeypatch, why):
    pipe, block = _pipe(device)
    if why == "no_runtime":
        monkeypatch.setattr(pld, "compile_only_supported", lambda: False)
    elif why == "dynamic_load":
        pipe.dynamic_load = True
    elif why == "exclusive_vae":
        pipe.vae_decoder.requires_exclusive_residency = True
    else:
        pipe._diffusion_decoder = object()
    with pytest.raises(RuntimeError):
        pipe.warm_kernels(*NEW)
    assert device.ran == [] and device.scratch == []


def test_device_dispatch_off_tracks_compile_only(monkeypatch):
    monkeypatch.setattr(cache, "set_program_compile_only", lambda on: False)
    assert not cache.device_dispatch_off()
    with cache.program_compile_only(True):
        assert cache.device_dispatch_off()
        with cache.program_compile_only(False):
            assert not cache.device_dispatch_off()
        assert cache.device_dispatch_off()
    assert not cache.device_dispatch_off()


def test_scratch_snapshot_restores_attrs_and_contents(device):
    root = types.SimpleNamespace(a=1, d={"k": FakeTensor(1)}, l=[FakeTensor(2)], t=FakeTensor(3))
    d, l = root.d, root.l
    snap = scratch_state.ScratchSnapshot([root, root])
    root.a = 2
    root.new = FakeTensor(10)
    root.t = FakeTensor(11)
    root.d["k2"] = FakeTensor(12)
    root.l.append(FakeTensor(13))
    root.l.append(root.d["k"])  # a kept tensor re-referenced: not freed
    del root.a
    out = snap.restore()
    assert root.a == 1 and not hasattr(root, "new") and root.d is d and root.l is l
    assert set(root.d) == {"k"} and len(root.l) == 1 and root.t.addr == 3
    assert sorted(t.addr for t in device.freed) == [10, 11, 12, 13]
    assert out == {"tracers_released": 0, "tensors_freed": 4}


def test_a_failing_cleanup_step_still_puts_the_warm_shape_back(device):
    pipe, block = _pipe(device)
    before = _active(pipe)
    pipe._new_upsampler = lambda nf: types.SimpleNamespace(
        is_loaded=lambda: True, deallocate_weights=lambda: 1 / 0, named_children=lambda: iter(()), loaded=False
    )
    pipe._prepare_upsampler = lambda: None
    out = pipe.warm_kernels(*NEW)
    assert any("ZeroDivisionError" in e for e in out["cleanup_errors"])
    after = _active(pipe)
    assert all(after[a] is before[a] for a in before)
    assert set(block.cache) == {"kept"} and pipe.ccl_manager._ping_pong_buffer_cache == {}
    assert not cache.device_dispatch_off() and tracing._kernel_prewarm_capturing is False


def test_scratch_snapshot_restores_an_ordered_dict(device):
    from collections import OrderedDict

    root = types.SimpleNamespace(c=OrderedDict(a=FakeTensor(1)))
    c = root.c
    snap = scratch_state.ScratchSnapshot([root])
    root.c.move_to_end("a")
    root.c["b"] = FakeTensor(2)
    snap.restore()
    assert root.c is c and list(root.c) == ["a"] and [t.addr for t in device.freed] == [2]
