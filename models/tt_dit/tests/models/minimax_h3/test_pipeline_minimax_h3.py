# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""End-to-end `t2va` quality gate, swept over the published working points.

Six aspect ratios (21:9 .. 9:16) x three durations (5 / 10 / 15 s), 50 steps. The canvas comes from
`resolve_canvas_size` -- short edge 768 from 16:9 through 9:16, ~1 MPix for wider -- and the frame
count from `align_num_frames`, so neither is tabulated here. Each case writes its own artifact stem,
so a sweep does not overwrite itself.

Pipeline wall-clock lives in `test_performance_minimax_h3.py`. Sanity, seam, CLIP, and reminder logs
are silent unless `H3_LOG_QUALITY=1`.
"""

from __future__ import annotations

import os

import pytest
from loguru import logger

import ttnn

from ....models.transformers.minimax_h3.length_classes import length_class
from ....pipelines.minimax_h3 import pipeline_minimax_h3
from ....pipelines.minimax_h3.packing import MINIMAX_H3_FPS, resolve_canvas_size
from ....pipelines.minimax_h3.pipeline_minimax_h3 import (
    _AUDIO_T_FACTOR_ENV,
    _DIT_FSDP_ENV,
    _DYNAMIC_LENGTH_ENV,
    _PRESETS_BH,
    _PRESETS_WH,
    MINIMAX_H3_TRACE_REGION_BYTES,
    MiniMaxH3Pipeline,
    _check_tp_sp,
    _DenoisePath,
    _resolve_audio_t_shard,
    _resolve_denoise_path,
    _resolve_dit_fsdp,
    _resolve_encoder_dynamic_length,
    _resolve_max_sequence_length,
    validate_bucket_ladder,
)
from ....pipelines.minimax_h3.pipeline_minimax_h3_pdd import MiniMaxH3PDDPipeline
from ....pipelines.minimax_h3.policy import align_num_frames, get_num_frames
from ....pipelines.pipeline_api import MissingPresetError
from ....utils.test import preset_row
from ..wan2_2.common import check_output_sanity
from .common import GALAXY_MESHES, MESH_4X8_LINE, MESH_4X8_RING, MESH_4X32_RING
from .common_av import (
    CALIBRATED_FOX_PROMPT,
    artifact_dir,
    assert_generation_ok,
    check_audio_sanity,
    check_av_sync,
    check_spatial_seams,
    check_written_file,
    gate_clip,
    gate_vbench,
    is_host,
    log_quality,
    log_quality_warning,
    log_spectral_flatness,
    quality_logs_enabled,
    run_warm_generation,
    to_uint8_frames,
    weights_dir,
    write_artifacts,
)

NUM_INFERENCE_STEPS = 50
SEED = 0

# The published working points: short edge 768 from 16:9 through 9:16, and ~1 MPix for anything
# wider. `resolve_canvas_size` already implements exactly that (768 short edge, area capped at
# 768*1344, both axes snapped to 32), so the canvas is derived rather than tabulated here --
# 21:9 lands on 672x1536, which is the documented example.
ASPECT_RATIOS = [(21, 9), (16, 9), (4, 3), (1, 1), (3, 4), (9, 16)]
DURATIONS_S = [5, 10, 15]


# calibrated 2026-08-04, fox prompt, seed 0 (single sample; margins are generous)
VBENCH_THRESHOLDS = {
    "subject_consistency": 0.95,
    "background_consistency": 0.95,
    "motion_smoothness": 0.97,
    "dynamic_degree": 1.0,
    "imaging_quality": 0.64,
}
CLIP_THRESHOLD = 33.0  # calibrated 2026-08-04, fox prompt, seed 0

# tier-6 thresholds are calibrated against this exact prompt; swapping it invalidates both bars.
PROMPT = CALIBRATED_FOX_PROMPT

SWEEP = [
    pytest.param(ratio, seconds, id=f"{ratio[0]}x{ratio[1]}_{seconds}s")
    for seconds in DURATIONS_S
    for ratio in ASPECT_RATIOS
]


# Pure (no-device) coverage for the audio T-shard resolver: axis selection, tie-break, 8->4->1 fallback.
@pytest.mark.parametrize(
    ("requested", "mesh_shape", "tp_axis", "sp_axis", "expected"),
    [
        (8, (4, 8), 0, 1, (8, 1)),  # factor 8 -> size-8 SP axis
        (8, (8, 4), 1, 0, (8, 0)),  # reversed 8x4 -> size-8 axis 0
        (4, (4, 8), 0, 1, (4, 0)),  # factor 4 -> size-4 TP axis
        (8, (4, 32), 0, 1, (4, 0)),  # no size-8 axis -> fall back to 4
        (8, (1, 1), 0, 1, (1, None)),  # single device -> unsharded
        (4, (4, 4), 0, 1, (4, 0)),  # equal axes -> prefer TP
        (1, (4, 8), 0, 1, (1, None)),  # explicit unsharded
        (2, (4, 8), 0, 1, (1, None)),  # below the 4/8 chain -> unsharded
        (32, (4, 32), 0, 1, (32, 1)),  # opt-in 32 on a quad -> the 32-wide inter-host axis
        (32, (4, 8), 0, 1, (8, 1)),  # requesting 32 on a single galaxy -> falls to 8
    ],
)
def test_resolve_audio_t_shard(requested, mesh_shape, tp_axis, sp_axis, expected):
    assert _resolve_audio_t_shard(requested, mesh_shape, tp_axis, sp_axis) == expected


def test_check_tp_sp(expect_error):
    _check_tp_sp((4, 0), (8, 1), (4, 8))
    with expect_error(ValueError, "different mesh axes"):
        _check_tp_sp((4, 0), (4, 0), (4, 8))
    with expect_error(ValueError, "must each span"):
        _check_tp_sp((4, 0), (4, 1), (4, 8))


# Pure (no-device) coverage of the pipeline config: the MINIMAX_H3_* layer, the device params read from it, and the
# shapes and chips without a preset.
_ENV_SWITCHES = (
    "MINIMAX_H3_TOPOLOGY",
    _DYNAMIC_LENGTH_ENV,
    _DIT_FSDP_ENV,
    _AUDIO_T_FACTOR_ENV,
    "MINIMAX_H3_AUDIO_T_SHARD",
)


@pytest.fixture
def chip(monkeypatch):
    """`chip(True)`: Blackhole, `False`: Wormhole, `None`: neither; no MINIMAX_H3_* switch set."""
    for name in _ENV_SWITCHES:
        monkeypatch.delenv(name, raising=False)

    def set_chip(blackhole):
        monkeypatch.setattr(pipeline_minimax_h3, "is_blackhole", lambda: blackhole is True)
        monkeypatch.setattr(pipeline_minimax_h3, "is_wormhole_b0", lambda: blackhole is False)
        monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: blackhole is True)
        monkeypatch.setattr(ttnn, "get_arch_name", lambda: "quasar")

    return set_chip


def test_env_switches_sit_between_the_table_and_the_caller(chip, monkeypatch, expect_error):
    chip(True)
    config = MiniMaxH3Pipeline.get_pipeline_config((4, 8))
    assert (config["task"], config["topology"], config["dynamic_length"]) == ("t2va", ttnn.Topology.Ring, True)
    assert "is_fsdp" not in config and "audio_t_factor" not in config
    for name, value in zip(_ENV_SWITCHES, ("linear", "0", "1", "32", "1")):
        monkeypatch.setenv(name, value)
    config = MiniMaxH3Pipeline.get_pipeline_config((4, 8))
    assert config["topology"] == ttnn.Topology.Linear and config["dynamic_length"] is False
    assert config["is_fsdp"] is True and config["audio_t_factor"] == 32 and config["audio_t_shard"] is True
    # the caller wins over every switch
    config = MiniMaxH3Pipeline.get_pipeline_config(
        (4, 8), topology=ttnn.Topology.Ring, dynamic_length=True, is_fsdp=False, audio_t_factor=8
    )
    assert config["topology"] == ttnn.Topology.Ring and config["dynamic_length"] is True
    assert config["is_fsdp"] is False and config["audio_t_factor"] == 8
    # the device params read the same config
    linear = MiniMaxH3Pipeline.get_pipeline_config((4, 8))
    assert MiniMaxH3Pipeline.get_device_params((4, 8), linear)["fabric_config"] == ttnn.FabricConfig.FABRIC_1D
    for name, bad in (("MINIMAX_H3_TOPOLOGY", "mesh"), (_DYNAMIC_LENGTH_ENV, "yes"), (_DIT_FSDP_ENV, "yes")):
        monkeypatch.setenv(name, bad)
        with expect_error(ValueError, name):
            MiniMaxH3Pipeline.get_pipeline_config((4, 8))
        monkeypatch.delenv(name)
    monkeypatch.setenv(_AUDIO_T_FACTOR_ENV, "thirty-two")
    with expect_error(ValueError, _AUDIO_T_FACTOR_ENV):
        MiniMaxH3Pipeline.get_pipeline_config((4, 8))


def test_device_params_follow_the_config(chip):
    chip(True)
    params = MiniMaxH3Pipeline.get_device_params((4, 8))
    assert params["fabric_config"] == ttnn.FabricConfig.FABRIC_1D_RING and params["l1_small_size"] == 65536
    assert params["trace_region_size"] == 0
    ref2va = MiniMaxH3Pipeline.get_pipeline_config((4, 8), task="ref2va")
    assert MiniMaxH3Pipeline.get_device_params((4, 8), ref2va)["l1_small_size"] == 16384
    line = MiniMaxH3Pipeline.get_pipeline_config((4, 8), topology=ttnn.Topology.Linear)
    assert MiniMaxH3Pipeline.get_device_params((4, 8), line)["fabric_config"] == ttnn.FabricConfig.FABRIC_1D
    # the quad traces its denoise, so it reserves the trace region
    assert MiniMaxH3Pipeline.get_device_params((4, 32))["trace_region_size"] == MINIMAX_H3_TRACE_REGION_BYTES
    chip(False)
    params = MiniMaxH3Pipeline.get_device_params((4, 8))
    assert params["l1_small_size"] == 32768 and params["fabric_router_config"].max_packet_payload_size_bytes == 4096


def test_shapes_and_chips_without_a_preset(chip, expect_error):
    chip(False)
    with expect_error(MissingPresetError, "4, 32"):
        MiniMaxH3Pipeline.get_pipeline_config((4, 32))
    chip(None)
    with expect_error(MissingPresetError, "Blackhole and Wormhole B0 only"):
        MiniMaxH3Pipeline.get_pipeline_config((4, 8))
    # a row on such a chip skips, so the test module still collects
    row = preset_row(MiniMaxH3Pipeline, (4, 8), config={"task": "t2va"}, id="4x8")
    assert any(mark.name == "skip" for mark in row.marks)


def test_pdd_configs_default_to_ref2va(chip):
    chip(True)
    assert MiniMaxH3Pipeline.get_pipeline_config((4, 8))["task"] == "t2va"
    assert MiniMaxH3PDDPipeline.get_pipeline_config((4, 8))["task"] == "ref2va"
    assert MiniMaxH3PDDPipeline.get_device_params((4, 8))["l1_small_size"] == 16384
    assert MiniMaxH3PDDPipeline._config_task(None) == "ref2va"
    assert MiniMaxH3Pipeline._config_task({"task": "ref2va"}) == "ref2va"


# Pure (no-device) coverage of which denoise path each config selects.
def _denoise_path(config, *, coresident=True):
    path = _resolve_denoise_path(config, coresident=coresident)
    return path.trace_denoise, path.bucket_denoise, path.dynamic_length


DYNAMIC, BUCKETED, TRACED, UNBUCKETED = (False, False, True), (False, True, False), (True, True, False), (False,) * 3


def test_resolve_denoise_path_bh_4x8(chip, monkeypatch, expect_error):
    chip(True)
    bh = MiniMaxH3Pipeline.get_pipeline_config((4, 8))
    assert _denoise_path(bh) == DYNAMIC
    # dynamic_length chooses the path; the bucketed settings only tune that path
    assert _denoise_path({**bh, "dynamic_length": False}) == BUCKETED
    assert _denoise_path({**bh, "dynamic_length": False, "trace_denoise": True}) == TRACED
    assert _denoise_path({**bh, "dynamic_length": False, "bucket_denoise": False}) == UNBUCKETED
    assert _denoise_path({**bh, "trace_denoise": False}) == DYNAMIC
    # a dynamic config that also asks to trace or bucket the denoise is contradictory
    with expect_error(ValueError, "eager-only"):
        _denoise_path({**bh, "trace_denoise": True})
    with expect_error(ValueError, "both denoise paths"):
        _denoise_path({**bh, "bucket_denoise": True})
    # MINIMAX_H3_DYNAMIC_LENGTH: below the caller, above the table
    monkeypatch.setenv(_DYNAMIC_LENGTH_ENV, "0")
    assert _denoise_path(MiniMaxH3Pipeline.get_pipeline_config((4, 8))) == BUCKETED
    assert _denoise_path(MiniMaxH3Pipeline.get_pipeline_config((4, 8), dynamic_length=True)) == DYNAMIC
    monkeypatch.setenv(_DYNAMIC_LENGTH_ENV, "1")
    assert _denoise_path(MiniMaxH3Pipeline.get_pipeline_config((4, 8))) == DYNAMIC
    assert _denoise_path(MiniMaxH3Pipeline.get_pipeline_config((4, 8), dynamic_length=False)) == BUCKETED
    with expect_error(ValueError, "eager-only"):
        _denoise_path(MiniMaxH3Pipeline.get_pipeline_config((4, 8), trace_denoise=True))


def test_resolve_denoise_path_quad_and_wormhole(chip, monkeypatch, expect_error):
    chip(True)
    quad = MiniMaxH3Pipeline.get_pipeline_config((4, 32))
    # the quad stays bucketed, through its trace, which evicting stages drops
    assert _denoise_path(quad) == TRACED
    assert _denoise_path(quad, coresident=False) == UNBUCKETED
    # a dynamic quad config must give up the table's trace
    with expect_error(ValueError, "eager-only"):
        _denoise_path({**quad, "dynamic_length": True})
    assert _denoise_path({**quad, "dynamic_length": True, "trace_denoise": False}) == DYNAMIC
    monkeypatch.setenv(_DYNAMIC_LENGTH_ENV, "1")
    with expect_error(ValueError, "eager-only"):
        _denoise_path(MiniMaxH3Pipeline.get_pipeline_config((4, 32)))
    assert _denoise_path(MiniMaxH3Pipeline.get_pipeline_config((4, 32), trace_denoise=False)) == DYNAMIC
    assert _denoise_path(MiniMaxH3Pipeline.get_pipeline_config((4, 32), dynamic_length=False)) == TRACED
    # the Wormhole 4x8 is dynamic
    monkeypatch.delenv(_DYNAMIC_LENGTH_ENV)
    chip(False)
    wormhole = MiniMaxH3Pipeline.get_pipeline_config((4, 8))
    assert _denoise_path(wormhole) == DYNAMIC
    assert _denoise_path({**wormhole, "dynamic_length": False}) == BUCKETED
    monkeypatch.setenv(_DYNAMIC_LENGTH_ENV, "0")
    assert _denoise_path(MiniMaxH3Pipeline.get_pipeline_config((4, 8))) == BUCKETED


def test_resolve_max_sequence_length(expect_error):
    """Both paths size the K/V gather pair from the cap; the bucketed path serves every rung, so the cap may not
    sit below the top one."""
    ladder = _PRESETS_BH[(4, 8)]["bucket_ladder"]["t2va"]
    kw = dict(sp_alignment=256)
    assert _resolve_max_sequence_length(ladder, None, bucket_denoise=True, dynamic_length=False, **kw) == ladder[-1]
    assert _resolve_max_sequence_length(ladder, None, bucket_denoise=False, dynamic_length=True, **kw) == ladder[-1]
    assert _resolve_max_sequence_length(ladder, 37888, bucket_denoise=False, dynamic_length=True, **kw) == 37888
    assert _resolve_max_sequence_length(ladder, 37888, bucket_denoise=False, dynamic_length=False, **kw) == 37888
    with expect_error(ValueError, "below the top rung"):
        _resolve_max_sequence_length(ladder, ladder[-1] - 256, bucket_denoise=True, dynamic_length=False, **kw)
    with expect_error(ValueError, "multiple"):
        _resolve_max_sequence_length(ladder, 37889, bucket_denoise=False, dynamic_length=True, **kw)


def test_resolve_dit_fsdp(chip):
    chip(True)
    bh, quad = MiniMaxH3Pipeline.get_pipeline_config((4, 8)), MiniMaxH3Pipeline.get_pipeline_config((4, 32))
    chip(False)
    wormhole = MiniMaxH3Pipeline.get_pipeline_config((4, 8))
    assert "is_fsdp" not in bh and quad["is_fsdp"] is False  # the quad pins it off on both paths
    # dynamic ref2va shards the DiT; bucketed ref2va and dynamic t2va stay unsharded
    assert _resolve_dit_fsdp(bh, task="ref2va", dynamic_length=True) == (True, "dynamic ref2va")
    assert _resolve_dit_fsdp(bh, task="ref2va", dynamic_length=False) == (False, "default")
    assert _resolve_dit_fsdp(bh, task="t2va", dynamic_length=True) == (False, "default")
    # a config that sets it wins over the rule
    assert _resolve_dit_fsdp(quad, task="ref2va", dynamic_length=True) == (False, "config")
    assert _resolve_dit_fsdp({**bh, "is_fsdp": False}, task="ref2va", dynamic_length=True) == (False, "config")
    assert _resolve_dit_fsdp(wormhole, task="t2va", dynamic_length=False) == (True, "config")


def test_resolve_encoder_dynamic_length(chip):
    chip(True)
    bh, quad = MiniMaxH3Pipeline.get_pipeline_config((4, 8)), MiniMaxH3Pipeline.get_pipeline_config((4, 32))
    chip(False)
    wormhole = MiniMaxH3Pipeline.get_pipeline_config((4, 8))
    # on with `dynamic_length` on both Blackhole configs, for the t2va task (which serves fl2va too) only
    for config in (bh, quad):
        assert _resolve_encoder_dynamic_length(config, dynamic_length=True, task="t2va")
        assert not _resolve_encoder_dynamic_length(config, dynamic_length=False, task="t2va")
        assert not _resolve_encoder_dynamic_length(config, dynamic_length=True, task="ref2va")
    # off where the config does not enable it
    for config in (wormhole, {}, {**bh, "encoder_dynamic_length": False}):
        assert not _resolve_encoder_dynamic_length(config, dynamic_length=True, task="t2va")


# Pure (no-device) coverage for the per-mesh bucket ladders.
@pytest.mark.parametrize("task", ["t2va", "ref2va"])
def test_preset_bucket_ladder_is_aligned(task):
    preset = _PRESETS_BH[(4, 8)]
    validate_bucket_ladder(preset["bucket_ladder"][task], 8 * ttnn.TILE_SIZE)
    # dynamic by default; the ladder stays valid as the backup path (bucketed unless the config says otherwise) and
    # supplies the admission cap
    assert preset["dynamic_length"] and "bucket_denoise" not in preset and not preset.get("trace_denoise")


@pytest.mark.parametrize("task", ["t2va", "ref2va"])
def test_quad_preset_bucket_ladder_is_aligned(task):
    validate_bucket_ladder(_PRESETS_BH[(4, 32)]["bucket_ladder"][task], 32 * ttnn.TILE_SIZE)


def test_presets_never_trace_a_dynamic_length():
    for presets in (_PRESETS_BH, _PRESETS_WH):
        for shape, preset in presets.items():
            assert not (preset.get("dynamic_length") and preset.get("trace_denoise")), shape
    # both 4x8 presets are dynamic by default; on the quad the eager step is slower than the trace, so it is opt-in
    assert not _PRESETS_BH[(4, 32)].get("dynamic_length") and _PRESETS_WH[(4, 8)]["dynamic_length"]


def test_denoise_path_name():
    """The construction log's name for each path."""
    assert _DenoisePath(False, False, True).name == "dynamic length"
    assert _DenoisePath(True, True, False).name == "bucketed, traced"
    assert _DenoisePath(False, True, False).name == "bucketed"
    assert _DenoisePath(False, False, False).name == "unbucketed"


# Pure (no-device) coverage of the dynamic-length padding and admission rule.
def test_dynamic_padded_length_admission(expect_error):
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.sp_factor, pipeline.dynamic_length, pipeline.max_sequence_length = 8, True, 120320
    pipeline._force_pad_to = None
    assert pipeline._padded_length(37749) == 37888  # 256-aligned, not a ladder rung
    assert pipeline._padded_length(120320) == 120320
    with expect_error(ValueError, "beyond the longest served packed length"):
        pipeline._padded_length(120321)
    pipeline._force_pad_to = 120320  # the warm-up's capacity point
    assert pipeline._padded_length(37749) == 120320
    pipeline._force_pad_to = 18944
    with expect_error(ValueError, "smaller than the packed length"):
        pipeline._padded_length(37749)


# The dynamic-length gate: one program set per length class must serve every length in it. The cheap form runs by
# default on the Blackhole 4x8 (`MINIMAX_H3_DYNAMIC_GATE=0` opts out); `=1` adds the hour-long full-warm form.
DYNAMIC_GATE_ENV = "MINIMAX_H3_DYNAMIC_GATE"
# (quiet warm, measured) durations inside each length class of `length_classes.py` at 16:9.
DYNAMIC_GATE_CLASS_POINTS_S = [(4, 5), (10, 15)]


def _ccl_pairs(pipeline) -> set:
    """The DiT CCL manager's cached ping-pong pairs (all-gather and reduce-scatter), by key: a request that
    allocated none leaves the set as it was."""
    return set(pipeline.ccl_manager._ping_pong_buffer_cache)


def _assert_no_denoise_misses(pipeline, warm_s: int, measured_s: int) -> None:
    misses = pipeline.last_program_cache_misses
    assert (
        misses["denoising"] == 0
    ), f"the {measured_s} s request compiled {misses['denoising']} denoise programs after the {warm_s} s warm: {misses}"


@pytest.mark.skipif(os.environ.get(DYNAMIC_GATE_ENV) != "1", reason=f"set {DYNAMIC_GATE_ENV}=1 to run")
@pytest.mark.timeout(5400)
@pytest.mark.parametrize(
    ("mesh_device", "device_params", "pipeline_config"),
    [MESH_4X8_RING, MESH_4X8_LINE, MESH_4X32_RING],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("encoder_dynamic_length", [None, False], ids=["encoder_default", "encoder_per_length"])
def test_prompt_encoder_warm_walk_leaves_no_program(mesh_device, pipeline_config, reset_seeds, encoder_dynamic_length):
    """The reduced prompt-encoder warm-up compiles everything the full layout x length product does, with the
    `dynamic_length` encoder and with one program set per length."""
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        pipeline_config={
            **pipeline_config,
            "dynamic_length": True,
            "trace_denoise": False,
            "trace_audio": False,
            **({} if encoder_dynamic_length is None else {"encoder_dynamic_length": encoder_dynamic_length}),
        },
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        vae_output_type="yuv420",
        warmup=False,
    )
    assert pipeline._reduced_prompt_warm
    pipeline._warm_prompt_encoder_envelope()
    warmed = mesh_device.num_program_cache_entries()
    pipeline._reduced_prompt_warm = False
    pipeline._warm_prompt_encoder_envelope()
    left = mesh_device.num_program_cache_entries() - warmed
    assert left == 0, f"the reduced warm-up left {left} programs for the full envelope to compile"


@pytest.mark.skipif(os.environ.get(DYNAMIC_GATE_ENV) == "0", reason=f"{DYNAMIC_GATE_ENV}=0 opts out of the gate")
@pytest.mark.timeout(5400)
@pytest.mark.parametrize(
    ("mesh_device", "device_params", "pipeline_config"),
    [MESH_4X8_RING, MESH_4X8_LINE, MESH_4X32_RING],
    indirect=["mesh_device", "device_params"],
)
def test_t2va_dynamic_length_zero_misses(mesh_device, pipeline_config, reset_seeds):
    """Per length class: one quiet request, then a measured one at a new padded length in the same class, which
    must add no denoise program. No init warm-up, so the class's first request is its only compile; audio is
    untraced because the tracer captures on its first call."""
    weights = weights_dir("transformer", "text_encoder", "vae", "audio_vae")
    height, width = resolve_canvas_size(16, 9)
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        pipeline_config={**pipeline_config, "dynamic_length": True, "trace_denoise": False, "trace_audio": False},
        weights_dir=weights,
        vae_output_type="yuv420",
        warmup=False,
    )
    assert pipeline.dynamic_length and not pipeline.bucket_denoise
    for warm_s, measured_s in DYNAMIC_GATE_CLASS_POINTS_S:
        with pipeline.quiet():
            pipeline(
                PROMPT, num_frames=get_num_frames(warm_s), height=height, width=width, num_inference_steps=3, seed=SEED
            )
        warm_rows = pipeline.last_seq_len.padded // pipeline.sp_factor
        pairs_after_warm = _ccl_pairs(pipeline)
        output = pipeline(
            PROMPT, num_frames=get_num_frames(measured_s), height=height, width=width, num_inference_steps=3, seed=SEED
        )
        measured_rows = pipeline.last_seq_len.padded // pipeline.sp_factor
        assert warm_rows != measured_rows, f"{warm_s} s and {measured_s} s both pad to {warm_rows} rows/device"
        assert length_class(warm_rows) == length_class(measured_rows), f"{warm_s} s and {measured_s} s span two classes"
        assert_generation_ok(output, align_num_frames(get_num_frames(measured_s)))
        _assert_no_denoise_misses(pipeline, warm_s, measured_s)
        # Persistent pairs (the quad) are sized at the row capacity, so a new length allocates none; the 4x8's
        # transient pairs are freed with each request.
        assert _ccl_pairs(pipeline) == pairs_after_warm, "the measured request allocated new CCL pairs"
    pipeline.release_traces()


@pytest.mark.skipif(
    os.environ.get(DYNAMIC_GATE_ENV) != "1",
    reason=f"the full-warm gate (init warm-up, then a cross-class measure) runs on request: set {DYNAMIC_GATE_ENV}=1",
)
@pytest.mark.timeout(7200)
@pytest.mark.parametrize(
    ("mesh_device", "device_params", "pipeline_config"),
    [MESH_4X8_RING, MESH_4X8_LINE],
    indirect=["mesh_device", "device_params"],
)
def test_t2va_dynamic_length_zero_misses_full_warm(mesh_device, pipeline_config, reset_seeds):
    """The served configuration: the init warm-up, a quiet 5 s request, then a measured 10 s one across the class
    boundary, which must add no denoise program."""
    weights = weights_dir("transformer", "text_encoder", "vae", "audio_vae")
    height, width = resolve_canvas_size(16, 9)
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        pipeline_config={**pipeline_config, "dynamic_length": True, "trace_denoise": False},
        weights_dir=weights,
        vae_output_type="yuv420",
    )
    assert pipeline.dynamic_length and not pipeline.bucket_denoise
    with pipeline.quiet():
        pipeline(PROMPT, num_frames=get_num_frames(5), height=height, width=width, num_inference_steps=3, seed=SEED)
    output = pipeline(
        PROMPT, num_frames=get_num_frames(10), height=height, width=width, num_inference_steps=3, seed=SEED
    )
    assert_generation_ok(output, align_num_frames(get_num_frames(10)))
    _assert_no_denoise_misses(pipeline, 5, 10)
    pipeline.release_traces()


@pytest.mark.timeout(7200)
@pytest.mark.parametrize(("aspect_ratio", "duration_s"), SWEEP)
@pytest.mark.parametrize(
    ("mesh_device", "device_params", "pipeline_config"), GALAXY_MESHES, indirect=["mesh_device", "device_params"]
)
def test_t2va_end_to_end(mesh_device, pipeline_config, reset_seeds, aspect_ratio, duration_s):
    weights = weights_dir("transformer", "text_encoder", "vae", "audio_vae")
    artifacts = artifact_dir("h3_t2va_artifacts")
    prompt = PROMPT

    HEIGHT, WIDTH = resolve_canvas_size(*aspect_ratio)
    NUM_FRAMES = get_num_frames(duration_s)
    # One artifact per working point, so a sweep does not overwrite itself.
    stem = f"t2va_{aspect_ratio[0]}x{aspect_ratio[1]}_{WIDTH}x{HEIGHT}_{duration_s}s"
    if is_host():
        logger.info(
            f"working point: {aspect_ratio[0]}:{aspect_ratio[1]} -> {WIDTH}x{HEIGHT}, {NUM_FRAMES} frames, {stem}"
        )

    # A missing dependency must report SKIPPED before the long generation, never silently pass as green.
    pytest.importorskip("open_clip", reason="the CLIP gate needs open_clip, which is not installed")

    if is_host() and not os.environ.get("TT_DIT_CACHE_DIR"):
        logger.warning(
            "TT_DIT_CACHE_DIR is unset, so every weight load reads safetensors and the run will take far longer."
        )

    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        pipeline_config=pipeline_config,
        weights_dir=weights,
        vae_output_type="float",
    )

    output = run_warm_generation(
        pipeline,
        prompt,
        num_frames=NUM_FRAMES,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        seed=SEED,
    )

    expected_frames = align_num_frames(NUM_FRAMES)
    log_quality(
        f"generated {output.num_frames} frames ({output.video_seconds:.3f} s) and "
        f"{output.audio_seconds:.3f} s of audio at {output.sampling_rate} Hz"
    )

    frames = to_uint8_frames(output)

    check_output_sanity(
        frames,
        num_frames=expected_frames,
        height=HEIGHT,
        width=WIDTH,
        log=quality_logs_enabled() and is_host(),
    )
    check_audio_sanity(
        output.audio,
        sampling_rate=output.sampling_rate,
        expected_seconds=expected_frames / MINIMAX_H3_FPS,
    )
    sync = check_av_sync(
        frames,
        output.audio,
        sampling_rate=output.sampling_rate,
        fps=MINIMAX_H3_FPS,
    )
    log_spectral_flatness(output.audio, sampling_rate=output.sampling_rate)

    # Boundaries from the VAE's own tile grid; re-deriving them with a wrong overlap gates non-boundaries.
    ratio = pipeline.vae_config.spatial_compression_ratio
    (y_starts, _, _), (x_starts, _, _) = pipeline.vae.decode_tile_grid(HEIGHT // ratio, WIDTH // ratio)
    check_spatial_seams(frames, vertical_boundaries=x_starts[1:], horizontal_boundaries=y_starts[1:])

    # Rank 0 alone writes and scores, and its outcome is held rather than raised: every other rank
    # goes straight to the barrier below, so a gate failure, a VBench `pytest.skip` or an artifact I/O
    # error raised here would leave them blocked and skip the trace release. `pytest.skip.Exception`
    # is named alongside `Exception` because `Skipped` does not derive from it.
    outcome: BaseException | None = None
    is_distributed = ttnn.using_distributed_env()
    if is_host():
        try:
            paths = write_artifacts(frames, output.audio.cpu().numpy(), output.sampling_rate, artifacts, stem=stem)
            check_written_file(paths, expected_frames, height=HEIGHT, width=WIDTH)

            # CLIP_THRESHOLD was measured at 16:9 / 5 s. Applying it across the sweep is an extrapolation,
            # but a generous one: the bar sits well under the calibrated point, and the score is a
            # prompt-alignment number rather than a resolution-dependent one. A prompt change would
            # invalidate it outright -- recalibrate before swapping PROMPT.
            gate_clip(frames, prompt, CLIP_THRESHOLD, stem)
            # RUN_VBENCH=0 drops the VBench gate. It needs its own interpreter (~/vbench_env, pinned to
            # numpy<2 / transformers 4.33), and without one `run_vbench` skips -- which marks the whole
            # test SKIPPED *after* the full generation, hiding the A/V results behind a non-result.
            # Off means "not measured": everything above still gates.
            if os.environ.get("RUN_VBENCH", "1") not in ("0", "false", "False"):
                gate_vbench(paths, prompt, VBENCH_THRESHOLDS, stem)
            else:
                log_quality_warning("RUN_VBENCH=0, so the VBench gate did not run; generative quality is UNMEASURED")

            log_quality(f"artifacts in {artifacts}: {sorted(p.name for p in artifacts.iterdir())}")
        except (Exception, pytest.skip.Exception) as exc:
            outcome = exc
    if is_distributed:
        ttnn.distributed_context_barrier()
    log_quality(
        "REMINDER: read the artifact rubric against these frames -- the seam and flicker scores above "
        "are statistics, and only looking at the output catches what they average away"
    )
    # Every rank, and before the fixture closes the mesh: a captured trace holds device buffers
    # for the request. Only the 4x32 preset traces, so this is a no-op at 4x8.
    pipeline.release_traces()
    # Now that every rank has resynchronised and released its trace, rank 0 reports. mpirun surfaces
    # a single failing rank as a failing job, so the run fails rather than hanging.
    if outcome is not None:
        raise outcome
    assert sync["video_seconds"] > 0
