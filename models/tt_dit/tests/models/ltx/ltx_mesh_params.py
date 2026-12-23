# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import os

import pytest

import ttnn
from models.tt_dit.pipelines.ltx.pipeline_ltx import LTXPipeline
from models.tt_dit.pipelines.ltx.pipeline_ltx_distilled import LTXDistilledPipeline
from models.tt_dit.pipelines.ltx.pipeline_ltx_one_stage import LTXOneStagePipeline
from models.tt_dit.utils.test import (
    REQ_EXACT,
    line_params_req_exact_devices,
    preset_row,
    ring_params_8k_req_exact_devices,
    ring_params_req_exact_devices,
)

_line = line_params_req_exact_devices
_ring = ring_params_req_exact_devices

_1x1sp0tp1nl1_line_is_fsdp0 = pytest.param(
    (1, 1), 0, 1, 1, {}, ttnn.Topology.Linear, False, id="1x1sp0tp1nl1_line_is_fsdp0"
)
_2x4sp0tp1nl1_line_is_fsdp1 = pytest.param(
    (2, 4), 0, 1, 1, _line, ttnn.Topology.Linear, True, id="2x4sp0tp1nl1_line_is_fsdp1"
)
_2x4sp1tp0nl1_line_is_fsdp1 = pytest.param(
    (2, 4), 1, 0, 1, _line, ttnn.Topology.Linear, True, id="2x4sp1tp0nl1_line_is_fsdp1"
)
# is_fsdp=False mirrors production BH 2x4 (dynamic_load path, not per-layer FSDP gathers)
_2x4sp1tp0nl2_line_is_fsdp0 = pytest.param(
    (2, 4), 1, 0, 2, _line, ttnn.Topology.Linear, False, id="2x4sp1tp0nl2_line_is_fsdp0"
)

# WH has 4 links.
_4x8sp1tp0nl4_ring_is_fsdp1 = pytest.param(
    (4, 8), 1, 0, 4, _ring, ttnn.Topology.Ring, True, id="4x8sp1tp0nl4_ring_is_fsdp1"
)
_4x8sp1tp0nl2_line_is_fsdp0 = pytest.param(
    (4, 8), 1, 0, 2, _line, ttnn.Topology.Linear, False, id="4x8sp1tp0nl2_line_is_fsdp0"
)
_4x8sp1tp0nl2_ring_is_fsdp0 = pytest.param(
    (4, 8), 1, 0, 2, _ring, ttnn.Topology.Ring, False, id="4x8sp1tp0nl2_ring_is_fsdp0"
)


# Pipeline rows: (mesh, the pipeline's device params, its pipeline config). Each row runs the same config on both chip
# types, so it overrides what differs from either one's preset.
# Traced rows reserve a trace region for both stage traces' command streams (~236 MB at 1080p,
# get_trace_buffers_size).
_trace = {**REQ_EXACT, "trace_region_size": 500_000_000}
# fabric_router_config (8 KB payload): the strided all-gather packs up to 4 bf16 tiles per fabric packet
_ring_trace = {**ring_params_8k_req_exact_devices, "trace_region_size": 500_000_000}
# Rows that run without the L1_SMALL pool the audio vocoder's conv taps need (deselected by the CI -k).
_no_l1_small = {**REQ_EXACT, "l1_small_size": 0}
# The WH 4x8 ring config's RingAttention otherwise hits a kernel code-size error; the larger worker L1 gives its
# command stream room.
_worker_l1 = {**_no_l1_small, "worker_l1_size": 1344544}
# The line-vs-ring experiment rows run Linear on a ring shape, so they open the Linear fabric.
_line_fabric = {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}

# dynamic_load=True only for the 2x4 (BH-like) configs — mirrors production, where 2x4 pages weights in/out
# (dynamic_load path) to avoid init-time DRAM OOM rather than per-layer FSDP gathers.
LTX_ONE_STAGE_MESH_PARAMS_DL = [
    preset_row(LTXOneStagePipeline, (2, 2), device=_no_l1_small, id="2x2sp0tp1nl2_line_is_fsdp1"),
    preset_row(
        LTXOneStagePipeline,
        (2, 4),
        device=_no_l1_small,
        config={"sp_axis": 0, "tp_axis": 1, "num_links": 1, "is_fsdp": True, "dynamic_load": True},
        id="2x4sp0tp1nl1_line_is_fsdp1",
    ),
    preset_row(
        LTXOneStagePipeline,
        (2, 4),
        device=_no_l1_small,
        config={"sp_axis": 1, "tp_axis": 0, "dynamic_load": True},
        id="2x4sp1tp0nl2_line_is_fsdp0",
    ),
    preset_row(
        LTXOneStagePipeline,
        (4, 8),
        device=_no_l1_small,
        config={"num_links": 4, "is_fsdp": True},
        id="4x8sp1tp0nl4_ring_is_fsdp1",
    ),
    # experiment: line vs ring
    preset_row(
        LTXOneStagePipeline,
        (4, 8),
        device=_line_fabric,
        config={"num_links": 2, "topology": ttnn.Topology.Linear},
        id="4x8sp1tp0nl2_line_is_fsdp0",
    ),
    preset_row(LTXOneStagePipeline, (4, 8), device=REQ_EXACT, config={"num_links": 2}, id="4x8sp1tp0nl2_ring_is_fsdp0"),
    preset_row(LTXOneStagePipeline, (4, 32), device=_no_l1_small, id="4x32sp1tp0nl2_ring_is_fsdp0"),
]
LTX_TWO_STAGES_MESH_PARAMS_DL = LTX_ONE_STAGE_MESH_PARAMS_DL

LTX_DISTILLED_MESH_PARAMS_DL = [
    preset_row(LTXDistilledPipeline, (2, 2), device=_no_l1_small, id="2x2sp0tp1nl2_line_is_fsdp1"),
    preset_row(
        LTXDistilledPipeline,
        (2, 4),
        device=_no_l1_small,
        config={"sp_axis": 0, "tp_axis": 1, "num_links": 1, "is_fsdp": True, "dynamic_load": True},
        id="2x4sp0tp1nl1_line_is_fsdp1",
    ),
    preset_row(
        LTXDistilledPipeline,
        (2, 4),
        device=_trace,
        config={"sp_axis": 1, "tp_axis": 0, "dynamic_load": True},
        id="2x4sp1tp0nl2_line_is_fsdp0",
    ),
    preset_row(
        LTXDistilledPipeline,
        (4, 8),
        device=_worker_l1,
        config={"num_links": 4, "dynamic_load": True, "is_fsdp": True},
        id="4x8sp1tp0nl4_ring_is_fsdp1",
    ),
    # experiment: line vs ring
    preset_row(
        LTXDistilledPipeline,
        (4, 8),
        device={**_trace, **_line_fabric},
        config={"num_links": 2, "topology": ttnn.Topology.Linear},
        id="4x8sp1tp0nl2_line_is_fsdp0",
    ),
    preset_row(
        LTXDistilledPipeline,
        (4, 8),
        device=_ring_trace,
        config={"num_links": 2},
        id="4x8sp1tp0nl2_ring_is_fsdp0",
    ),
    preset_row(LTXDistilledPipeline, (4, 32), device=_no_l1_small, id="4x32sp1tp0nl2_ring_is_fsdp0"),
]

# I2V chained t2v->i2v; both configs are traced. 4x8 Galaxy (ring):
# full-res 1088x1920 latent shards unevenly on the 4x8 mesh (s1 cond latent 17x30, full 34x60),
# so the VAE encoder fold + even-shard padding must handle non-mesh-aligned dims here — the 2x4
# loudbox shards evenly and never hits this, so it's kept as a distinct id.
LTX_DISTILLED_I2V_MESH_PARAMS_DL = [
    preset_row(
        LTXDistilledPipeline,
        (2, 4),
        device=_trace,
        config={"sp_axis": 1, "tp_axis": 0, "dynamic_load": True},
        id="2x4sp1tp0nl2_line_is_fsdp0",
    ),
    preset_row(
        LTXDistilledPipeline,
        (4, 8),
        device=_ring_trace,
        config={"num_links": 2},
        id="i2v_4x8sp1tp0nl2_ring_is_fsdp0",
    ),
]

# Two-stages (Pro) I2V smoke reuses the same geometry + device params as the distilled i2v chain
# (2x4 loudbox + 4x8 galaxy, traced + L1_SMALL for the audio vocoder), so the Pro-I2V leg can run on
# the single 4x8 galaxy in addition to the 2x4 loudbox.
LTX_TWO_STAGES_I2V_MESH_PARAMS_DL = LTX_DISTILLED_I2V_MESH_PARAMS_DL

# Audio-decode-only profiling: both configs are traced so LTX_TRACED=1 can capture the vocoder.
LTX_DISTILLED_AUDIO_MESH_PARAMS_DL = [
    preset_row(
        LTXDistilledPipeline,
        (2, 4),
        device=_trace,
        config={"sp_axis": 1, "tp_axis": 0, "dynamic_load": True},
        id="2x4sp1tp0nl2_line_is_fsdp0",
    ),
    # experiment: line vs ring
    preset_row(
        LTXDistilledPipeline,
        (4, 8),
        device={**_trace, **_line_fabric},
        config={"num_links": 2, "topology": ttnn.Topology.Linear},
        id="4x8sp1tp0nl2_line_is_fsdp0",
    ),
]

# No 1x1 config: real-grid shapes require SP padding, and video self-attention only masks
# padded keys via ring SDPA's logical_n (sp>1). Production never runs sp=1.
LTX_TRANSFORMER_MESH_PARAMS = [
    _2x4sp0tp1nl1_line_is_fsdp1,
    _2x4sp1tp0nl2_line_is_fsdp0,
    _4x8sp1tp0nl4_ring_is_fsdp1,
    _4x8sp1tp0nl2_ring_is_fsdp0,
    _4x8sp1tp0nl2_line_is_fsdp0,
]

LTX_ATTENTION_MESH_PARAMS = [
    _1x1sp0tp1nl1_line_is_fsdp0,
    _2x4sp0tp1nl1_line_is_fsdp1,
    _2x4sp1tp0nl1_line_is_fsdp1,
    _4x8sp1tp0nl4_ring_is_fsdp1,
    _4x8sp1tp0nl2_line_is_fsdp0,
]

# Upsampler uses VaeHWParallelConfig (h_axis, w_axis) instead of DiT sp/tp axes.
_2x4h0w1nl1_line = pytest.param(
    (2, 4), 0, 1, 1, {**_line, "trace_region_size": 23887872}, ttnn.Topology.Linear, id="2x4h0w1nl1_line"
)

_4x8h0w1nl2_line = pytest.param(
    (4, 8), 0, 1, 2, {**_line, "trace_region_size": 23887872}, ttnn.Topology.Linear, id="4x8h0w1nl2_line"
)

LTX_UPSAMPLER_MESH_PARAMS = [
    _2x4h0w1nl1_line,
    _4x8h0w1nl2_line,
]

# VAE decoder mesh params — multi-device configs for full LTXVideoDecoder parity.
# Format: (mesh_shape, h_axis, w_axis, num_links, device_params, topology)
_LTX_SKIP_SMALL_MESH_FABRIC = os.environ.get("LTX_VAE_FORCE_SMALL_MESH_FABRIC", "0") != "1"

_1x1h0w1nl1_line_vae = pytest.param(
    (1, 1),
    0,
    1,
    1,
    _line_fabric,
    ttnn.Topology.Linear,
    marks=pytest.mark.skipif(
        _LTX_SKIP_SMALL_MESH_FABRIC,
        reason="Known flaky fabric handshake on 1x1 mesh; set LTX_VAE_FORCE_SMALL_MESH_FABRIC=1 to force-run.",
    ),
    id="1x1h0w1nl1_line",
)

_2x4h0w1nl1_line_vae = pytest.param((2, 4), 0, 1, 1, _line_fabric, ttnn.Topology.Linear, id="2x4h0w1nl1_line")

_2x4h1w0nl1_line_vae = pytest.param((2, 4), 1, 0, 1, _line_fabric, ttnn.Topology.Linear, id="2x4h1w0nl1_line")

_1x8h0w1nl1_line_vae = pytest.param((1, 8), 0, 1, 1, _line_fabric, ttnn.Topology.Linear, id="1x8h0w1nl1_line")

_1x4h1w0nl1_line_vae = pytest.param(
    (1, 4),
    1,
    0,
    1,
    _line_fabric,
    ttnn.Topology.Linear,
    marks=pytest.mark.skipif(
        _LTX_SKIP_SMALL_MESH_FABRIC,
        reason="Known flaky fabric handshake on 1x4 mesh; set LTX_VAE_FORCE_SMALL_MESH_FABRIC=1 to force-run.",
    ),
    id="1x4h1w0nl1_line",
)

_4x8h0w1nl2_line_vae = pytest.param((4, 8), 0, 1, 2, _line_fabric, ttnn.Topology.Linear, id="4x8h0w1nl2_line")

LTX_VAE_DECODER_MESH_PARAMS = [
    _1x1h0w1nl1_line_vae,
    _2x4h0w1nl1_line_vae,
    _2x4h1w0nl1_line_vae,
    _1x8h0w1nl1_line_vae,
    _1x4h1w0nl1_line_vae,
    _4x8h0w1nl2_line_vae,
]

# Multi-device only (2K decode doesn't fit on a single device).
LTX_VAE_DECODER_MULTI_ONLY_MESH_PARAMS = [
    _2x4h0w1nl1_line_vae,
    _2x4h1w0nl1_line_vae,
    _4x8h0w1nl2_line_vae,
]

# Encoder production mesh (mirrors the I2V pipeline layout).
LTX_VAE_ENCODER_PROD_MESH_PARAMS = [
    _4x8h0w1nl2_line_vae,
]

# ---------------------------------------------------------------------------
# Audio mesh params — (mesh_device, mesh_shape, device_params, pipeline_config)
# Audio tests create a submesh from mesh_device using mesh_shape, hence the
# duplicate shape field.
# ---------------------------------------------------------------------------
_line_audio = {**_line, "l1_small_size": 32768}
_ring_audio = {**_ring, "l1_small_size": 32768}
_ring_trace_audio = {**_ring_audio, "trace_region_size": 300_000_000}

# is_fsdp / dynamic_load False on every row: main's audio tests discarded those columns (__init__'s defaults).
LTX_AUDIO_MESH_PARAMS_FULL = [
    pytest.param(
        (2, 2),
        (2, 2),
        _line_audio,
        LTXPipeline.get_pipeline_config(
            (2, 2), sp_axis=0, tp_axis=1, num_links=2, topology=ttnn.Topology.Linear, is_fsdp=False, dynamic_load=False
        ),
        id="2x2sp0tp1nl2_line_is_fsdp1",
    ),
    pytest.param(
        (2, 4),
        (2, 4),
        _line_audio,
        LTXPipeline.get_pipeline_config(
            (2, 4), sp_axis=0, tp_axis=1, num_links=1, topology=ttnn.Topology.Linear, is_fsdp=False, dynamic_load=False
        ),
        id="2x4sp0tp1nl1_line_is_fsdp1",
    ),
    pytest.param(
        (2, 4),
        (2, 4),
        _line_audio,
        LTXPipeline.get_pipeline_config(
            (2, 4), sp_axis=1, tp_axis=0, num_links=2, topology=ttnn.Topology.Linear, is_fsdp=False, dynamic_load=False
        ),
        id="2x4sp1tp0nl2_line_is_fsdp0",
    ),
    pytest.param(
        (4, 8),
        (4, 8),
        _ring_audio,
        LTXPipeline.get_pipeline_config(
            (4, 8), sp_axis=1, tp_axis=0, num_links=4, topology=ttnn.Topology.Ring, is_fsdp=False, dynamic_load=False
        ),
        id="4x8sp1tp0nl4_ring_is_fsdp1",
    ),
    pytest.param(
        (4, 8),
        (4, 8),
        _line_audio,
        LTXPipeline.get_pipeline_config(
            (4, 8), sp_axis=1, tp_axis=0, num_links=2, topology=ttnn.Topology.Linear, is_fsdp=False, dynamic_load=False
        ),
        id="4x8sp1tp0nl2_line_is_fsdp0",
    ),
    pytest.param(
        (4, 8),
        (4, 8),
        _ring_trace_audio,
        LTXPipeline.get_pipeline_config(
            (4, 8), sp_axis=1, tp_axis=0, num_links=2, topology=ttnn.Topology.Ring, is_fsdp=False, dynamic_load=False
        ),
        id="4x8sp1tp0nl2_ring_is_fsdp0",
    ),
    pytest.param(
        (4, 32),
        (4, 32),
        _ring_audio,
        LTXPipeline.get_pipeline_config(
            (4, 32), sp_axis=1, tp_axis=0, num_links=2, topology=ttnn.Topology.Ring, is_fsdp=False, dynamic_load=False
        ),
        id="4x32sp1tp0nl2_ring_is_fsdp0",
    ),
]
