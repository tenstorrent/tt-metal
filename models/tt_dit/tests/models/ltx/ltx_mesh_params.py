# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import os

import pytest

import ttnn
from models.tt_dit.pipelines.ltx.pipeline_ltx_distilled import LTXDistilledPipeline
from models.tt_dit.pipelines.ltx.pipeline_ltx_one_stage import LTXOneStagePipeline
from models.tt_dit.utils.test import REQ_EXACT, line_params_req_exact_devices, ring_params_req_exact_devices

_line = line_params_req_exact_devices
_ring = ring_params_req_exact_devices

_1x1sp0tp1nl1_line_is_fsdp0 = pytest.param(
    (1, 1), 0, 1, 1, {}, ttnn.Topology.Linear, False, id="1x1sp0tp1nl1_line_is_fsdp0"
)
_2x2sp0tp1nl2_line_is_fsdp1 = pytest.param(
    (2, 2), 0, 1, 2, _line, ttnn.Topology.Linear, True, id="2x2sp0tp1nl2_line_is_fsdp1"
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
_4x32sp1tp0nl2_ring_is_fsdp0 = pytest.param(
    (4, 32), 1, 0, 2, _ring, ttnn.Topology.Ring, False, id="4x32sp1tp0nl2_ring_is_fsdp0"
)


def _pipeline_param(param, dynamic_load, device_params, *, id=None, marks=()):
    """A pipeline row from a 7-field mesh param, yielding the pipeline signature
    (mesh_device, sp_axis, tp_axis, num_links, device_params, topology, is_fsdp, dynamic_load): its geometry with
    device_params replaced and dynamic_load appended. Optional id override for variants that need a distinct test id
    (e.g. the i2v prefix)."""
    v = param.values  # (mesh_shape, sp, tp, num_links, device_params, topology, is_fsdp)
    assert len(v) == 7, f"expected a 7-field mesh param, got {len(v)}: {param.id}"
    return pytest.param(*v[:4], device_params, *v[5:], dynamic_load, marks=[*param.marks, *marks], id=id or param.id)


# Pipeline rows take their pipeline's device params. Traced rows reserve a trace region for both stage traces'
# command streams (~236 MB at 1080p, get_trace_buffers_size).
_1d = ttnn.FabricConfig.FABRIC_1D
_trace = 500_000_000

_one_stage_2x2 = LTXOneStagePipeline.get_device_params((2, 2), **REQ_EXACT)
_one_stage_2x4 = LTXOneStagePipeline.get_device_params((2, 4), **REQ_EXACT)
_one_stage_4x8 = LTXOneStagePipeline.get_device_params((4, 8), **REQ_EXACT)
# experiment: line vs ring
_one_stage_4x8_line = LTXOneStagePipeline.get_device_params((4, 8), fabric_config=_1d, **REQ_EXACT)
_one_stage_4x32 = LTXOneStagePipeline.get_device_params((4, 32), **REQ_EXACT)

_distilled_2x2 = LTXDistilledPipeline.get_device_params((2, 2), **REQ_EXACT)
_distilled_2x4 = LTXDistilledPipeline.get_device_params((2, 4), **REQ_EXACT)
_distilled_2x4_traced = LTXDistilledPipeline.get_device_params((2, 4), trace_region_size=_trace, **REQ_EXACT)
_distilled_4x8 = LTXDistilledPipeline.get_device_params((4, 8), **REQ_EXACT)
_distilled_4x8_traced = LTXDistilledPipeline.get_device_params((4, 8), trace_region_size=_trace, **REQ_EXACT)
# experiment: line vs ring
_distilled_4x8_line_traced = LTXDistilledPipeline.get_device_params(
    (4, 8), fabric_config=_1d, trace_region_size=_trace, **REQ_EXACT
)
_distilled_4x32 = LTXDistilledPipeline.get_device_params((4, 32), **REQ_EXACT)
_bh_only = [
    pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="traced 4x8 ring decode is a Blackhole configuration")
]


def _distilled_param(param, dynamic_load, device_params, traced_by_default, **kwargs):
    """A distilled e2e row: a pipeline row plus whether it runs traced when LTX_TRACED is unset."""
    row = _pipeline_param(param, dynamic_load, device_params, **kwargs)
    return pytest.param(*row.values, traced_by_default, marks=row.marks, id=row.id)


# dynamic_load=True only for the 2x4 (BH-like) configs — mirrors production, where 2x4 pages weights in/out
# (dynamic_load path) to avoid init-time DRAM OOM rather than per-layer FSDP gathers.
LTX_ONE_STAGE_MESH_PARAMS_DL = [
    _pipeline_param(_2x2sp0tp1nl2_line_is_fsdp1, False, _one_stage_2x2),
    _pipeline_param(_2x4sp0tp1nl1_line_is_fsdp1, True, _one_stage_2x4),
    _pipeline_param(_2x4sp1tp0nl2_line_is_fsdp0, True, _one_stage_2x4),
    _pipeline_param(_4x8sp1tp0nl4_ring_is_fsdp1, False, _one_stage_4x8),
    _pipeline_param(_4x8sp1tp0nl2_line_is_fsdp0, False, _one_stage_4x8_line),
    _pipeline_param(_4x8sp1tp0nl2_ring_is_fsdp0, False, _one_stage_4x8),
    _pipeline_param(_4x32sp1tp0nl2_ring_is_fsdp0, False, _one_stage_4x32),
]
LTX_TWO_STAGES_MESH_PARAMS_DL = LTX_ONE_STAGE_MESH_PARAMS_DL

# Traced on the served shapes (2x4 loudbox, BH 4x8). The WH 4x8 ring config runs dynamic_load.
LTX_DISTILLED_MESH_PARAMS_DL = [
    _distilled_param(_2x2sp0tp1nl2_line_is_fsdp1, False, _distilled_2x2, False),
    _distilled_param(_2x4sp0tp1nl1_line_is_fsdp1, True, _distilled_2x4, False),
    _distilled_param(_2x4sp1tp0nl2_line_is_fsdp0, True, _distilled_2x4_traced, True),
    _distilled_param(_4x8sp1tp0nl4_ring_is_fsdp1, True, _distilled_4x8, False),
    _distilled_param(_4x8sp1tp0nl2_line_is_fsdp0, False, _distilled_4x8_line_traced, True),
    _distilled_param(_4x8sp1tp0nl2_ring_is_fsdp0, False, _distilled_4x8_traced, True, marks=_bh_only),
    _distilled_param(_4x32sp1tp0nl2_ring_is_fsdp0, False, _distilled_4x32, False),
]

# I2V chained t2v->i2v; both configs are traced. 4x8 Galaxy (ring):
# full-res 1088x1920 latent shards unevenly on the 4x8 mesh (s1 cond latent 17x30, full 34x60),
# so the VAE encoder fold + even-shard padding must handle non-mesh-aligned dims here — the 2x4
# loudbox shards evenly and never hits this, so it's kept as a distinct id.
LTX_DISTILLED_I2V_MESH_PARAMS_DL = [
    _pipeline_param(_2x4sp1tp0nl2_line_is_fsdp0, True, _distilled_2x4_traced),
    _pipeline_param(
        _4x8sp1tp0nl2_ring_is_fsdp0, False, _distilled_4x8_traced, id="i2v_4x8sp1tp0nl2_ring_is_fsdp0", marks=_bh_only
    ),
]

# Two-stages (Pro) I2V smoke reuses the same geometry + device params as the distilled i2v chain
# (2x4 loudbox + 4x8 galaxy, traced + L1_SMALL for the audio vocoder), so the Pro-I2V leg can run on
# the single 4x8 galaxy in addition to the 2x4 loudbox.
LTX_TWO_STAGES_I2V_MESH_PARAMS_DL = LTX_DISTILLED_I2V_MESH_PARAMS_DL

# Audio-decode-only profiling: both configs are traced so LTX_TRACED=1 can capture the vocoder.
LTX_DISTILLED_AUDIO_MESH_PARAMS_DL = [
    _pipeline_param(_2x4sp1tp0nl2_line_is_fsdp0, True, _distilled_2x4_traced),
    _pipeline_param(_4x8sp1tp0nl2_line_is_fsdp0, False, _distilled_4x8_line_traced),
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

_line_fabric = {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}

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
# Audio mesh params — (mesh_device, mesh_shape, sp_axis, tp_axis, num_links,
#                       dynamic_load, device_params, topology, is_fsdp)
# Audio tests create a submesh from mesh_device using mesh_shape, hence the
# duplicate shape field.
# ---------------------------------------------------------------------------
_line_audio = {**_line, "l1_small_size": 32768}
_ring_audio = {**_ring, "l1_small_size": 32768}
_ring_trace_audio = {**_ring_audio, "trace_region_size": 300_000_000}

LTX_AUDIO_MESH_PARAMS_FULL = [
    pytest.param(
        (2, 2), (2, 2), 0, 1, 2, False, _line_audio, ttnn.Topology.Linear, True, id="2x2sp0tp1nl2_line_is_fsdp1"
    ),
    pytest.param(
        (2, 4), (2, 4), 0, 1, 1, True, _line_audio, ttnn.Topology.Linear, True, id="2x4sp0tp1nl1_line_is_fsdp1"
    ),
    pytest.param(
        (2, 4), (2, 4), 1, 0, 2, True, _line_audio, ttnn.Topology.Linear, False, id="2x4sp1tp0nl2_line_is_fsdp0"
    ),
    pytest.param(
        (4, 8), (4, 8), 1, 0, 4, False, _ring_audio, ttnn.Topology.Ring, True, id="4x8sp1tp0nl4_ring_is_fsdp1"
    ),
    pytest.param(
        (4, 8), (4, 8), 1, 0, 2, False, _line_audio, ttnn.Topology.Linear, False, id="4x8sp1tp0nl2_line_is_fsdp0"
    ),
    pytest.param(
        (4, 8), (4, 8), 1, 0, 2, False, _ring_trace_audio, ttnn.Topology.Ring, False, id="4x8sp1tp0nl2_ring_is_fsdp0"
    ),
    pytest.param(
        (4, 32), (4, 32), 1, 0, 2, False, _ring_audio, ttnn.Topology.Ring, False, id="4x32sp1tp0nl2_ring_is_fsdp0"
    ),
]
