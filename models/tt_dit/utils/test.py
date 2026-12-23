# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import ttnn
from models.demos.utils.trace_region_sizes import TRACE_MODEL_KEY_PARAM


def create_fabric_router_config(max_packet_payload_size_bytes=8192):
    config = ttnn.FabricRouterConfig()
    config.max_packet_payload_size_bytes = max_packet_payload_size_bytes
    return config


def mesh_device_config_to_string(val) -> str:
    """Readable pytest id for a combined (mesh_device, device_params) param.

    Called once per value by pytest: a (rows, cols) mesh shape -> '2x4', or a
    device_params dict -> a fabric tag like 'fabric_1d' / 'no_fabric'.
    """
    if isinstance(val, dict):
        fabric_config = val.get("fabric_config")
        return "no_fabric" if fabric_config is None else fabric_config.name.lower()
    rows, cols = val
    return f"{rows}x{cols}"


# TODO: consider using these fixtures instead of copy-pasting the full dict.
line_params = {"fabric_config": ttnn.FabricConfig.FABRIC_1D}
ring_params = {"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}
line_params_8k = {**line_params, "fabric_router_config": create_fabric_router_config()}
ring_params_8k = {**ring_params, "fabric_router_config": create_fabric_router_config()}
ring_params_4k = {**ring_params, "fabric_router_config": create_fabric_router_config(4096)}
line_params_req_exact_devices = {**line_params, "require_exact_physical_num_devices": True}
line_params_8k_req_exact_devices = {**line_params_8k, "require_exact_physical_num_devices": True}
ring_params_req_exact_devices = {**ring_params, "require_exact_physical_num_devices": True}
ring_params_4k_req_exact_devices = {**ring_params_4k, "require_exact_physical_num_devices": True}
ring_params_8k_req_exact_devices = {**ring_params_8k, "require_exact_physical_num_devices": True}
REQ_EXACT = {"require_exact_physical_num_devices": True}
# device_params keys only the mesh_device fixture reads; preset_row adds them after get_device_params.
FIXTURE_ONLY_KEYS = ("require_exact_physical_num_devices", TRACE_MODEL_KEY_PARAM)

# Marks for rows that run on one chip type only.
BH_ONLY = pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="Blackhole-only mesh configuration")
WH_ONLY = pytest.mark.skipif(ttnn.device.is_blackhole(), reason="Wormhole-only mesh configuration")


def preset_row(pipeline, mesh_shape, *, id, config=None, device=None, extra=(), marks=()):
    """A test row `(mesh_shape, device params, pipeline config, *extra)` from the pipeline's presets.

    `config` goes on top of `get_pipeline_config` and `device` on top of `get_device_params`; a None in `device` removes
    the key, so the opener's default applies. FIXTURE_ONLY_KEYS in `device` (e.g. REQ_EXACT) are added after
    `get_device_params`; any other key goes to it, so an unknown key raises ValueError at collection. A `ValueError`
    from `get_pipeline_config` (no preset for the shape on this chip type) skips the row, so the test module still
    collects.
    """
    try:
        pipeline_config = pipeline.get_pipeline_config(mesh_shape, **(config or {}))
    except ValueError as error:
        skip = pytest.mark.skip(reason=str(error))
        return pytest.param(mesh_shape, None, None, *extra, id=id, marks=[*marks, skip])
    device = device or {}
    fixture_only = {key: value for key, value in device.items() if key in FIXTURE_ONLY_KEYS}
    overrides = {key: value for key, value in device.items() if key not in FIXTURE_ONLY_KEYS}
    device_params = {**pipeline.get_device_params(mesh_shape, **overrides), **fixture_only}
    device_params = {key: value for key, value in device_params.items() if value is not None}
    return pytest.param(mesh_shape, device_params, pipeline_config, *extra, id=id, marks=marks)


def is_global_rank_zero():
    """True when this process should do once-per-run host work (e.g. benchmark reporting).

    In a multi-process (multihost) run only rank 0 qualifies; in a single-process
    run there is no distributed context and every caller qualifies. Multihost ranks
    time the same collective pipeline, so per-rank benchmark records are duplicates,
    and concurrent writes to the shared benchmark output path race with each other.
    """
    return not ttnn.distributed_context_is_initialized() or int(ttnn.distributed_context_get_rank()) == 0


def skip_if_unsupported_num_links(mesh_device, num_links):
    """Skip the test if the mesh device does not support the requested number of links."""
    from models.common.tt_ccl import get_num_links

    available_links = get_num_links(mesh_device)

    # WARNING: get_num_links() returns 0 for 1x1 device meshes.
    # Some tests requested a 1x1 device mesh with nl=1. They will
    # be erroneously skipped. TODO Fix all parameterizations which request
    # 1x1 mesh_device with num_links = 1.
    if available_links < num_links:
        pytest.skip(
            f"Mesh device supports {available_links} link(s) but test requires {num_links}. "
            f"Mesh shape: {mesh_device.shape}"
        )
