# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import ttnn
from models.tt_dit.pipelines.pipeline_api import MissingPresetError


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

# Marks for rows that run on one chip type only.
BH_ONLY = pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="Blackhole-only mesh configuration")
WH_ONLY = pytest.mark.skipif(ttnn.device.is_blackhole(), reason="Wormhole-only mesh configuration")


def mesh_id(mesh_shape, pipeline_config, fields=("sp", "tp"), prefix=""):
    """The test id main gives a mesh row, from its resolved pipeline config.

    "<prefix><rows>x<cols>", then for each name in `fields`, in order:
    "cfg" -> cfg<axis>, "sp" -> sp<axis>, "tp" -> tp<axis>, "num_links" -> nl<n>,
    "line" -> _line or _ring, "linear" -> _linear or _ring (the topology), "is_fsdp" -> _is_fsdp<0 or 1>.
    Every field must be in the config (the topology for "line" / "linear"); a model whose table carries a key on
    some shapes only names those rows with an explicit id.
    Example: fields ("sp", "tp", "num_links", "line", "is_fsdp") on a 4x8 row with sequence parallel on axis 1, tensor
    parallel on axis 0, four links, Ring and FSDP gives "4x8sp1tp0nl4_ring_is_fsdp1".
    """
    rows, cols = mesh_shape
    name = f"{prefix}{rows}x{cols}"
    for field in fields:
        if field in ("cfg", "sp", "tp"):
            name += f"{field}{pipeline_config[field][1]}"
        elif field == "num_links":
            name += f"nl{pipeline_config['num_links']}"
        elif field in ("line", "linear"):
            name += f"_{field}" if pipeline_config["topology"] == ttnn.Topology.Linear else "_ring"
        elif field == "is_fsdp":
            name += f"_is_fsdp{int(pipeline_config['is_fsdp'])}"
        else:
            raise ValueError(f"mesh_id has no field {field!r}")
    return name


def preset_row(
    pipeline,
    mesh_shape,
    *,
    device=None,
    config=None,
    extra=(),
    id=None,
    id_fields=("sp", "tp"),
    id_prefix="",
    device_id=None,
    marks=(),
):
    """A test row `(mesh_shape, device params, pipeline config, *extra)` from the pipeline's presets.

    `config` holds the `get_pipeline_config` overrides and `device` those of `get_device_params`; the device params are
    built from that same config, so the fabric matches its topology. `extra` holds further columns of the row and
    `marks` (one mark or several) the row's marks. The row's id is `id` if given, else `mesh_id` of the resolved config
    with `id_fields` and `id_prefix`, so each chip type gets main's name for what it runs; `device_id`, if given, is
    appended to either ("<id>-<device_id>": main's device-params segment); where main put that segment before the
    mesh part, it goes in `id_prefix` ("device_params0-"). The row's id wins over a parametrize `ids=` list, so give
    main's special names with `id=` or `id_prefix`. On a chip type with no preset for the shape, the row is skipped,
    so the test module still collects; its id comes from `config` if that holds every id field, else it is
    "<id_prefix><rows>x<cols>" (plus `device_id` either way).
    """
    marks = [marks] if isinstance(marks, (pytest.MarkDecorator, pytest.Mark)) else list(marks)
    try:
        pipeline_config = pipeline.get_pipeline_config(mesh_shape, **(config or {}))
        device_params = pipeline.get_device_params(mesh_shape, pipeline_config, **(device or {}))
    except MissingPresetError as error:
        skip = pytest.mark.skip(reason=str(error))
        if id is None:
            try:
                id = mesh_id(mesh_shape, config or {}, fields=id_fields, prefix=id_prefix)
            except KeyError:
                id = mesh_id(mesh_shape, {}, fields=(), prefix=id_prefix)
        id = id if device_id is None else f"{id}-{device_id}"
        return pytest.param(mesh_shape, None, None, *extra, id=id, marks=[*marks, skip])
    if id is None:
        id = mesh_id(mesh_shape, pipeline_config, fields=id_fields, prefix=id_prefix)
    id = id if device_id is None else f"{id}-{device_id}"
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
