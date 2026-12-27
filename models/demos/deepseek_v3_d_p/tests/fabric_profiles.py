# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Shared device-fixture profiles for scoped prefill tests.

Return a fresh dictionary for every ``pytest.param`` so cases cannot share mutable fixture state.
"""

import os
import re
from pathlib import Path

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_fabric_router_config, get_max_payload_size
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload_size

# Each model opens the fabric at its production packet size; other variants at the arch maximum.
MODEL_PAYLOAD_CONFIGS = {
    "kimi_k3_1": KimiK31Config,
    "glm_5_3": GLM53Config,
    "glm_5_4": GLM54Config,
    "mistral_large_4": MistralLarge4Config,
    "mistral_5_flash": FlashConfig,
}


def model_fabric_payload(variant_name):
    """The production fabric packet size for `variant_name` - the runner's: TtMoe's payload, through
    moe_impl.moe_block_fabric_payload_size for a model whose MoE is the MoE block - or None (the arch maximum) for a
    variant without one."""
    config = MODEL_PAYLOAD_CONFIGS.get(variant_name)
    if config is None:
        return None
    return moe_block_fabric_payload_size(config, config.FABRIC_PAYLOAD_SIZE, moe_impl=getattr(config, "MOE_IMPL", None))


def fabric2d_device_params(*, fabric_payload_size=None, **overrides) -> dict:
    """Unwrapped local Fabric2D profile for 2x2/2x4/4x2 Blackhole tests."""
    params = {
        "fabric_config": ttnn.FabricConfig.FABRIC_2D,
        "fabric_router_config": create_fabric_router_config(
            max_payload_size=get_max_payload_size() if fabric_payload_size is None else fabric_payload_size
        ),
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }
    params.update(overrides)
    return params


def fabric_1d_device_params(*, fabric_payload_size=None, **overrides) -> dict:
    """Unwrapped 1D fabric profile."""
    params = {
        "fabric_config": ttnn.FabricConfig.FABRIC_1D,
        "fabric_router_config": create_fabric_router_config(
            max_payload_size=get_max_payload_size() if fabric_payload_size is None else fabric_payload_size
        ),
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }
    params.update(overrides)
    return params


def fabric_1d_plain_device_params(**overrides) -> dict:
    """Bare 1D fabric profile: ``fabric_config`` and nothing else.

    ``fabric_1d_device_params`` above additionally pins a router config and RELAXED_INIT, which the
    dispatch/combine tests want. The op-level CSA tests deliberately do not -- they open a 1D fabric on
    its defaults, which is what they were characterized against, and adding a router config to them is
    a behavioral change that needs its own hardware run. This exists so those tests still get a FRESH
    dict per ``pytest.param`` (a shared literal is mutable fixture state) and so the profile has one
    home instead of one copy per test file.
    """
    params = {"fabric_config": ttnn.FabricConfig.FABRIC_1D}
    params.update(overrides)
    return params


def fabric_disabled_device_params(**overrides) -> dict:
    """No fabric, for the single-device (1x1) cases that run no collective at all."""
    params = {"fabric_config": ttnn.FabricConfig.DISABLED}
    params.update(overrides)
    return params


def torus_y_device_params(*, fabric_payload_size=None, **overrides) -> dict:
    """Fabric2D Ring/Linear profile for an Nx1 mesh."""
    params = {
        "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
        "fabric_router_config": create_fabric_router_config(
            max_payload_size=get_max_payload_size() if fabric_payload_size is None else fabric_payload_size
        ),
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }
    params.update(overrides)
    return params


def torus_x_device_params(*, fabric_payload_size=None, **overrides) -> dict:
    """Fabric2D Linear/Ring profile for a 1xN mesh."""
    params = {
        "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_X,
        "fabric_router_config": create_fabric_router_config(
            max_payload_size=get_max_payload_size() if fabric_payload_size is None else fabric_payload_size
        ),
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }
    params.update(overrides)
    return params


def torus_xy_device_params(*, fabric_payload_size=None, **overrides) -> dict:
    """Production 8x4 Ring/Ring profile.

    Leave `TT_MESH_GRAPH_DESC_PATH` unset. A torus descriptor declares its channel counts
    `policy: STRICT`, which prunes any physical pair carrying fewer channels than declared,
    so a box one degraded link down fails the whole map; auto-discovery validates RELAXED
    and maps the wrap. What auto-discovery gives up is an error on a wrap it cannot cable,
    substituting a lesser fabric instead, which is what `assert_requested_tp_wrap_was_realized`
    holds it to.
    """
    params = {
        "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "fabric_router_config": create_fabric_router_config(
            max_payload_size=get_max_payload_size() if fabric_payload_size is None else fabric_payload_size
        ),
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }
    params.update(overrides)
    return params


def _device_topologies(path: str) -> tuple[Path, list[tuple[str, str, str, str]]]:
    """(dims..., dim_types...) of every device mesh a descriptor declares; fails on a non-2D one."""
    descriptor_path = Path(path).resolve()
    text = descriptor_path.read_text()
    declared = len(re.findall(r"device_topology\s*\{", text))
    topologies = re.findall(
        r"device_topology\s*\{[^}]*dims:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\][^}]*"
        r"dim_types:\s*\[\s*(\w+)\s*,\s*(\w+)\s*\]",
        text,
    )
    assert topologies, f"{descriptor_path}: no two-dimensional device topology found"
    assert len(topologies) == declared, (
        f"{descriptor_path}: {declared} device_topology block(s) declared but only "
        f"{len(topologies)} are two-dimensional; a certified torus requires every mesh to be 2D"
    )
    return descriptor_path, topologies


def mesh_descriptor_topologies(path: str) -> list[tuple[str, str, str, str]]:
    """(dims..., dim_types...) of every device mesh a mesh graph descriptor declares."""
    return _device_topologies(path)[1]


def assert_torus_xy_descriptor(path: str) -> None:
    """Fail before device open unless every declared device mesh is 8x4 Ring/Ring."""
    descriptor_path, topologies = _device_topologies(path)
    assert all(
        topology == ("8", "4", "RING", "RING") for topology in topologies
    ), f"{descriptor_path}: TorusXY requires every device topology to be 8x4 Ring/Ring; found {topologies}"


# One tray half as a 4x4 prefill stage: SP on the axis-0 line, TP on the axis-1 ring.
STAGE_4X4_TOPOLOGY = ("4", "4", "LINE", "RING")
# The single-Galaxy [RING, RING] carve (ASICs 3, 4, 7, 8 of trays 1-4): rings on both axes.
STAGE_4X4_RING_RING_TOPOLOGY = ("4", "4", "RING", "RING")


def certified_torus_fabric(path: str) -> ttnn.FabricConfig:
    """The wrapped fabric a cabling-certified Galaxy may open under this explicit descriptor.

    8x4 Ring/Ring is the production TorusXY. A 4x4 Line/Ring descriptor is one tray half (the
    4x4 stage), whose axis-1 rings are the certified torus's own X wraps, so it certifies TorusX.
    A 4x4 Ring/Ring descriptor is the single-Galaxy carve with a wrap on both axes (TorusXY).
    Anything else fails before device open.
    """
    _, topologies = _device_topologies(path)
    if all(topology == STAGE_4X4_TOPOLOGY for topology in topologies):
        return ttnn.FabricConfig.FABRIC_2D_TORUS_X
    if all(topology == STAGE_4X4_RING_RING_TOPOLOGY for topology in topologies):
        return ttnn.FabricConfig.FABRIC_2D_TORUS_XY
    assert_torus_xy_descriptor(path)
    return ttnn.FabricConfig.FABRIC_2D_TORUS_XY


def tp_axis_is_wrapped(mesh_device, axis: int = 1) -> bool:
    """Whether the fabric that came up rings mesh axis `axis`, read from the routes it resolved.

    The mesh graph descriptor cannot answer this: it is absent whenever the graph came from
    auto-discovery, which is the one path that substitutes a fabric for the requested one.
    Routing tables are always populated, and they are what the collective actually consumes,
    so a wrap is detected by where a route goes rather than by what the topology claims. The
    far peer sits one hop behind on a ring and `n - 1` hops ahead on a line.
    """
    assert axis in (0, 1), f"axis must be 0 or 1, got {axis}"
    n = tuple(mesh_device.shape)[axis]

    def direction(src, dst):
        # The line along `axis` through the mesh's first coordinate, resolved to fabric nodes through the mesh itself so
        # a mesh that is not laid out like the physical one still probes its own chips.
        node = lambda i: mesh_device.get_fabric_node_id(  # noqa: E731
            ttnn.MeshCoordinate(i, 0) if axis == 0 else ttnn.MeshCoordinate(0, i)
        )
        value = ttnn.get_eth_forwarding_direction(mesh_device, node(src), node(dst))
        assert value is not None, f"no route along axis {axis} from index {src} to {dst}"
        return value

    return direction(0, n - 1) == direction(1, 0)


_WRAPPED_AXES = {
    ttnn.FabricConfig.FABRIC_2D_TORUS_X: (1,),
    ttnn.FabricConfig.FABRIC_2D_TORUS_Y: (0,),
    ttnn.FabricConfig.FABRIC_2D_TORUS_XY: (0, 1),
}


def assert_requested_tp_wrap_was_realized(mesh_device) -> None:
    """Fail an arm whose wrap the control plane dropped on its way to the device.

    Auto-discovery matches the requested fabric against the cabling it finds and falls back
    TORUS_XY -> TORUS_Y -> TORUS_X -> MESH behind a log warning rather than raising. A box
    short one wrap link therefore answers a torus request with an unwrapped fabric and runs
    the arm to green on the single topology that arm exists to exercise.
    """
    wrapped_axes = _WRAPPED_AXES.get(ttnn.get_fabric_config(mesh_device), ())
    shape = tuple(mesh_device.shape)
    for axis in wrapped_axes:
        if shape[axis] <= 2:
            # `is_genuine_torus_dim`: a dimension this narrow keeps ordinary mesh links, so the
            # fabric is right to leave it unwrapped and there is nothing here to hold it to.
            continue
        assert tp_axis_is_wrapped(mesh_device, axis), (
            f"{ttnn.get_fabric_config(mesh_device)} was requested but mesh axis {axis} came up unwrapped; "
            f"this box cannot gate a wrap-direction bug -- check the wrap cabling"
        )


def flash_stage_mesh(test=None, **overrides):
    size = model_fabric_payload("mistral_5_flash")
    decorate = pytest.mark.parametrize(
        "mesh_device,device_params",
        [
            pytest.param(
                (4, 4),
                torus_x_device_params(fabric_payload_size=size, l1_small_size=FlashConfig.L1_SMALL_SIZE, **overrides),
                id="4x4-line-ring",
                marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            )
        ],
        indirect=True,
    )
    return decorate(test) if test is not None else decorate


def flash_block_cases(cfg, rank):
    """Use the recorded decoder schedule for full sweeps on each tray half."""
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import FlashStage

    layout = FlashStage.build(cfg, rank, forward_chunks=1, users=FlashConfig.MAX_USERS).layout
    for i in layout.layers:
        yield ("dsa" if i in layout.dsa else "gdp"), i
        kind = cfg["ffn_layer_types"][i]
        if kind != "none":
            yield {"dense": "ffn", "moe": "moe"}[kind], i


def flash_checkpoint(kind, *layers):
    """One isolated block or all its instances, using the same line × ring fixture as the layer tests."""
    if os.getenv("M5_SWEEP_BLOCKS") == "1":
        from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config

        cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
        layers = [i for op, i in flash_block_cases(cfg, int(os.environ["M5_RANK"])) if op == kind]

    def decorate(fn):
        fn = pytest.mark.parametrize("layer", [pytest.param(i, id=f"{kind}{i}") for i in layers])(fn)
        fn = pytest.mark.uncollect_if(
            pred=lambda **_: not (os.getenv("M5_CHECKPOINT") and os.getenv("M5_BLOCK_INPUTS"))
        )(fn)
        return flash_stage_mesh(trace_region_size=128 << 20)(pytest.mark.timeout(1800)(fn))

    return decorate


def check_worker_l1(mesh):
    """Verify the effective per-core split once, outside the timed window."""
    main, small = (
        ttnn.get_memory_view(mesh, kind).total_bytes_per_bank for kind in (ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL)
    )
    print(f"Flash worker L1 main={main} small={small} total={main + small}", flush=True)
    assert small == FlashConfig.L1_SMALL_SIZE
