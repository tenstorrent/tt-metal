# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Fabric / collective-topology selection for the M3 harnesses, from environment variables.

Shared by ``tests/galaxy_prefill_kv_pcc.py`` and ``tests/perf/profile_prefill.py`` so both spell the knobs
the same way as the production runner (``PREFILL_FABRIC_MODE`` in
``models/demos/common/prefill/runners/runner_utils.py``) and reject a typo with a readable message.
"""

import os

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload, moe_block_split_rows

FABRIC_CONFIGS = {
    "1d": ttnn.FabricConfig.FABRIC_1D,
    "1d_ring": ttnn.FabricConfig.FABRIC_1D_RING,
    "2d": ttnn.FabricConfig.FABRIC_2D,
    "2d_torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
}

CCL_TOPOLOGIES = {
    "linear": ttnn.Topology.Linear,
    "ring": ttnn.Topology.Ring,
}


def _lookup(table, var, default):
    value = os.getenv(var, "").strip().lower() or default
    if value not in table:
        raise ValueError(f"{var} must be one of {sorted(table)} (got {os.getenv(var)!r})")
    return table[value]


def fabric_config_from_env(var="M3_FABRIC", default="2d"):
    """``M3_FABRIC=1d|1d_ring|2d|2d_torus_xy`` -> ttnn.FabricConfig (unset / empty -> ``default``)."""
    return _lookup(FABRIC_CONFIGS, var, default)


def ccl_topology_from_env(var="M3_CCL_TOPOLOGY", default="linear"):
    """``M3_CCL_TOPOLOGY=linear|ring`` (case-insensitive) -> ttnn.Topology for the legacy CCLs."""
    return _lookup(CCL_TOPOLOGIES, var, default)


def moe_fabric_payload_size(emb_dim: int = 6144, model_cfg=None) -> int:
    """Fabric packet payload size required by MoEBlock for MiniMax-M3."""
    return moe_block_fabric_payload(emb_dim, moe_block_split_rows(model_cfg))


def make_moe_fabric_router_config(emb_dim: int = 6144, model_cfg=None):
    """FabricRouterConfig sized for MoEBlock's packet payload."""
    payload = moe_fabric_payload_size(emb_dim=emb_dim, model_cfg=model_cfg)
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = payload
    return cfg, payload


def set_moe_fabric_config(fabric_config=None, emb_dim: int = 6144, model_cfg=None) -> int:
    """Configure the 2D fabric with MoEBlock's packet payload size and return the payload in bytes."""
    if fabric_config is None:
        fabric_config = fabric_config_from_env()
    router_config, payload = make_moe_fabric_router_config(emb_dim=emb_dim, model_cfg=model_cfg)
    ttnn.set_fabric_config(
        fabric_config,
        ttnn.FabricReliabilityMode.RELAXED_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
        router_config,
    )
    return payload
