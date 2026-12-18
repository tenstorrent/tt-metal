# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The fabric the Galaxy tests open the mesh with, picked by environment (set before ``open_mesh_device``).

ML4_FABRIC        torus_xy (default with MOE_IMPL=block): FABRIC_2D_TORUS_XY with RELAXED_INIT (the 8x4 profile of
                  GLM-5.3 and Kimi)
                  ring1d (default with MOE_IMPL=ttnn): FABRIC_1D_RING
                  fabric2d: plain FABRIC_2D
ML4_FABRIC_PAYLOAD  max fabric packet payload in bytes (default 12288: the CCLs' 4096 B pages travel 3 to a packet
                  instead of 1 in the default 4352 B packet; 0 = the fabric's default); with MOE_IMPL=block at least
                  BLOCK_PAYLOAD
ML4_L1_SMALL_SIZE the L1_SMALL carve-out in bytes (default BLOCK_L1_SMALL with MOE_IMPL=block, else 0)
"""

import os

DEFAULT_PAYLOAD = 12288
RUNNER_DEFAULT_PAYLOAD = 4352  # the fabric's default packet, which payload 0 asks for
BLOCK_PAYLOAD = 12352  # the MoE block's dispatch / combine packet: one 6144-wide bf16 row plus its trailer
BLOCK_L1_SMALL = 5888  # the MoE block's persistent words


def _block() -> bool:
    from models.demos.deepseek_v3_d_p.tt.mistral_large_4.settings import settings

    return settings.get("MOE_IMPL") == "block"


_CONFIGS = {
    "ring1d": "FABRIC_1D_RING",
    "torus_xy": "FABRIC_2D_TORUS_XY",
    "fabric2d": "FABRIC_2D",
}


def payload() -> int:
    """ML4_FABRIC_PAYLOAD (default 12288; 0 = the fabric's default packet), raised to BLOCK_PAYLOAD under the block."""
    own = int(os.environ.get("ML4_FABRIC_PAYLOAD", str(DEFAULT_PAYLOAD)))
    return max(own or RUNNER_DEFAULT_PAYLOAD, BLOCK_PAYLOAD) if _block() else own


def l1_small_size() -> int:
    """ML4_L1_SMALL_SIZE, else BLOCK_L1_SMALL under the block and 0 without."""
    return int(os.environ.get("ML4_L1_SMALL_SIZE", str(BLOCK_L1_SMALL if _block() else 0)))


def name() -> str:
    """ML4_FABRIC, else torus_xy under the block and ring1d without."""
    return os.environ.get("ML4_FABRIC", "torus_xy" if _block() else "ring1d")


def set_from_env() -> dict:
    """Sets the fabric config from ML4_FABRIC / ML4_FABRIC_PAYLOAD; returns what was set (for the result json)."""
    import ttnn

    fabric = name()
    payload_bytes = payload()
    cfg = getattr(ttnn.FabricConfig, _CONFIGS[fabric])
    if fabric == "ring1d" and not payload_bytes:
        ttnn.set_fabric_config(cfg)
    else:
        router = None
        if payload_bytes:
            router = ttnn._ttnn.fabric.FabricRouterConfig()
            router.max_packet_payload_size_bytes = payload_bytes
        args = [
            cfg,
            ttnn.FabricReliabilityMode.RELAXED_INIT if fabric != "ring1d" else ttnn.FabricReliabilityMode.STRICT_INIT,
            None,
            ttnn.FabricTensixConfig.DISABLED,
            ttnn.FabricUDMMode.DISABLED,
            ttnn.FabricManagerMode.DEFAULT,
        ]
        if router is not None:
            args.append(router)
        ttnn.set_fabric_config(*args)
    return {"fabric": fabric, "fabric_payload": payload_bytes or None}
