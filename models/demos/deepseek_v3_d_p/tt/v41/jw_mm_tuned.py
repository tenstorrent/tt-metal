# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""JW_MM_TUNED=1: explicit matmul program configs for the V4.1 prefill attention linears (jerrywang).

The attention projections call ttnn.linear without a program config, so matmul picks its default grid. A sweep of each
per-chip shape (tests/pcc/test_jw_attn_mm_tune.py, bf16 activations x bfp8 weights, HiFi2 like matmul's default) found
faster MatmulMultiCoreReuseMultiCast configs; this module installs them by wrapping ttnn.linear ONCE, keyed on the
weight's (K, N). A call that brings its own program_config / compute_kernel_config, or a shape the table does not fit,
falls through to the default unchanged. Measured: ~5.5 ms less device time per 4K chunk (20 encoder layers).

Installed at import of tt/v41/prefill.py when JW_MM_TUNED=1, so the serving runner gets it, not only the bench.
"""
from __future__ import annotations

import os

from loguru import logger

import ttnn

# (K, N): (grid_x, grid_y, in0_block_w, out_subblock_h, out_subblock_w)
TABLE = {
    (1280, 1280): (10, 8, 8, 1, 4),
    (1280, 8192): (8, 8, 8, 1, 8),
    (1280, 512): (8, 8, 8, 2, 2),
    (4096, 1024): (8, 8, 16, 1, 4),
    (2048, 5120): (10, 8, 8, 1, 4),
    (1280, 4096): (8, 8, 10, 1, 4),
    (1280, 1024): (8, 8, 8, 1, 4),
    (6144, 6400): (10, 8, 16, 1, 5),
}

_STATE = {"installed": False, "seen": {}, "cc": {}}


def _cfg(a, b):
    K, N = int(b.shape[-2]), int(b.shape[-1])
    t = TABLE.get((K, N))
    if t is None or int(a.shape[-1]) != K or a.layout != ttnn.TILE_LAYOUT:
        return None
    gx, gy, ibw, sh, sw = t
    Mt, Nt, Kt = int(a.shape[-2]) // 32, N // 32, K // 32
    if Mt % gy or Nt % gx or Kt % ibw or (Mt // gy) % sh or (Nt // gx) % sw:
        return None
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=ibw,
        out_subblock_h=sh,
        out_subblock_w=sw,
        per_core_M=Mt // gy,
        per_core_N=Nt // gx,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


def install() -> bool:
    """Wrap ttnn.linear with the tuned configs (idempotent). Returns True when the wrapper is in place."""
    if _STATE["installed"]:
        return True
    base = ttnn.linear

    def linear(a, b, *args, **kw):
        cfg = None
        if kw.get("program_config") is None and kw.get("compute_kernel_config") is None:
            cfg = _cfg(a, b)
        key = (tuple(a.shape), tuple(b.shape), str(a.dtype), str(b.dtype), cfg is not None)
        if key not in _STATE["seen"]:
            _STATE["seen"][key] = 1
            logger.info(f"[jw mm] linear a{tuple(a.shape)} {a.dtype} w{tuple(b.shape)} {b.dtype} tuned={cfg is not None}")
        if cfg is not None:
            dev = a.device()
            cc = _STATE["cc"].get(id(dev))
            if cc is None:
                cc = ttnn.init_device_compute_kernel_config(
                    dev.arch(),
                    math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("JW_MM_FID", "HiFi2")),
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                    packer_l1_acc=True,
                )
                _STATE["cc"][id(dev)] = cc
            try:
                return base(a, b, *args, program_config=cfg, compute_kernel_config=cc, **kw)
            except RuntimeError as e:
                logger.warning(f"[jw mm] tuned config refused for w{tuple(b.shape)}: {str(e)[:160]}; default")
        return base(a, b, *args, **kw)

    linear._jw_mm_tuned = True
    ttnn.linear = linear
    _STATE["installed"] = True
    logger.info(f"[jw mm] JW_MM_TUNED: ttnn.linear wrapped with {len(TABLE)} tuned attention matmul configs")
    return True


def install_from_env() -> bool:
    return install() if os.environ.get("JW_MM_TUNED", "0") == "1" else False
