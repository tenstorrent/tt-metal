# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The generic_op version of ds41_kv_compressor (the op before its native port, f5bc86643e3): the ProgramDescriptor
built in Python on every call (ds41_kv_compressor_program_descriptor.py, unchanged) and dispatched through
ttnn.generic_op on the pre-port kernels (kernels/, unchanged). Test-only: the comparison route of the native op."""

from __future__ import annotations

import struct

import ttnn

from ..ds41_kv_compressor import D, RECORD_BYTES, default_compute_kernel_config, validate
from .ds41_kv_compressor_program_descriptor import create_program_descriptor


def ds41_kv_compressor_generic(
    p: ttnn.Tensor,
    norm_weight: ttnn.Tensor,
    cos: ttnn.Tensor,
    sin: ttnn.Tensor,
    *,
    valid: int,
    eps: float,
    bf16_rounding: str = "rne",
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
):
    axes = validate(
        p,
        norm_weight,
        cos,
        sin,
        valid=valid,
        eps=eps,
        bf16_rounding=bf16_rounding,
        compute_kernel_config=compute_kernel_config,
    )
    cfg = compute_kernel_config or default_compute_kernel_config()
    ratio, rows = axes["ratio"], axes["rows"]
    n = rows // ratio
    device = p.device()

    latent = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    records = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n, RECORD_BYTES]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    descriptor = create_program_descriptor(
        p,
        norm_weight,
        cos,
        sin,
        latent,
        records,
        ratio=ratio,
        rows=rows,
        valid=int(valid),
        eps_bits=eps_bits,
        compute_config=cfg,
    )
    ttnn.generic_op([p, norm_weight, cos, sin, latent, records], descriptor)
    return latent, records
