# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-chip Flash serving workload for the BF16 and packed-history SDPA gates."""

import torch

import ttnn


def flash_step(device, *, packed=False, stage=False):
    # 160 queries per chip, 64 heads. Each query reads 128 window rows and 512 distinct history rows.
    rng = torch.Generator().manual_seed(70775)

    def upload(value, dtype):
        return ttnn.from_torch(value, device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)

    def bf16(shape):
        return upload(torch.randn(shape, generator=rng, dtype=torch.bfloat16), ttnn.bfloat16)

    q = bf16((1, 64, 160, 512))
    window = bf16((1, 1, 10496, 512))
    history = bf16((1, 1, 10240, 512))
    if packed:
        history = ttnn.experimental.deepseek_prefill.pack_flash_bfp4_rows(history)
    windows = torch.arange(160)[:, None] + torch.arange(128)
    picked = torch.stack([torch.randperm(10240, generator=rng)[:512].sort().values for _ in range(160)])
    host_ids = torch.cat((windows, picked + window.shape[2]), dim=1)
    indices = upload(host_ids[None, None], ttnn.uint32)
    sink = bf16((1, 1, 1, 64))

    def step():
        return ttnn.transformer.sparse_sdpa_two_source(
            q,
            window,
            history,
            indices,
            q.shape[-1],
            kv_format=ttnn.transformer.SparseKVFormat.ROW_BFP4 if packed else ttnn.transformer.SparseKVFormat.BF16,
            stage_history=stage,
            attention_sink=sink,
            k_chunk_size=128,
            compute_kernel_config=ttnn.types.BlackholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            ),
        )

    return step, q.shape, host_ids
