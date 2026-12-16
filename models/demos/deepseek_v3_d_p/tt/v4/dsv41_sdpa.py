# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_chunks import WINDOW_SIZE
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_window import AttentionWindow


class TtV41SDPA(LightweightModule):
    """Local Flash attention before inverse RoPE. The caller owns both histories."""

    def __init__(self, device: ttnn.MeshDevice, sink: torch.Tensor) -> None:
        if sink.shape not in ((32,), (64,)):
            raise ValueError("Expected a sink logit per local head (32 or 64)")
        self.device = device
        self.heads = len(sink)
        self.scale = 512**-0.5
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        # sparse_sdpa scales the sink along with QK. The checkpoint already
        # stores the final logit, with no corresponding value vector.
        self.sink = ttnn.from_torch(
            sink.float().reshape(1, 1, 1, -1) / self.scale,
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )

    def forward(
        self,
        q: ttnn.Tensor,
        *,
        window: AttentionWindow | None = None,
        compressed: ttnn.Tensor | None = None,
        selected: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """Attend over real rows. Input and output are BF16 [1, heads, tokens, 512].

        Supply a window, a compressed table with selection, or both. Selected
        is select_index_keys output, indexing the supplied [capacity, 512]
        history from zero. All nonnegative ids must name populated rows and
        only a suffix may be -1. Causality belongs to the two index producers.
        """
        if (
            len(q.shape) != 4
            or not q.shape[2]
            or tuple(q.shape)[:2] != (1, self.heads)
            or q.shape[3] != 512
            or q.dtype != ttnn.bfloat16
        ):
            raise ValueError("Expected BF16 [1, heads, tokens, 512] queries")
        rows = q.shape[2]
        if (compressed is None) != (selected is None) or (window is None and compressed is None):
            raise ValueError("Supply a window and/or compressed KV with its selection")

        def upload(ids: torch.Tensor) -> ttnn.Tensor:
            return ttnn.from_torch(
                ids[None, None].int(), device=self.device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )

        offset = 0
        if compressed is not None:
            if (
                len(compressed.shape) != 2
                or not compressed.shape[0]
                or compressed.shape[1] != 512
                or compressed.dtype != ttnn.bfloat16
                or selected.shape != (rows, 512)
                or selected.dtype != ttnn.int32
            ):
                raise ValueError("Expected BF16 compressed KV [capacity,512] and INT32 selection [tokens,512]")
            offset = compressed.shape[0]
            table = ttnn.to_layout(compressed, ttnn.ROW_MAJOR_LAYOUT)
            # Preserve -1 as sparse_sdpa's UINT32_MAX sentinel.
            ids = ttnn.to_layout(ttnn.bitcast(selected, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
            ids = ttnn.reshape(ids, (1, 1, rows, 512))

        if window is not None:
            if window.valid.shape != (rows, WINDOW_SIZE) or window.indices.shape != window.valid.shape:
                raise ValueError("Expected one window per real query")
            kv = ttnn.from_torch(window.kv, device=self.device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            win_ids = upload((window.indices + offset).masked_fill(~window.valid, -1))
            # The sparse reader stops at the first sentinel. Move masked window
            # entries behind *all* selections, including on truncated replay.
            masked = ~window.valid
            if compressed is None:
                table, ids = kv, win_ids
            else:
                table = ttnn.concat([table, kv], dim=0)
                ids = ttnn.concat([win_ids, ids], dim=3)
                masked = torch.nn.functional.pad(masked, (0, 512))
            ids = ttnn.gather(ids, -1, upload(masked.argsort(dim=-1, stable=True)))

        out = ttnn.transformer.sparse_sdpa(
            ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT),
            ttnn.reshape(table, (1, 1, table.shape[0], 512)),
            ids,
            512,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=self.scale,
            k_chunk_size=128,
            attention_sink=self.sink,
            compute_kernel_config=self.compute,
        )
        return ttnn.to_layout(out, ttnn.TILE_LAYOUT)
