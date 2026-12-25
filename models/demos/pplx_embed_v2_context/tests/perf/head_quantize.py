# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""EmbeddingHead.quantize against the same function as four ops (tanh, multiply, round, clamp): must be bit-identical."""

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tt.pooling import EmbeddingHead


def main():
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        torch.manual_seed(0)
        edge = torch.atanh((torch.arange(-126, 126) + 0.5) / 127)  # the rounding boundaries
        x = torch.cat([torch.randn(32 * 1024 * 16 - 3 * len(edge)) * 0.8, edge, edge + 1e-6, edge - 1e-6])
        t = ttnn.from_torch(x.view(1, 16, 32, 1024), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        a = ttnn.to_torch(EmbeddingHead.quantize(t))
        b = ttnn.to_torch(ttnn.clamp(ttnn.round(ttnn.multiply(ttnn.tanh(t), 127.0), decimals=0), -128.0, 127.0))
        ref = torch.round(torch.tanh(x.double()) * 127).view(a.shape).float()
        print(
            "QUANT differs from four ops:",
            int((a != b).sum()),
            "| from fp64:",
            int((a != ref).sum()),
            int((b != ref).sum()),
            "| range",
            float(a.min()),
            float(a.max()),
            flush=True,
        )
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
