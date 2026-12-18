# SPDX-License-Identifier: Apache-2.0
"""Generate paired weight streams for the 56-worker expert test."""
import torch

from ..reference import fp32
from ..reference.dual_format import components, restore


def bfp8(h, l):
    def expand(t, bits):
        codes = t[..., 64:, None] >> torch.arange(0, 8, bits, dtype=torch.uint8)
        return codes.flatten(-2) & ((1 << bits) - 1)

    a, b = expand(h, 4), expand(l, 2)
    mantissa = (a << 4) | ((b & 1) << 3) | ((b & 2) << 6)
    return torch.cat([h[..., :64], mantissa], dim=-1)


def inputs():
    torch.set_num_threads(4)
    ckpt = fp32.Checkpoint(fp32.snapshot_path())
    x = torch.randn(1024, generator=torch.Generator().manual_seed(12)).bfloat16()
    streams = [[], [], []]
    for expert in range(10):
        for side, n, k in ((1, 4, 24), (2, 3, 32)):
            name = f"layers.5.experts.{expert}.w{side}.weight"
            data = ckpt.raw(name)[: 256 * n, : 16 * k].contiguous()
            scale = ckpt.raw(name + "_scale")[: 256 * n, :k].contiguous()
            high, low = components(data, scale)
            control = bfp8(high, low)
            full = fp32.unpack(data, scale)
            assert torch.equal(restore(control, 8), full)
            assert torch.equal(restore(high, 4) + restore(low, 2), full)
            streams[0].append(control.reshape(8, -1))
            streams[1].append(torch.cat([s.reshape(8, n, -1) for s in (high, low)], -1).reshape(8, -1))
            streams[2].append((full @ x[: 32 * k].float()).reshape(8, n, 32))

    def interleave(rows, size):
        pages = torch.cat(rows, 1).view(8, 1920, size)
        return pages.transpose(0, 1).contiguous().reshape(-1, size).view(torch.int32)

    reference = torch.cat(streams[2], 1).reshape(8, 10, 7, 32).transpose(1, 2)
    return x.repeat(8, 1), interleave(streams[0], 1088), interleave(streams[1], 896), reference


if __name__ == "__main__":
    print([t.shape for t in inputs()])
