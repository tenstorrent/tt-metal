"""CPU test: host bfp packer vs a scalar port of tt-metal's row_scalar; MXFP4 -> bfp8 is lossless."""
import struct
import sys

import torch

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe import bfp


def row_scalar(vals, bits):
    words = [struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in vals]
    shared = max((w >> 23) & 255 for w in words)
    shift = 24 - bits
    limit = (1 << bits) - 1
    codes = []
    for w in words:
        e = (w >> 23) & 255
        d = shared - e
        m = (w & 0x7FFFFF) | 0x800000
        m = 0 if d >= 32 else m >> d
        m = (m + ((1 << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift
        m = min(m, limit) if e else 0
        codes.append(m | ((w >> 31) << bits) if m else 0)
    return shared, codes


def ref_pack(tile, fmt):
    bits = bfp.BITS[fmt]
    exps, mants = [], []
    for tr in range(2):
        for tc in range(2):
            for r in range(16):
                row = tile[tr * 16 + r, tc * 16:(tc + 1) * 16].tolist()
                s, c = row_scalar(row, bits)
                exps.append(s)
                if bits == 7:
                    mants += c
                else:
                    mants += [c[2 * i] | (c[2 * i + 1] << 4) for i in range(8)]
    return torch.tensor(exps + mants, dtype=torch.uint8)


def main():
    torch.manual_seed(0)
    x = torch.randn(6, 32, 32) * torch.exp2(torch.randint(-20, 20, (6, 32, 1)).float())
    x[0, 3, :] = 0
    x[1, :, 5] = -0.0
    x[2, 7, 7] = 1e-40  # denormal -> flushed
    for fmt in ("bfp8", "bfp4"):
        p = bfp.pack_tiles(x, fmt)
        for i in range(x.shape[0]):
            r = ref_pack(x[i], fmt)
            assert torch.equal(p[i], r), (fmt, i, (p[i] != r).nonzero()[:5])
        # decode agrees with what the packer stored (round trip of the packed values is a fixed point)
        y = bfp.unpack_tiles(p, fmt)
        assert torch.equal(bfp.pack_tiles(y, fmt), p), fmt
    # MXFP4 lossless: e2m1 values x per-32 power-of-two scales along the row (K) dimension
    e2m1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    codes = torch.randint(0, 16, (64, 32, 32))
    sc = torch.exp2(torch.randint(77 - 127, 123 - 127, (64, 32, 1)).float())
    w = e2m1[codes] * sc
    y = bfp.unpack_tiles(bfp.pack_tiles(w, "bfp8"), "bfp8")
    assert torch.equal(y, w + 0.0), (y - w).abs().max()
    y4 = bfp.unpack_tiles(bfp.pack_tiles(w, "bfp4"), "bfp4")
    rel = ((y4 - w).norm() / w.norm()).item()
    print("bfp8 MXFP4 lossless OK; bfp4 rel err on random e2m1 tiles", rel)
    print("PASS")


if __name__ == "__main__":
    main()
