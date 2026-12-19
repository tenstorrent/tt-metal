# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for scaled E5M9 cache correction bytes."""

import torch

from .packing import byte_code, byte_low, decompress, half_rhs, pack_codes, paged_kv, unpack_codes


def test_all_codes():
    high = (torch.arange(31, dtype=torch.int16)[:, None] << 10).expand(-1, 256)
    code = torch.arange(-128, 128, dtype=torch.int8).expand(31, -1).contiguous()
    # Integer steps used in byte_kv.hpp, including the wrap of the six
    # bits remaining from the byte's FP32 exponent.
    bits = code.float().view(torch.int32)
    raw = (bits >> 13) & 65535
    word = (raw + high.int() - (16 << 10)).short()
    word = torch.where((word < 1024) | (code == 0), 0, word | (code.short() & -32768))
    expected = byte_low(high.contiguous().view(torch.float16), code)
    torch.testing.assert_close(word, expected.view(torch.int16), atol=0, rtol=0)


def test_corrections():
    x = torch.randn(1 << 18, generator=torch.Generator().manual_seed(2026))
    high = half_rhs(x)
    exp = (high.view(torch.int16).int() >> 10) & 31
    inv = ((127 + 41 - exp) << 23).view(torch.float)
    base = high.float() / 512
    code = (((x - base) * inv + 12582912).view(torch.int32) - 0x4B400000).masked_fill_(base == 0, 0)
    assert torch.equal(code.clamp_(-128, 127).to(torch.int8), byte_code(x, high))
    restored = base + byte_low(high, byte_code(x, high)).float() / 512
    assert (x - restored).norm() / x.norm() < 3e-6


def test_layout():
    code = torch.randint(-128, 128, (3, 4, 128, 128), dtype=torch.int8, generator=torch.Generator().manual_seed(4321))
    payload = pack_codes(code)
    assert tuple(payload.shape) == (3, 2, 128, 128)
    assert torch.equal(unpack_codes(payload), code)
    # Hardware face i stores 16 consecutive rows of sixteen columns.
    packed = payload.view(-1, 4, 2, 16, 4, 2, 16).permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(torch.int8).flatten()
    for page, head in ((0, 0), (1, 3), (2, 1)):
        for row in range(128):
            for col in range(0, 128, 16):
                tile = ((page * 4 + head) * 4 + row // 32) * 4 + col // 32
                face = (row // 16 % 2) * 2 + (col // 16 % 2)
                offset = tile * 1024 + face * 256 + (row % 16) * 16
                assert torch.equal(packed[offset : offset + 16], code[page, head, row, col : col + 16])


def test_pages():
    gen = torch.Generator().manual_seed(238)
    golden = {name: torch.randn(511, 8, 128, generator=gen) for name in ("k", "v")}
    pages = torch.tensor([[4, 6, 3, 2, 1, 0, 5, 7]], dtype=torch.int32)
    for rank in range(4):
        args = golden, rank, [511], pages, 8
        opts = dict(paired=True, fp16_kv=True, float_attn=True)
        packed = paged_kv(*args, **opts, byte_kv=True)
        reference = paged_kv(*args, **opts, byte_reference=True)
        assert torch.equal(decompress(packed).flatten(0, 1).view(torch.int16), reference.view(torch.int16))


def test_ninth_bit():
    high = (torch.arange(31, dtype=torch.int16)[:, None] << 10).expand(-1, 512)
    codes = torch.arange(-256, 256, dtype=torch.int16).expand_as(high).contiguous()
    payload = (codes >> 1).to(torch.int8)
    word = high | (codes & 1)
    recovered = payload.short() * 2 + (word & 1)
    assert torch.equal(recovered, codes)
    bits = recovered.float().view(torch.int32)
    raw = (bits >> 13) & 65535
    magnitude = (raw + (word.int() & 0x7C00) - (17 << 10)).short()
    low = torch.where((magnitude < 1024) | (recovered == 0), 0, magnitude | (recovered & -32768))
    expected = byte_low(high.contiguous().view(torch.float16), codes, ninth_bit=True)
    assert torch.equal(low, expected.view(torch.int16))
    gen = torch.Generator().manual_seed(210)
    golden = {name: torch.randn(257, 8, 128, generator=gen) for name in ("k", "v")}
    pages = torch.tensor([[2, 0, 1]], dtype=torch.int32)
    args = golden, 3, [257], pages, 3
    opts = dict(paired=True, fp16_kv=True, float_attn=True, ninth_bit=True)
    packed = paged_kv(*args, **opts, byte_kv=True)
    reference = paged_kv(*args, **opts, byte_reference=True)
    assert torch.equal(decompress(packed, ninth_bit=True).flatten(0, 1).view(torch.int16), reference.view(torch.int16))


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_all_codes()
    test_corrections()
    test_layout()
    test_pages()
    test_ninth_bit()
    print("All cache byte checks passed")
