# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host packing for one TP4 attention shard. No device imports."""

import torch
from torch.nn.functional import pad


def coefficients(weights, rank, *, fold=True):
    """Rows for 6 Q, 6 relative, K0, K1, V0, V1. Four 128-column sticks per owner."""
    c = torch.zeros((16, 4, 128))
    c[:6, 0] = weights["attn.q_l2_clip.scale"].chunk(4)[rank]
    c[6:12, 0, :16] = weights["attn.rel_l2_clip.scale"].chunk(4)[rank]
    for start, name in ((12, "k"), (14, "v")):
        prefix = f"attn.{name}_sconv."
        if prefix + "weight" in weights:
            taps = weights[prefix + "weight"][:, 0].flip(-1)
        else:
            taps = weights[prefix + "static_w"].T
        c[start : start + 2] = taps.chunk(4)[rank].reshape(2, 128, 4).transpose(1, 2)
    # The convolution includes its input before division by sqrt(5) or 3.
    if fold:
        c[12:, 0] += 1
    return c.view(-1, 128).bfloat16()


def relative_bank(proj, *, paired=False):
    """One transposed 32-key profile per integer offset, indexed by p - tile_start."""
    if tuple(proj.shape) != (16, 1024):
        raise ValueError(proj.shape)
    # Distance 1055 or further uses the all-zero sentinel.
    distances = torch.arange(1056)[:, None] - torch.arange(32)[None, :]
    values = proj.T[distances.clamp(0, 1023)]
    values[(distances < 0) | (distances >= 1024)] = 0
    # A relative head is only half a tile. Pair its low term with the
    # same 16 coefficients, preserving both terms in a single dot product.
    if paired:
        return torch.cat((values, values), dim=-1).bfloat16()
    return pad(values, (0, 16)).bfloat16()


def injected_projections(golden, weights, rank, tokens):
    """Match projection GEMM layout with 70 FP32 tiles. Pad unused user rows with zero."""
    cols = torch.zeros(32, 70, 32)

    def matrix(name):
        return weights["attn." + name].chunk(4)[rank]

    def place(tile, source, name):
        x = golden[source + "_input"][tokens]
        y = torch.nn.functional.linear(x, matrix(name))
        cols[: len(tokens)].view(len(tokens), -1)[:, 32 * tile : 32 * tile + y.shape[-1]] = y

    for offset, name in [
        (0, "wq_du.weight"),
        (24, "gate_attn.weight"),
        (48, "wr_du.weight"),
        (51, "attn_sink_proj.weight"),
    ]:
        place(offset, "q", name)
    for offset, kind in [(52, "k"), (61, "v")]:
        place(offset, kind, f"w{kind}_dv.weight")
        name = f"{kind}_sconv.weight_proj"
        if "attn." + name in weights:
            place(offset + 8, kind, name)
    return cols.transpose(0, 1).contiguous()


def decode_history(storage):
    """Decode the signed E6M9 words from the three-row ring."""
    word = storage.bfloat16().view(torch.int16).int()
    mag = word & 0x7FFF
    value = ((mag << 14) + (96 << 23)).masked_fill(mag == 0, 0)
    return (value | ((word & 0x8000) << 16)).view(torch.float32)


def history(golden, rank, positions, pages, n_pages, precise=False, float_ring=False):
    """Populate raw history as if previous tokens had updated the page-local 3-entry ring."""
    raw = torch.zeros(n_pages, 4, 3, 128)
    for user, pos in enumerate(positions):
        for j in range(max(0, pos - 3), pos):
            p = int(pages[user, j // 128])
            for pair, kind in ((0, "k"), (2, "v")):
                raw[p, pair : pair + 2, (j % 128) % 3] = golden[kind + "_raw"][j].chunk(4)[rank].reshape(2, 128)
    raw = raw.view(-1, 128)
    if float_ring:
        return raw
    if not precise:
        return raw.bfloat16()
    bits = raw.view(torch.int32)
    mag = bits & 0x7FFFFFFF
    bias = 96 << 23
    mag = mag.masked_fill(mag < bias + (1 << 23), bias)
    word = ((mag + 8191 - bias + ((mag >> 14) & 1)) >> 14).clamp_max(0x7FFF)
    return (word | ((bits >> 16) & 0x8000)).short().view(torch.bfloat16)


def half_rhs(x):
    """Round normalized K/V to 9 explicit fraction bits and store with 2^9 scale."""
    scaled = x * 512
    bits = scaled.contiguous().view(torch.int32)
    rounded = (bits + 8191 + ((bits >> 14) & 1)) & -16384
    return rounded.view(torch.float32).masked_fill_(scaled.abs() < 2**-14, 0).half()


def decode_half(storage):
    return storage.bfloat16().view(torch.float16).float() / 512


def byte_unit(high):
    """Code spacing in unscaled KV units, derived from the high half exponent."""
    exp = (high.contiguous().view(torch.int16).int() >> 10) & 31
    return ((exp + 127 - 41) << 23).view(torch.float)


def byte_code(x, high, *, ninth_bit=False):
    """Signed nearest-even error, with the upper endpoint clipped by one unit."""
    base = high.float() / 512
    if ninth_bit:
        return torch.round((x - base) * 2 / byte_unit(high)).masked_fill_(base == 0, 0).clamp_(-256, 255).short()
    return torch.round((x - base) / byte_unit(high)).masked_fill_(base == 0, 0).clamp_(-128, 127).to(torch.int8)


def byte_low(high, code, *, ninth_bit=False):
    return half_rhs(code.float() * byte_unit(high) * (0.5 if ninth_bit else 1.0))


def _faces(x):
    # Convert each rank's row-major host matrices to consecutive device faces.
    return x.reshape(-1, 4, 2, 16, 4, 2, 16).permute(0, 1, 4, 2, 5, 3, 6).contiguous()


def _matrices(x):
    return x.reshape(-1, 4, 4, 2, 2, 16, 16).permute(0, 1, 3, 5, 2, 4, 6).reshape(-1, 128, 128)


def pack_codes(code):
    """Each BF16 tile holds the bytes of two successive high tiles."""
    return _matrices(_faces(code).view(torch.bfloat16)).view(-1, 2, 128, 128)


def unpack_codes(storage):
    return _matrices(_faces(storage).view(torch.int8)).view(-1, 4, 128, 128)


def offset_code(x, *, ninth_bit=False):
    """E5M9 high one or two ULPs beyond x and the opposite residual mantissa."""
    bits = x.contiguous().view(torch.int32)
    mag = bits & 0x7FFFFFFF
    raw = (mag - (103 << 23)).masked_fill(mag < (104 << 23), 0)
    m = ((raw + 16383) >> 14) + 1
    m += (m & 511) == 0
    tiny = mag < (113 << 23)
    small = (raw + 8191 + ((raw >> 14) & 1)) >> 14
    m = torch.where(tiny, small.clamp_max((10 << 9) - 1), m)
    high = ((m << 1) | ((bits >> 16) & 0x8000)).short().view(torch.float16)
    precision = 9 if ninth_bit else 8
    # The correction is a normal half with the same sign as x subtracted
    # from the high term. Round only the normalized residual mantissa.
    unit = byte_unit(high) * 256
    mantissa = (high.float().abs() / 512 - x.abs()) / unit - 1
    code = torch.round(mantissa * (1 << precision)).clamp_(0, (1 << precision) - 1).masked_fill_(tiny, 0).short()
    return high, code


def offset_low(high, code, *, ninth_bit=False):
    word = high.contiguous().view(torch.int16).int()
    base = (word & 0xFC00) + (23 << 10)
    decoded = base + (code.int() << (1 if ninth_bit else 2))
    return decoded.masked_fill_((word & 0x7C00) < (10 << 10), 0).short().view(torch.float16)


def decompress(storage, *, ninth_bit=False, offset_kv=False):
    """Expose a six-matrix page as high and low halves for the ordinary checks."""
    pages = storage.view(-1, 6, 128, 128)
    high = pages[:, :4].contiguous()
    codes = unpack_codes(pages[:, 4:])
    unused = high.isnan()
    if (codes[unused] != 85).any():
        raise AssertionError("Correction payload changed on a poisoned cache row")
    if offset_kv:
        codes = codes.view(torch.uint8)
    if ninth_bit:
        words = high.view(torch.int16)
        codes = codes.short() * 2 + (words & 1)
        high = torch.where(unused, words, words & -2).view(torch.bfloat16)
    decode = offset_low if offset_kv else byte_low
    low = decode(high.view(torch.float16), codes, ninth_bit=ninth_bit).view(torch.bfloat16)
    low[unused] = torch.nan
    return torch.cat((high, low), dim=1)


def paged_kv(
    golden,
    rank,
    positions,
    pages,
    n_pages,
    fp16_kv=False,
    paired=False,
    *,
    float_attn=False,
    byte_kv=False,
    byte_reference=False,
    ninth_bit=False,
    offset_kv=False,
):
    # Poison unallocated rows to detect leakage past the causal boundary.
    if (ninth_bit or offset_kv) and not (byte_kv or byte_reference):
        raise ValueError("The selected correction format requires byte corrections")
    if byte_kv or byte_reference:
        assert float_attn and paired and fp16_kv and not (byte_kv and byte_reference)
    kv = torch.full((n_pages, 8 if paired and not byte_kv else 4, 128, 128), torch.nan, dtype=torch.bfloat16)
    if byte_kv:
        corrections = torch.full((n_pages, 4, 128, 128), 85, dtype=torch.int8)
    for i, pos in enumerate(positions):
        for start in range(0, pos, 128):
            physical = int(pages[i, start // 128])
            end = min(pos, start + 128)
            for group, name in ((0, "k"), (2, "v")):
                x = golden[name][start:end, rank * 2 : rank * 2 + 2].transpose(0, 1)
                if float_attn:
                    assert paired and fp16_kv
                    if offset_kv:
                        high, code = offset_code(x, ninth_bit=ninth_bit)
                    else:
                        high = half_rhs(x)
                    if ninth_bit or offset_kv:
                        if not offset_kv:
                            code = byte_code(x, high, ninth_bit=True)
                        if byte_kv:
                            packed = high.view(torch.int16) | (code & int(ninth_bit))
                            kv[physical, group : group + 2, : end - start] = packed.view(torch.bfloat16)
                            corrections[physical, group : group + 2, : end - start] = (code >> int(ninth_bit)).to(
                                torch.int8
                            )
                        else:
                            assert byte_reference
                            decode = offset_low if offset_kv else byte_low
                            low = decode(high, code, ninth_bit=ninth_bit)
                            kv[physical, group : group + 2, : end - start] = high.view(torch.bfloat16)
                            kv[physical, group + 4 : group + 6, : end - start] = low.view(torch.bfloat16)
                        continue
                    kv[physical, group : group + 2, : end - start] = high.view(torch.bfloat16)
                    if byte_kv:
                        corrections[physical, group : group + 2, : end - start] = byte_code(x, high)
                        continue
                    low = byte_low(high, byte_code(x, high)) if byte_reference else half_rhs(x - high.float() / 512)
                    kv[physical, group + 4 : group + 6, : end - start] = low.view(torch.bfloat16)
                elif paired:
                    high = x.bfloat16()
                    kv[physical, group : group + 2, : end - start] = high
                    kv[physical, group + 4 : group + 6, : end - start] = x - high.float()
                else:
                    kv[physical, group : group + 2, : end - start] = half_rhs(x).view(torch.bfloat16) if fp16_kv else x
    if byte_kv:
        kv = torch.cat((kv, pack_codes(corrections)), dim=1)
    return kv.flatten(0, 1)
