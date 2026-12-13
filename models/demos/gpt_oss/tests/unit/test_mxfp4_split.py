# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the exact MXFP4 split packer (tt/fused_decode/mxfp4_split.py, GPT_OSS_DECODE_EXPERTS_SPLIT):
the split itself, the BFP4 / BFP2 byte layout, the per-column stream bytes and the compressed custom_mm metadata words,
with gpt-oss-20b's gate|up width (k_tiles = 90, a multiple of the 10 tiles a metadata word holds)."""

import pytest
import torch

from models.demos.gpt_oss.tt.fused_decode import mxfp4_split as ms

TILE, FACE = ms.TILE, ms.FACE
CODES = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6])  # MXFP4 (E2M1) magnitudes


def _mxfp4(E, K, N, seed=0):
    """Random exact MXFP4 values [E, K, N]: per 32 input values of a column one scale 2^s."""
    g = torch.Generator().manual_seed(seed)
    mag = CODES[torch.randint(0, len(CODES), (E, K, N), generator=g)]
    sign = torch.where(torch.rand(E, K, N, generator=g) < 0.5, -1.0, 1.0)
    s = torch.randint(-12, 2, (E, K // 32, 1, N), generator=g).float()
    return (sign * mag).reshape(E, K // 32, 32, N) * torch.pow(2.0, s).reshape(E, K // 32, 1, N)


def _w(E, K, N, seed=0):
    return _mxfp4(E, K, N, seed).reshape(E, K, N)


def test_split_exact_parts():
    w = _w(2, 128, 64)
    small, big = ms.split_exact(w)
    assert torch.equal(small + big, w)
    g = w.reshape(2, 128 // FACE, FACE, 64)
    m = g.abs().amax(-2, keepdim=True)
    u = torch.where(m > 0, torch.pow(2.0, torch.floor(torch.log2(m.clamp_min(1e-38))) - 3), torch.ones_like(m))
    s = (small.reshape(g.shape) / u).abs()
    b = (big.reshape(g.shape) / u).abs()
    assert torch.isin(s, torch.tensor([0.0, 1, 2, 3, 4, 6])).all(), "small part must be BFP4-exact codes"
    assert torch.isin(b, torch.tensor([0.0, 8])).all(), "big part must be 0 or 8 u"


def test_split_exact_rejects_non_mxfp4(expect_error):
    w = _w(1, 32, 32)
    w[0, 0, 0] = 0.3 * w[0, 1:16, 0].abs().max()  # not on the group's grid
    with expect_error(AssertionError, ""):
        ms.split_exact(w)


@pytest.mark.parametrize("bits, nbytes", [(3, ms.BFP4_BYTES), (1, ms.BFP2_BYTES)])
def test_pack_bfp_round_trip(bits, nbytes):
    small, big = ms.split_exact(_w(1, 64, 96, seed=1))
    part = small if bits == 3 else big
    tiles = ms.stored_tiles(part).reshape(-1, TILE, TILE)
    raw = ms.pack_bfp(tiles, bits)
    assert raw.dtype == torch.uint8 and raw.shape == (tiles.shape[0], nbytes)
    assert torch.equal(ms.unpack_bfp(raw, bits), tiles.float())


def test_pack_bfp_byte_layout():
    """64 exponent bytes (face-major, one per face row), then per face row the codes packed little-end first."""
    t = torch.zeros(1, TILE, TILE)
    t[0, 0, 0] = 1.0  # face 0, row 0, element 0
    t[0, 0, 1] = -0.5  # face 0, row 0, element 1
    t[0, 0, FACE] = 2.0  # face 1, row 0, element 0
    t[0, FACE + 1, 0] = 4.0  # face 2, row 1, element 0
    raw = ms.pack_bfp(t, 3)
    exps = raw[0, :64].reshape(4, FACE)
    assert exps[0, 0] == 127  # largest exponent of face 0 row 0: 1.0
    assert exps[1, 0] == 128 and exps[2, 1] == 129 and exps[0, 1] == 0
    words = raw[0, 64:].to(torch.int64).reshape(-1, 4)
    words = (words * torch.tensor([1, 256, 65536, 16777216])).sum(-1)
    # face 0 row 0: E = 127, step 2^(127 - 129) = 0.25 -> 1.0 = 4, -0.5 = sign | 2
    assert words[0] & 0xF == 4 and (words[0] >> 4) & 0xF == (8 | 2)
    # face 1 row 0 starts after face 0's 16 rows x 2 words: 2.0 at E 128 -> 4
    assert words[2 * FACE] & 0xF == 4


@pytest.mark.parametrize("with_round", [False, True])
def test_pack_columns_reconstructs_weights(with_round):
    E, K, N = 2, 64, 64
    w = _w(E, K, N, seed=2)
    bias = torch.randn(E, N)
    out = ms.pack_columns(w, bias, with_round=with_round)
    p4, p2 = out[:2]
    kt, nt = K // TILE, N // TILE
    assert p4.shape == (E, nt, (kt + 1) * ms.BFP4_BYTES) and p2.shape == (E, nt, kt * ms.BFP2_BYTES)
    small = ms.unpack_bfp(p4[..., : kt * ms.BFP4_BYTES].reshape(-1, ms.BFP4_BYTES), 3).reshape(E, nt, kt, TILE, TILE)
    big = ms.unpack_bfp(p2.reshape(-1, ms.BFP2_BYTES), 1).reshape(E, nt, kt, TILE, TILE)
    stored = small + big  # stored[e, n, k] = W[e, k, n] tile-transposed
    w_back = stored.permute(0, 2, 4, 1, 3).reshape(E, K, N)
    assert torch.equal(w_back, w)
    b_tile = ms.unpack_bfp(p4[..., kt * ms.BFP4_BYTES :].reshape(-1, ms.BFP4_BYTES), 3).reshape(E, nt, TILE, TILE)
    assert torch.equal(b_tile, ms.bias_tiles_t(bias.reshape(E, nt, TILE)))  # the bias terms at K 0 and 16 only
    b_back = (b_tile[..., 0] + b_tile[..., FACE]).reshape(E, N)
    torch.testing.assert_close(b_back, bias, atol=0, rtol=2**-3)  # two BFP4 terms per bias
    if with_round:
        r4 = out[2]
        rounded = ms.unpack_bfp(r4[..., : kt * ms.BFP4_BYTES].reshape(-1, ms.BFP4_BYTES), 3)
        assert torch.equal(rounded.reshape(E, nt, kt, TILE, TILE), ms.stored_tiles(ms.round_k(w)))
        assert torch.equal(r4[..., kt * ms.BFP4_BYTES :], p4[..., kt * ms.BFP4_BYTES :])  # the same bias tile


def test_round_k_is_bfp4_along_k():
    w = torch.randn(1, 64, 32)
    r = ms.round_k(w)
    assert torch.equal(ms.round_k(r), r)  # already on the grid
    tiles = ms.stored_tiles(r).reshape(-1, TILE, TILE)
    assert torch.equal(ms.unpack_bfp(ms.pack_bfp(tiles, 3), 3), tiles)  # BFP4-exact in the stored layout


def _decode_metadata(words, n):
    """Independent reading of the compressed custom_mm metadata: word i holds the format of the tile before it (bits
    1:0) and, per tile j < 10, use_b at bit 3j + 2 and the format at bits 3j + 3 .. 3j + 4."""
    tiles, prevs = [], []
    for i, w in enumerate(words):
        prevs.append(w & 3)
        for j in range(min(10, n - 10 * i)):
            tiles.append(((w >> (3 * j + 2)) & 1, (w >> (3 * j + 3)) & 3))
    return tiles, prevs


@pytest.mark.parametrize("k_tiles", [90, 89, 10, 1])  # 90: gpt-oss-20b gate|up (hidden 2880 / 32)
def test_gate_up_metadata(k_tiles):
    s4, s2 = ms.gate_up_sequences(k_tiles)
    assert len(s4) % 2 == 0 and len(s2) % 2 == 0
    assert s4[: k_tiles + 1] == [(1, ms.FMT_BFP4)] * (k_tiles + 1)
    assert s2[:k_tiles] == [(1, ms.FMT_BFP2)] * k_tiles
    for seq in (s4, s2):
        words = ms.metadata_words(seq)
        assert len(words) == -(-len(seq) // 10)
        assert all(0 <= w < 2**32 for w in words)
        tiles, prevs = _decode_metadata(words, len(seq))
        assert tiles == list(seq)
        assert prevs[0] == ms.FMT_ZERO
        assert prevs[1:] == [seq[10 * i - 1][1] for i in range(1, len(words))]


def test_metadata_word_boundary_at_10_tiles():
    """k_tiles = 90 -> the BFP2 call is exactly 9 full words: no partial last word, each word's prev format = BFP2."""
    _, s2 = ms.gate_up_sequences(90)
    words = ms.metadata_words(s2)
    assert len(s2) == 90 and len(words) == 9
    assert [w & 3 for w in words] == [ms.FMT_ZERO] + [ms.FMT_BFP2] * 8
    assert all(w >> 32 == 0 for w in words) and words[-1] >> (3 * 9 + 3) & 3 == ms.FMT_BFP2


def test_metadata_rejects_bad_lengths(expect_error):
    with expect_error(AssertionError, ""):
        ms.metadata_words([(1, ms.FMT_BFP4)] * 3)  # odd
    with expect_error(AssertionError, ""):
        ms.metadata_words([(1, ms.FMT_BFP4)] * 258)  # over 256


@pytest.mark.parametrize("ranks", [None, 0, 1, 4])
def test_down_sequences(ranks):
    seg, num_sel = 12, 4
    s4, s2 = ms.down_sequences(seg, num_sel, ranks)
    assert s4 == [(1, ms.FMT_BFP4)] * ((seg + 1) * num_sel)
    exact = num_sel if ranks is None else ranks
    if exact == 0:
        assert s2 == [(1, ms.FMT_ZERO), (1, ms.FMT_ZERO)]
    else:
        body = ([(1, ms.FMT_BFP2)] * seg + [(1, ms.FMT_ZERO)]) * exact
        assert s2[: len(body)] == body and len(s2) - len(body) in (0, 1)
    for seq in (s4, s2):
        assert _decode_metadata(ms.metadata_words(seq), len(seq))[0] == list(seq)


@pytest.mark.parametrize("dtype, expected", [("split", (True, None)), ("split_r0", (True, 0)), ("split_r1", (True, 1))])
def test_split_spec(dtype, expected):
    assert ms.split_spec(dtype) == expected
    assert ms.split_spec(None) == (False, None)


def test_page_bytes():
    assert ms.page_bytes(91 * ms.BFP4_BYTES) % 64 == 0
    assert (91 * ms.BFP4_BYTES) % ms.page_bytes(91 * ms.BFP4_BYTES) == 0
    assert ms.page_bytes(90 * ms.BFP2_BYTES) <= 16384
