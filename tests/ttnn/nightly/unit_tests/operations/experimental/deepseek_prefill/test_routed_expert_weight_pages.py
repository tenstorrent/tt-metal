# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Table-addressed weights of ``unified_routed_expert_moe`` (``weight_pages``): the op reads every gate / up / down weight
tile through a host-built page table from byte streams instead of from per-expert weight tensors.

Table layout (uint32, one row per local expert e): the gate columns' entries (weights_n_gate_up), then up's (same
count), then down's (weights_n_down); each entry is (dram_bank_id, byte_offset) of the column's tile k = 0, relative to
the source tensor's buffer address in that bank. Tile k of the column is at byte_offset + k * k_stride. Gate and up
entries are relative to gate_up_weight_source, down's to down_weight_source; with up_weight_source (up's tiles in their
own allocation, as gpt-oss's TP prefill keeps them), up's are relative to it instead.

Host tests (torch only, no device): the BFP packer below produces the device's tile bytes for values on the BFP grid,
and reading tile (e, column, k) through a built table returns that tile's bytes.

Device tests (one Blackhole chip): random weights on the BFP grid, run the op once with per-expert weight tensors and
once with the same tiles scattered over the 8 DRAM banks of two width-sharded uint8 streams (random bank per column,
random gaps and garbage between them, gaps between a column's tiles). The two outputs must be bit-identical, and close
to an fp32 torch reference. A second table-addressed call with other weights in newly allocated streams and table of
the same specs must hit the program cache and match its own reference (the cache hit patches the stream and table
addresses). Covers bfloat4_b tile-transposed tiles (gpt-oss GPTQ), bfloat8_b, 32 local experts with a 768-wide
intermediate (gpt-oss-20b TP=4: every device holds a quarter of every expert), and multi-chunk experts at 4096 tokens
per expert (the tall expert-group grid, next-chunk prefetch within an expert, a one-token final tile-row), and up tiles
in a third stream passed as up_weight_source.
"""

import pytest
import torch

try:
    from loguru import logger

    import ttnn
    from tests.ttnn.utils_for_testing import comp_pcc
    from tt_py_test_utils_common.utility_functions import is_blackhole
except ImportError:  # host-only run without a ttnn build: only the host tests below can run
    ttnn = None

TILE = 32
FACE = 16
EMB = 2880  # gpt-oss-20b hidden size
K_GU = EMB // TILE  # gate / up K tiles
N_D = EMB // TILE  # down output tile columns
N_GU = 24  # gate / up tile columns per expert: a 768-wide TP quarter of the 2880 intermediate, padded
SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0
BITS = {"bf4": 3, "bf8": 7}  # BFP magnitude bits (bfloat4_b, bfloat8_b)


# ----------------------------------------------------------------------------------------------- host-only helpers


def tile_bytes(bits):
    """Bytes of one BFP tile: 64 shared exponents, then 1024 values of (bits + 1) bits."""
    return 64 + 1024 * (bits + 1) // 8


def tile_transpose(w):
    """Transpose every 32x32 tile of w [K, N] in place (the tile grid is unchanged). Its own inverse."""
    K, N = w.shape
    return w.reshape(K // TILE, TILE, N // TILE, TILE).permute(0, 3, 2, 1).reshape(K, N)


def _faces(tiles):
    """[n, 32, 32] -> [n, 4, 16, 16] faces in tile order (face 0: rows 0-15 x cols 0-15, 1: cols 16-31, 2, 3)."""
    n = tiles.shape[0]
    return tiles.reshape(n, 2, FACE, 2, FACE).permute(0, 1, 3, 2, 4).reshape(n, 4, FACE, FACE)


def _unfaces(f):
    n = f.shape[0]
    return f.reshape(n, 2, 2, FACE, FACE).permute(0, 1, 3, 2, 4).reshape(n, TILE, TILE)


def _exp_fp32(x):
    """Biased FP32 exponent field of x (0 for 0)."""
    return (x.float().contiguous().view(torch.int32) >> 23) & 0xFF


def bfp_quantize(tiles, bits):
    """[n, 32, 32] -> the nearest values on the BFP grid (one exponent per 16-value face row, `bits` magnitude
    bits), which a BFP pack stores exactly."""
    f = _faces(tiles.float())
    E = _exp_fp32(f.abs().amax(-1, keepdim=True))
    scale = torch.pow(2.0, (E - 127 - (bits - 1)).float())
    q = torch.clamp(torch.round(f.abs() / scale), max=(1 << bits) - 1)
    return _unfaces(torch.where(E > 0, torch.sign(f) * q * scale, torch.zeros_like(f)))


def pack_bfp(tiles, bits):
    """[n, 32, 32] values on the BFP grid -> [n, tile_bytes(bits)] uint8, the device's BFP tile bytes (tt_metal
    blockfloat_common.cpp, is_exp_a = false): 64 exponent bytes (face-major, one per face row), then per face row the
    16 values as (sign << bits) | magnitude, packed into 32-bit words with element 0 in the low bits."""
    f = _faces(tiles.float())
    E = _exp_fp32(f).amax(-1)  # [n, 4, 16]
    scale = torch.pow(2.0, (E.float() - 127 - (bits - 1)).unsqueeze(-1))
    mag = f.abs() / scale
    q = torch.round(mag)
    assert torch.equal(q, mag) and (q <= (1 << bits) - 1).all(), "value not on the BFP grid"
    sign = ((f < 0) & (q > 0)).to(torch.int64)
    code = (sign << bits) | q.to(torch.int64)
    per_word = 32 // (bits + 1)
    code = code.reshape(*code.shape[:-1], FACE // per_word, per_word)
    words = (code << (torch.arange(per_word) * (bits + 1))).sum(-1).reshape(f.shape[0], -1)
    wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], -1).reshape(f.shape[0], -1)
    return torch.cat([E.reshape(E.shape[0], -1), wbytes], -1).to(torch.uint8)


def unpack_bfp(raw, bits):
    """Inverse of pack_bfp: [n, tile_bytes(bits)] uint8 -> [n, 32, 32] float."""
    n = raw.shape[0]
    E = raw[:, :64].to(torch.int64).reshape(n, 4, FACE)
    words = (raw[:, 64:].to(torch.int64).reshape(n, -1, 4) * torch.tensor([1, 1 << 8, 1 << 16, 1 << 24])).sum(-1)
    per_word = 32 // (bits + 1)
    code = (words.unsqueeze(-1) >> (torch.arange(per_word) * (bits + 1))) & ((1 << (bits + 1)) - 1)
    code = code.reshape(n, 4, FACE, FACE)
    q = (code & ((1 << bits) - 1)).float()
    sign = torch.where((code >> bits) & 1 == 1, -1.0, 1.0)
    return _unfaces(sign * q * torch.pow(2.0, (E.float() - 127 - (bits - 1)).unsqueeze(-1)))


def on_bfp_grid(stored, bits):
    """stored [K, N] (the layout the device tiles) -> the same matrix with every tile moved onto the BFP grid."""
    K, N = stored.shape
    tiles = stored.reshape(K // TILE, TILE, N // TILE, TILE).permute(0, 2, 1, 3).reshape(-1, TILE, TILE)
    q = bfp_quantize(tiles, bits)
    return q.reshape(K // TILE, N // TILE, TILE, TILE).permute(0, 2, 1, 3).reshape(K, N)


def column_tile_bytes(stored, bits):
    """stored [K, N] -> [N / 32, K / 32, tile_bytes] uint8: column n's tiles k = 0.. as the device stores them."""
    K, N = stored.shape
    tiles = stored.reshape(K // TILE, TILE, N // TILE, TILE).permute(2, 0, 1, 3).reshape(-1, TILE, TILE)
    return pack_bfp(tiles, bits).reshape(N // TILE, K // TILE, -1)


def scatter_columns(columns, k_stride, banks, gen):
    """columns: [C, K, tile_bytes] uint8 -> (bank_bytes [banks, L] uint8, entries [C, 2] int64 (bank, byte offset)).

    Each column goes to a random bank, in random order, after a random gap (whole 64-byte units); its tiles sit
    k_stride bytes apart. Every byte no tile covers is random, so a misaddressed read returns garbage."""
    C, K, tb = columns.shape
    assert k_stride % 64 == 0 and k_stride >= tb
    span = (K - 1) * k_stride + tb
    span = (span + 63) // 64 * 64
    entries = torch.zeros(C, 2, dtype=torch.int64)
    cursor = [0] * banks
    for c in torch.randperm(C, generator=gen).tolist():
        b = int(torch.randint(banks, (1,), generator=gen))
        cursor[b] += 64 * int(torch.randint(4, (1,), generator=gen))
        entries[c] = torch.tensor([b, cursor[b]])
        cursor[b] += span
    length = max(cursor) + 64
    bank_bytes = torch.randint(256, (banks, length), dtype=torch.uint8, generator=gen)
    for c in range(C):
        b, off = entries[c].tolist()
        for k in range(K):
            bank_bytes[b, off + k * k_stride : off + k * k_stride + tb] = columns[c, k]
    return bank_bytes, entries


def page_table(gate_entries, up_entries, down_entries):
    """Per-expert entries ([E, n_gu, 2], [E, n_gu, 2], [E, n_d, 2]) -> the op's weight_pages rows [E, 2 * (2 n_gu +
    n_d)]: gate's entries, then up's, then down's."""
    E = gate_entries.shape[0]
    return torch.cat([gate_entries, up_entries, down_entries], dim=1).reshape(E, -1)


def read_via_table(bank_bytes, table, e, entry, k, k_stride, tb):
    """Bytes of tile k of the column whose entry index (in the expert's row) is `entry`, read the way the kernel does."""
    bank, off = table[e, 2 * entry].item(), table[e, 2 * entry + 1].item()
    return bank_bytes[bank, off + k * k_stride : off + k * k_stride + tb]


def width_sharded_rows(bank_bytes):
    """[banks, L] -> [L / 64, banks * 64]: the uint8 ROW_MAJOR tensor whose DRAM width-sharded layout (one 64-byte
    page per shard row, shard b on bank b) holds bank b's bytes contiguously (the decode expert streams' layout)."""
    banks, L = bank_bytes.shape
    assert L % 64 == 0
    return torch.cat([bank_bytes[b].reshape(L // 64, 64) for b in range(banks)], dim=-1)


def _expert_streams(stored, bits, gu_stride, d_stride, banks, gen, separate_up=False):
    """stored: per expert {gate, up, down} [K, N] on the BFP grid -> (gate/up bank bytes, up bank bytes, down bank
    bytes, table). separate_up: gate and up columns go to two streams (up's entries relative to the up stream, the
    op's up_weight_source); otherwise both share the gate/up stream and the up bank bytes are that stream."""
    E = len(stored)
    n_gu = stored[0]["gate"].shape[1] // TILE
    n_d = stored[0]["down"].shape[1] // TILE
    d_cols = torch.cat([column_tile_bytes(stored[e]["down"], bits) for e in range(E)])
    if separate_up:
        g_cols = torch.cat([column_tile_bytes(stored[e]["gate"], bits) for e in range(E)])
        u_cols = torch.cat([column_tile_bytes(stored[e]["up"], bits) for e in range(E)])
        gu_bytes, g_entries = scatter_columns(g_cols, gu_stride, banks, gen)
        up_bytes, u_entries = scatter_columns(u_cols, gu_stride, banks, gen)
        g_entries, u_entries = g_entries.reshape(E, n_gu, 2), u_entries.reshape(E, n_gu, 2)
    else:
        gu_cols = torch.cat([column_tile_bytes(stored[e][r], bits) for e in range(E) for r in ("gate", "up")])
        gu_bytes, gu_entries = scatter_columns(gu_cols, gu_stride, banks, gen)
        up_bytes = gu_bytes
        gu_entries = gu_entries.reshape(E, 2, n_gu, 2)
        g_entries, u_entries = gu_entries[:, 0], gu_entries[:, 1]
    d_bytes, d_entries = scatter_columns(d_cols, d_stride, banks, gen)
    table = page_table(g_entries, u_entries, d_entries.reshape(E, n_d, 2))
    return gu_bytes, up_bytes, d_bytes, table


def _pad_banks(bank_bytes, length, gen):
    """[banks, L] -> [banks, length] (length >= L): random bytes appended, so two scatters share one tensor spec."""
    banks, L = bank_bytes.shape
    return torch.cat([bank_bytes, torch.randint(256, (banks, length - L), dtype=torch.uint8, generator=gen)], dim=1)


def _random_stored(E, k_gu, n_gu, n_d, bits, gen):
    def w(k, n, s):
        return on_bfp_grid(torch.randn(k * TILE, n * TILE, generator=gen) * s, bits)

    return [{"gate": w(k_gu, n_gu, 0.08), "up": w(k_gu, n_gu, 0.08), "down": w(n_gu, n_d, 0.05)} for _ in range(E)]


@pytest.mark.parametrize("fmt", ["bf4", "bf8"])
def test_bfp_pack_round_trip(fmt):
    """Host only: values on the BFP grid pack and unpack exactly (byte count = the device tile size)."""
    bits = BITS[fmt]
    gen = torch.Generator().manual_seed(1)
    tiles = bfp_quantize(torch.randn(6, TILE, TILE, generator=gen) * 0.1, bits)
    tiles[0, 3] = 0.0  # an all-zero face row
    raw = pack_bfp(tiles, bits)
    assert raw.shape == (6, tile_bytes(bits))
    assert torch.equal(unpack_bfp(raw, bits), tiles)
    assert tile_bytes(3) == 576 and tile_bytes(7) == 1088


def test_tile_transpose_is_involution():
    """Host only: tile_transpose transposes each tile and is its own inverse."""
    w = torch.randn(64, 96)
    assert torch.equal(tile_transpose(tile_transpose(w)), w)
    assert torch.equal(tile_transpose(w)[32:64, 64:96], w[32:64, 64:96].T)


@pytest.mark.parametrize("separate_up", [False, True], ids=["gate-up-stream", "separate-up-stream"])
@pytest.mark.parametrize("fmt, gu_extra, d_extra", [("bf4", 0, 128), ("bf8", 64, 0)])
def test_page_table_reads_back_every_tile(fmt, gu_extra, d_extra, separate_up):
    """Host only: through the built table, tile (e, column, k) of every role is exactly that tile's bytes, the columns
    are spread over several banks, and the width-sharded tensor holds each bank's bytes contiguously. separate_up: up's
    entries are read from the up stream (up_weight_source), gate's from the gate/up stream."""
    bits = BITS[fmt]
    tb = tile_bytes(bits)
    gen = torch.Generator().manual_seed(3)
    E, k_gu, n_gu, n_d, banks = 3, 4, 3, 5, 8
    stored = _random_stored(E, k_gu, n_gu, n_d, bits, gen)
    gu_stride, d_stride = tb + gu_extra, tb + d_extra
    gu_bytes, up_bytes, d_bytes, table = _expert_streams(stored, bits, gu_stride, d_stride, banks, gen, separate_up)
    assert (up_bytes is not gu_bytes) == separate_up
    assert table.shape == (E, 2 * (2 * n_gu + n_d))
    for e in range(E):
        for role, base, n_cols, src, stride, k_tiles in (
            ("gate", 0, n_gu, gu_bytes, gu_stride, k_gu),
            ("up", n_gu, n_gu, up_bytes, gu_stride, k_gu),
            ("down", 2 * n_gu, n_d, d_bytes, d_stride, n_gu),
        ):
            expect = column_tile_bytes(stored[e][role], bits)
            for n in range(n_cols):
                for k in range(k_tiles):
                    got = read_via_table(src, table, e, base + n, k, stride, tb)
                    assert torch.equal(got, expect[n, k]), (e, role, n, k)
                    tile = unpack_bfp(got.unsqueeze(0), bits)[0]
                    assert torch.equal(tile, stored[e][role][k * TILE : (k + 1) * TILE, n * TILE : (n + 1) * TILE])
    assert len(set(table[:, 0::2].flatten().tolist())) > 1, "expected columns on several banks"
    rows = width_sharded_rows(gu_bytes)
    for b in range(banks):
        assert torch.equal(rows[:, b * 64 : (b + 1) * 64].reshape(-1), gu_bytes[b])


# ------------------------------------------------------------------------------------------------------ device test


def _swigluoai_ffn(x, w, b):
    """Clamped SwiGLU-OAI expert FFN with biases (gpt-oss), fp32. Weights (in, out)."""
    gate = (x @ w["gate"] + b["gate"]).clamp(max=SWIGLU_LIMIT)
    up = (x @ w["up"] + b["up"]).clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return ((up + 1.0) * gate * torch.sigmoid(SWIGLU_ALPHA * gate)) @ w["down"] + b["down"]


SINGLE_CHIP_MESH_PARAMS = (
    [pytest.param(1, {"fabric_config": ttnn.FabricConfig.DISABLED}, id="single-chip")] if ttnn is not None else []
)


def _run_weight_pages(mesh_device, fmt, transposed, counts, max_tokens, indexed=False, separate_up=False):
    """indexed: x is a token-ordered ROW_MAJOR input read through x_row_index (buffer row r = x row index[r]) and the
    output is ROW_MAJOR bf16 (the gpt-oss prefill call); otherwise x is the ROW_MAJOR dispatch buffer itself.
    separate_up: the up tiles live in a third stream passed as up_weight_source, and the table's up entries are
    relative to it (the gpt-oss dense TP layout: gate and up in separate allocations)."""
    bits = BITS[fmt]
    wdtype = ttnn.bfloat4_b if fmt == "bf4" else ttnn.bfloat8_b
    tb = tile_bytes(bits)
    E = len(counts)
    banks = mesh_device.dram_grid_size().x
    gen = torch.Generator().manual_seed(17)

    # stored = the matrices the device tiles (tile-transposed when `transposed`); logical (in, out) weights from them
    stored = _random_stored(E, K_GU, N_GU, N_D, bits, gen)
    logical = [{r: tile_transpose(s) if transposed else s for r, s in st.items()} for st in stored]
    biases = [
        {
            "gate": (torch.randn(N_GU * TILE, generator=gen) * 0.5).bfloat16().float(),
            "up": (torch.randn(N_GU * TILE, generator=gen) * 0.5).bfloat16().float(),
            "down": (torch.randn(EMB, generator=gen) * 0.5).bfloat16().float(),
        }
        for _ in range(E)
    ]
    rows_total = E * max_tokens
    if indexed:
        x_in = torch.randn(512, EMB, generator=gen).bfloat16().float()
        row_index = torch.randint(x_in.shape[0], (rows_total,), generator=gen)
        x = x_in[row_index]  # buffer row r
    else:
        x_in = x = torch.randn(rows_total, EMB, generator=gen).bfloat16().float()

    dram = ttnn.DRAM_MEMORY_CONFIG

    def dev(t, dtype, layout, tile=None):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh_device, memory_config=dram, tile=tile)

    # transposed: the weight tensors carry a transposed tile (ttnn tiles them transposed: the same bytes as `stored`);
    # the table-addressed byte streams are described by weights_tile
    w_tile = ttnn.Tile((ttnn.TILE_SIZE, ttnn.TILE_SIZE), transpose_tile=True) if transposed else None

    def idx(values):
        return dev(torch.tensor(values, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    offsets, tt_counts, global_idx = idx([e * max_tokens for e in range(E)]), idx(counts), idx(list(range(E)))
    tt_x = dev(x_in, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    bias_lists = {
        r: [dev(biases[e][r].reshape(1, -1), ttnn.bfloat16, ttnn.TILE_LAYOUT) for e in range(E)]
        for r in ("gate", "up", "down")
    }
    common = dict(
        activation=ttnn.RoutedExpertActivation.SwiGluOai,
        gate_biases=bias_lists["gate"],
        up_biases=bias_lists["up"],
        down_biases=bias_lists["down"],
    )
    if indexed:
        common.update(x_row_index=idx(row_index.tolist()), output_row_major=True)

    # 1) per-expert weight tensors (DRAM interleaved), the logical weights in w_tile tiles
    w_lists = {
        r: [dev(logical[e][r], wdtype, ttnn.TILE_LAYOUT, tile=w_tile) for e in range(E)] for r in ("gate", "up", "down")
    }
    out_tensors = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        tt_x,
        offsets,
        tt_counts,
        global_idx,
        w_lists["gate"],
        w_lists["up"],
        w_lists["down"],
        max_dispatched_tokens_per_expert=max_tokens,
        **common,
    )
    out_tensors = ttnn.to_torch(out_tensors).float().reshape(-1, EMB)
    for ws in w_lists.values():
        for w in ws:
            ttnn.deallocate(w)

    # 2) the same tiles scattered over two (separate_up: three) width-sharded uint8 byte streams, read through the
    # page table
    gu_stride, d_stride = tb, tb + 128  # gate/up tiles back to back (as the decode streams), down tiles with gaps
    gu_bytes, up_bytes, d_bytes, table = _expert_streams(stored, bits, gu_stride, d_stride, banks, gen, separate_up)
    # Other weights for the cache-hit call, scattered differently; both stream pairs are padded to one length so the
    # second call's tensors have the first's specs (same program) but other addresses and contents.
    stored2 = _random_stored(E, K_GU, N_GU, N_D, bits, gen)
    logical2 = [{r: tile_transpose(s) if transposed else s for r, s in st.items()} for st in stored2]
    gu_bytes2, up_bytes2, d_bytes2, table2 = _expert_streams(
        stored2, bits, gu_stride, d_stride, banks, gen, separate_up
    )
    gu_len = max(gu_bytes.shape[1], gu_bytes2.shape[1])
    d_len = max(d_bytes.shape[1], d_bytes2.shape[1])
    gu_bytes, gu_bytes2 = _pad_banks(gu_bytes, gu_len, gen), _pad_banks(gu_bytes2, gu_len, gen)
    d_bytes, d_bytes2 = _pad_banks(d_bytes, d_len, gen), _pad_banks(d_bytes2, d_len, gen)
    if separate_up:
        up_len = max(up_bytes.shape[1], up_bytes2.shape[1])
        up_bytes, up_bytes2 = _pad_banks(up_bytes, up_len, gen), _pad_banks(up_bytes2, up_len, gen)

    def stream(bank_bytes):
        rows = width_sharded_rows(bank_bytes)
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))}),
                (rows.shape[0], 64),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        return ttnn.from_torch(
            rows, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=mem
        )

    def run_pages(gu_src, up_src, d_src, tt_table):
        out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            tt_x,
            offsets,
            tt_counts,
            global_idx,
            [],
            [],
            [],
            max_dispatched_tokens_per_expert=max_tokens,
            weight_pages=tt_table,
            gate_up_weight_source=gu_src,
            up_weight_source=up_src,
            down_weight_source=d_src,
            gate_up_k_stride=gu_stride,
            down_k_stride=d_stride,
            weights_n_gate_up=N_GU,
            weights_n_down=N_D,
            weights_k_gate_up=K_GU,
            weights_k_down=N_GU,
            weights_dtype=wdtype,
            weights_tile=w_tile,
            **common,
        )
        return ttnn.to_torch(out).float().reshape(-1, EMB)

    gu_src, d_src = stream(gu_bytes), stream(d_bytes)
    up_src = stream(up_bytes) if separate_up else None
    tt_table = dev(table.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    out_pages = run_pages(gu_src, up_src, d_src, tt_table)

    # 3) cache hit: new streams and table (the first ones stay allocated, so every address differs) of the same specs
    gu_src2, d_src2 = stream(gu_bytes2), stream(d_bytes2)
    up_src2 = stream(up_bytes2) if separate_up else None
    tt_table2 = dev(table2.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    entries = mesh_device.num_program_cache_entries()
    out_pages2 = run_pages(gu_src2, up_src2, d_src2, tt_table2)
    assert mesh_device.num_program_cache_entries() == entries, "the second table-addressed call missed the cache"

    # rows outside the expert regions' counts are never written: compare the written rows only
    for e, c in enumerate(counts):
        rows = slice(e * max_tokens, e * max_tokens + c)
        if c == 0:
            continue
        # Not bit-exact: the table path picks its own grid width (the fewest phantom hidden columns, 12 for 24 tiles
        # on a 12-wide grid) and down K-block, so it may sum in a different order than the tensor path's 11 columns
        # (on one grid the two are bit-equal).
        _, pcc_paths = comp_pcc(out_tensors[rows], out_pages[rows], 0.9999)
        assert pcc_paths >= 0.9999, f"expert {e}: table-addressed output differs from the tensor path (PCC {pcc_paths})"
        with torch.no_grad():
            ref = _swigluoai_ffn(x[rows], logical[e], biases[e])
        assert torch.isfinite(out_pages[rows]).all(), f"expert {e}: NaN / Inf"
        _, pcc = comp_pcc(ref, out_pages[rows], 0.98)
        logger.info(f"{fmt} transposed={transposed} separate_up={separate_up} expert {e} ({c} tokens): PCC {pcc:.6f}")
        assert pcc >= 0.98, f"expert {e}: PCC {pcc}"
        with torch.no_grad():
            ref2 = _swigluoai_ffn(x[rows], logical2[e], biases[e])
        assert torch.isfinite(out_pages2[rows]).all(), f"expert {e}: NaN / Inf on the cache hit"
        _, pcc2 = comp_pcc(ref2, out_pages2[rows], 0.98)
        logger.info(f"{fmt} transposed={transposed} expert {e} cache hit: PCC {pcc2:.6f}")
        assert pcc2 >= 0.98, f"expert {e}: cache-hit PCC {pcc2} (stale stream or table address?)"


@pytest.mark.skipif(ttnn is None or not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize(
    "fmt, transposed",
    [("bf4", True), ("bf8", False), ("bf8", True)],
    ids=["bf4-transposed", "bf8", "bf8-transposed"],
)
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_weight_pages_match_weight_tensors(mesh_device, device_params, fmt, transposed):
    """4 experts with different token counts (one partial tile-row, one empty expert)."""
    _run_weight_pages(mesh_device, fmt, transposed, counts=[128, 45, 0, 256], max_tokens=256)


@pytest.mark.skipif(ttnn is None or not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_weight_pages_32_local_experts(mesh_device, device_params):
    """gpt-oss-20b TP shape: 32 local experts, each a 768-wide quarter, bfloat4_b tile-transposed tiles, with the
    prefill call's x_row_index input and ROW_MAJOR output."""
    counts = [(37 * e) % 161 for e in range(32)]  # 0 .. 160 tokens, expert 0 empty
    _run_weight_pages(mesh_device, "bf4", True, counts=counts, max_tokens=160, indexed=True)


@pytest.mark.skipif(ttnn is None or not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_weight_pages_multi_chunk(mesh_device, device_params):
    """4096-token capacity (the tall expert-group grid): experts of several chunks each, so the reader prefetches the
    same expert's next chunk; 2049 tokens end on a one-token tile-row; plus a short and an empty expert."""
    _run_weight_pages(mesh_device, "bf4", True, counts=[4096, 2049, 45, 0], max_tokens=4096, indexed=True)


@pytest.mark.skipif(ttnn is None or not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_weight_pages_separate_up_source(mesh_device, device_params):
    """Up tiles in their own stream (up_weight_source), the table's up entries relative to it: gpt-oss's dense TP
    prefill layout (gate and up separate allocations). bfloat4_b tile-transposed tiles, the prefill call's x_row_index
    input and ROW_MAJOR output; the cache-hit call moves all three streams."""
    _run_weight_pages(
        mesh_device, "bf4", True, counts=[128, 45, 0, 256], max_tokens=256, indexed=True, separate_up=True
    )
