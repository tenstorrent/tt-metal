# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The routed prefill's expert FFN as the model's own generic_op op (tt/experts/routed_ffn: op.py, plan.py, program.py,
the unified_routed_expert_ffn kernels copied into kernels/), adapted from ttnn's
tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_routed_expert_weight_pages.py.

The op reads every gate / up / down weight tile through a host-built page table (weight_pages) from byte streams: per
local expert e one row of the gate columns' entries (weights_n_gate_up), then up's, then down's (weights_n_down), each
entry (dram_bank_id, byte_offset) of the column's tile k = 0 relative to the source's buffer address in that bank; tile
k is at byte_offset + k * k_stride. Gate and up entries are relative to gate_up_weight_source, down's to
down_weight_source; with up_weight_source (gpt-oss's dense TP layout: gate and up separate allocations) up's are
relative to it.

Host tests (no device): the BFP packer below produces the device's tile bytes for values on the BFP grid; reading a
tile through a built table returns its bytes; the plan's expert-group grids match the C++ factory's documented ones;
unsupported inputs fail loudly.

Device tests (one Blackhole chip, 1x1 mesh): random weights on the BFP grid scattered over the DRAM banks of
width-sharded uint8 streams (random bank per column, random gaps and garbage between them, gaps between a column's
tiles), run through the op with the gpt-oss prefill call's inputs (x_row_index, ROW_MAJOR output, zero_output_row,
SwiGluOai with biases). The output must match an fp32 torch reference, the ttnn op's per-expert-tensor path on the
same tiles, and zero its spare row. A second call with other weights in newly allocated streams and table of the same
specs must hit the program cache and match its own reference (the cache hit takes the new addresses). Covers both
gpt-oss weight configurations: the decode-stream experts (bfloat4_b, tile-transposed, gate and up in one stream) and
the dense TP experts (up_weight_source, bfloat8_b / bfloat4_b, transposed or not, 23-tile experts: the uneven-width
expert-group branch), 32 local experts with a 768-wide intermediate, multi-chunk experts at 4096 tokens per expert
(the tall expert-group grid) and a reduced l1_end (the L1 fitter narrows the K-block).
"""

import importlib.util
from pathlib import Path

import pytest
import torch

import ttnn

from ..test_factory import parametrize_mesh_with_fabric, skip_on_single_device


pytestmark = skip_on_single_device

TILE = 32
FACE = 16
EMB = 2880  # gpt-oss-20b hidden size
K_GU = EMB // TILE  # gate / up K tiles
N_D = EMB // TILE  # down output tile columns
N_GU = 24  # gate / up tile columns per expert: a 768-wide TP quarter of the 2880 intermediate (decode streams)
N_GU_DENSE = 23  # the dense TP experts: 720 columns padded to 23 tiles
SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0
BITS = {"bf4": 3, "bf8": 7}  # BFP magnitude bits (bfloat4_b, bfloat8_b)

_PLAN = Path(__file__).resolve().parents[2] / "tt" / "experts" / "routed_ffn" / "plan.py"


def _load_plan():
    spec = importlib.util.spec_from_file_location("routed_ffn_plan", _PLAN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1])


# ------------------------------------------------------------------------------------------------------ host tests


@pytest.mark.parametrize("fmt", ["bf4", "bf8"])
def test_bfp_pack_round_trip(fmt):
    """Values on the BFP grid pack and unpack exactly (byte count = the device tile size)."""
    bits = BITS[fmt]
    gen = torch.Generator().manual_seed(1)
    tiles = bfp_quantize(torch.randn(6, TILE, TILE, generator=gen) * 0.1, bits)
    tiles[0, 3] = 0.0  # an all-zero face row
    raw = pack_bfp(tiles, bits)
    assert raw.shape == (6, tile_bytes(bits))
    assert torch.equal(unpack_bfp(raw, bits), tiles)
    assert tile_bytes(3) == 576 and tile_bytes(7) == 1088


@pytest.mark.parametrize("separate_up", [False, True], ids=["gate-up-stream", "separate-up-stream"])
@pytest.mark.parametrize("fmt, gu_extra, d_extra", [("bf4", 0, 128), ("bf8", 64, 0)])
def test_page_table_reads_back_every_tile(fmt, gu_extra, d_extra, separate_up):
    """Through the built table, tile (e, column, k) of every role is exactly that tile's bytes, the columns are spread
    over several banks, and the width-sharded tensor holds each bank's bytes contiguously."""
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
    assert len(set(table[:, 0::2].flatten().tolist())) > 1, "expected columns on several banks"
    rows = width_sharded_rows(gu_bytes)
    for b in range(banks):
        assert torch.equal(rows[:, b * 64 : (b + 1) * 64].reshape(-1), gu_bytes[b])


def _plan(plan_mod, grid, m_tiles, n_gu, weight_tile_bytes, l1_end=0):
    return plan_mod.plan(
        grid_x=grid[0],
        grid_y=grid[1],
        m_tiles=m_tiles,
        experts_per_chip=32,
        k_gate_tiles=K_GU,
        n_gate_tiles=n_gu,
        k_down_tiles=n_gu,
        n_down_tiles=N_D,
        weight_tile_bytes=weight_tile_bytes,
        bias_tile_bytes=2048,
        pages_page_bytes=-(-2 * (2 * n_gu + N_D) * 4 // 64) * 64,
        has_zero_row=True,
        l1_size_per_core=1572864,
        l1_reserved=96 * 1024,
        l1_end=l1_end,
        dram_align=64,
    )


def test_plan_expert_groups():
    """The expert-group grids the C++ factory documents (unified_routed_expert_ffn_program_factory.cpp): on a 12-wide
    grid, light loads of the 24-tile stream experts run 5 groups of 12x2; 23-tile dense experts take two side-by-side
    groups at every load, 4 hidden tiles per core (the last core one phantom tile); heavy loads (m_tiles >= 128) take
    taller groups; every plan's circular buffers fit its L1 budget, and a lower l1_end narrows the plan to fit."""
    plan_mod = _load_plan()
    light = _plan(plan_mod, (12, 10), 32, N_GU, 576)
    assert (light.NGX, light.NGY, light.GRID_X, light.GRID_Y) == (1, 5, 12, 2)
    assert light.per_core_N_gu == 2
    dense = _plan(plan_mod, (12, 10), 32, N_GU_DENSE, 1088)
    assert (dense.NGX, dense.GRID_X, dense.per_core_N_gu) == (2, 6, 4)
    heavy = _plan(plan_mod, (12, 10), 128, N_GU, 576)
    assert (heavy.NGX, heavy.GRID_X, heavy.GRID_Y, heavy.NGY) == (2, 6, 5, 2)
    for p in (light, dense, heavy):
        assert p.cb_footprint <= p.l1_budget
        assert p.K_gate_tiles % p.in0_block_w_gu == 0
    tight = _plan(plan_mod, (12, 10), 32, N_GU_DENSE, 1088, l1_end=1_100_000)
    assert tight.cb_footprint <= tight.l1_budget
    assert (tight.per_core_M, tight.in0_block_w_gu) < (dense.per_core_M, dense.in0_block_w_gu)


def test_rejects_unsupported_inputs(expect_error):
    """Inputs outside gpt-oss's configuration fail before touching the device."""
    from models.demos.gpt_oss.tt.experts.routed_ffn import unified_routed_expert_moe

    with expect_error(AssertionError, "projection lists empty"):
        unified_routed_expert_moe(None, None, None, None, [None], [None], [None], 32)
    with expect_error(AssertionError, "weight_pages, gate_up_weight_source and down_weight_source are required"):
        unified_routed_expert_moe(None, None, None, None, [], [], [], 32)
    table_args = dict(weight_pages=1, gate_up_weight_source=1, down_weight_source=1, weights_dtype=ttnn.bfloat4_b)
    with expect_error(AssertionError, "only SwiGluOai"):
        unified_routed_expert_moe(
            None, None, None, None, [], [], [], 32, activation=ttnn.RoutedExpertActivation.Silu, **table_args
        )
    with expect_error(AssertionError, "biases are required"):
        unified_routed_expert_moe(
            None, None, None, None, [], [], [], 32, activation=ttnn.RoutedExpertActivation.SwiGluOai, **table_args
        )


# ------------------------------------------------------------------------------------------------------ device tests


def _swigluoai_ffn(x, w, b):
    """Clamped SwiGLU-OAI expert FFN with biases (gpt-oss), fp32. Weights (in, out)."""
    gate = (x @ w["gate"] + b["gate"]).clamp(max=SWIGLU_LIMIT)
    up = (x @ w["up"] + b["up"]).clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return ((up + 1.0) * gate * torch.sigmoid(SWIGLU_ALPHA * gate)) @ w["down"] + b["down"]


def _run(mesh_device, fmt, transposed, counts, max_tokens, separate_up=False, n_gu=N_GU, l1_end=0):
    """The gpt-oss prefill call: x is a token-ordered ROW_MAJOR input read through x_row_index (buffer row r = x row
    index[r]), the output is ROW_MAJOR bf16 with a spare tile-row after the expert regions whose first row is
    zero_output_row. separate_up: the up tiles live in a third stream passed as up_weight_source (the dense TP
    layout); otherwise gate and up share one stream (the decode-stream layout)."""
    from models.demos.gpt_oss.tt.experts import routed_ffn
    from models.demos.gpt_oss.tt.experts.routed_ffn import op as routed_ffn_op

    bits = BITS[fmt]
    wdtype = ttnn.bfloat4_b if fmt == "bf4" else ttnn.bfloat8_b
    tb = tile_bytes(bits)
    E = len(counts)
    banks = mesh_device.dram_grid_size().x
    gen = torch.Generator().manual_seed(17)

    # stored = the matrices the device tiles (tile-transposed when `transposed`); logical (in, out) weights from them
    stored = _random_stored(E, K_GU, n_gu, N_D, bits, gen)
    logical = [{r: tile_transpose(s) if transposed else s for r, s in st.items()} for st in stored]
    biases = [
        {
            "gate": (torch.randn(n_gu * TILE, generator=gen) * 0.5).bfloat16().float(),
            "up": (torch.randn(n_gu * TILE, generator=gen) * 0.5).bfloat16().float(),
            "down": (torch.randn(EMB, generator=gen) * 0.5).bfloat16().float(),
        }
        for _ in range(E)
    ]
    spare = E * max_tokens  # the spare tile-row: zero_output_row is its first row
    rows_total = spare + TILE
    x_in = torch.randn(512, EMB, generator=gen).bfloat16().float()
    row_index = torch.randint(x_in.shape[0], (rows_total,), generator=gen)
    x = x_in[row_index]  # buffer row r

    dram = ttnn.DRAM_MEMORY_CONFIG

    def dev(t, dtype, layout, tile=None):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh_device, memory_config=dram, tile=tile)

    w_tile = ttnn.Tile((ttnn.TILE_SIZE, ttnn.TILE_SIZE), transpose_tile=True) if transposed else None

    def idx(values):
        return dev(torch.tensor(values, dtype=torch.int32).reshape(1, -1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    offsets, tt_counts, global_idx = idx([e * max_tokens for e in range(E)]), idx(counts), idx(list(range(E)))
    tt_x = dev(x_in, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    tt_rows = idx(row_index.tolist())
    bias_lists = {
        r: [dev(biases[e][r].reshape(1, -1), ttnn.bfloat16, ttnn.TILE_LAYOUT) for e in range(E)]
        for r in ("gate", "up", "down")
    }
    common = dict(
        max_dispatched_tokens_per_expert=max_tokens,
        activation=ttnn.RoutedExpertActivation.SwiGluOai,
        gate_biases=bias_lists["gate"],
        up_biases=bias_lists["up"],
        down_biases=bias_lists["down"],
        l1_end=l1_end,
        x_row_index=tt_rows,
        output_row_major=True,
        zero_output_row=spare,
    )

    # 1) the ttnn op on per-expert weight tensors (DRAM interleaved), the logical weights in w_tile tiles
    w_lists = {
        r: [dev(logical[e][r], wdtype, ttnn.TILE_LAYOUT, tile=w_tile) for e in range(E)] for r in ("gate", "up", "down")
    }
    out_tensors = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        tt_x, offsets, tt_counts, global_idx, w_lists["gate"], w_lists["up"], w_lists["down"], **common
    )
    out_tensors = ttnn.to_torch(out_tensors).float().reshape(-1, EMB)
    for ws in w_lists.values():
        for w in ws:
            ttnn.deallocate(w)

    # 2) the same tiles scattered over width-sharded uint8 byte streams, read through the page table by the custom op
    gu_stride, d_stride = tb, tb + 128  # gate/up tiles back to back (as the decode streams), down tiles with gaps
    gu_bytes, up_bytes, d_bytes, table = _expert_streams(stored, bits, gu_stride, d_stride, banks, gen, separate_up)
    # Other weights for the cache-hit call, scattered differently; both stream sets are padded to one length so the
    # second call's tensors have the first's specs (same program) but other addresses and contents.
    stored2 = _random_stored(E, K_GU, n_gu, N_D, bits, gen)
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
        out = routed_ffn.unified_routed_expert_moe(
            tt_x,
            offsets,
            tt_counts,
            global_idx,
            [],
            [],
            [],
            weight_pages=tt_table,
            gate_up_weight_source=gu_src,
            up_weight_source=up_src,
            down_weight_source=d_src,
            gate_up_k_stride=gu_stride,
            down_k_stride=d_stride,
            weights_n_gate_up=n_gu,
            weights_n_down=N_D,
            weights_k_gate_up=K_GU,
            weights_k_down=n_gu,
            weights_dtype=wdtype,
            weights_tile=w_tile,
            **common,
        )
        assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.ROW_MAJOR_LAYOUT
        assert list(out.shape) == [rows_total, EMB], out.shape
        return ttnn.to_torch(out).float().reshape(-1, EMB)

    gu_src, d_src = stream(gu_bytes), stream(d_bytes)
    up_src = stream(up_bytes) if separate_up else None
    tt_table = dev(table.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    out_pages = run_pages(gu_src, up_src, d_src, tt_table)

    # 3) cache hit: new streams and table (the first ones stay allocated, so every address differs) of the same specs
    gu_src2, d_src2 = stream(gu_bytes2), stream(d_bytes2)
    up_src2 = stream(up_bytes2) if separate_up else None
    tt_table2 = dev(table2.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    entries, programs = mesh_device.num_program_cache_entries(), len(routed_ffn_op._PROGRAMS)
    out_pages2 = run_pages(gu_src2, up_src2, d_src2, tt_table2)
    assert mesh_device.num_program_cache_entries() == entries, "the second table-addressed call missed the cache"
    assert len(routed_ffn_op._PROGRAMS) == programs, "the second call rebuilt its descriptors"

    assert torch.equal(out_pages[spare], torch.zeros(EMB)), "zero_output_row is not zero"
    assert torch.equal(out_pages2[spare], torch.zeros(EMB)), "zero_output_row is not zero on the cache hit"
    # rows outside the expert regions' counts are never written: compare the written rows only
    for e, c in enumerate(counts):
        if c == 0:
            continue
        rows = slice(e * max_tokens, e * max_tokens + c)
        assert torch.isfinite(out_pages[rows]).all(), f"expert {e}: NaN / Inf"
        # Not bit-exact: the table path picks its own grid (expert groups, the fewest phantom hidden columns) and
        # down K-block, so it may sum in a different order than the tensor path's 11 columns (reduced l1_end on QB2
        # emulation: 0.99985).
        pcc_paths = _pcc(out_tensors[rows], out_pages[rows])
        assert pcc_paths >= 0.9995, f"expert {e}: custom op output differs from the ttnn tensor path (PCC {pcc_paths})"
        ref = _swigluoai_ffn(x[rows], logical[e], biases[e])
        pcc = _pcc(ref, out_pages[rows])
        assert pcc >= 0.98, f"expert {e} ({c} tokens): PCC {pcc} against the torch reference"
        ref2 = _swigluoai_ffn(x[rows], logical2[e], biases[e])
        assert torch.isfinite(out_pages2[rows]).all(), f"expert {e}: NaN / Inf on the cache hit"
        pcc2 = _pcc(ref2, out_pages2[rows])
        assert pcc2 >= 0.98, f"expert {e}: cache-hit PCC {pcc2} (stale stream or table address?)"


def _skip_unless_blackhole(mesh_device):
    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("the unified routed expert kernels are Blackhole-only")


@parametrize_mesh_with_fabric([(1, 1)])
@pytest.mark.parametrize(
    "fmt, transposed, separate_up, n_gu",
    [
        ("bf4", True, False, N_GU),  # decode-stream experts
        ("bf8", False, True, N_GU_DENSE),  # dense TP experts, normal tiles
        ("bf8", True, True, N_GU_DENSE),  # dense TP experts, GPTQ (transposed) tiles
        ("bf4", True, True, N_GU_DENSE),  # dense TP experts, bfloat4_b GPTQ tiles
    ],
    ids=["stream-bf4-transposed", "dense-bf8", "dense-bf8-transposed", "dense-bf4-transposed"],
)
def test_routed_ffn_matches_reference(mesh_device, device_params, fmt, transposed, separate_up, n_gu):
    """4 experts with different token counts (one partial tile-row, one empty expert)."""
    _skip_unless_blackhole(mesh_device)
    _run(mesh_device, fmt, transposed, [128, 45, 0, 256], 256, separate_up=separate_up, n_gu=n_gu)


@parametrize_mesh_with_fabric([(1, 1)])
@pytest.mark.parametrize("separate_up, n_gu", [(False, N_GU), (True, N_GU_DENSE)], ids=["stream", "dense"])
def test_routed_ffn_32_local_experts(mesh_device, device_params, separate_up, n_gu):
    """gpt-oss-20b TP shape: 32 local experts, each a TP quarter, bfloat4_b tile-transposed tiles."""
    _skip_unless_blackhole(mesh_device)
    counts = [(37 * e) % 161 for e in range(32)]  # 0 .. 160 tokens, expert 0 empty
    _run(mesh_device, "bf4", True, counts, 160, separate_up=separate_up, n_gu=n_gu)


@parametrize_mesh_with_fabric([(1, 1)])
def test_routed_ffn_multi_chunk(mesh_device, device_params):
    """4096-token capacity (the tall expert-group grid): experts of several chunks each, so the reader prefetches the
    same expert's next chunk; 2049 tokens end on a one-token tile-row; plus a short and an empty expert."""
    _skip_unless_blackhole(mesh_device)
    _run(mesh_device, "bf4", True, [4096, 2049, 45, 0], 4096)


@parametrize_mesh_with_fabric([(1, 1)])
def test_routed_ffn_reduced_l1_end(mesh_device, device_params):
    """l1_end below the L1 end (DFlash keeps buffers resident in L1): the L1 fitter picks a smaller block for the
    bfloat8_b dense experts, and the result is unchanged in accuracy."""
    _skip_unless_blackhole(mesh_device)
    _run(mesh_device, "bf8", False, [128, 45, 0, 256], 256, separate_up=True, n_gu=N_GU_DENSE, l1_end=1_100_000)
