# pone share track, step 1, G0 (CPU, no device): the addresses the fork's flat routed expert reads rel7's ring-40
# tensors at (FlatLayoutOptions.ring_source=40: flat_routed_expert_plan.cpp ring_geometry / ring_w2_k_order,
# flat_routed_expert_program_factory.cpp's gate/up weight-read and down-stream args, gate_up_weight_read.hpp,
# down_weight_reader.cpp, down_compute.cpp's K table) checked against rel7's own packers (the Python mirror
# ttnn/ttnn/_experimental/moe_compute_utils.py of moe_compute_utils.cpp) on index-encoded tensors: every tile a kernel
# reads is the tile it multiplies, at the K / N (hidden) index the kernel assumes.
#
#   python -m pytest models/demos/deepseek_v41_flash_d_p/tests/p1d/test_share_ring_layout_cpu.py   (or run as a script)
import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[5]
H, I, TILE = 5120, 2304, 32
KT, NT = H // TILE, I // TILE
RING, BANKS = 40, 8
E = 2  # (experts a chip in the check: the expert stride is what matters)
# rel7's tensors with DSV41_MOE_RC=R hold E + R slots a chip, replicas after the home experts; P routes to the E home
# experts only and takes the slot count from the shard (flat_routed_expert_program_factory.cpp shard_banks)
SLOTS = (E, E + 1)
TB = 576  # bfloat4_b tile bytes (the byte offsets below are in tiles x TB)
KBLK = 8


def load_mirror():
    stub = types.ModuleType("ttnn")
    stub.TILE_SIZE = TILE
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = stub
    try:
        spec = importlib.util.spec_from_file_location("mcu", ROOT / "ttnn/ttnn/_experimental/moe_compute_utils.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        if saved is not None:
            sys.modules["ttnn"] = saved
        else:
            del sys.modules["ttnn"]
    return m


# ---- the plan's ring geometry (flat_routed_expert_plan.cpp ring_geometry / ring_w2_k_order, transcribed) ----
def shard_tiles(n, c, cores):
    n_big, small = n % cores, n // cores
    return small + (1 if n_big > 0 and (c * n_big) % cores < n_big else 0)


def ring_geometry(ring=RING, banks=BANKS):
    block_rows, half_rows = 7, 14
    bpc, bph = math.ceil(KT / block_rows), math.ceil(KT / half_rows)
    cols = [shard_tiles(NT, c, ring) for c in range(ring)]
    col0 = [sum(cols[:c]) for c in range(ring)]
    core_blocks = [(n // 2) * bpc + (n % 2) * bph for n in cols]
    offs = [sum(core_blocks[:c]) for c in range(ring)]
    bank_blocks = math.ceil(sum(core_blocks) / banks)
    cpb = ring // banks
    for c in range(ring):
        s = c // cpb
        assert (
            cols[c] == cols[c % cpb]
            and s * bank_blocks <= offs[c]
            and offs[c] + core_blocks[c] <= (s + 1) * bank_blocks
        )
    w2_rows = math.ceil(NT / block_rows) * block_rows
    return dict(
        cols=cols,
        col0=col0,
        offs=offs,
        bank_rows=bank_blocks * block_rows,
        w2_rows=w2_rows,
        cpb=cpb,
        block_rows=block_rows,
    )


def k_order(g, c, ring=RING):
    out = []
    for i in range(ring):
        ch = (c + ring - i) % ring
        out += list(range(g["col0"][ch], g["col0"][ch] + g["cols"][ch]))
    return out


def tile_ids(n_e, rows, cols_, base):
    e = torch.arange(n_e).view(n_e, 1, 1, 1, 1)
    r = torch.arange(rows).view(1, rows, 1, 1, 1)
    c = torch.arange(cols_).view(1, 1, cols_, 1, 1)
    i = torch.arange(TILE).view(1, 1, 1, TILE, 1)
    j = torch.arange(TILE).view(1, 1, 1, 1, TILE)
    t = ((base + (e * rows + r) * cols_ + c) * 1024 + i * 32 + j).permute(0, 1, 3, 2, 4)
    return t.reshape(1, n_e, rows * TILE, cols_ * TILE)


def as_tiles(t):
    lead = t.shape[0]
    t = t.reshape(lead, -1, 128)
    R = t.shape[1] // TILE
    return t.reshape(lead, R, TILE, 4, TILE).permute(0, 1, 3, 2, 4).reshape(lead, R * 4, TILE, TILE)


def prepared(S=E):
    mcu = load_mirror()
    w0 = tile_ids(S, KT, NT, 0)
    w1 = tile_ids(S, KT, NT, S * KT * NT)
    w2 = tile_ids(S, NT, KT, 2 * S * KT * NT)
    shard_map = [mcu._shard_tiles(NT, c, RING) for c in range(RING)]
    p01 = mcu.prepare_w0_w1_tensor_for_moe_compute(w0, w1, 1, S, H, I, shard_map, num_banks=BANKS)
    tpt = mcu._tiles_per_txn(KT, NT, False, RING)
    groups = math.ceil(max(mcu._w2_shard_tiles(KT, c, NT, RING) for c in range(RING)) / 4)
    w2map = []
    for c in range(RING):
        t = mcu._w2_shard_tiles(KT, c, NT, RING)
        w2map.append((t - (groups - 1) * 4, groups * 4 - t))
    p2 = mcu.prepare_w2_tensor_for_moe_compute(w2, 1, S, I, H, w2map, shard_map)
    assert tpt == 14 and groups == 1
    return as_tiles(p01), as_tiles(p2.reshape(BANKS, -1, 128))


def shard_slots(g, T01, T2):
    """The expert slots a chip the program factory reads off the w0_w1 / w2 shards (shard_banks)."""
    gu, gu_rest = divmod(T01.shape[1], g["bank_rows"] * 4)
    dn, dn_rest = divmod(T2.shape[1], g["cpb"] * g["w2_rows"] * 4)
    assert gu_rest == 0 and dn_rest == 0 and gu == dn >= E, (T01.shape, T2.shape, gu, dn)
    return dn


def down_bad(g, T2, S, w2_stride):
    """Tiles of the E routed experts' w2 the down cores read at the wrong address, of all they read: down core d reads
    ring cores 2 d + s (s = 0, 1): its shard (c // 5) row ((c % 5) x stride + e) x w2_rows + b x kr + rr; that stored
    row's 4 tiles are hidden tiles 4 c .. 4 c + 3 at K tile k_order(c)[b x kr + rr]."""
    intra = (torch.arange(32).view(32, 1) * 32 + torch.arange(32).view(1, 32)).long()
    row_bytes = 4 * TB
    kr = 4 if NT % 4 == 0 else 2
    bad = n = 0
    for d in range(RING // 2):
        for s in range(2):
            c = 2 * d + s
            order = k_order(g, c)
            assert sorted(order) == list(range(NT))
            for e in range(E):
                for b in range(NT // kr):
                    for rr in range(kr):
                        for col in range(4):
                            byte = ((c % g["cpb"] * w2_stride + e) * g["w2_rows"] + b * kr + rr) * row_bytes + col * TB
                            got = T2[c // g["cpb"], byte // TB]
                            kt, ht = order[b * kr + rr], 4 * c + col
                            want = (2 * S * KT * NT + (e * NT + kt) * KT + ht) * 1024 + intra
                            n += 1
                            bad += 0 if torch.equal(got, want) else 1
    return bad, n


@pytest.mark.parametrize("S", SLOTS)
def test_ring_gate_up_and_down_addresses(S):
    g = ring_geometry()
    T01, T2 = prepared(S)
    intra = (torch.arange(32).view(32, 1) * 32 + torch.arange(32).view(1, 32)).long()
    assert shard_slots(g, T01, T2) == S
    row_bytes = 4 * TB
    bad = n = 0
    # gate/up: core j of the shard in bank s reads ring core c = 5 s + j: first row (offs[c] - offs[5 s]) x 7, expert
    # stride bank_rows rows, K-block cb at cb x CHUNK (8 K rows x 2 NP tiles, contiguous), tile t of a block =
    # (K row kk, pair p, gate / up m) at kk x 2 NP + 2 p + m (P's pairs block order)
    for c in range(RING):
        s, np_ = c // g["cpb"], g["cols"][c]
        first = (g["offs"][c] - g["offs"][g["cpb"] * s]) * g["block_rows"] * row_bytes
        estride = g["bank_rows"] * row_bytes
        block_tiles = KBLK * 2 * np_
        chunk = block_tiles * TB
        for e in range(E):
            for cb in range(KT // KBLK):
                for kk in range(KBLK):
                    for p in range(np_):
                        for m in range(2):
                            t = kk * 2 * np_ + 2 * p + m
                            byte = first + e * estride + cb * chunk + t * TB
                            assert byte % TB == 0
                            got = T01[s, byte // TB]
                            k, nt = cb * KBLK + kk, g["col0"][c] + p
                            want = (m * S * KT * NT + (e * KT + k) * NT + nt) * 1024 + intra
                            n += 1
                            bad += 0 if torch.equal(got, want) else 1
    assert bad == 0, f"gate/up: {bad} of {n} tiles at the wrong address"
    bad, n = down_bad(g, T2, S, w2_stride=S)
    assert bad == 0, f"down: {bad} of {n} tiles at the wrong address"
    if S > E:  # (striding by the routed experts instead of the slots reads other slots' w2 on ring cores 1..4 a bank)
        bad, n = down_bad(g, T2, S, w2_stride=E)
        assert bad > 0, "down: the w2 stride is not observable in this check"
    # the down cores' output columns: [8 d, 8 d + 8) = their two ring cores' hidden tiles, all 160 covered once
    assert sorted(4 * c + col for c in range(RING) for col in range(4)) == list(range(KT))


if __name__ == "__main__":
    for S in SLOTS:
        test_ring_gate_up_and_down_addresses(S)
    print("PASS")
