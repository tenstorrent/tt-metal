"""CPU (needs torch): the P zero-conversion packer reproduces D's layouts, checked against D's OWN code (wt/two_node_full, D 5d605454160):
kv_paged.PageLayout.phys_rows (pages), two_node_state.keys_to_slab_cols(unpack_row192(.)) (keys), window_to_halo / ring_writes (window at n)."""
import os
import sys

import numpy as np
import torch

D_TREE = os.environ.get("D_TREE", "/mnt/tt-data/ssinghal/wt/two_node_full")
sys.path.insert(0, D_TREE)
from models.demos.blackhole.deepseek_v41_flash.tt import two_node_state as TS  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.kv_paged import PageLayout  # noqa: E402

from pf_two_node import zc_emit as Z  # noqa: E402

RNG = np.random.default_rng(7)


def _lat(n_tokens, first_token=0):
    return {s: RNG.integers(0, 256, (n_tokens // r - first_token // r, 512), dtype=np.uint8) for s, r in zip(Z.SOURCES, Z.RATIOS)}


def _d_pool(lat, pt, n_tokens, first_token, num_pages):
    """D's addressing with D's own PageLayout.phys_rows (torch)."""
    L = PageLayout()
    assert L.rows_per_page == Z.rows_per_page() == 320 and tuple(L.sources) == Z.SOURCES and tuple(L.ratios) == Z.RATIOS
    pool = np.zeros((num_pages * L.rows_per_page, 512), dtype=np.uint8)
    ptt = torch.as_tensor(pt, dtype=torch.long)
    for s_pos, (src, r) in enumerate(zip(L.sources, L.ratios)):
        e0 = first_token // r
        ent = torch.arange(e0, n_tokens // r)
        phys = L.phys_rows(ptt, s_pos, ent).numpy()
        pool[phys] = lat[src][: ent.numel()]
    return pool


def test_pages_equal_d_addressing():
    for n_tokens, first in ((1000, 0), (5120, 0), (13001, 0), (13001, 512), (131072, 65536)):
        num_pages = -(-n_tokens // 128) + 7
        pt = RNG.permutation(num_pages)  # scattered physical pages
        lat = _lat(n_tokens, first)
        k0, blocks = Z.page_blocks(lat, n_tokens, first)
        mine = Z.write_blocks(np.zeros((num_pages * 320, 512), dtype=np.uint8), pt, k0, blocks)
        ref = _d_pool(lat, pt, n_tokens, first, num_pages)
        assert np.array_equal(mine, ref), (n_tokens, first)
        assert np.array_equal(Z.scatter_reference(np.zeros_like(ref), pt, lat, n_tokens, first), ref)
        # records round trip
        recs = Z.page_records(k0, blocks, max_payload=1 << 20)
        back = np.concatenate([np.frombuffer(bytes(Z.unrec(r)["body"]), dtype=np.uint8).reshape(-1, 320, 512) for r in recs])
        assert np.array_equal(back, blocks) and Z.unrec(recs[0])["pos"] == k0
    print("pages: logical page blocks written at pt[k] == D's phys_rows scatter (5 cases incl. deltas)")


def test_keys_equal_d_slab():
    keys = torch.randn(4096, 128) * 3
    u8 = TS.pack_row192(keys).numpy()
    for cols in (8, 4):
        ref = TS.keys_to_slab_cols(TS.unpack_row192(u8), cols)
        mine = Z.key_columns(u8, cols)
        for c in range(cols):
            assert mine[c][0] == 0
            assert np.array_equal(mine[c][1], ref[c].reshape(-1, 128).view(torch.int16).numpy().view(np.uint16)), c
    # delta: entries from 1024 on land at row 1024 / cols of every column
    d = Z.key_columns(u8[1024:], 8, row0_entry=1024)
    full = TS.keys_to_slab_cols(TS.unpack_row192(u8), 8)
    for c in range(8):
        assert d[c][0] == 128 and np.array_equal(d[c][1], full[c].reshape(-1, 128)[128:].view(torch.int16).numpy().view(np.uint16))
    print("keys: column slabs == keys_to_slab_cols(unpack_row192) bit for bit (cols 8/4, delta row0)")


def test_window_at_n():
    for n in (100, 128, 5000, 131071, 131072):
        ring = torch.randn(128, 512).to(torch.bfloat16)
        win = ring.clone()  # slot p % 128 = position p (ring_host(n) layout)
        h_ref = TS.window_to_halo(win, n)
        h = Z.halo_at(ring.view(torch.int16).numpy(), n)
        assert np.array_equal(h, h_ref.view(torch.int16).numpy()), n
        for rr in (128, 160):
            ids, data = TS.ring_writes(win, n, n, rr, 0, 0)
            slots = Z.ring_slots(ring.view(torch.int16).numpy(), n, rr)
            assert np.array_equal(slots[ids.numpy()], data.view(torch.int16).numpy()), (n, rr)
    print("window: halo at n == window_to_halo(cap=n); ring slots == ring_writes(cap=n, n_tokens=n) for ring_rows 128/160")


if __name__ == "__main__":
    test_pages_equal_d_addressing()
    test_keys_equal_d_slab()
    test_window_at_n()


def test_page_assembler_streaming_equals_whole():
    for n_tokens, first, cuts in ((13001, 0, (5120, 10240, 10432)), (20480, 512, (5632, 7104, 12224, 17344)), (300, 0, ())):
        lat = _lat(n_tokens, first)
        k0, whole = Z.page_blocks(lat, n_tokens, first)
        A = Z.PageAssembler(first)
        got = []
        edges = [first] + [c for c in cuts if first < c < n_tokens] + [n_tokens]
        for a, b in zip(edges[:-1], edges[1:]):  # chunk edges like the exact plan (32-aligned, not page aligned)
            for s, r in zip(Z.SOURCES, Z.RATIOS):
                e0, e1 = a // r - first // r, b // r - first // r
                A.feed(s, a // r, lat[s][e0:e1])
            p = A.pop()
            if p is not None:
                got.append(p)
        p = A.flush(n_tokens)
        if p is not None:
            got.append(p)
        assert got[0][0] == k0
        blocks = np.concatenate([b for _, b in got])
        assert np.array_equal(blocks, whole), (n_tokens, first)
    print("page assembler: streamed chunks with unaligned edges == whole-request page blocks")


if __name__ == "__main__":
    test_page_assembler_streaming_equals_whole()
