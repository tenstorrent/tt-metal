"""CPU (needs torch): P's ZcExporter, fed the way the worker feeds it (per chunk, per layer, read ranges cut at ceil32(n), unaligned chunk edges, a delta ship_from),
produces frames that pf2X's D-side ZcAssembler (D branch ssinghal/dsv4p1-zc-writer b51c1186624, tt/two_node_zc.py, path via ZC_D_ASM) accepts as COMPLETE, and the
assembled state equals D's own conversion of the same data (keys_to_slab_cols(unpack_row192), window_to_halo, fp8 rows in D's PageLayout pages, ring_writes)."""
import importlib.util
import os
import sys

import numpy as np
import torch

from pf_two_node import frames as F
from pf_two_node import zc_emit as Z

D_TREE = os.environ.get("D_TREE", "/mnt/tt-data/ssinghal/wt/two_node_full")
sys.path.insert(0, D_TREE)
from models.demos.blackhole.deepseek_v41_flash.tt import two_node_state as TS  # noqa: E402

ASM = os.environ.get("ZC_D_ASM", "/tmp/claude-1000/-mnt-tt-data-ssinghal-tests-tt-metal/9f313510-26a3-47cd-8736-0cc09623d5a0/scratchpad/dzc/two_node_zc.py")
spec = importlib.util.spec_from_file_location("two_node_zc", ASM)
DZ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DZ)


def run(n, ship_from, chunk_edges, cols=8, ring_rows=128, seed=0, page_tokens=128):
    g = torch.Generator().manual_seed(seed)
    c32 = -(-n // 32) * 32
    lat = {L: (torch.randn(c32 // r, 512, generator=g) * 2).to(torch.bfloat16) for L, r in Z.ZcExporter.RATIO.items()}
    lat[2][:3] = torch.tensor([1000.0, -1000.0, float("inf")]).to(torch.bfloat16).reshape(3, 1)  # out-of-range rows: D saturates (torch's cast would give NaN)  # P's slab rows up to ceil32(n) (rows past n are junk)
    keys = {L: TS.pack_row192(torch.randn(c32 // r, 128, generator=g) * 3) for L, r in Z.ZcExporter.RATIO.items()}
    rings = {L: (torch.randn(128, 512, generator=g)).to(torch.bfloat16) for L in range(40)}
    frames = []
    geom = {"key_cols": cols, "ring_rows": ring_rows, "page_tokens": page_tokens}
    ex = Z.ZcExporter(77, n, ship_from, frames.append, geom=geom)
    edges = [ship_from] + [e for e in chunk_edges if ship_from < e < n] + [n]
    for lo, hi in zip(edges[:-1], edges[1:]):
        ce = min(-(-hi // 32) * 32, c32)  # the worker's read range (ceil32)
        for L, r in Z.ZcExporter.RATIO.items():
            pre = {Z.ZcExporter.LAT_CFG[L]: lat[L][lo // r : ce // r].contiguous().view(torch.uint8).numpy().tobytes(),
                   Z.ZcExporter.KEY_CFG[L]: keys[L][lo // r : ce // r].numpy().tobytes()}
            ex.on_layer_ack(L, lo, ce, pre)
    ex.window(rings)
    # D side: parse frames -> ZcAssembler
    A = DZ.ZcAssembler(n, ship_from, layers=range(40), cols=cols, ring_rows=ring_rows, page_tokens=page_tokens)
    for fr in frames:
        ftype, flags, rid, plen, crc = F.unpack_header(fr[:32])
        assert ftype == F.T_REC and rid == 77
        F.check_payload(flags, crc, memoryview(fr)[32:])
        A.add(Z.unrec(bytes(fr[32:])))
    assert A.missing() == [], A.missing()[:4]
    st = A.state()
    # D's own conversion of the same data
    pages_ref = {L: Z.bf16_to_e4m3_np(lat[L][ship_from // r : n // r].view(torch.int16).numpy().view(np.uint16)) for L, r in Z.ZcExporter.RATIO.items()}  # D's conversion (pfdec port)
    k0, blocks = Z.page_blocks(pages_ref, n, ship_from, page_tokens=page_tokens)
    assert st.k0 == k0 and np.array_equal(st.pages, blocks)
    for L, r in Z.ZcExporter.RATIO.items():
        ne = n // r
        kb = TS.unpack_row192(keys[L][:ne])
        pad = (-ne) % cols  # D's keys_to_slab_cols needs a multiple of cols: pad, then keep each column's real rows (entry e < ne at column e % cols, row e // cols)
        full = TS.keys_to_slab_cols(torch.cat([kb, torch.zeros(pad, 128, dtype=kb.dtype)]), cols)
        row0 = ship_from // r // cols
        for c in range(cols):
            rows_c = len(range(c, ne, cols))
            want = full[c].reshape(-1, 128)[row0:rows_c].view(torch.int16).numpy().view(np.uint16)
            assert np.array_equal(st.keys[L][c], want), (L, c)
        assert st.key_row0[L] == row0
    for L in range(40):
        assert np.array_equal(st.halo[L], TS.window_to_halo(rings[L], n).view(torch.int16).numpy().view(np.uint16)), L
        ids, data = TS.ring_writes(rings[L], n, n, ring_rows, 0, 0)
        assert np.array_equal(st.ring[L][ids.numpy()], Z.bf16_to_e4m3_np(data.view(torch.int16).numpy().view(np.uint16))), L
    return ex, st


def test_cold_and_delta():
    for n, sf, edges, rr in ((13001, 0, (5120, 10304), 128), (20001, 512, (5632, 10752, 15872, 17312), 160), (5001, 0, (2304,), 128), (131072, 65536, tuple(range(65536, 131072, 5120)) + (128384,), 128)):
        ex, st = run(n, sf, edges, ring_rows=rr)
        print(f"n={n} ship_from={sf} ring_rows={rr}: {ex.counts} frames={ex.total_frames} bytes={ex.total_bytes} -> D assembler complete, state == D conversion")


def test_b32_geometry():
    """a fake D with a DIFFERENT geometry (as the B=32 entry may have: other key column count, ring with spec slack, other page size): nothing in P is a B=16 constant"""
    for n, sf, edges in ((13001, 0, (5120, 10304)), (40001, 1024, (6144, 11264, 16384, 21504, 26624, 31744, 36864, 37312))):
        ex, st = run(n, sf, edges, cols=4, ring_rows=160, page_tokens=256)
        print(f"B=32-style geometry (key_cols 4, ring_rows 160, page_tokens 256) n={n} ship_from={sf}: {ex.counts} -> D assembler complete, state == D conversion")


if __name__ == "__main__":
    test_cold_and_delta()
    test_b32_geometry()
