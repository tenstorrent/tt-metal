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

ASM = os.environ.get("ZC_D_ASM", os.path.join(D_TREE, "models/demos/blackhole/deepseek_v41_flash/tt/two_node_zc.py"))  # pf2X's current D assembler (geometry + S3)
spec = importlib.util.spec_from_file_location("two_node_zc", ASM)
DZ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DZ)


def run(n, ship_from, chunk_edges, cols=8, ring_rows=128, seed=0, page_tokens=128, s3=True, users_per_row=4):
    g = torch.Generator().manual_seed(seed)
    c32 = -(-n // 32) * 32
    lat = {L: (torch.randn(c32 // r, 512, generator=g) * 2).to(torch.bfloat16) for L, r in Z.ZcExporter.RATIO.items()}
    lat[2][:3] = torch.tensor([1000.0, -1000.0, float("inf")]).to(torch.bfloat16).reshape(3, 1)  # out-of-range rows: D saturates (torch's cast would give NaN)  # P's slab rows up to ceil32(n) (rows past n are junk)
    keys = {L: TS.pack_row192(torch.randn(c32 // r, 128, generator=g) * 3) for L, r in Z.ZcExporter.RATIO.items()}
    rings = {L: (torch.randn(128, 512, generator=g)).to(torch.bfloat16) for L in range(40)}
    frames = []
    geom = {"key_cols": cols, "ring_rows": ring_rows, "page_tokens": page_tokens}
    ex = Z.ZcExporter(77, n, ship_from, frames.append, geom=dict(geom, tap_layers=[37, 38, 39], tap_rows_per_pos=10))
    edges = [ship_from] + [e for e in chunk_edges if ship_from < e < n] + [n]
    for lo, hi in zip(edges[:-1], edges[1:]):
        ce = min(-(-hi // 32) * 32, c32)  # the worker's read range (ceil32)
        for L, r in Z.ZcExporter.RATIO.items():
            pre = {Z.ZcExporter.LAT_CFG[L]: lat[L][lo // r : ce // r].contiguous().view(torch.uint8).numpy().tobytes(),
                   Z.ZcExporter.KEY_CFG[L]: keys[L][lo // r : ce // r].numpy().tobytes()}
            ex.on_layer_ack(L, lo, ce, pre)
    ex.window(rings)
    s3_on, s3 = s3, {"taps": {L: torch.randn(128, 5120, generator=g) for L in (37, 38, 39)}, "headin": (torch.randn(4, 5120, generator=g), torch.rand(4, generator=g)),
          "prevcs": {L: torch.randn(1024, generator=g) for L in (2, 8, 14)}}
    if s3_on:
        ex.s3(s3)
    # D side: parse frames -> ZcAssembler with the geometry D would send (default_geometry + the test's values), S3 on
    geom_d = DZ.default_geometry(users_per_row=users_per_row, cols=cols, ring_rows=ring_rows)
    geom_d["page_tokens"] = page_tokens
    A = DZ.ZcAssembler(n, ship_from, layers=range(40), geom=geom_d, s3=s3_on)
    big = max(len(fr) - 32 for fr in frames)
    assert big <= F.MAX_PAYLOAD, (big, F.MAX_PAYLOAD)  # (pf2X 11-30 B=16 stall: every record type must fit one frame at any N)
    for fr in frames:
        ftype, flags, rid, plen, crc = F.unpack_header(fr[:32])
        assert ftype == F.T_REC and rid == 77
        F.check_payload(flags, crc, memoryview(fr)[32:])
        A.add(Z.unrec(bytes(fr[32:])))
    assert A.missing() == [], A.missing()[:4]
    end = ex.end_payload()
    bad = [k for k, want in end["digest"].items() if f"{A.digest(*map(int, k.split(':'))):08x}" != want]  # D's _maybe_finish check
    n_kc = sum(1 for L, r in Z.ZcExporter.RATIO.items() for c in range(cols) if len(range(ship_from // r + ((c - ship_from // r) % cols), n // r, cols)))  # (key columns with >= 1 row: all 4 x cols except for tiny n)
    assert not bad and len(end["digest"]) == 1 + n_kc + 80 + (7 if s3_on else 0), (bad[:4], len(end["digest"]), n_kc)
    assert end["total_bytes"] == A.bytes, (end["total_bytes"], A.bytes)
    st = A.state()
    if s3_on:
        assert np.array_equal(np.asarray(st.head_x), s3["headin"][0].numpy()) and np.allclose(np.asarray(st.head_pres), s3["headin"][1].numpy())
        for L in (2, 8, 14):
            assert np.array_equal(np.asarray(st.prev_cs[L]), s3["prevcs"][L].numpy()), L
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
    ex.max_payload_seen = big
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


def test_tail_mode_state_at_cap():
    """first ZC deploy (pf2X 11-30): DS41_PREFILL_END=cap, D runs the tail: P ships the state at today's cap = ((n-1)//512*512)//64*64 (a 64-multiple, often a
    half page), S3 off, ship_from 0 (D's DHIT off); B=32 geometry (8 users per row, ring_rows 288). D's assembler (s3=False) must be complete with no S3 records."""
    for n_prompt, edges, align in ((13001, (5120, 10240), 512), (33000, (5120, 10240, 15360, 20480, 25600, 30720), 512), (13001, (5120, 10240), 0), (12100, (5120, 10240), 0)):
        end = (n_prompt - 1) // align * align if align else n_prompt - 1  # (D's cap_align 512 today; align 0 gives half pages: cap % 128 = 64)
        cap = end // 64 * 64
        ex, st = run(cap, 0, edges, ring_rows=288, s3=False, users_per_row=8)
        assert not any(k.startswith(("9:", "10:", "11:")) for k in ex.end_payload()["digest"])
        print(f"tail mode n_prompt={n_prompt} align={align} cap={cap} (cap % 128 = {cap % 128}): {ex.counts} -> D assembler (s3=False) complete, state == D conversion")


def test_max_seq_shipped_from_0_every_frame_fits():
    """pfrate 11-30 audit after the KEYCOL oversize stall: N = 1,044,480 (P_MAXSEQ) shipped from 0, chunk 5120, S3 on, B=16 and B=32 geometries: every frame (PAGE, KEYCOL,
    HALO, RING, TAPS, HEADIN, PREVCS) <= frames.MAX_PAYLOAD, D's assembler complete, digests equal, state == D's conversion"""
    n = 1044480
    # two delivery shapes: chunk by chunk (a cold compute), and ONE read of the whole history (catch_up of a resumed / 'same' request: the shape that broke the B=16 arm;
    # without the KEYCOL split it fails here: 438,784 tokens in one read -> a 14.0 MB KEYCOL record [M])
    for upr, edges in ((4, ()), (8, tuple(range(5120, n, 5120)))):
        ex, st = run(n, 0, edges, ring_rows=288, users_per_row=upr)
        print(f"N={n} from 0, users_per_row {upr}, {'one catch-up read' if not edges else 'chunked'}: {ex.counts} frames={ex.total_frames} bytes={ex.total_bytes} largest payload {ex.max_payload_seen} <= {F.MAX_PAYLOAD}")


def test_any_prompt_length_no_tail():
    """pfrate 11-30 (user: EVERY prefill on P, N >= 1): no-tail states of N = 1, 16, 100, 511, 513 (one chunk, partial first page, fewer than 128 window positions, empty key
    columns, S3 on) are complete in D's assembler, digests equal, state == D's own conversion"""
    for n in (1, 16, 100, 127, 129, 511, 513):
        ex, st = run(n, 0, (), ring_rows=288, s3=True)
        print(f"N={n}: {ex.counts} -> D assembler complete, state == D conversion")


if __name__ == "__main__":
    test_cold_and_delta()
    test_b32_geometry()


def test_keycol_split_into_records_below_max_payload(monkeypatch):
    """pf2X 11-30 (B=16 arm stall): a key column of a long state in ONE KEYCOL record (10.3 MB) broke frames.MAX_PAYLOAD (8 MiB) -> session break loop. The exporter
    now splits each column's rows into records of <= MAX_KEYCOL_BYTES; D's assembler must still be complete, the digests equal and the state equal to D's conversion."""
    monkeypatch.setattr(Z, "MAX_KEYCOL_BYTES", 64 << 10)  # (small, so a 13k state already needs several records per column)
    for n, sf, edges in ((13001, 0, ()), (20001, 512, (5632,))):
        ex, st = run(n, sf, edges, ring_rows=288, s3=False, users_per_row=4)
        assert ex.counts["keyrows"] > 0
        print(f"n={n} ship_from={sf}: frames={ex.total_frames} (KEYCOL split at 64 KiB) -> D assembler complete, digests equal, state == D conversion")


def test_no_tail_halo_at_m_for_the_import():
    """pfrate 11-30 (P_ZC_HALO_M, no-tail: D imports [0, m) into its APC with the halo at m = floor512(n)): HALOM records at m for every window layer reach D's assembler
    (pfrate's D branch ssinghal/dsv4p1-halo-m, env ZC_D_ASM_HM), complete + digests equal; its halo_m equals D's own window_to_halo of the window at m"""
    asm_path = os.environ.get("ZC_D_ASM_HM", "/mnt/tt-data/ssinghal/wt/pfrate_hm/models/demos/blackhole/deepseek_v41_flash/tt/two_node_zc.py")
    spec_ = importlib.util.spec_from_file_location("two_node_zc_hm", asm_path)
    DH = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(DH)
    g = torch.Generator().manual_seed(5)
    for n in (13001, 40961, 33000):
        m = n // 512 * 512
        c32 = -(-n // 32) * 32
        lat = {L: (torch.randn(c32 // r, 512, generator=g)).to(torch.bfloat16) for L, r in Z.ZcExporter.RATIO.items()}
        keys = {L: TS.pack_row192(torch.randn(c32 // r, 128, generator=g)) for L, r in Z.ZcExporter.RATIO.items()}
        rings = {L: torch.randn(128, 512, generator=g).to(torch.bfloat16) for L in range(40)}
        rings_m = {L: torch.randn(128, 512, generator=g).to(torch.bfloat16) for L in range(40)}
        frames = []
        geom = DH.default_geometry(users_per_row=4, cols=8, ring_rows=288)
        ex = Z.ZcExporter(9, n, 0, frames.append, geom=geom)
        for lo, hi in ((0, m), (m, n)):  # (the split request: the part to m, then the cont chunk [m, n))
            ce = min(-(-hi // 32) * 32, c32)
            for L, r in Z.ZcExporter.RATIO.items():
                ex.on_layer_ack(L, lo, ce, {Z.ZcExporter.LAT_CFG[L]: lat[L][lo // r : ce // r].contiguous().view(torch.uint8).numpy().tobytes(), Z.ZcExporter.KEY_CFG[L]: keys[L][lo // r : ce // r].numpy().tobytes()})
            if hi == m:
                ex.halo_m(rings_m, m)
        ex.window(rings)
        end = ex.end_payload()
        assert end["halo_m"] == m
        A = DH.ZcAssembler(n, 0, layers=range(40), geom=geom, halo_m=m)
        for fr in frames:
            A.add(Z.unrec(bytes(fr[32:])))
        assert A.missing() == []
        bad = [k for k, w in end["digest"].items() if f"{A.digest(*map(int, k.split(':'))):08x}" != w]
        assert not bad and any(k.startswith("12:") for k in end["digest"]), bad[:3]
        st = A.state()
        assert st.m == m and len(st.halo_m) == 40
        for L in range(40):
            assert np.array_equal(st.halo_m[L], TS.window_to_halo(rings_m[L], m).view(torch.int16).numpy().view(np.uint16)), L
        # announced but not sent -> incomplete; sent but not announced -> refused
        B = DH.ZcAssembler(n, 0, layers=range(40), geom=geom, halo_m=m)
        for fr in frames:
            r_ = Z.unrec(bytes(fr[32:]))
            if r_["cfg"] != 12:
                B.add(r_)
        assert any(x[0] == 12 for x in B.missing())
        C_ = DH.ZcAssembler(n, 0, layers=range(40), geom=geom)
        try:
            for fr in frames:
                C_.add(Z.unrec(bytes(fr[32:])))
            raise AssertionError("HALOM accepted without an announced m")
        except ValueError:
            pass
        print(f"n={n} m={m}: HALOM x{ex.counts['halo_m']} -> D assembler complete, digests equal, halo_m == D's window_to_halo at m")
