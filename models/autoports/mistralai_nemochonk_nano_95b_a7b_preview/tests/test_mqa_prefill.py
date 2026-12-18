"""MQA prefill on device vs the fp32 golden (tt/mqa/golden.py) with real block weights and synthetic normed inputs.

Cases: fresh chunk below 2048 positions, fresh chunk crossing 2048 (selection active), and a chunked continuation
from cached positions. Checks the output (PCC, relative error) and the cache contents written.
Mode "long": one fresh 32K prefill (selection over 30K+ positions per row) checked on sampled rows against the fp32
golden restricted to those rows, then prefill times at 128, 4096 and 32768 tokens (fresh, one call each).
Run: python tests/test_mqa_prefill.py [long]  (through tools/devjob.sh)
"""
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as P


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def rel(a, b):
    return float((a - b).norm() / b.norm())


def chip_sum(t):
    return sum(ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(t))


def main():
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    mesh = CM.open_mesh()
    l1_guard = reserve_decode_l1(mesh)  # noqa: F841 (decode residents' top 320 KB, doc/DESIGN.md L1 contract)
    fails = []
    try:
        t0 = time.time()
        w = P.prepare_mqa_weights(mesh, blk)
        print(f"weights ready {time.time()-t0:.1f}s", flush=True)
        nb = 128
        caches = C.allocate(mesh, nb)  # sequence-sharded, block size 32 x chips
        B = caches.block_size
        g = torch.Generator().manual_seed(1)
        perm = torch.randperm(nb, generator=g)
        cases = [("fresh256", [(0, 256)]), ("fresh2560", [(0, 2560)]), ("chunked1536+1024", [(0, 1536), (1536, 1024)]),
                 ("padded200", [(0, 200)]), ("unaligned37+1+162", [(0, 37), (37, 1), (38, 162)])]
        dev_y, dev_cache = {}, {}
        for name, chunks in cases:
            total = sum(n for _, n in chunks)
            h_all = G.synthetic_h(W, total, seed=7).bfloat16().float()
            ref_cache = G.Cache()
            pt_row = perm[: (total + B - 1) // B].tolist()
            before = None
            if total % 32:  # rows past n_valid must not reach the K/V cache
                ptt = C.page_table_tensor(mesh, pt_row)
                before = ttnn.to_torch(ttnn.get_device_tensors(C.gather_kv(mesh, caches, ptt, 256))[0]).float()
            ys = []
            for p0, n in chunks:
                n32 = (n + 31) // 32 * 32
                hp = torch.zeros(n32, 3072)
                hp[:n] = h_all[p0:p0 + n]
                hd = ttnn.from_torch(hp.reshape(1, 1, n32, 3072), dtype=ttnn.bfloat16,
                                     layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                t0 = time.time()
                y = P.mqa_prefill(w, hd, caches, pt_row, p0, n)
                yt = chip_sum(y).reshape(n32, 3072)[:n]
                ys.append(yt)
                dt = time.time() - t0
                yr, Pr = G.mqa_forward(W, h_all[p0:p0 + n], ref_cache, keep=True)
                p_, r_ = pcc(yt, yr), rel(yt, yr)
                print(f"RES {name} chunk p0={p0} n={n}: y pcc={p_:.5f} rel={r_:.4f} ({dt:.1f}s incl. compile)", flush=True)
                if p_ < 0.99:
                    fails.append(f"{name} p0={p0} pcc {p_}")
            # cache contents
            ptt = C.page_table_tensor(mesh, pt_row)
            kv = ttnn.to_torch(ttnn.get_device_tensors(C.gather_kv(mesh, caches, ptt, total))[0]).float()
            ntile = (total + 31) // 32 * 32
            kI = ttnn.to_torch(ttnn.get_device_tensors(C.gather_idx(mesh, caches, ptt, ntile))[0]).float()[0, 0, :total]
            dev_y[name], dev_cache[name] = torch.cat(ys), (kv, kI)
            pk, pv, pi = pcc(kv[:, :256], ref_cache.K), pcc(kv[:, 256:], ref_cache.V), pcc(kI, ref_cache.kI)
            print(f"RES {name} cache: K pcc={pk:.5f} V pcc={pv:.5f} kI pcc={pi:.5f} kI rel={rel(kI, ref_cache.kI):.4f}",
                  flush=True)
            if before is not None:
                after = ttnn.to_torch(ttnn.get_device_tensors(C.gather_kv(mesh, caches, ptt, 256))[0]).float()
                kept = bool((after[total:] == before[total:]).all())
                ki_pad = ttnn.to_torch(ttnn.get_device_tensors(C.gather_idx(mesh, caches, ptt, ntile))[0]).float()
                zpad = float(ki_pad[0, 0, total:].abs().max())
                print(f"RES {name} padding: kv rows past n_valid untouched={kept}, idx pad rows max={zpad}", flush=True)
                if not kept or zpad != 0:
                    fails.append(f"{name} padding")
            if min(pk, pv, pi) < 0.999:
                fails.append(f"{name} cache {pk} {pv} {pi}")
        # chunked at unaligned positions == one prefill (outputs of matching rows, caches)
        ya, yb = dev_y["padded200"], dev_y["unaligned37+1+162"]
        (kva, kia), (kvb, kib) = dev_cache["padded200"], dev_cache["unaligned37+1+162"]
        p_, r_ = pcc(yb, ya), rel(yb, ya)
        dkv, dki = float((kva - kvb).abs().max()), float((kia - kib).abs().max())
        print(f"RES chunked-vs-one: y pcc={p_:.5f} rel={r_:.4f}; cache max|diff| kv={dkv:.3g} kI={dki:.3g}", flush=True)
        if p_ < 0.999 or dkv > 0.01 * float(kva.abs().max()) or dki > 0.05:  # matmul blocking may differ by M
            fails.append(f"chunked-vs-one {p_} {dkv} {dki}")
    finally:
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 0  # numeric failures: the FAILS line (exit 0 so devjob.sh does not reset the boards for them)


def golden_rows(W, h, rows):
    """fp32 golden output y of a fresh prefill of h [T, 3072], for the given rows only."""
    Pr = G.projections(W, h)
    rows = torch.as_tensor(rows)
    sc = G.index_scores(Pr["qI"][rows], Pr["wI"][rows], Pr["kI"])
    m = G.select(sc, rows)
    out = G.attend(Pr["Q"][rows], Pr["K"], Pr["V"], m)
    return out.reshape(len(rows), -1) @ W["wo"].T


def main_long():
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    mesh = CM.open_mesh()
    l1_guard = reserve_decode_l1(mesh)  # noqa: F841 (decode residents' top 320 KB, doc/DESIGN.md L1 contract)
    fails = []
    nd = int(mesh.shape[1])
    try:
        w = P.prepare_mqa_weights(mesh, blk)
        T = 32768
        caches = C.allocate(mesh, T // C.block_size_for(nd) + 8)
        B = caches.block_size
        pt_row = torch.randperm(caches.num_blocks, generator=torch.Generator().manual_seed(3))[: T // B].tolist()
        with CM.heartbeat("32K golden inputs"):
            h = G.synthetic_h(W, T, seed=11).bfloat16().float()
        hd = ttnn.from_torch(h.reshape(1, 1, T, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        with CM.heartbeat("32K prefill"):
            y = P.mqa_prefill(w, hd, caches, pt_row, 0, T)
            ttnn.synchronize_device(mesh)
            yt = chip_sum(y).reshape(T, 3072)
        rows = [0, 1, 2047, 2048, 2049, 5000, 12345, 20000, 30000, T - 2, T - 1]
        with CM.heartbeat("32K golden rows"):
            yr = golden_rows(W, h, rows)
        for i, r in enumerate(rows):
            p_, r_ = pcc(yt[r], yr[i]), rel(yt[r], yr[i])
            print(f"RES long32K row {r}: y pcc={p_:.5f} rel={r_:.4f}", flush=True)
            if p_ < 0.99:
                fails.append(f"long32K row {r} pcc {p_}")
        ttnn.deallocate(y)
        # timings: fresh prefill of n tokens, 1 warm-up + 3 timed calls (synchronized)
        for n in (128, 4096, 32768):
            hn = ttnn.from_torch(h[:n].reshape(1, 1, n, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            ys = P.mqa_prefill(w, hn, caches, pt_row, 0, n)
            ttnn.synchronize_device(mesh)
            ttnn.deallocate(ys)
            reps = 3
            t0 = time.time()
            for _ in range(reps):
                ys = P.mqa_prefill(w, hn, caches, pt_row, 0, n)
                ttnn.synchronize_device(mesh)
                ttnn.deallocate(ys)
            ms = (time.time() - t0) / reps * 1e3
            print(f"TIME prefill n={n}: {ms:.2f} ms per layer (host-dispatched ops)", flush=True)
    finally:
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main_long() if len(sys.argv) > 1 and sys.argv[1] == "long" else main())
