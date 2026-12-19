"""The 0-overlap row of test_p0_buckets 32768+1000 (pos 33173, ovl_off and ovl_on alike), explained on the device.

Host analysis (fp8 golden): all 4 head weights of that row are negative, so every score is <= 0, the max is 0 and
2633 keys tie at exactly 0 (every head's relu 0); torch.topk picks an arbitrary 2048 of them, the device kept 2048
keys disjoint from that choice. Here: the row's exact fp8 inputs (golden qI / kI e4m3, wI) through the dense path's
ops (indexer_score_dsa -> topk_large_indices -> gather -> ge) and through SEL32 (scores32 -> select); printed: the
device scores at the tied keys (zeros, sign bits, values), tau, the kept set vs the tied set Z, and ttnn.ge's answer
for -0 >= +0 / +0 >= -0 in bf16 and fp32.
Run (snapjob): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_lowov
"""
import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import sel32 as S

POS, L, TOPK = 33173, 33280, 2048
BASE = POS // 32 * 32  # indexer_score_dsa needs a tile-aligned chunk start: rows BASE .. BASE + 31, the row J
J = POS - BASE


def rep(mesh, t, dtype):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def chip0(t, shape):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).reshape(shape)


def desc(name, sc, Z, keep):
    z = sc[Z]
    if not bool(keep.any()):  # (lowov_t2: SEL32 kept no key)
        print(f"{name}: kept 0 keys; tied-set Z ({int(Z.sum())} keys) device score min {z.min():.3e} max {z.max():.3e}",
              flush=True)
        return
    nz = int((z == 0).sum())
    neg0 = int(((z == 0) & torch.signbit(z)).sum())
    print(f"{name}: tied-set Z ({int(Z.sum())} keys): device score == 0: {nz} (of which -0: {neg0}), min {z.min():.3e} "
          f"max {z.max():.3e}; whole row max {sc.max():.3e}; kept {int(keep.sum())}, kept in Z {int((keep & Z).sum())}, "
          f"kept range {int(torch.nonzero(keep).min())}..{int(torch.nonzero(keep).max())}; kept scores min "
          f"{sc[keep].min():.3e} max {sc[keep].max():.3e}; +0 in row {int(((sc == 0) & ~torch.signbit(sc)).sum())} "
          f"-0 in row {int(((sc == 0) & torch.signbit(sc)).sum())}", flush=True)


def main():
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    h = G.synthetic_h(W, 33768, seed=11).bfloat16().float()
    with torch.no_grad():
        kI = G.layernorm(h[:L] @ W["i_wk"].T, W["i_kn_w"], W["i_kn_b"])
        hr = h[BASE:BASE + 32]
        qI = (G.layernorm(hr, W["i_qn_w"], W["i_qn_b"]) @ W["i_wq"].T).view(32, 4, 128)
        wI = (hr @ W["i_ww"].T) * G.W_SCALE
        q8, k8 = G.fp8_indexer(qI, kI)
        sc_g = G.index_scores(q8[J:J + 1], wI[J:J + 1], k8)[0]
        sc_g[POS + 1:] = float("-inf")
        Z = sc_g == 0
        top = torch.sort(sc_g, descending=True).values
    print(f"GOLDEN pos {POS}: wI {wI[J].tolist()}; max {top[0]:.3e} tau {top[TOPK - 1]:.3e}; keys at 0: {int(Z.sum())} "
          f"(-0: {int((Z & torch.signbit(sc_g)).sum())})", flush=True)
    mesh = CM.open_mesh()
    try:
        # ttnn.ge on signed zeros
        for dt in (ttnn.bfloat16, ttnn.float32):
            a = torch.zeros(32, 32)
            a[:16] = -0.0
            b = torch.zeros(32, 32)
            b[:, :16] = -0.0
            g = chip0(ttnn.ge(rep(mesh, a.reshape(1, 1, 32, 32), dt), rep(mesh, b.reshape(1, 1, 32, 32), dt)),
                      (32, 32)).float()
            print(f"GE {dt}: -0>=+0 {g[0, 20]:.0f} +0>=-0 {g[20, 0]:.0f} -0>=-0 {g[0, 0]:.0f} +0>=+0 {g[20, 20]:.0f}",
                  flush=True)
        qd = rep(mesh, q8.permute(1, 0, 2).reshape(1, 4, 32, 128), ttnn.bfloat16)
        kd = rep(mesh, k8.reshape(1, 1, L, 128), ttnn.bfloat16)
        wpad = torch.zeros(1, 1, 32, 32)
        wpad[0, 0, :, :4] = wI
        wb = ttnn.slice(rep(mesh, wpad, ttnn.bfloat16), [0, 0, 0, 0], [1, 1, 32, 4])
        # dense bf16 path (chip 0 rows = positions POS + i)
        sc = ttnn.experimental.indexer_score_dsa(qd, kd, wb, chunk_start_idx=BASE, seq_shard_axes=[1])
        sc = ttnn.to_layout(sc, ttnn.TILE_LAYOUT)
        finite = ttnn.gt(sc, -1e30)
        idx = ttnn.experimental.topk_large_indices(ttnn.to_layout(sc, ttnn.ROW_MAJOR_LAYOUT), k=TOPK)
        last = ttnn.slice(idx, [0, 0, 0, TOPK - 1], [1, 1, 32, TOPK])
        last = ttnn.typecast(ttnn.to_layout(last, ttnn.TILE_LAYOUT), ttnn.float32)
        last = ttnn.typecast(ttnn.minimum(last, float(L - 1)), ttnn.uint32)
        tau = ttnn.gather(sc, -1, last)
        keep = ttnn.logical_and(finite, ttnn.ge(sc, tau))
        s0 = chip0(sc, (32, L))[J].float()
        k0 = chip0(keep, (32, L))[J] != 0
        t0 = chip0(tau, (32, 1))[J, 0].float()
        i0 = chip0(idx, (32, TOPK))[J].to(torch.int64) & 0xFFFFFFFF
        print(f"BF16 tau {float(t0):.3e} (signbit {bool(torch.signbit(t0))}); topk indices in Z {int(Z[i0.clamp(max=L - 1)].sum())}"
              f"/{TOPK}; top-k scores max {s0[i0.clamp(max=L - 1)].max():.3e} min {s0[i0.clamp(max=L - 1)].min():.3e}",
              flush=True)
        desc("BF16 dense", s0, Z, k0)
        # SEL32
        w32 = rep(mesh, wpad, ttnn.float32)
        sc32 = S.scores32(qd, kd, w32, BASE)
        S.STATS = {}
        keep32 = S.select(sc32)
        print(f"SEL32 STATS {S.STATS}", flush=True)
        S.STATS = None
        desc("SEL32", chip0(sc32, (32, L))[J].float(), Z, chip0(keep32, (32, L))[J] != 0)
        g_ = torch.zeros(L, dtype=torch.bool)
        g_[torch.topk(sc_g, TOPK).indices] = True
        print(f"GOLDEN topk choice: in Z {int((g_ & Z).sum())}; device bf16 kept ∩ golden choice {int((k0 & g_).sum())}",
              flush=True)
    finally:
        CM.close_mesh(mesh)


if __name__ == "__main__":
    main()
