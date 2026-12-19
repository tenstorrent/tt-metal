"""sel32 (NEMOCHONK_MQA_SEL32, exact fp32 selection) on the device vs torch.

(1) tau32 kernel on crafted fp32 score rows (per-chip rows, causal -inf tails, rows with < 2048 finite keys, narrow
    bands that overflow CAP (rescan path), exact ties at the threshold, +-0): tau32 bit-equal to torch's 2048th
    largest, keep count = #(x >= tau32), flags; the keep mask of select() equal to torch's.
(2) scores32 on e4m3-valued qI / kI vs the fp32 torch index scores (causal): max abs / rel error, exact fraction;
    selection overlap of select(scores32) vs the fp32 golden select (torch.topk of the torch fp32 scores).
(3) time of scores32 + select vs the bf16 path (indexer_score_dsa + topk + gather + ge) per sub-chunk of R rows.
Run (snapjob): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sel32
"""
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import fp8idx as F
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import sel32 as S

TOPK = 2048
FAILS = []


def shard(mesh, t, dtype):  # [nd, 1, R, X] -> chip c gets [1, 1, R, X]
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))


def rep(mesh, t, dtype):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def down(t, R, X):
    return torch.cat([ttnn.to_torch(d).reshape(R, X) for d in ttnn.get_device_tensors(t)], 0)


def canon(x):
    return torch.where(x == 0, torch.zeros_like(x), x)  # -0 -> +0


def crafted(nd, R, L, gen):
    """[nd*R, L] fp32 rows of every kind."""
    rows = []
    n = nd * R
    for i in range(n):
        kind = i % 8
        x = torch.randn(L, generator=gen) * 2.0 ** int(torch.randint(-6, 6, (1,), generator=gen))
        if kind == 1:  # causal tail
            p = int(torch.randint(TOPK, L, (1,), generator=gen))
            x[p + 1:] = float("-inf")
        elif kind == 2:  # fewer than 2048 finite keys
            p = int(torch.randint(0, TOPK - 1, (1,), generator=gen))
            x[p + 1:] = float("-inf")
        elif kind == 3:  # narrow band: every key within one bf16 step (candidates overflow CAP -> rescan)
            x = 1.0 + torch.rand(L, generator=gen) * 2.0**-9
        elif kind == 4:  # exact ties at the 2048th value
            x = torch.randn(L, generator=gen)
            v = torch.sort(x, descending=True).values[TOPK - 1]
            idx = torch.randperm(L, generator=gen)[:50]
            x[idx] = v
        elif kind == 5:  # relu-like: many exact zeros (+-0), threshold at 0
            x = torch.relu(torch.randn(L, generator=gen)) * torch.where(torch.rand(L, generator=gen) < 0.5, -1.0, 1.0)
            x[torch.rand(L, generator=gen) < 0.97] = 0.0
            x[torch.rand(L, generator=gen) < 0.5] = -0.0
        elif kind == 6:  # quantized scores: few distinct values (massive ties)
            x = torch.randint(-20, 20, (L,), generator=gen).float() * 0.125
        elif kind == 7:  # values straddling a bf16 step boundary around the threshold
            x = 1.0 + (torch.rand(L, generator=gen) - 0.5) * 2.0**-5
        rows.append(x)
    return torch.stack(rows)


def ref(x):
    """torch: tau32 (canonical), keep count; rows with < 2048 finite -> -inf, all finite kept."""
    xc = canon(x)
    fin = torch.isfinite(xc)
    kth = torch.sort(xc, dim=-1, descending=True).values[:, TOPK - 1]
    few = fin.sum(-1) < TOPK
    kth = torch.where(few, torch.full_like(kth, float("-inf")), kth)
    keep = fin & (xc >= kth[:, None])
    return kth, keep


def check_kernel(mesh, L, gen):
    nd = mesh.shape[1]
    R = 64
    x = crafted(nd, R, L, gen)
    sc = shard(mesh, x.reshape(nd, 1, R, L), ttnn.float32)
    S.STATS = {}
    keep = S.select(sc)
    st = dict(S.STATS)
    S.STATS = None
    kth, keep_ref = ref(x)
    # tau32 itself: rerun the kernel pieces to read col 0
    sc_b = ttnn.typecast(sc, ttnn.bfloat16)
    idx = ttnn.experimental.topk_large_indices(ttnn.to_layout(sc_b, ttnn.ROW_MAJOR_LAYOUT), k=TOPK)
    last = ttnn.slice(idx, [0, 0, 0, TOPK - 1], [1, 1, R, TOPK])
    last = ttnn.typecast(ttnn.to_layout(last, ttnn.TILE_LAYOUT), ttnn.float32)
    last = ttnn.typecast(ttnn.minimum(last, float(L - 1)), ttnn.uint32)
    tau_b = ttnn.gather(sc_b, -1, last)
    bits = down(S.tau32(sc, tau_b), R, 32).to(torch.int64) & 0xFFFFFFFF
    t32 = bits[:, 0].to(torch.int32).view(torch.float32)
    kc, nc, fl = bits[:, 1], bits[:, 2], bits[:, 3]
    first_ok = (bits[:, 6] == (x[:, 0].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF)) | ((fl & 1) != 0)
    print(f"KERNEL L={L} debug: rows whose first scanned value is the row's first score {int(first_ok.sum())}/"
          f"{x.shape[0]}; scanned per row {sorted(set(bits[:, 8].tolist()))[:4]}; row 0 words "
          f"{[hex(int(v)) for v in bits[0, :9]]} (x[0,0] {hex(int(x[0, 0].view(torch.int32)) & 0xFFFFFFFF)})", flush=True)
    tb = down(tau_b, R, 1).float()[:, 0]
    # tau_b = bf16 of the fp32 2048th (any monotone rounding)
    tb_ok = (tb == kth.bfloat16().float()) | (torch.isinf(kth) & torch.isinf(tb))
    t_ok = (t32 == kth) | (torch.isinf(kth) & torch.isinf(t32))
    keep_dev = down(keep, R, L) != 0
    kc_ref = keep_ref.sum(-1)
    full = (fl & 1) == 0
    kc_ok = (kc[full] == kc_ref[full]).all().item()
    mask_ok = bool((keep_dev == keep_ref).all())
    by_kind = {k: int((~t_ok[k::8]).sum()) for k in range(8)}
    print(f"KERNEL L={L}: rows {x.shape[0]} tau_b==bf16(t32) {int(tb_ok.sum())}/{x.shape[0]} tau32 bit-equal "
          f"{int(t_ok.sum())}/{x.shape[0]} (misses by kind {by_kind}) keepcount ok {kc_ok} keep mask equal {mask_ok} "
          f"(differ {int((keep_dev != keep_ref).sum())}) overflow rows {int(((fl & 2) != 0).sum())} "
          f"err rows {int(((fl & 4) != 0).sum())} few rows {int(((fl & 1) != 0).sum())} max cand {int(nc.max())} "
          f"tie rows {int((kc_ref > TOPK).sum())} STATS {st}", flush=True)
    if not (t_ok.all() and kc_ok and mask_ok) or int(((fl & 4) != 0).sum()):
        FAILS.append(f"kernel L={L}")
    if int(((fl & 2) != 0).sum()) == 0:
        FAILS.append(f"kernel L={L}: overflow path not exercised")


def e4m3_rows(gen, n, scale_spread=4):
    x = torch.randn(n, 128, generator=gen) * 2.0 ** torch.randint(-scale_spread, scale_spread, (n, 1), generator=gen)
    return F.qdq_rows(x)


def check_scores(mesh, L, first_pos, gen):
    nd = mesh.shape[1]
    R = 256
    qI = e4m3_rows(gen, nd * R * 4).reshape(nd, R, 4, 128).permute(0, 2, 1, 3).contiguous()  # [nd,4,R,128]
    kI = e4m3_rows(gen, L).reshape(1, 1, L, 128)
    wI = torch.randn(nd, 1, R, 32, generator=gen) * 0.05
    qd = shard(mesh, qI, ttnn.bfloat16)
    kd = rep(mesh, kI, ttnn.bfloat16)
    wd = shard(mesh, wI, ttnn.float32)
    assert torch.equal(qI.bfloat16().float(), qI) and torch.equal(kI.bfloat16().float(), kI)
    sc = S.scores32(qd, kd, wd, first_pos)
    got = down(sc, R, L)
    # torch fp32
    s = torch.einsum("chrd,sd->chrs", qI, kI[0, 0]).relu()
    s = (s * wI[:, 0, :, :4].permute(0, 2, 1)[..., None]).sum(1).reshape(nd * R, L)
    pos = first_pos + torch.arange(nd * R)
    causal = torch.arange(L)[None, :] <= pos[:, None]
    s = s.masked_fill(~causal, float("-inf"))
    fin = torch.isfinite(s)
    inf_ok = bool((torch.isfinite(got) == fin).all())
    d = (got - s)[fin].abs()
    rel = d / s[fin].abs().clamp(min=1e-30)
    exact = float((got[fin] == s[fin]).float().mean())
    # also printed (not a check): the error over the row's max |s| (sel32_t2: the matmul is off the fp32 sums with
    # packer_l1_acc on or off; the strict bound below stays)
    rowmax = s.masked_fill(~fin, 0).abs().amax(-1, keepdim=True).expand_as(s)[fin]
    relm = float((d / rowmax.clamp(min=1e-30)).max())
    print(f"SCORES L={L} p={first_pos}: causal mask equal {inf_ok} max abs {d.max():.3e} max |err| / row max {relm:.3e} "
          f"max rel(|s|>1e-3) {rel[s[fin].abs() > 1e-3].max():.3e} exact {exact:.4f}", flush=True)
    if not inf_ok or rel[s[fin].abs() > 1e-3].max() > 1e-5:
        FAILS.append(f"scores L={L}")
    if L > TOPK:
        S.STATS = {}
        keep = down(S.select(sc), R, L) != 0
        st = dict(S.STATS)
        S.STATS = None
        top = torch.topk(s, TOPK, dim=-1).indices
        gold = torch.zeros_like(fin)
        gold.scatter_(1, top, True)
        gold &= fin
        few = fin.sum(-1) <= TOPK
        gold[few] = fin[few]
        inter = (keep & gold).sum(-1).float() / gold.sum(-1).clamp(min=1).float()
        print(f"OVERLAP sel32 vs fp32 golden L={L}: mean {inter.mean():.6f} min {inter.min():.6f} rows<1 "
              f"{int((inter < 1).sum())}/{inter.numel()} keep>2048 rows {int((keep.sum(-1) > TOPK).sum())} "
              f"STATS {st}", flush=True)
        if inter.min() < 0.999:
            FAILS.append(f"overlap L={L}")


def bench(mesh, L, R=1024):
    """Per sub-chunk: scores32 + select vs indexer_score_dsa + topk + gather + ge (both on e4m3-valued bf16 inputs)."""
    gen = torch.Generator().manual_seed(7)
    nd = mesh.shape[1]
    qI = e4m3_rows(gen, R * 4).reshape(1, R, 4, 128).permute(0, 2, 1, 3).contiguous()
    kI = e4m3_rows(gen, L).reshape(1, 1, L, 128)
    qd = rep(mesh, qI, ttnn.bfloat16)
    kd = rep(mesh, kI, ttnn.bfloat16)
    wd32 = rep(mesh, torch.randn(1, 1, R, 32, generator=gen) * 0.05, ttnn.float32)
    wd = ttnn.slice(ttnn.typecast(wd32, ttnn.bfloat16), [0, 0, 0, 0], [1, 1, R, 4])
    fp = L - nd * R  # the last sub-chunk of a chunk ending at L

    def sel32():
        sc = S.scores32(qd, kd, wd32, fp)
        k = S.select(sc)
        ttnn.deallocate(sc)
        return k

    def bf16():
        sc = ttnn.experimental.indexer_score_dsa(qd, kd, wd, chunk_start_idx=fp, seq_shard_axes=[1])
        sc = ttnn.to_layout(sc, ttnn.TILE_LAYOUT)
        finite = ttnn.gt(sc, -1e30)
        idx = ttnn.experimental.topk_large_indices(ttnn.to_layout(sc, ttnn.ROW_MAJOR_LAYOUT), k=TOPK)
        last = ttnn.slice(idx, [0, 0, 0, TOPK - 1], [1, 1, R, TOPK])
        last = ttnn.typecast(ttnn.to_layout(last, ttnn.TILE_LAYOUT), ttnn.float32)
        last = ttnn.typecast(ttnn.minimum(last, float(L - 1)), ttnn.uint32)
        tau = ttnn.gather(sc, -1, last)
        return ttnn.logical_and(finite, ttnn.ge(sc, tau))

    for name, fn in (("bf16", bf16), ("sel32", sel32)):
        fn()
        ttnn.synchronize_device(mesh)
        t = time.perf_counter()
        for _ in range(3):
            k = fn()
            ttnn.deallocate(k)
        ttnn.synchronize_device(mesh)
        print(f"TIME {name} R={R} L={L}: {(time.perf_counter() - t) / 3 * 1e3:.2f} ms", flush=True)


def main():
    mesh = CM.open_mesh()
    try:
        gen = torch.Generator().manual_seed(0)
        for L in (2080, 4128, 8192):
            check_kernel(mesh, L, gen)
        for L, p in ((1024, 0), (4096, 3000), (9216, 8192 - 1024)):
            check_scores(mesh, L, p, gen)
        for L in (8192, 32768):
            bench(mesh, L)
    finally:
        CM.close_mesh(mesh)
    print(f"FAILS {FAILS}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
