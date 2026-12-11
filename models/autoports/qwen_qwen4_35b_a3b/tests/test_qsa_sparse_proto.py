#!/usr/bin/env python
"""Prototype: QSA prefill attention through ttnn.transformer.sparse_sdpa (DeepSeek-DSA sparse prefill op) at the QSA
shapes of one chip: 4 q heads (padded to H 32), 1 KV head, d 256. The op takes V as the leading v_dim columns of the
K row, so rows are [v | k] (512 wide) and q is [0 | q]. Indices per query: 512 selected groups x 4 tokens + the
incomplete group's tokens (cg * 4 .. pos) + 0xFFFFFFFF sentinels, TOPK 2080 (or 2176 for k_chunk 128).
Checks sampled rows vs an fp32 torch reference and times one 8192-row chunk at the end of a T context.

  python tests/test_qsa_sparse_proto.py --T 32768 131072 262144 --S 8192
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

import ttnn

sys.path.insert(0, __file__.rsplit("/models/", 1)[0])
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402

SENT = 0xFFFFFFFF
SCALE = 1.0 / 16


def make_indices(pos: torch.Tensor, topk: int, gen) -> torch.Tensor:
    """[S, topk] int64 token indices: 512 groups spread over the causal groups (sorted, unique; all of them when
    cg <= 512), x 4 tokens, then the partial group's tokens, then sentinels"""
    S = pos.numel()
    out = torch.full((S, topk), SENT, dtype=torch.int64)
    for i in range(S):
        p = int(pos[i])
        cg = (p + 1) // 4
        if cg <= 512:
            g = torch.arange(cg)
        else:
            stride = cg / 512
            g = (torch.arange(512) * stride + torch.rand(512, generator=gen) * (stride - 1)).long()
            g = torch.minimum(g, torch.tensor(cg - 1))
        t = (g[:, None] * 4 + torch.arange(4)).flatten()
        t = torch.cat([t, torch.arange(cg * 4, p + 1)])
        out[i, : t.numel()] = t
    return out


def heads_test(mesh, ck, T=32768, S=4096, topk=2080, kch=160):
    """are the 32 padded q heads independent? real q in heads 0..7, heads 8..31 zeros / random / NaN; per-head rel
    error of heads 0..7 vs fp32 (the pair split puts 8 heads there)"""
    gen = torch.Generator().manual_seed(1)
    rep = dict(mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pos = torch.arange(T - S, T)
    k = torch.randn(T, 256, generator=gen) * 0.5
    v = torch.randn(T, 256, generator=gen)
    q = torch.randn(8, S, 256, generator=gen) * 0.5
    idx = make_indices(pos, topk, gen)
    kv_d = ttnn.from_torch(torch.cat([v, k], 1).to(torch.bfloat16).reshape(1, 1, T, 512), dtype=ttnn.bfloat16,
                           layout=ttnn.ROW_MAJOR_LAYOUT, **rep)  # fmt: skip
    idx_d = ttnn.from_torch(idx.reshape(1, 1, S, topk).to(torch.uint32), dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT, **rep)  # fmt: skip
    rows = torch.linspace(0, S - 1, 16).long().tolist()
    ok, outs = True, {}
    for fill in ("zeros", "random", "nan", "zcols_only"):
        qh = torch.zeros(1, 32, S, 512)
        if fill == "random":
            qh[0, 8:] = torch.randn(24, S, 512, generator=gen) * 3
        elif fill == "nan":
            qh[0, 8:] = float("nan")
        qh[0, :8, :, 256:] = q
        if fill == "zcols_only":  # as the pair path: heads 0..7 [0 | q], heads 8..31 random in both halves
            qh[0, 8:] = torch.randn(24, S, 512, generator=gen) * 3
        q_d = ttnn.from_torch(qh.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, **rep)
        o = ttnn.transformer.sparse_sdpa(q_d, kv_d, idx_d, 256, kv_format=ttnn.SparseKVFormat.BF16, scale=SCALE,
                                         k_chunk_size=kch, compute_kernel_config=ck)  # fmt: skip
        oh = ttnn.to_torch(o, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))[0].float()  # [32, S, 256]
        outs[fill] = oh[:8].clone()
        ttnn.deallocate(o)
        ttnn.deallocate(q_d)
        err = torch.zeros(8)
        for r in rows:
            ii = idx[r]
            ii = ii[ii != SENT]
            kk, vv = k.to(torch.bfloat16).float()[ii], v.to(torch.bfloat16).float()[ii]
            qq = q[:, r].to(torch.bfloat16).float()
            ref = torch.softmax(qq @ kk.T * SCALE, -1) @ vv  # [8, 256]
            err = torch.maximum(err, (oh[:8, r] - ref).norm(dim=-1) / ref.norm(dim=-1))
        bad = bool((err > 0.05).any()) or bool(torch.isnan(oh[:8]).any())
        ok &= not bad
        print(f"HEADS fill {fill} S {S}: per-head max rel err heads 0..7 {[round(float(e), 4) for e in err]}"
              f"{'  BAD' if bad else ''}", flush=True)  # fmt: skip
    for f in ("random", "nan", "zcols_only"):
        print(f"HEADS heads 0..7 bitwise equal zeros vs {f}: {torch.equal(outs['zeros'], outs[f])}", flush=True)
    ttnn.deallocate(kv_d)
    ttnn.deallocate(idx_d)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, nargs="+", default=[32768, 131072, 262144])
    ap.add_argument("--S", type=int, default=8192)
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--cfg", nargs="+", default=["2080:160", "2176:128", "2080:416"], help="topk:k_chunk")
    ap.add_argument("--approx", type=int, default=0)
    ap.add_argument("--check-rows", type=int, default=48)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--heads-test", action="store_true", help="only the padded-heads independence test")
    a = ap.parse_args()
    mesh = open_mesh()
    if a.heads_test:
        ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                    math_approx_mode=False, fp32_dest_acc_en=True,
                                                    packer_l1_acc=False)  # fmt: skip
        ok = heads_test(mesh, ck, S=4096) & heads_test(mesh, ck, S=8192)
        print("PASS" if ok else "FAIL")
        close_mesh(mesh)
        return
    res = []
    gen = torch.Generator().manual_seed(0)
    ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                math_approx_mode=bool(a.approx), fp32_dest_acc_en=True,
                                                packer_l1_acc=False)  # fmt: skip
    rep = dict(mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    try:
        for T in a.T:
            S = a.S
            pos = torch.arange(T - S, T)
            k = torch.randn(T, 256, generator=gen) * 0.5
            v = torch.randn(T, 256, generator=gen)
            q = torch.randn(4, S, 256, generator=gen) * 0.5
            kvh = torch.cat([v, k], 1).to(torch.bfloat16)  # [T, 512] rows [v | k]
            qh = torch.zeros(1, a.H, S, 512, dtype=torch.bfloat16)
            qh[0, :4, :, 256:] = q.to(torch.bfloat16)
            kv_d = ttnn.from_torch(kvh.reshape(1, 1, T, 512), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, **rep)
            q_d = ttnn.from_torch(qh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, **rep)
            for cfg in a.cfg:
                topk, kch = map(int, cfg.split(":"))
                t0 = time.time()
                idx = make_indices(pos, topk, gen)
                th = time.time() - t0
                idx_t = idx.reshape(1, 1, S, topk).to(torch.uint32)
                idx_d = ttnn.from_torch(idx_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, **rep)

                def run():
                    return ttnn.transformer.sparse_sdpa(q_d, kv_d, idx_d, 256, kv_format=ttnn.SparseKVFormat.BF16,
                                                        scale=SCALE, k_chunk_size=kch,
                                                        compute_kernel_config=ck)  # fmt: skip

                o = run()
                ttnn.synchronize_device(mesh)
                ts = []
                for _ in range(a.reps):
                    ttnn.deallocate(o)
                    t0 = time.time()
                    o = run()
                    ttnn.synchronize_device(mesh)
                    ts.append(time.time() - t0)
                oh = ttnn.to_torch(o, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))[0].float()  # [H, S, 256]
                ttnn.deallocate(o)
                ttnn.deallocate(idx_d)
                rows = torch.linspace(0, S - 1, a.check_rows).long()
                errs = []
                for r in rows.tolist():
                    ii = idx[r]
                    ii = ii[ii != SENT]
                    kk, vv = k.to(torch.bfloat16).float()[ii], v.to(torch.bfloat16).float()[ii]
                    qq = q[:, r].to(torch.bfloat16).float()  # [4, 256]
                    att = torch.softmax(qq @ kk.T * SCALE, -1)
                    ref = att @ vv  # [4, 256]
                    errs.append(float((oh[:4, r] - ref).norm() / ref.norm()))
                pad_ok = float(oh[4:].abs().max()) if a.H > 4 else 0.0
                r = dict(T=T, S=S, H=a.H, topk=topk, k_chunk=kch, approx=a.approx, ms=[round(1e3 * t, 2) for t in ts],
                         rel_err_max=max(errs), rel_err_mean=sum(errs) / len(errs), pad_heads_absmax=pad_ok,
                         host_idx_s=round(th, 1))  # fmt: skip
                print("SPARSE_PROTO " + json.dumps(r), flush=True)
                res.append(r)
            ttnn.deallocate(kv_d)
            ttnn.deallocate(q_d)
    finally:
        close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
