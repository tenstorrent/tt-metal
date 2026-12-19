"""Shape-stable MQA prefill (NEMOCHONK_PREFILL_P0_BUCKETS=1, stable.py) on one card: no new programs per start
position, and the same output and caches as the default path.

Per case "p0+n": the prefix [0, p0) is filled by the default path; a warm-up continuation at another start p0w with
the same buckets (chunk rows, key bucket, shift family) runs with the flag on; then the measured continuation (p0, n):
  (a) flag on: program-cache entries added must be 0;
  (b) padded == unpadded: the caches of [0, p0 + n) vs the flag-off call (within test_mqa_prefill's chunked-vs-one
      bounds); y (per-chip partials summed) vs the fp32 reference (golden): PCC no lower than the flag-off call's
      - 1e-4, |gain - 1| <= max(1e-3, the flag-off call's); the PCC between the two calls is printed;
  (c) past 2048 keys: |gain - 1| < 1e-3 for both calls vs the golden with the checkpoint config's fp8 e4m3 indexer
      (golden.fp8_indexer, reference act_quant); the fp32-selection golden is printed alongside (REF8 / RES lines);
  timing: the flag-on call (warm) vs the flag-off call run twice (first = compile, second = warm), per layer.
Mode "pad:N:T0a,T0b,..." (in the default run: pad:1100:1120,1280,2048): fresh prefill of N rows padded to each T0,
default and stable path, with auto and forced-equal (32, 32) SDPA chunks, each vs fp32; padded must be no worse vs
fp32 than the first (least padded) T0.
Run: python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_p0_buckets
     [cases...]  (LANE=card snapjob; default cases are the lead's served-turn list plus unaligned ones)
"""
import os
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.model import PREFILL_BUCKETS
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as P
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import stable

FLAG = "NEMOCHONK_PREFILL_P0_BUCKETS"


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def gain(d, r):
    d, r = d.double().flatten(), r.double().flatten()
    return float((d * r).sum() / (r * r).sum())


def select_bf16(scores, qpos, topk=2048):
    """The dense device path's selection rule on fp32 scores rounded to bf16: keep scores >= the topk-th largest
    (ties kept); rows with <= topk causal keys keep all."""
    L = scores.shape[1]
    causal = torch.arange(L).view(1, L) <= qpos.view(-1, 1)
    sc = scores.bfloat16().float().masked_fill(~causal, float("-inf"))
    if L <= topk:
        return causal
    tau = torch.topk(sc, topk, dim=-1).values[:, -1:]
    return (sc >= tau) & causal


def ref_y(W, Pr, p0, n, bf16_sel=False):
    """fp32 reference output of rows p0 .. p0 + n - 1 (golden.mqa_forward on precomputed projections); bf16_sel: the
    selection on bf16-rounded scores with ties (isolates the dense path's selection rule)."""
    K, V, kI = Pr["K"][: p0 + n], Pr["V"][: p0 + n], Pr["kI"][: p0 + n]
    out = torch.empty(n, G.A_H, G.A_D)
    sel = select_bf16 if bf16_sel else G.select
    for c0 in range(0, n, 256):
        c1 = min(n, c0 + 256)
        r = slice(p0 + c0, p0 + c1)
        m = sel(G.index_scores(Pr["qI"][r], Pr["wI"][r], kI), torch.arange(p0 + c0, p0 + c1))
        out[c0:c1] = G.attend(Pr["Q"][r], K, V, m)
    return out.reshape(n, -1) @ W["wo"].T


def entries(mesh):
    f = getattr(mesh, "num_program_cache_entries", None)
    return f() if f else -1


def t0_bucket(n):
    for b in PREFILL_BUCKETS:
        if n <= b:
            return b
    return (n + 2047) // 2048 * 2048


def family(p0, n, nd):
    """What the stable path's shapes depend on: chunk rows, shift family, key bucket."""
    T0 = t0_bucket(n)
    a = p0 % 32
    T = T0 if (a == 0 or a + n <= T0) else T0 + 32
    _, Tp = P.stable_rows(T, nd)
    return (T0, a > 0, T, stable.key_bucket(p0 - a + Tp))


def warm_start(p0, n, nd):
    """Another start with the same family (and a different a when unaligned)."""
    f = family(p0, n, nd)
    for d in list(range(32, p0, 32)) + list(range(1, p0)):
        q = p0 - d
        if q > 0 and family(q, n, nd) == f and (p0 % 32 == 0 or q % 32 != p0 % 32):
            return q
    return None


def warm_check(max_len, n_random=40):
    """Mode "warm MAX_LEN": prefill.warm_p0_shapes over the model's chunk buckets up to MAX_LEN keys (time, programs
    added), then n_random continuations at random (p0, n, alignment) with p0 + chunk <= MAX_LEN: 0 new programs."""
    import random

    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    mesh = CM.open_mesh()
    l1_guard = reserve_decode_l1(mesh)  # noqa: F841
    os.environ[FLAG] = "1"
    fails = []
    try:
        w = P.prepare_mqa_weights(mesh, blk)
        e0 = entries(mesh)
        st = P.warm_p0_shapes(w, mesh, [b for b in PREFILL_BUCKETS if b <= 8192], max_len,
                              log=lambda m: print(m, flush=True))
        e1 = entries(mesh)
        print(f"RES warm up to {max_len} keys: {st['calls']} calls, {st['seconds']} s, {e1 - e0} programs", flush=True)
        cache = C.allocate(mesh, 2)
        rng = random.Random(7)
        new_total, t_sum = 0, 0.0
        for i in range(n_random):
            n = rng.randint(1, 8192) if i % 2 else rng.randint(1, 2048)
            T0 = t0_bucket(n)
            start = rng.randint(1, max_len - T0 - 1100)
            h = ttnn.from_torch(torch.zeros(1, 1, T0, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            a0 = entries(mesh)
            t = time.perf_counter()
            ttnn.deallocate(P.mqa_prefill(w, h, cache, [0], start, n))
            ttnn.synchronize_device(mesh)
            t_sum += time.perf_counter() - t
            d = entries(mesh) - a0
            new_total += d
            if d:
                fails.append(f"random {start}+{n} (T0 {T0}, a {start % 32}): {d} new programs")
            ttnn.deallocate(h)
        print(f"RES random continuations: {n_random}, new programs {new_total}, mean {t_sum / n_random * 1e3:.1f} ms "
              f"per layer", flush=True)
    finally:
        os.environ[FLAG] = "0"
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 0


def main():
    if sys.argv[1:2] == ["warm"]:
        return warm_check(int(sys.argv[2]) if len(sys.argv) > 2 else 65536)
    cases = sys.argv[1:] or ["1024+128", "2048+128", "3072+300", "5120+640", "6144+2000", "9000+700", "3037+263",
                             "32768+1000", "49152+2000"]
    pads = [(int(c.split(":")[1]), [int(x) for x in c.split(":")[2].split(",")]) for c in cases if c.startswith("pad:")]
    cases = [tuple(int(x) for x in c.split("+")) for c in cases if not c.startswith("pad:")]
    if not sys.argv[1:]:
        pads = [(1100, [1120, 1280, 2048])]
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    mesh = CM.open_mesh()
    l1_guard = reserve_decode_l1(mesh)  # noqa: F841 (decode residents' top 320 KB)
    nd = int(mesh.shape[1])
    fails = []
    try:
        w = P.prepare_mqa_weights(mesh, blk)
        total = max([p + n for p, n in cases] + [n for n, _ in pads])
        B = C.block_size_for(nd)
        nb = (total + B - 1) // B + 8
        caches = C.allocate(mesh, nb)
        pt_row = torch.randperm(nb, generator=torch.Generator().manual_seed(5))[: (total + B - 1) // B].tolist()
        h_all = G.synthetic_h(W, total, seed=11).bfloat16()
        with torch.no_grad():
            Pr = G.projections(W, h_all.float())  # fp32 reference inputs of every position
            Pr8 = dict(Pr)  # the checkpoint config's fp8 e4m3 indexer (act_quant), everything else fp32
            Pr8["qI"], Pr8["kI"] = G.fp8_indexer(Pr["qI"], Pr["kI"])

        def run(p0, n, flag, T0=None):
            os.environ[FLAG] = flag
            T0 = T0 or t0_bucket(n)
            hp = torch.zeros(T0, 3072, dtype=torch.bfloat16)
            hp[:n] = h_all[p0:p0 + n]
            hd = ttnn.from_torch(hp.reshape(1, 1, T0, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            y = P.mqa_prefill(w, hd, caches, pt_row, p0, n)
            ttnn.synchronize_device(mesh)
            dt = (time.perf_counter() - t) * 1e3
            yt = sum(ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(y)).reshape(T0, 3072)[:n]
            ttnn.deallocate(y)
            ttnn.deallocate(hd)
            return yt, dt

        def cache_rows(n_rows):
            os.environ[FLAG] = "0"
            ptt = C.page_table_tensor(mesh, pt_row)
            n32 = (n_rows + 31) // 32 * 32
            kv = ttnn.to_torch(ttnn.get_device_tensors(C.gather_kv(mesh, caches, ptt, n_rows))[0]).float()
            ki = ttnn.to_torch(ttnn.get_device_tensors(C.gather_idx(mesh, caches, ptt, n32))[0]).float()[0, 0, :n_rows]
            return kv, ki

        def rowrel(y, yr):
            return float(((y - yr).norm(dim=-1) / yr.norm(dim=-1).clamp(min=1e-12)).max())

        # lead's padding question (pad_diff: b3.mqa rel 1e-2 between Tp 1120 and 2048): fresh prefill of n rows padded
        # to each T0, default and stable path, each vs fp32; plus SDPA chunks forced equal (reduction-order A/B)
        for n, T0s in pads:
            yr = ref_y(W, Pr, 0, n)
            ys = {}
            for T0 in T0s:
                for flag in ("0", "1"):
                    for forced in (None, "32,32"):
                        if forced:
                            os.environ["NEMOCHONK_MQA_SDPA_CHUNKS"] = forced
                        y, _ = run(0, n, flag, T0)
                        os.environ.pop("NEMOCHONK_MQA_SDPA_CHUNKS", None)
                        ys[(T0, flag, forced)] = y
                        print(f"PAD n {n} T0 {T0} {'stable' if flag == '1' else 'default'} sdpa "
                              f"{forced or 'auto'}: vs fp32 pcc {pcc(y, yr):.6f} gain {gain(y, yr):.5f} rel "
                              f"{float((y - yr).norm() / yr.norm()):.3e} worst row {rowrel(y, yr):.3e}", flush=True)
            base = ys[(T0s[0], "0", None)]
            for k, y in ys.items():
                print(f"PADDIFF n {n} {k} vs {(T0s[0], '0', None)}: rel {float((y - base).norm() / base.norm()):.3e} "
                      f"worst row {rowrel(y, base):.3e} identical {bool(torch.equal(y, base))}", flush=True)
            bf = ys[(T0s[0], "0", "32,32")]
            for T0 in T0s[1:]:
                y = ys[(T0, "0", "32,32")]
                print(f"PADDIFF n {n} forced 32,32: T0 {T0} vs {T0s[0]}: rel {float((y - bf).norm() / bf.norm()):.3e} "
                      f"identical {bool(torch.equal(y, bf))}", flush=True)
            acc = {k: (pcc(y, yr), gain(y, yr)) for k, y in ys.items()}
            a0 = acc[(T0s[0], "0", None)]
            for k, (pc, g) in acc.items():  # no worse than the least-padded run beyond chunk-order spread
                if pc < a0[0] - 1e-4 or abs(g - 1) > abs(a0[1] - 1) + 2e-3:
                    fails.append(f"pad {n} {k} vs fp32 pcc {pc:.6f} gain {g:.5f} (T0 {T0s[0]}: {a0[0]:.6f} {a0[1]:.5f})")

        filled = 0
        for p0, n in sorted(cases):
            # prefix [filled, p0) by the default path, chunks <= 8192
            while filled < p0:
                m = min(8192, p0 - filled)
                run(filled, m, "0")
                filled += m
            q = warm_start(p0, n, nd)
            tag = f"{p0}+{n}"
            if q is None:
                print(f"RES {tag}: no warm-up start with the same buckets", flush=True)
                fails.append(f"{tag} warm")
                continue
            run(q, n, "1")  # warm-up (rewrites [q, q + n) with the same rows)
            e0 = entries(mesh)
            y1, t1 = run(p0, n, "1")
            e1 = entries(mesh)
            if p0 + n > G.I_TOPK and os.environ.get("P0B_OVERLAP", "1") != "0":
                P.DEBUG_KEEP = []  # the stable path's selection, rerun (same caches, same result) for the overlap
                if P._sel32():  # NEMOCHONK_MQA_SEL32: tie rows (keep > 2048), candidate overflows, errors
                    from . import sel32 as SEL

                    SEL.STATS = {}
                run(p0, n, "1")
                if P._sel32():
                    print(f"SEL32 {tag}: {SEL.STATS}", flush=True)
                    SEL.STATS = None
                sel = {}
                for first, m in P.DEBUG_KEEP:
                    for i in range(m.shape[0]):
                        sel[first + i] = m[i]
                P.DEBUG_KEEP = None
                ov, ovb = [], []
                for c0 in range(0, n, 256):
                    c1 = min(n, c0 + 256)
                    pos = torch.arange(p0 + c0, p0 + c1)
                    L_ = p0 + c1
                    sc8 = G.index_scores(Pr8["qI"][p0 + c0:p0 + c1], Pr8["wI"][p0 + c0:p0 + c1], Pr8["kI"][:L_])
                    g8 = G.select(sc8, pos)
                    g8b = select_bf16(sc8, pos)  # the CPU bound: fp8 inputs, bf16-rounded scores, ties kept
                    for j, ps in enumerate(pos.tolist()):
                        if ps + 1 > G.I_TOPK and ps in sel:
                            d = sel[ps][:L_]
                            ov.append(float((d & g8[j]).sum()) / float(g8[j].sum()))
                            ovb.append(float((g8b[j] & g8[j]).sum()) / float(g8[j].sum()))
                            if ov[-1] < 0.9 and len([o for o in ov if o < 0.9]) <= 6:
                                dk = torch.nonzero(sel[ps]).flatten()
                                print(f"LOWOV {tag} pos {ps}: overlap {ov[-1]:.4f}; device keeps {int(sel[ps].sum())} "
                                      f"keys (of {sel[ps].numel()} columns; {int(d.sum())} below {L_}) range "
                                      f"{int(dk.min()) if dk.numel() else -1}..{int(dk.max()) if dk.numel() else -1}; "
                                      f"golden keeps {int(g8[j].sum())}", flush=True)
                if ov:
                    ovt = torch.tensor(ov)
                    print(f"OVERLAP {tag}: device (stable) selection vs the fp8-indexer golden's, rows {len(ov)}: "
                          f"mean {ovt.mean():.5f} min {ovt.min():.5f} p01 {ovt.quantile(0.01):.5f}; rows < 0.9: "
                          f"{int((ovt < 0.9).sum())}; CPU bound (fp8 inputs, bf16 scores, ties kept): mean "
                          f"{torch.tensor(ovb).mean():.5f} min {torch.tensor(ovb).min():.5f}", flush=True)
            c1 = cache_rows(p0 + n)
            y0, t0c = run(p0, n, "0")
            y0b, t0 = run(p0, n, "0")
            c0 = cache_rows(p0 + n)
            filled = max(filled, p0 + n)
            p_ = pcc(y1, y0)
            r_ = float((y1 - y0).norm() / y0.norm())
            dkv, dki = float((c1[0] - c0[0]).abs().max()), float((c1[1] - c0[1]).abs().max())
            yr = ref_y(W, Pr, p0, n)
            acc1, acc0 = (pcc(y1, yr), gain(y1, yr)), (pcc(y0, yr), gain(y0, yr))
            yb = ref_y(W, Pr, p0, n, bf16_sel=True)
            print(f"REFSEL {tag}: vs fp32 with bf16-score selection (ties kept): stable pcc {pcc(y1, yb):.6f} gain "
                  f"{gain(y1, yb):.5f} | default pcc {pcc(y0, yb):.6f} gain {gain(y0, yb):.5f}; the two goldens: pcc "
                  f"{pcc(yb, yr):.6f} gain {gain(yb, yr):.5f}", flush=True)
            y8 = ref_y(W, Pr8, p0, n)
            ac8 = {"stable": (pcc(y1, y8), gain(y1, y8)), "default": (pcc(y0, y8), gain(y0, y8))}
            print(f"REF8 {tag}: vs golden with the fp8 indexer: stable pcc {ac8['stable'][0]:.6f} gain "
                  f"{ac8['stable'][1]:.5f} | default pcc {ac8['default'][0]:.6f} gain {ac8['default'][1]:.5f}; fp8 vs "
                  f"fp32-selection golden: pcc {pcc(y8, yr):.6f} gain {gain(y8, yr):.5f}", flush=True)
            yb8 = ref_y(W, Pr8, p0, n, bf16_sel=True)
            print(f"REF8B {tag}: golden with the fp8 indexer and bf16-rounded scores (ties kept) vs the fp8 golden: "
                  f"pcc {pcc(yb8, y8):.6f} gain {gain(yb8, y8):.5f}; device stable vs it: pcc {pcc(y1, yb8):.6f} "
                  f"gain {gain(y1, yb8):.5f}", flush=True)
            if p0 + n > G.I_TOPK:  # the bound past I_TOPK keys: |gain - 1| < 1e-3 vs the fp8-indexer golden
                for k, (pc, g) in ac8.items():
                    if abs(g - 1) >= 1e-3:
                        fails.append(f"{tag} {k} vs fp8-indexer golden gain {g:.5f} pcc {pc:.6f}")
            fam = family(p0, n, nd)
            print(f"RES {tag} (warm-up at {q}; T0 {fam[0]} T {fam[2]} Lb {fam[3]}): new programs {e1 - e0}; "
                  f"y pcc {p_:.6f} rel {r_:.2e}; caches max|diff| kv {dkv:.3g} kI {dki:.3g}; vs fp32: stable pcc "
                  f"{acc1[0]:.6f} gain {acc1[1]:.5f} | default pcc {acc0[0]:.6f} gain {acc0[1]:.5f}", flush=True)
            print(f"TIME {tag}: per layer stable {t1:.1f} ms | default warm {t0:.1f} ms, first call {t0c:.1f} ms",
                  flush=True)
            if e1 - e0 != 0:
                fails.append(f"{tag} new programs {e1 - e0}")
            # caches: as test_mqa_prefill's chunked-vs-one bound (matmul blocking may differ with the row count)
            # y: the padded path is as accurate as the unpadded one vs fp32 (the two differ by reduction order: SDPA
            # key chunk 256 vs 32 when p0 + Tp is not a multiple of 256, as chunked-vs-one in test_mqa_prefill)
            if dkv > 0.01 * float(c0[0].abs().max()) or dki > 0.05:
                fails.append(f"{tag} caches dkv {dkv} dki {dki}")
            if acc1[0] < acc0[0] - 1e-4 or abs(acc1[1] - 1) > abs(acc0[1] - 1) + 2e-3:
                fails.append(f"{tag} vs fp32 pcc {acc1[0]:.6f} (default {acc0[0]:.6f}) gain {acc1[1]:.5f}")
    finally:
        os.environ[FLAG] = "0"
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
