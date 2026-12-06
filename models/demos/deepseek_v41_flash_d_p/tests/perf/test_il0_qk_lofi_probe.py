# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IL.0 probe (op level, accuracy first, then time): the plain indexer's ring score (ttnn.bringup.ds41.ring_indexer_score,
the dynamic glued call's form: lane_ranges, keys_gathered, q chunk 128 at 256 rows a chip) at INDEXER_QK_FIDELITY
hifi2 (ATTN_FIDELITY, the path before) vs lofi, on the held model's TtIndexer (its dtypes, grid, ring and compute
settings; no layer runs; BATCH_LAYERS executed: 0 loads on the resident runner).

Per history position (IL0_POS, default 131072,1024000), one 8192-row segment (the single layout):
1. Key order: the keys_gathered buffer is in the cache's block-cyclic layout, so the logical key a score column reads
   is decoded on the device first: keys k[p, d] = bit d of p (d < 24), q one-hot heads (head h on dim 8c + h), gates
   2^h; three exact calls (HiFi2: 0 / 1 operands) give the 24 bits of the buffer row behind every visible column.
2. Accuracy: random q (fp32 -> bfloat4_b on upload, as INDEX_Q_FORMAT), keys (fp32 -> bfloat8_b, INDEX_K_FORMAT) and
   gates (bf16); IL0_ROWS rows of the chip that sees the most keys; per row the top-512 set (order free) of
   - native: the CPU score at fp32 (no rounding of q / keys: the full-precision reference, rule 14);
   - official: the reference's own arithmetic (q and keys fp4 e2m1 per 32 with a pow2 scale, bf16, the score bf16:
     reference/ds41_ref.py _indexer, the official path): its miss vs native is the noise floor;
   - devfmt: the CPU at the device's formats (q bfp4, keys bfp8, fp32 math): the diagnosis (rule 14, never gates);
   - hifi2 / lofi: the device.
   Limit (as testing/e2e_limits: selection): overlap >= 1 - calib x max(official's miss, one key of 512).
   Also the score rel L2 vs devfmt (hifi2 should be ~bf16 output rounding; lofi the truncation).
3. Time: IL0_N rounds, both configs a round (order alternating), sync before and after each call: the call's host
   wall, median (the op is device-bound at these sizes).

    <the gate's walls env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_il0_qk_lofi_probe.py   (through resident submit)
"""

from __future__ import annotations

import json
import os
import statistics
import time

import pytest
import torch

from models.demos.common.bringup.core import defaults, metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("IL0_POS", "IL0_N", "IL0_OUT", "IL0_ROWS")
RANGE_STRIDE = 41  # ring_indexer_score lane_ranges: words a device
TOPK = 512
NBITS = 24


def _words(R: int, n: int, rows: list, starts: list, lens: list, qc: int) -> list:
    """lane_ranges words (tt/packed_glued._ranges: one buffer, keys gathered), chip-aligned segments
    (as tests/perf/test_iq1_qchunk_probe._words)."""
    out = []
    off = 0
    chips = [[] for _ in range(n)]
    for j, k in enumerate(rows):
        for q in range(off // R, (off + k - 1) // R + 1):
            b = min(off + k, (q + 1) * R) - q * R
            chips[q].append((0, b, starts[j] + q * R - off, lens[j]))
        off = -(-(off + k) // R) * R
    for q in range(n):
        w, last = [], 0
        for a, b, p, kv in chips[q]:
            bb = min(R, -(-b // qc) * qc)
            w.append((a, bb, 0, p, kv))
            last = bb
        if last < R:
            w.append((last, R, 0, 0, 32))
        flat = [len(w)]
        for r in w:
            flat += [int(v) for v in r]
        out += flat + [0] * (RANGE_STRIDE - len(flat))
    return out


def _topk_sets(score: torch.Tensor, k: int) -> torch.Tensor:
    return score.topk(k, dim=-1).indices.sort(dim=-1).values


def _overlap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """per-row |A n B| / k of two [rows, k] index sets."""
    return torch.tensor([len(set(x.tolist()) & set(y.tolist())) / a.shape[1] for x, y in zip(a, b)])


def _cpu_score(q: torch.Tensor, keys: torch.Tensor, w: torch.Tensor, bf16: bool = False) -> torch.Tensor:
    """q [nh, rows, hd], keys [kv, hd], w [rows, nh] -> [rows, kv] = sum_h relu(q_h . k) w_h (fp32; ``bf16``: the
    products, the gate multiply and the sum held bf16 per step as the official bf16 einsum, approximately)."""
    out = torch.empty(q.shape[1], keys.shape[0])
    for k0 in range(0, keys.shape[0], 32768):
        kb = keys[k0 : k0 + 32768]
        s = torch.einsum("hrd,kd->hrk", q, kb).relu_()
        if bf16:
            s = s.bfloat16().float()
        s = (s * w.t().unsqueeze(-1)).sum(0)
        out[:, k0 : k0 + kb.shape[0]] = s.bfloat16().float() if bf16 else s
    return out


@mesh_parametrize(timeout_s=3600)
def test_il0_qk_lofi_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import bfp_round
    from models.demos.deepseek_v41_flash_d_p.reference.kernels import fp4_quant_dequant
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import TtIndexer, score_config, use_block_select

    calib = float(defaults.get("e2e.calib"))
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    mesh = model.mesh
    sp, tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
    n = sp * tp
    ix = next(
        (b.indexer for i in model.layers if type(getattr(b := model.blocks[i], "indexer", None)) is TtIndexer), None
    )
    assert ix is not None, "no plain indexer layer held"
    R, nh, hd, ratio = ix.sq, ix.nh, ix.hd, ix.ratio
    assert R == 256 and R * n == model.chunk, (R, n, model.chunk)
    stripe = model.chunk // ratio
    T = max(ix._kbuf) if ix._kbuf else -(-(1044480 // ratio) // stripe) * stripe
    q_dtype = ttnn.bfloat4_b if ix.q_bfp4 else ttnn.bfloat16
    poss = [int(x) for x in os.environ.get("IL0_POS", "131072,1024000").split(",") if x.strip()]
    nrounds = int(os.environ.get("IL0_N", "6"))
    nrows = int(os.environ.get("IL0_ROWS", "16"))
    ckc = {"hifi2": ix._score_ckc_hifi, "lofi": ix._score_ckc_lofi}
    qc = 128
    cfg = score_config(ix.score_cfg_for(qc), gathered=True)

    def up(t, dtype, dims):
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=dims),
        )

    def rep(t, dtype):
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    k_local = up(torch.zeros(sp, 1, T // sp, hd), ix.k_dtype, (0, None))
    res, fails = [], []
    torch.manual_seed(20261206)
    for pos in poss:
        start = min(pos, T * ratio - model.chunk) // 32 * 32
        kv = min(T, -(-((start + ix.chunk) // ratio) // 32) * 32)
        words = _words(R, n, [n * R], [start], [kv], qc)
        bsel = use_block_select(ix, kv, T, packed=True)
        ep = ix.bsel_epilogue(T) if bsel else {}
        common = dict(
            cluster_axis=SP_AXIS,
            topology=ix.topology,
            num_links=ix.num_links,
            chunk_start_idx=0,
            key_compression_ratio=ratio,
            kv_len=kv,
            seq_subshard_axis=TP_AXIS if tp > 1 else None,
            block_cyclic_sp_axis=SP_AXIS,
            block_cyclic_chunk_local=ix.key_rows,
            natural_query_blocks=True,
            natural_query_rows=0 if ix.key_rows == ix.w_rows else ix.w_rows,
            k_extra=[],
            k_local_extra=[],
            keys_gathered=True,
            lane_ranges=words,
            program_config=cfg,
            **ep,
        )

        def call(qd, kg, wd, fid):
            return ttnn.bringup.ds41.ring_indexer_score(
                qd,
                kg,
                wd,
                k_local,
                ix.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
                compute_kernel_config=ckc[fid],
                **common,
            )

        def chip_out(out, dev):
            t = ttnn.to_torch(ttnn.get_device_tensors(out)[dev]).reshape(R, -1)[:, :kv].float()
            ttnn.deallocate(out)
            return t

        # 1. the key order: buffer row behind each visible column of the chip that sees the most keys (the last)
        dev = n - 1
        codes = torch.arange(T)
        kbits = torch.zeros(1, 1, T, hd)
        for d in range(NBITS):
            kbits[0, 0, :, d] = ((codes >> d) & 1).float()
        kg = rep(kbits, ix.k_dtype)
        wenc = torch.zeros(sp, tp, R, nh)
        wenc[..., :8] = torch.tensor([2.0**h for h in range(8)])
        wd = up(wenc, ttnn.bfloat16, (0, 1))
        perm = torch.zeros(R, kv, dtype=torch.int64)
        vis = None
        for c in range(NBITS // 8):
            qenc = torch.zeros(sp, tp * nh, R, hd)
            for h in range(8):
                qenc[:, [t * nh + h for t in range(tp)], :, 8 * c + h] = 1.0
            qd = up(qenc, q_dtype, (0, 1))
            o = chip_out(call(qd, kg, wd, "hifi2"), dev)
            ttnn.deallocate(qd)
            fin = torch.isfinite(o)
            vis = fin if vis is None else vis
            assert torch.equal(vis, fin), "visible columns differ between the decode calls"
            v = torch.where(fin, o, torch.zeros_like(o))
            assert torch.equal(v, v.round()) and v.max() <= 255, "decode call not exact"
            perm += v.long() << (8 * c)
        ttnn.deallocate(kg)
        ttnn.deallocate(wd)
        nvis = vis.sum(-1)
        rows = torch.linspace(0, R - 1, nrows).round().long().tolist()
        for r in rows:
            pr = perm[r, : nvis[r]]
            assert vis[r, : nvis[r]].all() and nvis[r] >= TOPK, (r, int(nvis[r]))
            assert pr.unique().numel() == pr.numel() and int(pr.max()) < T, f"row {r}: key order not a permutation"
        print(f"IL0 pos {pos}: kv {kv} visible {int(nvis.min())}..{int(nvis.max())} bsel {bsel}", flush=True)

        # 2. accuracy
        q32 = torch.randn(sp, tp * nh, R, hd)
        k32 = torch.randn(T, hd)
        w16 = (torch.randn(sp, tp, R, nh) / 64).bfloat16().float()
        qd = up(q32, q_dtype, (0, 1))
        kg = rep(k32.reshape(1, 1, T, hd), ix.k_dtype)
        wd = up(w16, ttnn.bfloat16, (0, 1))
        dout = {f: chip_out(call(qd, kg, wd, f), dev) for f in ("hifi2", "lofi")}
        again = chip_out(call(qd, kg, wd, "lofi"), dev)
        determ = bool(torch.equal(again.bfloat16().view(torch.int16), dout["lofi"].bfloat16().view(torch.int16)))
        r_sp, r_tp = divmod(dev, tp)
        qc_ = q32[r_sp, r_tp * nh : (r_tp + 1) * nh]  # [nh, R, hd]
        wc = w16[r_sp, r_tp]  # [R, nh]
        q_dev = bfp_round(qc_, 3) if q_dtype == ttnn.bfloat4_b else qc_.bfloat16().float()
        k_dev = bfp_round(k32, 7) if ix.k_dtype == ttnn.bfloat8_b else k32
        q_off = fp4_quant_dequant(qc_.bfloat16().float(), 32).bfloat16().float()
        k_off = fp4_quant_dequant(k32.bfloat16().float(), 32).bfloat16().float()
        ov = {m: [] for m in ("hifi2", "lofi", "official", "devfmt", "lofi_vs_hifi2")}
        rel = {"hifi2": [], "lofi": []}
        for r in rows:
            m = int(nvis[r])
            pr = perm[r, :m]
            qr, wr = qc_[:, r : r + 1], wc[r : r + 1]
            nat = _cpu_score(qr, k32[pr], wr)
            dfm = _cpu_score(q_dev[:, r : r + 1], k_dev[pr], wr)
            off = _cpu_score(q_off[:, r : r + 1], k_off[pr], wr, bf16=True)
            sets = {"native": _topk_sets(nat, TOPK), "devfmt": _topk_sets(dfm, TOPK), "official": _topk_sets(off, TOPK)}
            for f in ("hifi2", "lofi"):
                got = dout[f][r : r + 1, :m]
                sets[f] = _topk_sets(got, TOPK)
                rel[f].append(float((got - dfm).norm() / dfm.norm()))
            for k_ in ("hifi2", "lofi", "official", "devfmt"):
                ov[k_].append(float(_overlap(sets[k_], sets["native"])[0]))
            ov["lofi_vs_hifi2"].append(float(_overlap(sets["lofi"], sets["hifi2"])[0]))
        floor_miss = max(1.0 - statistics.mean(ov["official"]), 1.0 / TOPK)
        lim = 1.0 - calib * floor_miss
        row = {
            "pos": pos,
            "kv": kv,
            "rows": len(rows),
            "bsel": bool(bsel),
            "determinism_lofi": determ,
            "limit": round(lim, 4),
            "limit_source": f"1 - calib {calib} x official miss {floor_miss:.4f} (mean over rows)",
        }
        for k_, v in ov.items():
            row[f"ov_{k_}_mean"] = round(statistics.mean(v), 4)
            row[f"ov_{k_}_min"] = round(min(v), 4)
        for k_, v in rel.items():
            row[f"rel_{k_}_vs_devfmt"] = round(statistics.mean(v), 5)
        ok = row["ov_lofi_mean"] >= lim and determ
        print(f"IL0 acc {row} -> {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            fails.append(f"p{pos}: lofi overlap {row['ov_lofi_mean']} < limit {lim:.4f} or not deterministic")
        for k_ in ("hifi2", "lofi", "official"):
            metrics.record(f"il0_ov_{k_}_p{pos}", row[f"ov_{k_}_mean"])
        metrics.record(f"il0_ov_limit_p{pos}", lim)

        # 3. time (both configs warm)
        walls = {"hifi2": [], "lofi": []}
        for f in ("hifi2", "lofi", "hifi2", "lofi"):
            ttnn.deallocate(call(qd, kg, wd, f))
        ttnn.synchronize_device(mesh)
        for i in range(nrounds):
            for f in ("hifi2", "lofi") if i % 2 == 0 else ("lofi", "hifi2"):
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                out = call(qd, kg, wd, f)
                ttnn.synchronize_device(mesh)
                walls[f].append((time.perf_counter() - t0) * 1e3)
                ttnn.deallocate(out)
        row["off_ms"] = round(statistics.median(walls["hifi2"]), 4)
        row["on_ms"] = round(statistics.median(walls["lofi"]), 4)
        print(f"IL0 time p{pos}: hifi2 {row['off_ms']} ms lofi {row['on_ms']} ms (median of {nrounds})", flush=True)
        metrics.record(f"il0_off_ms_p{pos}", row["off_ms"])
        metrics.record(f"il0_on_ms_p{pos}", row["on_ms"])
        res.append(row)
        for t in (qd, kg, wd):
            ttnn.deallocate(t)
    ttnn.deallocate(k_local)
    out = os.environ.get("IL0_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/il0/op_probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    assert not fails, fails
