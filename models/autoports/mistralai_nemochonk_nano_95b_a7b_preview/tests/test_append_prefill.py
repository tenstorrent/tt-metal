"""Decode append == prefill row (session reuse vs cold prefill): the indexer-cache row decode's stage appends at t
(landing mode: the stage LayerNorms the fp32 ki_raw) vs the row prefill writes for the same token
(prefill.prefill_index_keys, read-only: bf16 linear -> ttnn.layer_norm -> _idx_keys), bit for bit, B=1 and B=16.
Then both against the fp32 golden: kI = LN(h @ i_wk.T) fp32 -> bf16 -> fp8_qdq_groups(., 128, floor=1e-10) (fp8) or
bfp8 (C.IDX_DTYPE): differing elements per side.
Prefill rows at T = 8192 (the served chunk) and T = 32 (its program configs depend on M).
Env as test_mqa_decode (NEMOCHONK_MQA_FP8IDX, NEMO_MQA_EXP e.g. klnx). Run (snapjob):
python models/autoports/mistralai_nemochonk_nano_95b_a7b_preview/tests/test_append_prefill.py
"""
import os
import sys

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as PF
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.reference.model import fp8_qdq_groups

sys.path.insert(0, os.path.dirname(__file__))
import test_mqa_decode as TMD  # noqa: E402

FP8 = bool(getattr(C, "IDX_FP8", False))
CASES = [(1, [9000], "rows"), (16, [i * 523 + 11 for i in range(16)], "rows")]
TS = (8192, 32)


def golden_row(W, h):
    k = G.layernorm(h.float() @ W["i_wk"].T, W["i_kn_w"], W["i_kn_b"])
    if FP8:
        return fp8_qdq_groups(k.bfloat16().float()[None], 128, floor=1e-10)[0]
    # bfp8: the host's bfp8_b block quantization of bf16(k) (one row in a tile)
    t = torch.zeros(32, 128)
    t[0] = k.bfloat16().float()
    q = ttnn.from_torch(t.bfloat16(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(q).float()[0]


def prefill_row(mesh, w, W, seed, t, T):
    t0 = max(0, t - T + 1)
    h = TMD.r7(G.synthetic_h(W, t0 + T, seed=seed)[t0:])  # the hub's 1+6-bit rows; row t - t0 is position t
    ht = ttnn.from_torch(h.reshape(1, 1, T, -1).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                         mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    k = PF.prefill_index_keys(w, ht)
    out = ttnn.to_torch(ttnn.get_device_tensors(k)[0]).float()[0, 0, t - t0]
    ttnn.deallocate(ht)
    ttnn.deallocate(k)
    return out, h[t - t0]


def ulps(a, b):
    """max |bf16 bit distance| (sign-magnitude) between two bf16-valued fp32 tensors."""
    def key(x):
        i = x.bfloat16().view(torch.int16).int()
        return torch.where(i < 0, -(i & 0x7FFF), i)
    return int((key(a) - key(b)).abs().max())


def main():
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    mesh = CM.open_mesh()
    tot = dict(rows=0, rows_diff={T: 0 for T in TS}, el_diff={T: 0 for T in TS}, dec_gold=0, pre_gold={T: 0 for T in TS},
               t_dep=0)
    try:
        w = PF.prepare_mqa_weights(mesh, blk)
        for batch, ts, nc in CASES:
            TMD.KI_STASH = {}
            print(f"case b{batch} t={ts} ncores={nc} land", flush=True)
            TMD.run_case(mesh, W, batch, ts, ncores=nc, land=True)
            for (b, u, t), (seed, dec, hdec) in sorted(TMD.KI_STASH.items()):
                gold = golden_row(W, hdec)
                pre = {}
                for T in TS:
                    pre[T], hp = prefill_row(mesh, w, W, seed, t, T)
                    assert torch.equal(hp.bfloat16().float(), hdec.bfloat16().float()), "same h row"
                tot["rows"] += 1
                dg = int((dec != gold).sum())
                tot["dec_gold"] += dg
                line = [f"APPPF b{b} u{u} t={t}: decode vs golden {dg} el"]
                for T in TS:
                    d = int((dec != pre[T]).sum())
                    pg = int((pre[T] != gold).sum())
                    tot["rows_diff"][T] += int(d > 0)
                    tot["el_diff"][T] += d
                    tot["pre_gold"][T] += pg
                    line.append(f"| T={T}: decode vs prefill {d} el (max {ulps(dec, pre[T])} bf16 ulp), prefill vs golden "
                                f"{pg} el")
                dep = int((pre[TS[0]] != pre[TS[1]]).sum())
                tot["t_dep"] += dep
                line.append(f"| prefill T={TS[0]} vs T={TS[1]} {dep} el")
                print(" ".join(line), flush=True)
            TMD.KI_STASH = None
    finally:
        CM.close_mesh(mesh)
    print(f"SUMMARY fp8={FP8} exp={os.environ.get('NEMO_MQA_EXP', '')}: rows {tot['rows']}; decode vs golden "
          f"{tot['dec_gold']} el; " + "; ".join(
              f"T={T}: rows differing decode vs prefill {tot['rows_diff'][T]}, el {tot['el_diff'][T]}, prefill vs golden "
              f"{tot['pre_gold'][T]} el" for T in TS) + f"; prefill T-dependence {tot['t_dep']} el", flush=True)
    print("APPEND==PREFILL " + ("PASS" if all(tot["el_diff"][T] == 0 for T in TS) else "FAIL"), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
