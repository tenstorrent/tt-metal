"""prefill_index_keys (the cached indexer-key rows) vs the fp32 reference, NEMOCHONK_MQA_KI32 off (bf16 projection into
the layer_norm, served) vs on (fp32 projection): reference = fp8_qdq_groups(bf16(LN(h @ i_wk.T) in fp32)) under
FP8IDX (golden.fp8_indexer), bf16(LN) for the bf16 part. Counts elements / rows that differ, max rel error, and
whether a row's bits depend on the call's T (T = 32 vs 8192: the M-dependent program configs). For the decode
agent's decode-vs-prefill kI bit-identity (session reuse): the side closer to the reference is the common target.
Run (snapjob, NEMOCHONK_MQA_FP8IDX=1): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_ki32
"""
import os
import sys

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as P


def main():
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    T = 8192
    h = G.synthetic_h(W, T, seed=11).bfloat16()
    with torch.no_grad():
        ln = G.layernorm(h.float() @ W["i_wk"].T, W["i_kn_w"], W["i_kn_b"])
        ref = G.fp8_indexer(torch.zeros(1, 1, 128), ln)[1] if C.IDX_FP8 else ln.bfloat16().float()
    mesh = CM.open_mesh()
    fails = []
    try:
        w = P.prepare_mqa_weights(mesh, blk)
        hd = ttnn.from_torch(h.reshape(1, 1, T, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        h32 = ttnn.slice(hd, [0, 0, 0, 0], [1, 1, 32, 3072])
        out = {}
        for mode in ("0", "1"):
            os.environ["NEMOCHONK_MQA_KI32"] = mode
            k = P.prefill_index_keys(w, hd)
            kt = ttnn.to_torch(ttnn.get_device_tensors(k)[0]).float().reshape(T, 128)
            k32 = ttnn.to_torch(ttnn.get_device_tensors(P.prefill_index_keys(w, h32))[0]).float().reshape(32, 128)
            out[mode] = kt
            d = kt != ref
            rel = ((kt - ref).abs() / ref.abs().clamp(min=1e-6)).max()
            tdep = int((k32 != kt[:32]).sum())
            print(f"KI ki32={mode} fp8={int(C.IDX_FP8)} dtype {C.IDX_DTYPE}: vs reference elements differ "
                  f"{int(d.sum())}/{d.numel()} rows differ {int(d.any(-1).sum())}/{T} max rel {rel:.3e}; "
                  f"T=32 vs T=8192 rows 0..31 differing elements {tdep}", flush=True)
            if tdep:
                fails.append(f"ki32={mode} rows depend on T")
        n0, n1 = int((out["0"] != ref).sum()), int((out["1"] != ref).sum())
        print(f"KI summary: off {n0} on {n1} differing elements vs reference -> closer: "
              f"{'ki32 on' if n1 < n0 else 'ki32 off' if n0 < n1 else 'equal'}", flush=True)
    finally:
        os.environ.pop("NEMOCHONK_MQA_KI32", None)
        CM.close_mesh(mesh)
    print(f"FAILS {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
