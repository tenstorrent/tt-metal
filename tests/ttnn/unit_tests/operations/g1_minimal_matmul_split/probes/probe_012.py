# Refinement 5: split_cost terms of the fold vs the rectangle split on the guard cases (host-only).
import torch, ttnn
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

dev = ttnn.open_device(device_id=0)
cases = {
    "qkv_none_hifi2": ((1, 2304, 6144), (6144, 9216), 3, ttnn.bfloat16, ttnn.MathFidelity.HiFi2, "none", False),
    "qkv_swiglu_hifi2": ((1, 2304, 6144), (6144, 9216), 3, ttnn.bfloat16, ttnn.MathFidelity.HiFi2, "swiglu", False),
    "qkv_bias_hifi2": ((1, 2304, 6144), (6144, 9216), 3, ttnn.bfloat16, ttnn.MathFidelity.HiFi2, "none", True),
    "qkv_hifi4": ((1, 2304, 6144), (6144, 9216), 3, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, "none", False),
    "mid512_fp32a_hifi4": ((1, 512, 5120), (5120, 3072), 3, ttnn.float32, ttnn.MathFidelity.HiFi4, "none", False),
    "mid512_swiglu_hifi4": ((1, 512, 5120), (5120, 3072), 3, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, "swiglu", False),
    "dit384_swiglu_hifi4": ((1, 384, 1536), (1536, 3072), 3, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, "swiglu", False),
    "vae_hifi4": ((1, 1, 16384, 512), (512, 768), 3, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, "none", True),
    "proj512_swiglu_hifi4": ((1, 512, 1024), (1024, 1536), 3, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, "swiglu", False),
}
try:
    for name, (sa, sb, ch, dt, fid, epi, bias) in cases.items():
        a = ttnn.from_torch(torch.zeros(sa), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(torch.zeros(sb), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        row = (
            ttnn.from_torch(torch.zeros(1, sb[-1]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            if bias
            else None
        )
        n_out = sb[-1] // (2 if epi == "swiglu" else 1)
        outs = [
            ttnn.from_torch(torch.zeros(list(sa[:-1]) + [n_out // ch]), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
            for _ in range(ch)
        ]
        out = []
        for f in (False, True):
            pd.FOLD_SPLIT = f
            g, gr, blk, _ = pd.plan(a, b, outs, True, dev, epilogue=epi, row=row, math_fidelity=fid)
            t = pd.split_cost_terms(g, gr, blk)
            out.append(
                f"{gr.placement}{gr.grid_m}x{gr.grid_n} {gr.core_m_tiles}x{gr.core_n_tiles} blk{blk.block_m_tiles}x{blk.block_n_tiles}k{blk.block_k_tiles} terms(k)={[round(x/1000) for x in t]} walk/oth={t[0]/max(t[1:]):.2f}"
            )
        print("T", name, " | ".join(out))
finally:
    pd.FOLD_SPLIT = True
    ttnn.close_device(dev)
