"""CPU: what does bfp8 weight quantization alone cost? fp32 reference with matmul weights rounded to emulated
bfloat8_b (blocks of 16 along the output dim share an exponent, 7-bit mantissa, round to nearest), vs fp32 logits.
Usage: python tests/ref_quant.py selfref_2000 [bfp8|bf16act]"""
import os
import sys
import time

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
from accuracy import compare_logits, format_report  # noqa: E402
from ref_model import RefModel  # noqa: E402

OUT = "/home/ttuser/bringup-gemma4-12b-p300/logs/prefill"


def bfp8(w_out_in):
    """w [out, in] (nn.Linear layout) -> emulated bfp8_b of the [in, out] device matrix (blocks along out)."""
    wt = w_out_in.t().contiguous()  # [in, out]
    K, N = wt.shape
    b = wt.reshape(K, N // 16, 16)
    mx = b.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    e = torch.floor(torch.log2(mx))
    step = torch.pow(2.0, e - 6)  # 7 magnitude bits: max |m| = 127 -> covers [0, 2^(e+1))
    q = torch.clamp(torch.round(b / step), -127, 127) * step
    return q.reshape(K, N).t().contiguous()


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("NT", "6")))
    name = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "bfp8"
    if mode == "bf16":  # HF-bf16-like: matmul inputs and outputs rounded to bf16, weights bf16 (exact)
        import ref_model as RM

        _lin = torch.nn.functional.linear
        bf = lambda t: t.to(torch.bfloat16).float()
        RM.F = type(
            "F",
            (),
            {"linear": staticmethod(lambda x, w: bf(_lin(bf(x), w))), "gelu": staticmethod(torch.nn.functional.gelu)},
        )
    sel = {
        "bfp8": lambda k: k.endswith("proj.weight"),
        "bf16": lambda k: False,
        "mlp8": lambda k: k.startswith("mlp.") and k.endswith("proj.weight"),
        "attn8": lambda k: k.startswith("self_attn.") and k.endswith("proj.weight"),
        "down8": lambda k: k == "mlp.down_proj.weight",
        "gu8": lambda k: k in ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
        "qkv8": lambda k: k in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
        "o8": lambda k: k == "self_attn.o_proj.weight",
    }[mode]
    with safe_open(f"{OUT}/{name}.safetensors", "pt") as f:
        ids = f.get_tensor("ids")
        ref_logits = f.get_tensor("logits")
    n = len(ids)
    t0 = time.time()
    with torch.no_grad():
        m = RefModel(layers=[])
        h = m.embed(ids)
        cache = m.new_cache()
        for g in range(0, 48, 8):
            m2 = RefModel(layers=list(range(g, g + 8)))
            for i in range(g, g + 8):
                for k, v in m2.layers[i].items():
                    if sel(k):
                        m2.layers[i][k] = bfp8(v)
                h = m2.layer(i, h, cache, 0)
                cache["K"][i] = cache["V"][i] = None
            del m2
            print("layers", g + 8, time.time() - t0, flush=True)
        lg = torch.cat([m.head(h[j : j + 256]) for j in range(0, n, 256)])
    rep = compare_logits(lg, ref_logits)
    print(f"== {mode}: fp32 model with emulated bfp8 weights (selected) vs fp32\n" + format_report(rep), flush=True)
