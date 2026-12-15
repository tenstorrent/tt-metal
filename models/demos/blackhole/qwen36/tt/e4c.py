# E4m (qwen38-gptq study): precision switches for the qwen36 demo at tt-metal main 3bcff5abb29. PRIVATE CHECKOUT
# ONLY, never committed. Port of the E4c switches (f9377427) reduced to the two that E4m measures.
#
# Every switch defaults to the stock demo: with no E4C_* variable set, every patched call site passes exactly the
# arguments it passed before (same compute configs, dtypes, memory configs, program configs, kernels).
#
# Load-time switch (read once, when the weights are built):
#   E4C_WEIGHTS=bf16      every linear weight and the LM head in BF16 (stock: bfp8_b / bfp4_b); the decode-only
#                         MLP w1/w3 copies are not loaded (prefill uses the packed w_gate_up).
# Run-time switch (read through CFG at every call; device_eval.py sets it with CFG.set(matmul=...)):
#   E4C_MATMUL=1          HiFi4 + fp32 dest + packer L1 acc for every prefill matmul (fused all-gather matmuls: GDN
#                         qkvzab in-proj, attention qkv+gate, MLP gate/up (fused SwiGLU), the column-parallel GDN
#                         out-proj; down_proj and o_proj take the fused matmul + reduce-scatter path with fp32
#                         partials and an fp32 reduce-scatter; LM head with fp32 logits and an fp32 logits all-gather.
# The E4c sdpa / norm / gated_norm / gdn_gates switches are NOT ported (E4c showed each < 5% of the floor).
import os

import ttnn


def _on(name):
    return os.environ.get(name, "0") == "1"


class _Cfg:
    RUNTIME = ("matmul",)

    def __init__(self):
        self.weights_bf16 = os.environ.get("E4C_WEIGHTS", "stock") == "bf16"
        self.matmul = _on("E4C_MATMUL")
        for n in ("E4C_SDPA", "E4C_NORM", "E4C_GATED_NORM", "E4C_GDN_GATES", "E4C_LOAD_AUX"):
            assert not _on(n), f"{n} is not ported to the E4m checkout"

    def set(self, **kw):
        for k, v in kw.items():
            assert k in self.RUNTIME, f"E4m: switch {k} not ported"
            setattr(self, k, v)

    def describe(self):
        return {k: getattr(self, k) for k in ("weights_bf16",) + self.RUNTIME}


CFG = _Cfg()

HIFI4_FP32 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
)


def mm(stock_cfg):
    """Matmul compute config: the stock one unless E4C_MATMUL."""
    return HIFI4_FP32 if CFG.matmul else stock_cfg


def wdtype(stock_dtype):
    """Linear-weight dtype: the stock one unless E4C_WEIGHTS=bf16."""
    return ttnn.bfloat16 if CFG.weights_bf16 else stock_dtype
