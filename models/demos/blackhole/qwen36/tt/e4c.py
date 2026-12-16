# E4m/E4x (qwen38-gptq study): precision switches for the qwen36 demo. The study ran them on tt-metal main 3bcff5abb29
# (commit c2ae8c62978, branch nmaurice/qwen38-accurate-device-study); this copy is that patch carried onto a newer main
# and is not re-measured on device. E4m ported E4c's matmul switch (f9377427); E4x adds the prefill element-wise /
# norm / attention switches below.
# sdpa and qk_norm act only in TPAttention.forward_prefill (not the paged / chunked prefill) and gdn_gates only in
# TPGatedDeltaNet.forward_prefill; the other switches act wherever their shared helpers run.
#
# Every switch defaults to the stock demo: with no E4C_* variable set (and every run-time switch False), every patched
# call site passes exactly the arguments it passed before (same compute configs, dtypes, memory configs, program
# configs, kernels). E4C_LOAD_AUX only adds fp32 side tensors (never read by a stock call site).
#
# Load-time switches (read once, when the weights are built):
#   E4C_WEIGHTS=bf16      every linear weight and the LM head in BF16 (stock: bfp8_b / bfp4_b); the decode-only
#                         MLP w1/w3 copies are not loaded (prefill uses the packed w_gate_up).
#   E4C_LOAD_AUX=1        also build the fp32 side tensors that norm / qk_norm / gdn_gates read: the distributed
#                         RMSNorm gammas (1+w), the Q/K-norm gammas (1+w), -exp(A_log) and dt_bias, all computed on
#                         the host in fp32 and never rounded to bf16 (as HF computes them). Not cached on disk.
# Run-time switches (read through CFG at every call; device_eval.py sets them with CFG.set(...)):
#   matmul      HiFi4 + fp32 dest + packer L1 acc for every prefill matmul (fused all-gather matmuls: GDN qkvzab
#               in-proj, attention qkv+gate, MLP gate/up (fused SwiGLU), the column-parallel GDN out-proj; down_proj
#               and o_proj take the fused matmul + reduce-scatter path with fp32 partials and an fp32 reduce-scatter;
#               LM head with fp32 logits and an fp32 logits all-gather. (E4m)
#   norm        distributed RMSNorms (attention_norm, ff_norm, final norm; common RMSNorm._distributed_rmsnorm):
#               HiFi4 / fp32 dest / exact math, fp32 sum(x^2) statistics and an fp32 stats all-gather, fp32 gamma
#               (1+w). (E4c's norm switch, distributed part)
#   qk_norm     attention Q/K RMSNorm: fp32 input (lossless typecast), HiFi4 / fp32 dest / exact rms_norm, x fp32
#               (1+w), one bf16 rounding at the end (HF Qwen3_5RMSNorm). (E4c's norm switch, Q/K part)
#   sdpa        causal SDPA prefill (forward_prefill) with HiFi4 / fp32 dest / math_approx_mode=False. On main this
#               selects the standard (non-streaming) kernel, whose softmax exp follows the program config's
#               exp_approx_mode (the demo passes False -> accurate exp; the streaming kernel the stock config takes
#               hard-codes the approximate exp), with fp32 QK^T and fp32 row sums. The O accumulator, the running max
#               and exp(max diff) stay BF16 (host C++, sdpa_program_factory.cpp im_df/stats_df). No kernel edit.
#   gated_norm  DeltaNet gated RMSNorm: HiFi4 / fp32 dest / exact rms_norm, and silu(z) in fp32 with the gate
#               multiply in fp32 (HF: silu(gate.float()) * normed), one bf16 rounding (typecast, RNE).
#   gdn_gates   g = -exp(A_log) * softplus(a + dt_bias) in fp32 from fp32 a (lossless cast), fp32 dt_bias and fp32
#               -exp(A_log), as HF (A_log.float().exp(), a.float() + dt_bias); g goes to the delta op in fp32.
#   resid       the two residual adds per layer in fp32 (operands cast losslessly; fp32 + fp32 -> SFPU add) and one
#               bf16 rounding by typecast (RNE; stock: FPU add, fp32 operands truncated to TF32, result rounded ties
#               away from zero). The residual stream stays BF16 (as HF).
#   rope        partial RoPE prefill on an fp32 copy of the rotary slice (fp32 intermediates instead of three BF16
#               roundings, HiFi4 / fp32 dest), cos/sin stay BF16 (HF: cos/sin cast to the activation dtype), one bf16
#               rounding (typecast, RNE) before the concat with the pass-through slice.
#   E4C_SDPA_CHUNK=<n>    optional q/k chunk override for the sdpa switch (default: the demo's 128 / 64).
import os

import ttnn


def _on(name):
    return os.environ.get(name, "0") == "1"


class _Cfg:
    RUNTIME = ("matmul", "norm", "qk_norm", "sdpa", "gated_norm", "gdn_gates", "resid", "rope")
    NEEDS_AUX = ("norm", "qk_norm", "gdn_gates")

    def __init__(self):
        self.weights_bf16 = os.environ.get("E4C_WEIGHTS", "stock") == "bf16"
        self.load_aux = _on("E4C_LOAD_AUX")
        self.sdpa_chunk = int(os.environ.get("E4C_SDPA_CHUNK", "0") or 0)
        for k in self.RUNTIME:
            setattr(self, k, _on("E4C_" + k.upper()))
        for k in self.NEEDS_AUX:
            assert not getattr(self, k) or self.load_aux, f"E4C_{k.upper()} needs E4C_LOAD_AUX=1"
        for n in ("E4C_GDN_GATES_STOCKFORM", "E4C_DRAM_ACTS"):
            assert not _on(n), f"{n} is not ported to the E4x checkout"

    def set(self, **kw):
        for k, v in kw.items():
            assert k in self.RUNTIME, f"E4x: unknown switch {k}"
            if k in self.NEEDS_AUX and v:
                assert self.load_aux, f"E4x {k} needs the fp32 side tensors: set E4C_LOAD_AUX=1 before loading"
            setattr(self, k, bool(v))

    def describe(self):
        return {k: getattr(self, k) for k in ("weights_bf16", "load_aux", "sdpa_chunk") + self.RUNTIME}


CFG = _Cfg()

HIFI4_FP32 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
)
# E4c's configs (sdpa: no packer L1 acc, as E4c; norms: L1 acc as the stock HiFi2 norm config)
SDPA_CFG = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)
NORM_CFG = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
)
GATED_NORM_CFG = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)
ROPE_CFG = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)
DRAM = ttnn.DRAM_MEMORY_CONFIG


def mm(stock_cfg):
    """Matmul compute config: the stock one unless E4C_MATMUL."""
    return HIFI4_FP32 if CFG.matmul else stock_cfg


def wdtype(stock_dtype):
    """Linear-weight dtype: the stock one unless E4C_WEIGHTS=bf16."""
    return ttnn.bfloat16 if CFG.weights_bf16 else stock_dtype


def as_tensor_fp32(t, mesh, mapper, layout=ttnn.TILE_LAYOUT):
    """fp32 side tensor (values computed on the host in fp32; never rounded to bf16; not cached on disk)."""
    import torch

    return ttnn.as_tensor(
        t.to(torch.float32).contiguous(),
        dtype=ttnn.float32,
        device=mesh,
        mesh_mapper=mapper,
        layout=layout,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def to_fp32(t, memory_config=DRAM):
    """Lossless widening (no-op for an fp32 tensor; the caller frees the result only when it is a new tensor)."""
    return t if t.dtype == ttnn.float32 else ttnn.typecast(t, ttnn.float32, memory_config=memory_config)


def resid_add(x, y):
    """Residual add. Stock: ttnn.add(x, y) exactly as the demo calls it. E4x resid: fp32 add (both operands fp32 ->
    binary_ng SFPU path), then one round-to-nearest-even to x's dtype (BH typecast fp32->bf16: +0x7FFF+lsb, mask)."""
    if not CFG.resid:
        return ttnn.add(x, y)
    x32, y32 = to_fp32(x), to_fp32(y)
    s = ttnn.add(x32, y32, dtype=ttnn.float32, memory_config=DRAM)
    if x32 is not x:
        ttnn.deallocate(x32)
    if y32 is not y:
        ttnn.deallocate(y32)
    out = ttnn.typecast(s, x.dtype, memory_config=x.memory_config()) if x.dtype != ttnn.float32 else s
    if out is not s:
        ttnn.deallocate(s)
    return out
