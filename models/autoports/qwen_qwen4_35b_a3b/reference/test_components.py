#!/usr/bin/env python3
"""(d) Component checks of qwen4_ref against the torch-native implementations that
exist in vLLM / transformers, on random CPU inputs.

vLLM is NOT imported as a package (its platform plugin imports ttnn); the pure-torch
sources are loaded from file / extracted with `ast` instead.

  1. GDN chunk + recurrent  vs transformers torch_chunk_gated_delta_rule /
     torch_recurrent_gated_delta_rule (with initial state, GQA expansion).
  2. Hyper-connection mix/combine vs vLLM models/qwen4_exp/common/hyperconnection.py
     GatedResidual (pure torch).
  3. N-gram ids vs vLLM nvidia/ngram_embedding.py compute_ngram_ids CPU branch,
     and vs exact Python big-int arithmetic (int64 wrap semantics).
  4. PLE hash buffers: recompute multipliers / prime sizes / offsets (vLLM
     _make_layer_multipliers/_make_vocab_layout) and compare to the checkpoint.
  5. GDN gated RMSNorm vs vLLM RMSNormGated.forward_static (sigmoid gate).
"""
import ast
import importlib.util
import os
import sys
import textwrap
import types

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_ref import rmsnorm_1p  # noqa: E402
from qwen4_ref import DEFAULT_CKPT, LM, SafetensorsMMap, gdn_chunk, gdn_recurrent, l2norm, ngram_ids

SP = "/home/vkovacevic/bringup-qwen4-p300/tt-metal/python_env/lib/python3.12/site-packages"
VQ = SP + "/vllm/models/qwen4_exp"
ok_all = True


def report(name, d, tol):
    global ok_all
    ok = d <= tol
    ok_all &= ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {d:.3e} (tol {tol:g})")


def extract_class_methods(path, cls, methods):
    src = open(path).read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
            assigns = [n for n in node.body if isinstance(n, ast.Assign)]

            def seg(n):
                deco = "".join("@" + ast.get_source_segment(src, d) + "\n" for d in getattr(n, "decorator_list", []))
                return deco + ast.get_source_segment(src, n)

            code = "class _X:\n" + "".join(textwrap.indent(seg(n), "    ") + "\n" for n in assigns + body)
            ns = {"torch": torch, "F": F}
            exec(code, ns)
            return ns["_X"]
    raise KeyError(cls)


def t_gdn():
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    torch.manual_seed(0)
    T, Hk, Hv, D = 150, 4, 8, 32
    q = torch.randn(T, Hk, D)
    k = torch.randn(T, Hk, D)
    v = torch.randn(T, Hv, D)
    g = -F.softplus(torch.randn(T, Hv)) * 0.5
    beta = torch.sigmoid(torch.randn(T, Hv))
    s0 = torch.randn(Hv, D, D) * 0.1
    qe = q.repeat_interleave(Hv // Hk, 1)
    ke = k.repeat_interleave(Hv // Hk, 1)
    o_hf, s_hf = torch_chunk_gated_delta_rule(
        qe[None],
        ke[None],
        v[None],
        g[None],
        beta[None],
        chunk_size=64,
        initial_state=s0[None],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    qn = l2norm(qe) * D**-0.5
    kn = l2norm(ke)
    o, s = gdn_chunk(qn, kn, v, g, beta, s0, 64)
    report("GDN chunk out vs HF torch_chunk_gated_delta_rule", (o - o_hf[0]).abs().max().item(), 1e-4)
    report("GDN chunk state vs HF", (s - s_hf[0]).abs().max().item(), 1e-4)
    o_r, s_r = gdn_recurrent(qn, kn, v, g, beta, s0)
    o_hr, s_hr = torch_recurrent_gated_delta_rule(
        qe[None],
        ke[None],
        v[None],
        g[None],
        beta[None],
        initial_state=s0[None],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    report("GDN recurrent out vs HF torch_recurrent_gated_delta_rule", (o_r - o_hr[0]).abs().max().item(), 1e-5)
    report("GDN chunk vs recurrent (ours)", (o - o_r).abs().max().item(), 1e-4)


def t_hc():
    spec = importlib.util.spec_from_file_location("vhc", VQ + "/common/hyperconnection.py")
    vhc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vhc)
    torch.manual_seed(0)
    cfg = vhc.HyperConnectionConfig(
        hc_count=4,
        hidden_size=64,
        params_dtype=torch.float32,
        hc_lowrank=16,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    gr = vhc.GatedResidual(cfg)
    with torch.no_grad():
        for p in gr.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
    h = torch.randn(5, 256)
    blk = torch.randn(5, 64)
    mixed_v, res = gr.mix(h)
    comb_v = gr.combine(blk, res)
    # ours (same math as Qwen4Ref.hc_mix/hc_combine)
    W = dict(gr.named_parameters())
    xn = rmsnorm_1p(h, W["hc_norm.weight"], 1e-6, group=64)
    g = torch.sigmoid(F.silu(xn @ W["input_mix_weight_down.weight"].T / 4) @ W["input_mix_weight_up.weight"].T)
    mixed = (g.view(5, 4, 64) * xn.view(5, 4, 64)).mean(1)
    inj = 2 * torch.sigmoid(xn @ W["block_inject_weight.weight"].T / 4)
    comb = (h.view(5, 4, 64) + blk[:, None] * inj[..., None]).reshape(5, 256)
    report("HC mix vs vLLM common GatedResidual.mix", (mixed - mixed_v).abs().max().item(), 1e-5)
    report("HC combine vs vLLM common GatedResidual.combine", (comb - comb_v).abs().max().item(), 1e-5)


def t_ngram():
    X = extract_class_methods(
        VQ + "/nvidia/ngram_embedding.py",
        "Qwen4ExpNGramEmbedding",
        {
            "_shift_precompute",
            "_shift_apply",
            "compute_ngram_ids",
            "_splitmix64",
            "_is_prime_64",
            "_nth_prime_after",
            "_make_layer_multipliers",
            "_make_vocab_layout",
        },
    )
    w = SafetensorsMMap(DEFAULT_CKPT)
    pf = LM + "layers.1.ple.ple_embedding."
    mult = w.get(pf + "layer_multipliers").clone()
    sizes = w.get(pf + "ngram_heads_vocab_sizes").clone()
    offs = w.get(pf + "ngram_heads_offsets").clone()
    # 4. buffers recomputed
    m2 = X._make_layer_multipliers(ngram_size=3, unigram_vocab_size=248320, seed=1234, ple_dense_layer_id=0)
    s2, o2, tot = X._make_vocab_layout(ngram_vocab_size_base=10_000_000, ngram_heads=16, ple_dense_layer_id=0)
    report("PLE layer_multipliers recomputed == checkpoint", float(m2 != mult.tolist()), 0)
    report("PLE head sizes/offsets recomputed == checkpoint", float(s2 != sizes.tolist() or o2 != offs.tolist()), 0)
    print(f"      total n-gram rows {tot}, padded to /512 -> {((tot + 511)//512)*512}")
    # 3. ids vs vLLM CPU path, with multiple requests and EOS boundaries, nonempty context
    self = types.SimpleNamespace(
        layer_multipliers=mult,
        ngram_heads_vocab_sizes=sizes,
        ngram_heads_offsets=offs,
        eos_token_id=248044,
        ngram_size=3,
        heads_per_ngram=8,
        _shift_precompute=X._shift_precompute,
        _shift_apply=X._shift_apply,
    )
    torch.manual_seed(0)
    toks = torch.randint(0, 248320, (60,))
    toks[[3, 17, 18, 40]] = 248044
    qsl = torch.tensor([0, 25, 60])
    ctx = torch.tensor([[248044, 248044], [11, 248044]])
    ids_v = X.compute_ngram_ids(self, toks, qsl, ctx)
    ids_o = torch.cat(
        [
            ngram_ids(toks[0:25], ctx[0], mult, sizes, offs, 248044, 3, 8),
            ngram_ids(toks[25:60], ctx[1], mult, sizes, offs, 248044, 3, 8),
        ]
    )
    report("n-gram ids vs vLLM compute_ngram_ids (CPU path)", float((ids_v != ids_o).sum()), 0)

    # exact python big-int arithmetic (two's-complement int64 wrap then floor-mod)
    def wrap(x):
        x &= (1 << 64) - 1
        return x - (1 << 64) if x >= 1 << 63 else x

    hist = [248044, 248044] + toks[:25].tolist()
    bad = 0
    for t in range(25):
        i = t + 2
        # tokens before the most recent EOS strictly before i are replaced by EOS
        prev = [hist[i - 1], hist[i - 2]]
        if hist[i - 1] == 248044:
            prev[1] = 248044
        for n, a in ((2, 0), (3, 8)):
            x = wrap(hist[i] * int(mult[0]))
            x ^= wrap(prev[0] * int(mult[1]))
            if n == 3:
                x ^= wrap(prev[1] * int(mult[2]))
            for hh in range(8):
                ref = (x % int(sizes[a + hh])) + int(offs[a + hh])
                bad += int(ref != int(ids_o[t, a + hh]))
    report("n-gram ids vs exact python int64-wrap arithmetic", float(bad), 0)


def t_gated_norm():
    path = SP + "/vllm/model_executor/layers/layernorm.py"
    src = open(path).read()
    tree = ast.parse(src)
    fs = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "RMSNormGated":
            for n in node.body:
                if isinstance(n, ast.FunctionDef) and n.name == "forward_static":
                    fs = ast.get_source_segment(src, n)
    ns = {"torch": torch, "F": F}
    exec(textwrap.dedent(fs).replace("@staticmethod\n", ""), ns)
    torch.manual_seed(0)
    x = torch.randn(7, 32, 128)
    z = torch.randn(7, 32, 128)
    w = torch.randn(128)
    ref = ns["forward_static"](x, z, w, 1e-6, torch.float32, None, True, "sigmoid")
    ours = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w * torch.sigmoid(z)
    report("GDN gated RMSNorm vs vLLM RMSNormGated.forward_static(sigmoid)", (ref - ours).abs().max().item(), 1e-5)


if __name__ == "__main__":
    torch.set_num_threads(8)
    t_gdn()
    t_hc()
    t_ngram()
    t_gated_norm()
    print("ALL PASS" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)
