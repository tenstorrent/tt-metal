#!/usr/bin/env python3
"""Cross-check qwen4_ref against transformers' pure-torch Qwen4Exp implementation
(transformers/models/qwen4_exp/modeling_qwen4_exp.py, the HF reference of this
architecture) on a tiny random config that exercises every block: hyper-
connections, PLE (n-gram hashing incl. EOS boundaries + dilated conv), GDN,
QSA with the indexer in its *sparse* regime (budget 8 tokens, ratio 4), MoE.

Checks: full-sequence logits (one-shot), and our chunked prefill + decode vs the
HF one-shot logits.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_ref import Cfg, DictWeights, Qwen4Ref  # noqa: E402


def build(seed=0):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    torch.manual_seed(seed)
    tc = dict(
        vocab_size=300,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000.0,
            partial_rotary_factor=0.25,
            mrope_section=[2, 1, 1],
            mrope_interleaved=True,
        ),
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts_per_tok=2,
        num_experts=8,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        eos_token_id=5,
        bos_token_id=5,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        max_position_embeddings=4096,
    )
    cfg = Qwen4ExpTextConfig(**tc)
    cfg._attn_implementation = "eager"
    model = Qwen4ExpForCausalLM(cfg).float().eval()
    # random-ize everything that inits to zero/one so no path is trivially identity
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dtype.is_floating_point:
                if "A_log" in n:
                    p.copy_(torch.empty_like(p).uniform_(0.01, 4).log())
                elif "norm" in n:
                    p.copy_(torch.randn_like(p) * 0.2 + (1.0 if "linear_attn.norm" in n else 0.0))
                else:
                    p.copy_(torch.randn_like(p) * (0.3 if p.dim() == 1 else 1.0 / max(p.shape[-1], 1) ** 0.5))
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sd.update({k: v.detach().clone() for k, v in model.named_buffers() if "ple_embedding" in k})
    # rename to checkpoint layout (model.language_model.*)
    w = {}
    for k, v in sd.items():
        if k.startswith("model."):
            w["model.language_model." + k[len("model.") :]] = v
        else:
            w[k] = v
    tcd = dict(tc)
    tcd["layer_types"] = tc["layer_types"]
    ref = Qwen4Ref(
        weights=DictWeights(w), cfg=Cfg.from_hf_text_config(tcd), threads=4, attn_q_chunk=7, gdn_chunk_size=8
    )
    return model, ref


def main():
    model, ref = build()
    torch.manual_seed(1)
    T = 48
    toks = torch.randint(6, 300, (T,))
    toks[10] = 5  # EOS inside the sequence: n-gram boundary
    toks[23] = 5
    with torch.no_grad():
        hf = model(input_ids=toks[None], use_cache=False).logits[0].float()
    st = ref.new_state()
    ours = ref.forward(toks, st)
    d1 = (hf - ours).abs().max().item()
    print(f"[tiny HF vs ref one-shot] max|dlogit|={d1:.3e}  (logit scale {hf.abs().max().item():.2f})")
    # chunked prefill + token decode vs HF one-shot
    st = ref.new_state()
    parts = [ref.forward(toks[:13], st), ref.forward(toks[13:30], st)]
    for t in range(30, T):
        parts.append(ref.decode(int(toks[t]), st))
    ours2 = torch.cat(parts, 0)
    d2 = (hf - ours2).abs().max().item()
    print(f"[tiny HF vs ref chunked(13,17)+decode] max|dlogit|={d2:.3e}")
    # HF with its own cache (prefill 30 then decode) vs HF one-shot (informational)
    with torch.no_grad():
        out = model(input_ids=toks[None, :30], use_cache=True)
        pkv = out.past_key_values
        hfd = [out.logits[0]]
        for t in range(30, T):
            o = model(input_ids=toks[None, t : t + 1], past_key_values=pkv, use_cache=True)
            pkv = o.past_key_values
            hfd.append(o.logits[0])
        hfd = torch.cat(hfd, 0)
    print(f"[tiny HF cached decode vs HF one-shot (info)] max|dlogit|={(hfd - hf).abs().max().item():.3e}")
    print(f"[tiny ref decode vs HF cached decode] max|dlogit|={(hfd - ours2).abs().max().item():.3e}")
    ok = d1 < 1e-3 and d2 < 1e-3
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
