# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Torch (CPU) reference of the MTP layer's K over a text prompt, for ``pup_dgen_harness.py --mtp-ref``.

Row ``i`` of the MTP layer (Qwen3.5 MTP, vLLM ``Qwen3_5MultiTokenPredictor``): ``x_i = fc(concat[enorm(embed(t_{i+1})),
hnorm(h_i)])`` with ``h_i`` the base model's last hidden state AFTER its final norm and ``t_L`` the lookahead (the token
after the prefilled ones); the MTP layer is one full-attention decoder layer, whose K at ``i`` is
``rope(k_norm(k_proj(input_layernorm(x_i))))`` at position ``i`` (text: the M-RoPE sections all read ``i``).

HF modules throughout (the PUP checkpoint's text model for ``h`` and the embedding / rotary tables; a fresh decoder
layer of the same class loaded with ``mtp.layers.0.*``), K in HF dim order [kv heads, positions, head_dim].

Usage: python pup_mtp_ref.py --gold DIR --ref DIR --mtp-weights FILE_OR_DIR --names t2i_0 --out DIR
"""

import argparse
import os

import torch


def mtp_k_reference(model, mtp_sd, ids, lookahead, positions):
    """K [kv heads, len(positions), head_dim] (HF order, fp32) of the MTP layer at ``positions`` of ``ids`` [1, L]."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    cfg = model.config
    L = int(ids.shape[1])
    with torch.no_grad():
        h = model.model(input_ids=ids).last_hidden_state[0].float()  # [L, dim], after the final norm
        toks = torch.cat([ids[0, 1:], torch.tensor([int(lookahead)])])  # row i -> token i + 1
        emb = model.model.embed_tokens(toks).float()

        def norm(key):
            n = type(model.model.norm)(cfg.hidden_size, eps=cfg.rms_norm_eps)
            n.weight.data.copy_(mtp_sd[key].float())
            return n.float()

        e = norm("mtp.pre_fc_norm_embedding.weight")(emb)
        hn = norm("mtp.pre_fc_norm_hidden.weight")(h)
        x = torch.cat([e, hn], dim=-1) @ mtp_sd["mtp.fc.weight"].float().T  # [L, dim]

        attn_idx = next(i for i, t in enumerate(cfg.layer_types) if t == "full_attention")
        layer = type(model.model.layers[attn_idx])(cfg, attn_idx).float()
        pre = "mtp.layers.0."
        missing, unexpected = layer.load_state_dict(
            {k[len(pre) :]: v.float() for k, v in mtp_sd.items() if k.startswith(pre)}, strict=False
        )
        assert not [k for k in missing if "k_proj" in k or "k_norm" in k or "input_layernorm" in k], missing
        att = layer.self_attn
        xn = layer.input_layernorm(x[None])  # [1, L, dim]
        hd = att.head_dim
        k = att.k_norm(att.k_proj(xn).view(1, L, -1, hd)).transpose(1, 2)  # [1, kvh, L, hd]
        cos, sin = model.model.rotary_emb(xn, torch.arange(L)[None])  # text: every M-RoPE section reads i
        q_dummy = torch.zeros_like(k)
        _, k_rot = M.apply_rotary_pos_emb(q_dummy, k, cos, sin)
    return k_rot[0][:, positions].contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--mtp-weights", required=True)
    ap.add_argument("--names", default="t2i_0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from models.demos.blackhole.qwen36.tt.runners.adapter import load_mtp_weights

    ckpt = os.environ["HF_MODEL"]
    cfg = Qwen3_5TextConfig.from_pretrained(ckpt)
    model = Qwen3_5ForCausalLM.from_pretrained(ckpt, config=cfg, dtype=torch.bfloat16).eval()
    mtp_sd = load_mtp_weights(a.mtp_weights)
    os.makedirs(a.out, exist_ok=True)
    for name in a.names.split(","):
        gold = torch.load(os.path.join(a.gold, f"{name}.pt"), weights_only=False)
        ref = torch.load(os.path.join(a.ref, f"{name}.pt"), weights_only=False)
        assert gold.get("grid") is None, f"{name}: text prompts only (M-RoPE image positions are not modelled here)"
        ids = gold["ids"].to(torch.long)
        L = int(ids.shape[1])
        P = 128 * (min(int(ref["n_sys"]), L - 3) // 128)
        positions = sorted({0, 1, 63, 64, max(P - 1, 0), P, L // 2, L - 2, L - 1})
        k = mtp_k_reference(model, mtp_sd, ids, int(ref["first_token"]), positions)
        torch.save(
            {"positions": positions, "k": k, "lookahead": int(ref["first_token"]), "L": L},
            os.path.join(a.out, f"{name}_mtp_ref.pt"),
        )
        print(f"MTPREF {name} L={L} positions={positions} k={tuple(k.shape)}", flush=True)


if __name__ == "__main__":
    main()
