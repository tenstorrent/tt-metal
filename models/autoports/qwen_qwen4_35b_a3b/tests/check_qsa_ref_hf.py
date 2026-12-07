# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Validate tt/mk/qsa_ref.py (our fp32 QSA decode oracle) against the official HF module.

Run with the HF env (no ttnn):  /home/ubuntu/bringup/ref_env/bin/python -m models.autoports.qwen_qwen4_35b_a3b.tests.check_qsa_ref_hf
Builds Qwen4MoeTextAttention (layer 3 config, fp32, random weights, o_proj = identity, eager), prefills L tokens through
HF with a DynamicCache, then decodes a few tokens; our oracle gets the same projections (chip c's slice), is prefilled
by prefill_user (the prefill writer contract) and steps with decode_step. Compares outputs and selections.
"""

import sys

import torch

sys.path.insert(0, "/home/ubuntu/bringup/tt-metal")
import functools  # noqa: E402

from transformers import AutoConfig  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.masking_utils import create_compression_mask  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as M  # noqa: E402

from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R  # noqa: E402

# deterministic tie order (stable sort) in HF = our oracle's / the device's rule; torch.topk's tie order is arbitrary
M.select_topk_indices = functools.partial(M.select_topk_indices, deterministic=True)
torch.manual_seed(0)
torch.set_grad_enabled(False)
cfg = AutoConfig.from_pretrained(CKPT).get_text_config()
cfg._attn_implementation = "eager"
LAYER = 3
att = M.Qwen4MoeTextAttention(cfg, LAYER).float()
for n, p in att.named_parameters():
    if "norm" in n:
        p.copy_(torch.randn_like(p) * 0.3)
    else:
        p.copy_(torch.randn_like(p) * 0.02)
att.o_proj = torch.nn.Identity()
rot = M.Qwen4MoeTextRotaryEmbedding(cfg)
H = cfg.hidden_size


def proj(h, chip):
    """chip's x row [T, 3200] from hidden states h [T, 2048] (the matvec stage's output)."""
    qg = att.q_proj(h).view(-1, 16, 512)[:, 4 * chip : 4 * chip + 4].reshape(-1, 2048)
    kv = chip // 2
    k = att.k_proj(h).view(-1, 2, 256)[:, kv]
    v = att.v_proj(h).view(-1, 2, 256)[:, kv]
    ix = att.indexer.index_qk_proj(h)
    return torch.cat([qg, k, v, ix], -1)


def hf_run(cache, h, start):
    T = h.shape[0]
    pos = torch.arange(start, start + T)[None]
    pe = rot(h[None], pos.view(1, 1, -1).expand(3, 1, -1))
    mask = create_compression_mask(cfg, h[None], None, cache=cache, layer_idx=LAYER)
    out, _ = att(h[None], pe, attention_mask=mask, cache=cache)
    return out[0]


def main():
    ok = True
    for L, steps in ((50, 3), (2047, 6), (2300, 6)):
        cache = DynamicCache(config=cfg)
        # the layer's cache index must be the attention's layer_idx: pad the earlier layers
        h_pre = torch.randn(L, H)
        hf_run(cache, h_pre, 0)
        w = R.Weights(att.q_norm.weight, att.k_norm.weight, att.indexer.q_layernorm.weight,
                      att.indexer.k_layernorm.weight)  # fmt: skip
        for chip in (0, 3):
            xp = proj(h_pre, chip)
            uc = R.prefill_user(xp[:, R.K0 : R.K0 + 256], xp[:, R.V0 : R.V0 + 256], xp[:, R.IK0 :], w,
                                store_dtype=None)  # fmt: skip
            chip_cache = uc
            setattr(main, f"uc{chip}", chip_cache)
        for s in range(steps):
            h = torch.randn(1, H)
            o_hf = hf_run(cache, h, L + s)[0].view(16, 256)
            for chip in (0, 3):
                uc = getattr(main, f"uc{chip}")
                o, ex = R.decode_step(proj(h, chip), [uc], w, store_dtype=None)
                ref = o_hf[4 * chip : 4 * chip + 4].reshape(-1)
                err = (o[0] - ref).abs().max().item()
                rel = err / ref.abs().max().item()
                print(f"L={L} step={s} chip={chip} pos={ex[0]['pos']} sel={len(ex[0]['sel'])} "
                      f"toks={len(ex[0]['toks'])} maxabs={err:.3e} rel={rel:.3e}")  # fmt: skip
                ok &= rel < 1e-4
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
