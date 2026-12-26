# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Check reference/model.py against the HF modeling code, fp32, real weights, all 52 layers.

HF's own decoder layers, masks (create_causal_mask / create_sliding_window_causal_mask), rotary embedding and logits
formula are used, one layer in RAM at a time. Also checks chunked prefill + single steps of ``Model`` on a few layers.
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.muse_glimmer import modeling_muse_glimmer as hf

sys.path.insert(0, str(Path(__file__).parent))
import model as ref


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=2400)
    p.add_argument("--layers", type=int, default=52)
    a = p.parse_args()
    torch.set_num_threads(ref.THREADS)
    tok = AutoTokenizer.from_pretrained(ref.snapshot_dir())
    ids = tok(Path(hf.__file__).read_text(), return_tensors="pt").input_ids[:, : a.tokens]
    T = ids.shape[1]
    cfg = AutoConfig.from_pretrained(ref.snapshot_dir()).text_config
    cfg._attn_implementation = "eager"
    W = ref.Weights()
    x = W.embed(ids[0])[None]
    emb = hf.MuseGlimmerTextNormedEmbedding(cfg.vocab_size, cfg.hidden_size, None, cfg.rms_norm_eps)
    emb.weight.data = W.get("model.language_model.embed_tokens.weight")
    hx = emb(ids)
    print("embedding max abs diff", (hx - x).abs().max().item())
    del emb
    pos = torch.arange(T)[None]
    kw = dict(config=cfg, inputs_embeds=hx, attention_mask=None, past_key_values=None, position_ids=pos)
    masks = {"full_attention": create_causal_mask(**kw), "sliding_attention": create_sliding_window_causal_mask(**kw)}
    sm = masks["sliding_attention"][0, 0] == 0
    want = torch.arange(T)[None] <= torch.arange(T)[:, None]
    want &= torch.arange(T)[None] > torch.arange(T)[:, None] - ref.CFG.window
    print(
        "sliding mask equals i-2047..i:",
        torch.equal(sm, want),
        "; full mask causal:",
        torch.equal(masks["full_attention"][0, 0] == 0, torch.ones(T, T).tril().bool()),
    )
    pe = hf.MuseGlimmerTextRotaryEmbedding(cfg)(hx, pos)
    x, t_ref, t_hf = x[0], 0, 0
    with torch.device("meta"):
        shells = [hf.MuseGlimmerTextDecoderLayer(cfg, i) for i in range(4)]
    for i in range(a.layers):
        w = W.layer(i)
        sh = shells[i % 4]
        sh.load_state_dict({n: w[s] for s, n in ref.LAYER_TENSORS.items()}, assign=True)
        t = time.time()
        hx = sh(
            hx,
            position_embeddings=pe if cfg.layer_rope_theta[i] else None,
            attention_mask=masks[cfg.layer_types[i]],
            position_ids=pos,
        )
        t1 = time.time()
        x, _ = ref.decoder_layer(x, w, i)
        t_ref, t_hf = t_ref + time.time() - t1, t_hf + t1 - t
        d = (hx[0] - x).norm() / hx.norm()
        if i % 8 == 3 or i == a.layers - 1:
            print(f"layer {i}: relative L2 diff {d:.2e}", flush=True)
    nw, head = W.final_norm(), W.lm_head()
    norm = hf.MuseGlimmerRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
    norm.weight.data = nw
    hl = norm(hx[0]) @ head.T * cfg.output_multiplier / cfg.final_logit_softcapping
    hl = torch.tanh(hl) * cfg.final_logit_softcapping
    l = ref.softcap(ref.raw_logits(x, nw, head))
    lp, lq = hl.log_softmax(-1), l.log_softmax(-1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    print(
        f"logits: max abs diff {(hl - l).abs().max():.2e}, KL mean {kl.mean():.2e} max {kl.max():.2e}, "
        f"top-1 agreement {(hl.argmax(-1) == l.argmax(-1)).float().mean():.4f}"
    )
    tgt = ids[0, 1:]
    print("mean NLL of the text", -lp[:-1].gather(1, tgt[:, None]).mean().item())
    print(f"layer time: HF {T / t_hf * a.layers / 52:.1f} tok/s, ref {T / t_ref * a.layers / 52:.1f} tok/s (52 layers)")
    # KV cache path, 4 layers
    m = ref.Model(layers=4)
    full, _ = m.prefill(ids[0], chunk=T, all_logits=True)
    c1, cache = m.prefill(ids[0, : T - 8], chunk=700, all_logits=True)
    batch = m.join([cache, cache], 8)
    steps = torch.cat([m.step([int(ids[0, j])] * 2, batch)[1:] for j in range(T - 8, T)])
    print(
        "KV cache path (4 layers): chunked prefill max diff",
        (c1 - full[: T - 8]).abs().max().item(),
        "steps",
        (steps - full[T - 8 :]).abs().max().item(),
    )


main()
