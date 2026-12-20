# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check that folding the residual rotation into the weights leaves gpt-oss's function unchanged."""
import argparse, time, torch
from models.demos.gpt_oss.tools.fold_rotation import fold_rotation
from models.demos.gpt_oss.utils.lazy_state_dict import GptOssLazyStateDict


def load_sd(path, n_layers, hf_config):
    lazy = GptOssLazyStateDict(path, head_dim=hf_config.head_dim, convert_to_meta_format=False)
    sd = {}
    for k in lazy:
        if k.startswith("model.layers.") and int(k.split(".")[2]) >= n_layers:
            continue
        sd[k] = lazy[k].float()
    if "lm_head.weight" not in sd:                       # untie: embed and lm_head rotate differently
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"].clone()
    return sd


def build(hf_config, sd):
    from transformers import AutoModelForCausalLM
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(hf_config, dtype=torch.float32)
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    assert not [x for x in missing if "rotary" not in x] and not unexpected, (missing[:4], unexpected[:4])
    m.model.rotary_emb = GptOssRotaryEmbedding(config=hf_config, device="cpu")
    return m.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/localdev/uaydonat/models/gpt-oss-120b")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--nofold", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(a.model)
    cfg.num_hidden_layers = a.layers; cfg.layer_types = cfg.layer_types[:a.layers]; cfg._attn_implementation = "eager"

    t0 = time.time(); sd = load_sd(a.model, a.layers, cfg); print(f"loaded ({time.time()-t0:.0f}s)", flush=True)
    ids = torch.tensor([[1212, 318, 257, 1332, 286, 262, 2746, 13, 554, 428]])

    with torch.inference_mode():
        ref = build(cfg, dict(sd))(ids).logits[0, -1].float()
        print("reference done", flush=True)
        if not a.nofold:
            fold_rotation(sd, a.layers, cfg.hidden_size, a.block)
        got = build(cfg, sd)(ids).logits[0, -1].float()

    d = (ref - got).abs()
    pcc = torch.corrcoef(torch.stack([ref, got]))[0, 1]
    print(f"\nblock={a.block} layers={a.layers}   max|diff| {d.max():.3e}   mean|ref| {ref.abs().mean():.3e}"
          f"   rel {d.max()/ref.abs().max():.3e}   PCC {pcc:.10f}   argmax {'OK' if ref.argmax()==got.argmax() else 'MISMATCH'}")
