# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end CPU check of BFP4 expert weights with and without a Hadamard rotation of down_proj.

  bf16       checkpoint (reference)
  bfp4       experts in BFP4_b, as the device holds them
  bfp4_fold  residual rotated and folded into the weights (zero online cost), then experts in BFP4_b
  bfp4_down  down_proj quantized rotated and un-rotated after the matmul (the online scheme)

Result on the full 120B over 1024 tokens of repo markdown -- the rotation does NOT pay off:

  config         NLL       ppl   dNLL vs bf16   top1 agree   logit PCC
  bf16       1.54200    4.6739              -            -           -
  bfp4       1.55383    4.7296       +0.01183       93.95%    0.988674
  bfp4_fold  1.58892    4.8985       +0.04692       92.38%    0.979522
  bfp4_down  1.56110    4.7641       +0.01910       93.65%    0.988284

Plain BFP4 wins even though the rotation lowers the Frobenius error of down_proj (14.5% -> 11.2%).
Per-output-channel error bucketed by column norm shows why: the rotation makes the loudest 1% of
channels 2-3x worse while improving the many quiet ones. BFP4_b's per-block shared exponent already
spends precision in proportion to channel magnitude; the Hadamard mixes channels and destroys that
alignment. Frobenius weight error is the wrong objective here.
"""
import argparse, pathlib, time, torch
from models.demos.gpt_oss.tools.fold_rotation import fold_rotation
from models.demos.gpt_oss.tt.experts_throughput.wht import bfp_quantize_rtn
from models.demos.gpt_oss.utils.lazy_state_dict import GptOssLazyStateDict

BFP4_MANT = 3


def load_sd(path, n_layers, hf_config):
    lazy = GptOssLazyStateDict(path, head_dim=hf_config.head_dim, convert_to_meta_format=False)
    sd = {}
    for k in lazy:
        if k.startswith("model.layers.") and int(k.split(".")[2]) >= n_layers:
            continue
        sd[k] = lazy[k]
    if "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"].clone()
    return sd


def quantize_experts(sd, n_layers, chunk=16, H=None):
    """Give the expert weights exactly the values the device would hold (16-wide blocks along each output dim)."""
    q = lambda w: bfp_quantize_rtn(w, BFP4_MANT)
    for L in range(n_layers):
        p = f"model.layers.{L}.mlp.experts."
        gu = sd[p + "gate_up_proj"]
        for e in range(0, gu.shape[0], chunk):  # gate/up are separate tensors on device: quantize separately
            w = gu[e : e + chunk].float()
            gu[e : e + chunk] = torch.stack(
                [q(w[..., 0::2].contiguous()), q(w[..., 1::2].contiguous())], dim=-1
            ).reshape(w.shape).to(gu.dtype)
        dn = sd[p + "down_proj"]
        for e in range(0, dn.shape[0], chunk):
            w = dn[e : e + chunk].float()
            # H is not None: the online scheme -- quantize the rotated weight, undo the rotation after the matmul
            dn[e : e + chunk] = (q(w @ H) @ H.T if H is not None else q(w)).to(dn.dtype)
    return sd


def build(hf_config, sd):
    from transformers import AutoModelForCausalLM
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(hf_config, dtype=torch.bfloat16)
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    assert not [x for x in missing if "rotary" not in x] and not unexpected, (missing[:4], unexpected[:4])
    m.model.rotary_emb = GptOssRotaryEmbedding(config=hf_config, device="cpu")
    return m.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/localdev/uaydonat/models/gpt-oss-120b")
    ap.add_argument("--config", required=True, choices=["bf16", "bfp4", "bfp4_fold", "bfp4_down"])
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoConfig, AutoTokenizer
    cfg = AutoConfig.from_pretrained(a.model); cfg._attn_implementation = "eager"
    if a.layers:
        cfg.num_hidden_layers = a.layers; cfg.layer_types = cfg.layer_types[: a.layers]
    n_layers = cfg.num_hidden_layers

    tok = AutoTokenizer.from_pretrained(a.model)
    root = pathlib.Path(__file__).resolve().parents[4]
    text = "".join((root / f).read_text() for f in ("README.md", "CONTRIBUTING.md"))
    ids = torch.tensor([tok.encode(text, add_special_tokens=False)[: a.tokens]])

    t0 = time.time(); sd = load_sd(a.model, n_layers, cfg); print(f"loaded ({time.time()-t0:.0f}s)", flush=True)
    if a.config == "bfp4_fold":
        t = time.time(); fold_rotation(sd, n_layers, cfg.hidden_size, a.block); print(f"folded ({time.time()-t:.0f}s)", flush=True)
    if a.config != "bf16":
        Hd = None
        if a.config == "bfp4_down":
            from models.demos.gpt_oss.tools.fold_rotation import hadamard_rotation
            Hd = hadamard_rotation(cfg.hidden_size, a.block).float()
        t = time.time(); quantize_experts(sd, n_layers, H=Hd); print(f"quantized ({time.time()-t:.0f}s)", flush=True)

    with torch.inference_mode():
        t = time.time(); logits = build(cfg, sd)(ids).logits[0].float(); print(f"forward ({time.time()-t:.0f}s)", flush=True)
    nll = torch.nn.functional.cross_entropy(logits[:-1], ids[0, 1:]).item()
    torch.save({"logits": logits.to(torch.float16), "ids": ids, "nll": nll, "config": a.config}, a.out)
    print(f"\n[{a.config}] tokens={ids.shape[1]} NLL {nll:.5f}  ppl {torch.tensor(nll).exp():.4f}", flush=True)
