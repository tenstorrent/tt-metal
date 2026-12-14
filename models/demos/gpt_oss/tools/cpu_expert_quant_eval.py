# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU reference of gpt-oss with the expert weights in a device block-float format, for accuracy studies.

The expert weights get exactly the values the device would hold (experts_throughput/wht.py quantizers, 16-value
blocks along each weight's output dim); every other weight stays bf16, so only the expert format differs between
runs. A WHT'd config is applied as W_eff = H Q(H.T W) (gate/up) and Q(W H) H.T (down): mathematically the same as
the device's rotated activations.

    python models/demos/gpt_oss/tools/cpu_expert_quant_eval.py --config bfp4 --prompts gpqa_mc.json --out bfp4.json
    python models/demos/gpt_oss/tools/cpu_expert_quant_eval.py --config bfp2_wht16 --generate "What is 17 * 23?"

Configs: bf16 (checkpoint), bfp4, bfp2 (round-to-nearest), bfp2opt (least squares), bfp2_wht<B>, bfp2opt_wht<B>.
"""

import argparse
import json
import re
import time

import torch

from models.demos.gpt_oss.tt.experts_throughput.wht import (
    _rotate_cols,
    _rotate_rows,
    bfp2_quantize,
    bfp_quantize_rtn,
    hadamard_rotation,
)
from models.demos.gpt_oss.utils.lazy_state_dict import GptOssLazyStateDict


def parse_config(name):
    if name == "bf16":
        return None
    if name == "bfp4":
        return {"bits": 3, "block": 0, "mode": "rtn"}
    m = re.fullmatch(r"bfp2(opt)?(?:_wht(\d+))?", name)
    assert m, f"unknown config {name}"
    return {"bits": 1, "block": int(m.group(2) or 0), "mode": "opt" if m.group(1) else "rtn"}


def quantize_experts(gate_up, down, cfg, hidden_size):
    """gate_up [E, H, 2I] (gate/up interleaved), down [E, I, H] -> effective (dequantized) weights, bf16."""
    block = cfg["block"]
    Hb = hadamard_rotation(block, block).float() if block else None

    def q(w):
        return bfp_quantize_rtn(w, 3) if cfg["bits"] == 3 else bfp2_quantize(w, cfg["mode"])

    out_gu, out_dn = [], []
    for e0 in range(0, gate_up.shape[0], 16):
        w = gate_up[e0 : e0 + 16].float()
        if Hb is not None:
            w = _rotate_rows(w, Hb)  # H.T W
        w = torch.stack([q(w[..., ::2].contiguous()), q(w[..., 1::2].contiguous())], dim=-1).reshape(w.shape)
        if Hb is not None:
            w = _rotate_rows(w, Hb.T)  # H (H.T W)_q   (Hb symmetric for Sylvester; Hb.T keeps it general)
        out_gu.append(w.bfloat16())
        d = down[e0 : e0 + 16].float()
        if Hb is not None:
            d = _rotate_cols(d, Hb)  # W H
        d = q(d)
        if Hb is not None:
            d = _rotate_cols(d, Hb.T)  # (W H)_q H.T
        out_dn.append(d.bfloat16())
    return torch.cat(out_gu), torch.cat(out_dn)


def build_model(model_path, config_name, num_layers=0):
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = parse_config(config_name)
    hf_config = AutoConfig.from_pretrained(model_path)
    hf_config._attn_implementation = "eager"
    if num_layers:  # truncated model, for testing this script
        hf_config.num_hidden_layers = num_layers
        hf_config.layer_types = hf_config.layer_types[:num_layers]
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(hf_config, torch_dtype=torch.bfloat16)
    lazy = GptOssLazyStateDict(model_path, head_dim=hf_config.head_dim, convert_to_meta_format=False)
    t0 = time.time()
    sd = {}
    for k in lazy:
        if num_layers and k.startswith("model.layers.") and int(k.split(".")[2]) >= num_layers:
            continue
        if k.endswith("mlp.experts.down_proj"):
            continue
        if k.endswith("mlp.experts.gate_up_proj"):
            gu = lazy[k]
            dn_key = k.replace("gate_up_proj", "down_proj")
            dn = lazy[dn_key]
            if cfg is not None:
                gu, dn = quantize_experts(gu, dn, cfg, hf_config.hidden_size)
            sd[k], sd[dn_key] = gu.bfloat16(), dn.bfloat16()
            print(f"  {k}: {config_name} ({time.time() - t0:.0f}s)", flush=True)
        else:
            sd[k] = lazy[k]
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if "rotary" not in m]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    if model.lm_head.weight.is_meta:
        model.tie_weights()
    # non-persistent buffers (rotary inv_freq) are not in the state dict: rebuild them on the CPU
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding

    model.model.rotary_emb = GptOssRotaryEmbedding(config=hf_config, device="cpu")
    leftover = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    assert not leftover, leftover[:5]
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/localdev/uaydonat/models/gpt-oss-120b")
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompts")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--generate", action="append", default=[])
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--layers", type=int, default=0, help="build only the first N layers (testing)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = build_model(args.model, args.config, args.layers)

    with torch.inference_mode():
        for text in args.generate:
            ids = tok.apply_chat_template(
                [{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt", return_dict=True
            )["input_ids"]
            t0 = time.time()
            out = model.generate(ids, max_new_tokens=args.max_new_tokens, do_sample=False)
            print(
                f"=== [{args.config}] {text}\n{tok.decode(out[0, ids.shape[1]:])}\n({time.time() - t0:.0f}s)",
                flush=True,
            )
        if args.prompts:
            items = json.load(open(args.prompts))
            if args.limit:
                items = items[: args.limit]
            results = []
            t0 = time.time()
            for i, it in enumerate(items):
                ids = torch.tensor([tok.encode(it["prompt"], add_special_tokens=False)])
                logits = model(ids, logits_to_keep=1).logits[0, -1].float()
                lp = torch.log_softmax(logits, -1)
                results.append(
                    {
                        "index": i,
                        "argmax_token": int(lp.argmax()),
                        "argmax_text": tok.decode([int(lp.argmax())]),
                        "score_logprobs": [float(lp[t]) for t in it["score_token_ids"]],
                        "prefill_len": ids.shape[1],
                    }
                )
                if (i + 1) % 16 == 0 or i + 1 == len(items):
                    json.dump(results, open(args.out, "w"), indent=1)
                    print(f"  {i + 1}/{len(items)} ({(time.time() - t0) / (i + 1):.1f}s/prompt)", flush=True)


if __name__ == "__main__":
    main()
