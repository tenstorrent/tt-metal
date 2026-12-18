#!/usr/bin/env python3
"""Build the serving model directory: a config.json translated from the checkpoint's params.json.

Why: vLLM 0.32.0's built-in mistral config adapter (`--config-format mistral`) does not know this checkpoint:
it asserts on `quantization.qscheme_act == BLOCK` (and would otherwise route the MoE+shared-expert checkpoint to
the MistralLarge3/DeepSeek-V3 path, and add a vision remap for `vision_encoder`). Mistral's fork handles it as
`MistralLarge5ForCausalLM`; upstream does not. We do not patch vLLM. Instead the server is pointed at a directory that
holds an HF-format config.json produced here (use `--config-format hf`), plus symlinks to tekken.json (tokenizer,
`--tokenizer-mode mistral`), params.json and the weight index. The model class never loads weights through vLLM.

config.json carries:
  - architectures ["NemoChonkForCausalLM"] (the plugin prefixes TT -> TTNemoChonkForCausalLM; selected through
    TT_MODEL_CLASS_OVERRIDES in serve.sh),
  - the fields vLLM/the plugin read for sizing: hidden_size, num_hidden_layers (= decoder BLOCKS, 40), heads, kv heads,
    head_dim, vocab_size, max_position_embeddings (1,048,576), eos/bos ids,
  - `layer_types` (full_attention / linear_attention per block) and `layers_block_type`,
  - `nemochonk_params` = the whole params.json (the real adapter reads its architecture from it, not from vLLM's fields).
Text only: `vision_encoder` and `mtp` are carried but unused.

usage: make_model_dir.py [--snapshot DIR] [--out DIR]
"""
import argparse
import json
import os
from pathlib import Path

DEFAULT_SNAPSHOT = (
    "/home/ttuser/bringup-nemochonk-claude/hf/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/"
    "734979ee6f2e51b194a223139ce58b00f7a6dde2"
)
HERE = Path(__file__).resolve().parent


def parse_pattern(pattern):
    """'M-M-M*EMEM...' -> (mixers, ffns) per decoder block; same rule as vllm.models.mistral.common.layer_pattern."""
    mixers, ffns = [], []
    for i, ch in enumerate(pattern):
        if ch == "M":
            mixers.append("linear_attention"); ffns.append("none")
        elif ch == "*":
            mixers.append("full_attention"); ffns.append("none")
        elif ch in "-E" and ffns and ffns[-1] == "none":
            ffns[-1] = "dense" if ch == "-" else "moe"
        else:
            raise ValueError(f"bad hybrid_layer_pattern symbol {ch!r} at {i}")
    return mixers, ffns


def config_from_params(p):
    mixers, ffns = parse_pattern(p["hybrid_layer_pattern"])
    n_blocks = len(mixers)
    cfg = {
        "architectures": ["NemoChonkForCausalLM"],
        "model_type": "mistral",  # a model_type transformers already knows; the extra keys below ride along
        "hidden_size": p["dim"],
        "num_hidden_layers": n_blocks,
        "num_attention_heads": p["n_heads"],
        "num_key_value_heads": p["n_kv_heads"],
        "head_dim": p["head_dim"],
        "intermediate_size": p["hidden_dim"],
        "vocab_size": p["vocab_size"],
        "max_position_embeddings": p["max_position_embeddings"],
        "rms_norm_eps": p["norm_eps"],
        "rope_theta": p["rope_theta"],
        "tie_word_embeddings": bool(p.get("tied_embeddings", False)),
        "hidden_act": "relu2",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 11,
        "torch_dtype": "bfloat16",
        "sliding_window": None,
        "layer_types": mixers,
        "ffn_layer_types": ffns,
        "layers_block_type": ["attention" if m == "full_attention" else "linear_attention" for m in mixers],
        "nemochonk_params": p,
    }
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=os.environ.get("NEMOCHONK_SNAPSHOT", DEFAULT_SNAPSHOT))
    ap.add_argument("--out", default=str(HERE / "model_dir"))
    a = ap.parse_args()
    snap, out = Path(a.snapshot), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    params = json.loads((snap / "params.json").read_text())
    (out / "config.json").write_text(json.dumps(config_from_params(params), indent=1))
    for name in ("params.json", "tekken.json", "consolidated.safetensors.index.json", "LICENSE.md"):
        dst = out / name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(snap / name)
    gen = HERE / "generation_config.json"
    if gen.exists():
        dst = out / "generation_config.json"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(gen)
    print(out)


if __name__ == "__main__":
    main()
