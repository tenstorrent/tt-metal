# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Layer-streamed Hugging Face reference for the original Cascade 3 checkpoint."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHBlock, NemotronHConfig, NemotronHRMSNorm


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path)
        self.config = NemotronHConfig.from_pretrained(path, local_files_only=True)
        self.config._attn_implementation = "sdpa"
        self.config._experts_implementation = "eager"
        self.index = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self.shards = {
            name: safe_open(self.path / name, framework="pt", device="cpu") for name in set(self.index.values())
        }

    def weight(self, key):
        return self.shards[self.index[key]].get_tensor(key).float()

    def block(self, i):
        with torch.device("meta"):
            layer = NemotronHBlock(self.config, i)
        prefix = f"backbone.layers.{i}."
        state = {}
        for key, param in layer.state_dict().items():
            if key.startswith("mixer.experts."):
                proj = key.split(".")[-1]
                # HF stores each projection as a single parameter. Fill in place to
                # avoid a second multi-GB fp32 copy when stacking the 128 experts.
                state[key] = torch.empty(param.shape, dtype=torch.float32)
                for expert, target in enumerate(state[key]):
                    name = prefix + f"mixer.experts.{expert}.{proj}.weight"
                    target.copy_(self.shards[self.index[name]].get_tensor(name))
            else:
                state[key] = self.weight(prefix + key)
        layer.load_state_dict(state, strict=True, assign=True)
        if layer.block_type == "linear_attention":
            # Checkpoint mamba_dt_limit defaults to [0, inf]. time_step_min
            # initializes weights and is not a lower clamp for inference.
            layer.mixer.time_step_limit = tuple(self.config.time_step_limit)
        return layer.eval()

    def logits(self, x):
        norm = NemotronHRMSNorm(self.config.hidden_size, self.config.layer_norm_epsilon)
        norm.load_state_dict({"weight": self.weight("backbone.norm_f.weight")})
        return F.linear(norm(x), self.weight("lm_head.weight"))


@torch.inference_mode()
def generate(weights, tokens, score_mask, output):
    start = time.monotonic()
    model = Checkpoint(weights)
    x = F.embedding(tokens, model.weight("backbone.embeddings.weight"))
    hidden = [x]
    for i, kind in enumerate(model.config.layers_block_type):
        layer = model.block(i)
        x = layer(x[None], is_causal=True)[0]
        del layer
        if not torch.isfinite(x).all():
            raise ArithmeticError(f"nonfinite layer {i}")
        hidden.append(x)
        print(f"{i:2d} {kind:<16} rms={x.square().mean().sqrt():.6g} elapsed={time.monotonic()-start:.2f}s", flush=True)
    logits = model.logits(x)
    if not torch.isfinite(logits).all():
        raise ArithmeticError("nonfinite logits")
    torch.save(dict(tokens=tokens, hidden=torch.stack(hidden), logits=logits, score_mask=score_mask), output)
    print(f"{output} generated in {time.monotonic()-start:.2f}s")


def short(tokenizer):
    messages = [
        dict(role="system", content="Explain the reasoning and give a working Python example."),
        dict(role="user", content="How many ways are there to tile a 2 by 10 board with dominoes?"),
        dict(
            role="assistant",
            content=(
                "<think>At the left edge I can place a vertical domino, or two horizontal ones together. "
                "Those leave widths n-1 and n-2. The empty board counts as one tiling. "
                "For width one there is also exactly one choice.</think>\n\n"
                "Let f(n) count the tilings. The two disjoint cases give f(n) = f(n-1) + f(n-2), "
                "with f(0) = f(1) = 1.\n\n"
                "```python\na, b = 1, 1\nfor n in range(2, 11):\n    a, b = b, a + b\nprint(b)\n```\n"
                "The answer is 89."
            ),
        ),
    ]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
    assert len(ids) >= 128
    return torch.tensor(ids[:128]), torch.ones(128, dtype=torch.bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    generate(args.weights, *short(tokenizer), args.output)


if __name__ == "__main__":
    main()
