# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Greedy next tokens of a prompt from the layer-streamed CPU oracle on the real checkpoint.

    python -m models.demos.deepseek_v3_d_p.reference.mistral_large_4.run_prompt \
        --prompt "The capital of France is" --max-new-tokens 1

Every generated token is a pass over all layers that re-reads each layer's attention weights and
the routed experts the new tokens select, so a token costs minutes, not milliseconds. One layer's
weights are resident at a time. Progress is printed per layer with a timestamp.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4.block import ml4_layer_streamed_forward
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.ffn import ml4_final_logits


def _log(message: str) -> None:
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="/mnt/models/mistralai/Mistral-Large-4-1T-A52B")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--chat", action="store_true", help="wrap the prompt as one user turn of the chat template")
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    if args.chat:
        token_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}], tokenize=True, add_generation_prompt=True
        )
        token_ids = list(token_ids["input_ids"] if hasattr(token_ids, "keys") else token_ids)
    else:
        token_ids = [tokenizer.bos_token_id] + tokenizer(args.prompt, add_special_tokens=False)["input_ids"]
    _log(f"STAGE prompt tokens {token_ids}")

    checkpoint = ML4Checkpoint(args.checkpoint, dtype=torch.float32)
    dims = checkpoint.dims
    alpha = checkpoint.lerope_alpha()
    final_norm, lm_head = checkpoint.final_norm(), checkpoint.lm_head()
    _log(f"STAGE checkpoint {checkpoint.identity} open, {dims.num_layers} layers, LM head read")

    states, new_tokens, generated = None, token_ids, []
    with torch.no_grad():
        for step in range(args.max_new_tokens):
            started = layer_started = time.monotonic()

            def on_layer(layer, result):
                nonlocal layer_started
                now = time.monotonic()
                rms = result.output.pow(2).mean().sqrt().item()
                _log(f"STAGE step {step} layer {layer} done in {now - layer_started:.1f} s, output RMS {rms:.4f}")
                layer_started = now

            hidden = checkpoint.embedding(torch.tensor([new_tokens]))
            output, states = ml4_layer_streamed_forward(
                dims, checkpoint.layer, hidden, lerope_alpha=alpha, states=states, on_layer=on_layer
            )
            logits = ml4_final_logits(dims, output[:, -1:], final_norm, lm_head)[0, 0]
            top = logits.topk(5)
            candidates = [
                (tokenizer.decode([index]), round(value, 3))
                for value, index in zip(top.values.tolist(), top.indices.tolist())
            ]
            _log(f"STAGE step {step} done in {time.monotonic() - started:.1f} s; top-5 next tokens {candidates}")
            new_tokens = [top.indices[0].item()]
            generated += new_tokens
    _log(f"RESULT generated token ids {generated}: {tokenizer.decode(generated)!r}")


if __name__ == "__main__":
    main()
