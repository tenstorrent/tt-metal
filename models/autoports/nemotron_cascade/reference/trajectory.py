# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixed teacher-forcing trajectory, with tool outputs excluded from scoring."""

import argparse
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

if __package__:
    from .goldens import Checkpoint
    from .streaming import streamed_block
else:
    from goldens import Checkpoint
    from streaming import streamed_block


def trajectory(tokenizer, length):
    # Deterministic simulated code reviews with distinct task numbers and inputs.
    rng = random.Random(1138)
    messages = [dict(role="system", content="Review each Python function. Run the given test and explain the result.")]
    for i in range(length // 100 + 1):
        start, step, count = rng.randrange(-50, 50), rng.randrange(2, 9), rng.randrange(3, 50)
        stop = start + step * count
        name = f"series_{i}"
        total = sum(range(start, stop, step))
        messages.extend(
            [
                dict(
                    role="user",
                    content=f"What should {name}() return? Test the last endpoint.\n"
                    f"```python\ndef {name}():\n    return sum(range({start}, {stop}, {step}))\n```",
                ),
                dict(
                    role="assistant",
                    content="I'll compare the generated sequence with the endpoint.",
                    tool_calls=[
                        dict(
                            name="python",
                            arguments=dict(code=f"print({name}(), list(range({start}, {stop}, {step}))[-1])"),
                        )
                    ],
                ),
                dict(role="tool", content=f"{total} {stop-step}"),
                dict(
                    role="assistant",
                    content=f"Python excludes the stop value, so the final term is {stop} - {step} = {stop-step}. "
                    f"There are ({stop} - ({start})) // {step} = {count} terms. Multiplying their mean by the count gives "
                    f"({start} + {stop-step}) * {count} // 2 = {total}. The test returned the same result.\n"
                    f"```python\nassert {name}() == {total}\nassert {stop} not in range({start}, {stop}, {step})\n```",
                ),
            ]
        )
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor(encoded.input_ids[:length])
    assert ids.numel() == length
    allowed = torch.ones(length + 1, dtype=torch.bool)
    import re

    spans = iter(re.finditer(r"<\|im_start\|>tool\n.*?<\|im_end\|>\n", text, re.S))
    span = next(spans)
    for i, (start, end) in enumerate(encoded.offset_mapping[: length + 1]):
        if start >= span.end():
            span = next(spans, None)
            if span is None:
                break
        if end > span.start():
            allowed[i] = False
    # Logit i predicts token i+1.
    return ids, allowed[1:]


@torch.inference_mode()
def generate(weights, output, tokens, score_mask, positions, checkpoint=None):
    start = time.monotonic()
    model = Checkpoint(weights)
    if len(tokens) > model.config.max_position_embeddings:
        raise ValueError("Trajectory exceeds model context")
    resume = 0
    if checkpoint and checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if not torch.equal(tokens, state["tokens"]) or state["snapshot"] != str(weights.resolve()):
            raise ValueError("Checkpoint belongs to a different trajectory or model")
        resume, x = state["resume"], state["x"]
        del state
        print(f"Resuming at layer {resume}", flush=True)
    else:
        x = F.embedding(tokens, model.weight("backbone.embeddings.weight"))
    for i, kind in enumerate(model.config.layers_block_type):
        if i < resume:
            continue
        layer = model.block(i)
        streamed_block(layer, x)
        del layer
        if not all(torch.isfinite(part).all() for part in x.split(8192)):
            raise ArithmeticError(f"nonfinite layer {i}")
        if checkpoint and kind == "full_attention":
            tmp = checkpoint.with_suffix(".partial")
            torch.save(dict(resume=i + 1, x=x, tokens=tokens, snapshot=str(weights.resolve())), tmp)
            tmp.replace(checkpoint)
        print(f"{i:2d} {kind:<16} elapsed={time.monotonic()-start:.2f}s", flush=True)
    logits = model.logits(x[positions])
    if not torch.isfinite(logits).all():
        raise ArithmeticError("nonfinite logits")
    torch.save(dict(tokens=tokens, positions=positions, logits=logits, score_mask=score_mask[positions]), output)
    print(f"{output} generated in {time.monotonic()-start:.2f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--steps", type=int, default=384)
    parser.add_argument("--checkpoint", type=Path, help="Atomic restart after each full-attention block")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    length = args.context + args.steps
    tokens, mask = trajectory(tokenizer, length)
    positions = torch.arange(args.context - 1, length)
    print(f"{length} tokens, scoring {mask[positions].sum().item()} rows")
    generate(args.weights, args.output, tokens, mask, positions, args.checkpoint)


if __name__ == "__main__":
    main()
