# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Rank expert projections on a separate, fixed calibration conversation."""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .bfp import quantizer, self_test
from .goldens import Checkpoint
from .streaming import streamed_block

# No benchmark tasks, hidden states or teacher-forced accuracy prompts enter
# the selection. Include numerical reasoning, punctuation and source code.
DIALOGUE = [
    ("user", "How many independent readings are there in eight channels sampled once every 2 seconds for a minute?"),
    (
        "assistant",
        "Each channel yields 60 / 2 = 30 samples over a half-open interval. "
        "Across eight channels that gives 240 readings. Independence would require an assumption "
        "about the sensor noise and the underlying signal.",
    ),
    (
        "user",
        "Write a small Python function that groups samples by channel and computes their mean. "
        "The probe sometimes emits None when a measurement fails.",
    ),
    (
        "assistant",
        """I would skip missing measurements and omit a channel if it has no valid samples.

```python
from collections import defaultdict
from statistics import fmean


def channel_means(records):
    readings = defaultdict(list)
    for channel, value in records:
        if value is not None:
            readings[channel].append(value)
    return {key: fmean(values) for key, values in readings.items()}


assert channel_means([(0, 3), (1, None), (0, -1)]) == {0: 1.0}
assert channel_means([]) == {}
```

The function consumes an iterable once. It keeps each valid measurement until it finishes computing
the means. To keep memory proportional to the channel count, update a running sum and count instead.""",
    ),
    ("user", "What happens when the sequence of time stamps has a gap?"),
    (
        "assistant",
        "An arithmetic mean gives each valid reading the same weight. A time weighted mean "
        "would need the timestamps and an explicit rule for the gaps. For example, suppose the readings "
        "are 10 at zero seconds and 4 at eight seconds and we stop at ten seconds. Holding each reading "
        "constant until the next one gives (10 × 8 + 4 × 2) / 10 = 8.8, while the arithmetic mean is 7.",
    ),
]


@torch.inference_mode()
def calibrate(path, threads):
    torch.set_num_threads(threads)
    start = time.perf_counter()
    quantize = quantizer(threads)
    self_test(quantize)
    model = Checkpoint(path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    messages = [{"role": role, "content": text} for role, text in DIALOGUE]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
    hidden = torch.nn.functional.embedding(torch.tensor(ids), model.weight("backbone.embeddings.weight"))
    print("tokens", len(hidden), flush=True)
    scores = []
    for index, kind in enumerate(model.config.layers_block_type):
        layer = model.block(index)
        result = streamed_block(layer, hidden.clone())
        if kind == "moe":
            scale = result.norm(dim=-1)
            for name in ("up", "down"):
                attr = name + "_proj"
                routed = getattr(layer.mixer.experts, attr)
                shared = getattr(layer.mixer.shared_experts, attr).weight
                orig = (routed.data, shared.data)
                routed.data = quantize(routed)
                shared.data = quantize(shared)
                estimate = streamed_block(layer, hidden.clone())
                routed.data, shared.data = orig
                error = (estimate - result).norm(dim=-1) / scale
                assert torch.isfinite(error).all()
                scores.append((error.quantile(0.95).item(), index, name))
                del orig
            del routed, shared
            print("p95", scores[-2:], round(time.perf_counter() - start, 2), flush=True)
        hidden = result
        del layer
    assert len(scores) == 46
    print(json.dumps({"selected": sorted(scores)[:11], "seconds": time.perf_counter() - start}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    calibrate(args.checkpoint, args.threads)
