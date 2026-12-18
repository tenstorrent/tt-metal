# SPDX-License-Identifier: Apache-2.0
"""vLLM repetition, frequency and presence parameters for a resident history."""

import numpy as np
import torch

from .reference import VOCAB

PROMPT = 1 << 31


def initial_history(capacity, params, prompts, outputs, tokens, positions):
    """One row per compact decode slot, excluding its as-yet-unconsumed token."""
    n = len(tokens)
    if not 1 <= n <= capacity <= 16 or len(positions) != n:
        raise ValueError("Invalid penalty history dimensions")
    controls = np.zeros((16, 4), dtype=np.float32)
    if (outputs is None) != (prompts is None):
        raise ValueError("Prompt and output histories must arrive together")
    counts = None
    for row, (token, pos) in enumerate(zip(tokens.flatten().tolist(), torch.as_tensor(positions).flatten().tolist())):
        if pos < 0:
            continue
        presence = params.presence_penalty[row]
        frequency = params.frequency_penalty[row]
        repetition = params.repetition_penalty[row]
        if (presence, frequency, repetition) == (0, 0, 1):
            continue
        if outputs is None or min(len(outputs), len(prompts)) < n:
            raise ValueError("Missing decode histories for active penalties")
        if counts is None:
            counts = np.zeros((4, capacity, VOCAB // 4), dtype=np.uint32)
        if repetition <= 0 or not np.isfinite((presence, frequency, repetition)).all():
            raise ValueError(f"Invalid penalties at row {row}")
        # vLLM CPU multiplies positive logits by a rounded FP32 reciprocal.
        controls[row] = presence, frequency, repetition, np.float32(1) / np.float32(repetition)
        prompt = prompts[row].numpy()
        output = outputs[row].numpy()
        prompt = prompt[prompt != -1]
        output = output[output != -1]
        if not len(output) or output[-1] != token or len(prompt) + len(output) != pos + 1:
            raise ValueError(f"Inconsistent history at row {row}, position {pos}")
        if any(len(x) and (x.min() < 0 or x.max() >= VOCAB) for x in (prompt, output)):
            raise ValueError(f"Invalid token at row {row}")
        # The leading dimension is TP rank. Each shard sees its local IDs.
        width = VOCAB // 4
        counts[prompt // width, row, prompt % width] = PROMPT
        prefix = output[:-1]
        np.add.at(counts, (prefix // width, row, prefix % width), 1)
    return controls, counts
