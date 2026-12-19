# SPDX-License-Identifier: Apache-2.0
"""Derive serial HTTP histories from the immutable FP32 teacher inputs."""

import torch

from ..report_accuracy import load
from .teacher import VOCAB
from .trajectory import digest


def schedule(profile):
    # Match adapter ingress. In a session the last prompt row directly
    # predicts the first scored token. For a cold prefix it is unscored.
    if profile.snapshots:
        yield "short", 128, 129
    else:
        yield "short", 0, 1
        yield "short", 128, 128
    for name, start in (("long_32768", 32768), ("agent_33811", 33811)):
        yield name, start, start + int(bool(profile.snapshots))
    if profile.name == "extended":
        yield "long_245248", 245248, 245249
    if profile.name == "million":
        yield "long_1048064", 1048064, 1048064


def manifest(tokens, key, start, prompt, context):
    ids = tokens["input_ids"]
    stop = (0 if key == "short" else start) + 512
    if ids.ndim != 1 or len(ids) != stop or stop > context or prompt - 1 not in (start, start - 1):
        raise ValueError("Changed reference or impossible prompt size")
    if not 0 < prompt <= stop or ids.dtype not in (torch.int64, torch.int32) or not ((ids >= 0) & (ids < VOCAB)).all():
        raise ValueError("Expected vocabulary IDs")
    x = ids.tolist()
    # vLLM requires prompt + output <= context. If there is capacity,
    # emit one terminal ID after observing the last reference distribution.
    # This last ID is never fed back. At the context ceiling the last
    # possible predictor is at index context-2.
    end = min(stop, context - 1)
    output = x[prompt:] + ([2] if end == stop else [])
    assert len(output) == end - (prompt - 1)
    return dict(prompt=x[:prompt]), dict(
        task=key, turn=start, prompt_sha256=digest(x[:prompt]), output=output, stop=end
    )


def records(root, profile):
    for key, start, prompt in schedule(profile):
        yield manifest(load(root / key / "tokens.pt"), key, start, prompt, profile.context)
