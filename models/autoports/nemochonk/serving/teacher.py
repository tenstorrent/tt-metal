# SPDX-License-Identifier: Apache-2.0
"""Observe unmodified host sampler inputs and advance a recorded trajectory."""

import json

import numpy as np
import torch

from .trajectory import digest

VOCAB = 262144
PLAN = "teacher_plan.json"


def filename(root, index):
    return root / f"teacher_{index:03d}.f32"


class Replay:
    """One live request at a time. Reject any unrelated or reordered input."""

    def __init__(self, root):
        self.root = root
        self.plan = json.loads((root / PLAN).read_text())
        self.next = 0
        self.slot = None
        self.output = []
        self.position = 0

    def is_argmax_invariant(self):
        return False

    def update_state(self, batch_update):
        if batch_update is None:
            return
        if batch_update.moved:
            raise ValueError("Unexpected request movement during serial teacher replay")
        for index in batch_update.removed:
            if self.slot != index or self.position != len(self.output):
                raise ValueError("Incomplete or unrelated teacher request removed")
            self.slot = None
        for index, params, prompt, running in batch_update.added:
            # vLLM can replace a completed slot without emitting a removal.
            replacing = index == self.slot and self.position == len(self.output)
            if (self.slot is not None and not replacing) or self.next >= len(self.plan) or running:
                raise ValueError("Unexpected simultaneous, extra or resumed teacher request")
            row = self.plan[self.next]
            if prompt is None or digest(list(prompt)) != row["prompt_sha256"]:
                raise ValueError("Wrong teacher prompt")
            self.output = row["output"]
            if params.max_tokens != len(self.output) or params.temperature != 0 or not params.ignore_eos:
                raise ValueError("Wrong teacher sampling settings")
            self.path = filename(self.root, self.next)
            self.path.touch(exist_ok=False)
            self.position = 0
            self.slot = index
            self.next += 1
        self.batch = batch_update.batch_size

    def apply(self, logits):
        if self.slot is None or self.position >= len(self.output):
            raise ValueError("Sampler ran outside the recorded span")
        if logits.shape != (self.batch, VOCAB) or not 0 <= self.slot < self.batch:
            raise ValueError(f"Unexpected sampler shape {logits.shape}, slot {self.slot} of {self.batch}")
        values = logits[self.slot].detach().float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite teacher logits")
        with self.path.open("ab") as stream:
            stream.write(values.tobytes())
        result = logits.clone()
        result[self.slot].fill_(-torch.inf)
        result[self.slot, self.output[self.position]] = 0
        self.position += 1
        return result


class ScheduledReplay(Replay):
    """Bridge TT's temporary row eviction without ending a logical teacher request.

    TTInputBatch registers the cached request's actual sampling parameters and
    mutable output list on every add. An idle scheduling frame can evict a
    request after a host draw. The very next add must restore those exact
    objects with the full forced prefix, or the measurement is invalid.
    """

    def __init__(self, root):
        super().__init__(root)
        self.paused = False

    def update_state(self, batch_update):
        if batch_update is None:
            return
        if self.paused:
            if (
                batch_update.batch_size != 1
                or batch_update.moved
                or batch_update.removed
                or len(batch_update.added) != 1
            ):
                raise ValueError("Expected a single resumed teacher")
            index, params, prompt, running = batch_update.added[0]
            if (
                index != self.slot
                or params is not self.params
                or running is not self.history
                or prompt != self.prompt
                or running != self.output[: self.position]
                or params.max_tokens != len(self.output)
                or params.temperature != 0
                or not params.ignore_eos
            ):
                raise ValueError("Resumed teacher state or token history differs")
            self.paused = False
            return
        if (
            self.slot is not None
            and 0 < self.position < len(self.output)
            and not batch_update.batch_size
            and not batch_update.added
            and not batch_update.moved
            and list(batch_update.removed) == [self.slot]
        ):
            self.paused = True
            return
        super().update_state(batch_update)
        if batch_update.added:
            _, self.params, prompt, self.history = batch_update.added[0]
            self.prompt = list(prompt)

    def apply(self, logits):
        if self.paused:
            raise ValueError("Unexpected sample in an idle scheduler frame")
        return super().apply(logits)
