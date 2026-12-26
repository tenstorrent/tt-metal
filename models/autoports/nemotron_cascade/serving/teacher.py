# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Explicit diagnostic for replaying one fixed sequence of requests on a separate server."""

import json
from pathlib import Path

from ..tt.generator_vllm import PromptCascadeForCausalLM


class Trajectory:
    """Record the real next-token distribution before imposing the teacher token."""

    def __init__(self, plan, output):
        self.plan = iter(plan)
        self.output = output
        self.case = None
        self.index = 0

    def prompt(self, ids, start, end, final):
        import torch

        if self.case is None:
            self.case = next(self.plan)
            self.index = 0
            self.start = start
        if self.index or ids.shape[0] != 1 or start != self.start:
            raise ValueError("Expected one continuous teacher prompt")
        prompt = self.case["prompt"]
        if not 0 <= start < end <= len(prompt) or bool(final) != (end == len(prompt)):
            raise ValueError("Teacher prompt length or final prefill mask changed")
        if not torch.equal(ids[0, :end].int(), torch.tensor(prompt[:end], dtype=torch.int32)):
            raise ValueError("Input differs from the recorded teacher prompt")
        self.start = end

    def check_input(self, tokens, start_pos):
        if self.case is None or not self.index:
            raise RuntimeError("Unexpected teacher decode")
        pos = len(self.case["prompt"]) + self.index - 1
        if start_pos.numel() != 1 or start_pos.item() != pos:
            raise ValueError("Teacher decode position mismatch")
        if tokens.numel() != 1 or tokens.item() != self.case["reply"][self.index - 1]:
            raise ValueError("Plugin did not feed the prior teacher output")

    def force(self, logits):
        import torch

        if logits.shape != (1, 1, 131072) or self.case is None:
            raise ValueError("Teacher requires one full-vocabulary logit vector")
        raw = logits.detach().cpu()
        encoded = raw.bfloat16()
        if not torch.isfinite(raw).all() or not torch.equal(encoded.float(), raw):
            raise ValueError("Refusing to truncate or record non-finite logits")
        self.output.write(encoded.view(torch.uint16).numpy().tobytes())
        reply = self.case["reply"]
        forced = logits.new_full(logits.shape, -float("inf"))
        forced[0, 0, reply[self.index]] = 0
        self.index += 1
        if self.index == len(reply):
            self.output.flush()
            self.case = None
        return forced


class TeacherCascadeForCausalLM(PromptCascadeForCausalLM):
    """Used only by validate.sh replay, never registered for ordinary requests."""

    def __init__(self, generator):
        super().__init__(generator)
        self.plan = Path("teacher-plan.jsonl").open()
        self.output = Path("teacher-logits.bf16").open("xb")
        self.teacher = Trajectory(map(json.loads, self.plan), self.output)

    def prefill_forward(self, tokens, start_pos, prompt_lens, page_table, kv_cache, **kwargs):
        if kwargs.get("sampling_params") is not None:
            raise ValueError("Diagnostic requests must use the host logprobs path")
        (final,) = kwargs["prefill_sampling_mask"]
        (start,) = start_pos
        (end,) = prompt_lens
        self.teacher.prompt(tokens, int(start), int(end), final)
        logits = super().prefill_forward(tokens, start_pos, prompt_lens, page_table, kv_cache, **kwargs)
        return self.teacher.force(logits) if final else logits

    def decode_forward(self, tokens, start_pos, page_table, kv_cache, **kwargs):
        if kwargs.get("sampling_params") is not None:
            raise ValueError("Teacher requests require host logits")
        self.teacher.check_input(tokens, start_pos)
        logits = super().decode_forward(tokens, start_pos, page_table, kv_cache, **kwargs)
        return self.teacher.force(logits)

    def release_persistent_capture(self):
        try:
            self.output.close()
            self.plan.close()
        finally:
            super().release_persistent_capture()
