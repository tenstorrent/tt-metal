# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Accuracy guard of the benchmark: output tokens and logit PCC of every run against a golden file.

Golden file (torch.save of a dict, FORMAT):

  {
    "format": "qwen38-flash-next-golden/v1",
    "source": "HF reference" | "bench --record-golden" | ...,
    "model": HF repo id, "revision": HF revision,
    "cases": {
      <input length T>: {
        "input_ids": LongTensor [users, T],       prompt of each golden user
        "tokens":    LongTensor [users, n_out],   greedy continuation: tokens[:, 0] follows the prompt
        "logits":    {step: Tensor [users, vocab]} logits that produce tokens[:, step]; step 0 is the prefill's
                                                   last position, step k the k-th decode step (any subset)
      }, ...
    }
  }

`users` may be fewer than the benchmark's batch (e.g. a single golden prompt): the guard checks the golden users
only, and repeats the last one up to the batch (never up to the 32 chips: a smaller batch runs only its users).

The guard teacher-forces: the benchmark feeds tokens[:, step] as the next input, so every decode step sees the
golden prefix and its logits stay comparable to the golden ones after a first token mismatch. The timing does
not depend on which token is fed. Token match is argmax(logits) == tokens[:, step].
"""

from pathlib import Path

import torch

FORMAT = "qwen38-flash-next-golden/v1"


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    denom = a.norm() * b.norm()
    return float((a @ b) / denom) if denom > 0 else float(torch.equal(a, b))


def load(path):
    golden = torch.load(Path(path), map_location="cpu", weights_only=False)
    if golden.get("format") != FORMAT:
        raise ValueError(f"{path}: format {golden.get('format')!r}, expected {FORMAT!r}")
    golden["cases"] = {int(t): case for t, case in golden["cases"].items()}
    return golden


class Guard:
    """Accuracy check of one benchmark run (one prefill + its decode steps) against a golden case."""

    def __init__(self, case, batch, min_pcc):
        self.case = case
        self.users = case["input_ids"].shape[0]
        assert self.users <= batch, f"golden has {self.users} users, the batch {batch}"
        self.batch = batch
        self.min_pcc = min_pcc
        self.n_tokens = case["tokens"].shape[1]
        self.pccs = {}  # step -> worst-user PCC
        self.matches = []  # per step: [users] bool

    def input_ids(self):
        """[batch, T]: the golden prompts, the last one repeated up to the batch."""
        ids = self.case["input_ids"]
        return torch.cat([ids, ids[-1:].expand(self.batch - self.users, -1)]) if self.users < self.batch else ids

    def next_tokens(self, step):
        """[batch]: the teacher-forced input of decode step step + 1 (the golden token at step)."""
        tok = self.case["tokens"][:, step]
        return torch.cat([tok, tok[-1:].expand(self.batch - self.users)]) if self.users < self.batch else tok

    def check(self, step, logits):
        """logits [batch, vocab] of step (0 = prefill)."""
        if step >= self.n_tokens:
            return
        mine = logits[: self.users].float()
        self.matches.append((mine.argmax(-1) == self.case["tokens"][:, step]).tolist())
        ref = self.case["logits"].get(step)
        if ref is not None:
            self.pccs[step] = min(pcc(mine[u], ref[u].float()) for u in range(self.users))

    def result(self):
        steps = len(self.matches)
        per_step = [all(m) for m in self.matches]
        first_mismatch = next((s for s, ok in enumerate(per_step) if not ok), None)
        worst = min(self.pccs.values()) if self.pccs else None
        return {
            "users": self.users,
            "steps_checked": steps,
            "token_match_rate": sum(sum(m) for m in self.matches) / max(1, steps * self.users),
            "first_token_mismatch_step": first_mismatch,
            "prefill_pcc": self.pccs.get(0),
            "min_pcc": worst,
            "pcc_by_step": {str(s): v for s, v in sorted(self.pccs.items())},
            "min_pcc_threshold": self.min_pcc,
            "passed": worst is None or worst >= self.min_pcc,
        }


class Recorder:
    """Records a run as a golden case (free-running greedy), for comparing later runs to this one."""

    def __init__(self, input_ids, logit_steps):
        self.input_ids = input_ids.clone()
        self.logit_steps = set(logit_steps)
        self.tokens = []
        self.logits = {}

    def add(self, step, logits):
        self.tokens.append(logits.argmax(-1))
        if step in self.logit_steps:
            self.logits[step] = logits.to(torch.bfloat16).clone()

    def case(self):
        return {"input_ids": self.input_ids, "tokens": torch.stack(self.tokens, dim=1), "logits": self.logits}


def save(path, cases, source, model=None, revision=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": FORMAT, "source": source, "model": model, "revision": revision, "cases": cases}, path)
