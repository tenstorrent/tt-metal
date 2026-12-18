# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One serial diagnostic trajectory. No request-supplied paths or token overrides."""

import json
import os
from pathlib import Path

import numpy as np
import torch


class Teacher:
    def __init__(self, vllm_config, device, is_pin_memory):
        self.root = Path(os.environ["INKLING_HTTP_REPLAY"])
        manifest = json.loads((self.root / "inputs.json").read_text())
        self.vocab = manifest["vocab"]
        self.records = manifest["records"]
        self.next = 0
        self.active = None

    def is_argmax_invariant(self):
        return False

    def update_state(self, batch_update):
        if batch_update is None:
            return
        for slot, params, prompt, generated in batch_update.added:
            index = (params.extra_args or {}).get("inkling_replay")
            if index is None:
                continue
            # TT can temporarily evict the row between prefill and
            # decode. Its cached request retains the running output
            # list. A new request can never resume an existing stream.
            if self.active is not None and generated is self.running:
                record = self.records[self.next]
                if (
                    slot != 0
                    or batch_update.batch_size != 1
                    or index != self.next
                    or params is not self.params
                    or params.temperature != 0
                    or not params.ignore_eos
                    or params.max_tokens != len(self.active)
                    or list(prompt) != record["prompt_token_ids"]
                    or list(generated) != self.active[: self.cursor]
                ):
                    raise ValueError(
                        f"Invalid replay reattachment at {self.next}:{self.cursor} with {len(generated)} committed tokens"
                    )
                print("Replay reattached", self.next, self.cursor, flush=True)
                continue
            if self.active is not None or slot or batch_update.batch_size != 1 or index != self.next:
                raise ValueError("Replay requests must be serial and in manifest order")
            record = self.records[index]
            if list(prompt) != record["prompt_token_ids"] or params.max_tokens != len(record["token_ids"]):
                raise ValueError(f"Wrong replay input at turn {index}")
            if params.temperature != 0 or not params.ignore_eos:
                raise ValueError("Replay requires greedy selection and the full response length")
            self.path = self.root / f"{index:05}.npy"
            self.temp = self.path.with_suffix(".partial")
            if self.temp.exists() or self.path.exists():
                raise FileExistsError(self.path)
            if generated:
                raise ValueError("New replay stream already has generated tokens")
            self.running = generated
            self.params = params
            self.active = record["token_ids"]
            self.cursor = 0
            self.scores = np.lib.format.open_memmap(
                self.temp, mode="w+", dtype=np.float32, shape=(len(self.active), self.vocab)
            )

    def apply(self, logits):
        if self.active is None:
            return logits
        if tuple(logits.shape) != (1, self.vocab) or logits.device.type != "cpu":
            raise ValueError(f"Unexpected replay batch {tuple(logits.shape)} on {logits.device}")
        row = logits[0]
        if not torch.isfinite(row).all():
            raise FloatingPointError(f"Nonfinite server logits at turn {self.next} step {self.cursor}")
        # Copy before masking for the greedy sampler. The original prompt
        # and expected forced sequence are checked separately by the client.
        self.scores[self.cursor] = row.detach().float().numpy()
        row.fill_(-torch.inf)
        row[self.active[self.cursor]] = 0
        self.cursor += 1
        if self.cursor == len(self.active):
            self.scores.flush()
            del self.scores
            self.temp.rename(self.path)
            self.active = None
            self.running = self.params = None
            self.next += 1
        return logits
