# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Test-only GLM chat input and greedy output head for decode via prefill."""

from pathlib import Path

import torch
from tokenizers import Tokenizer

from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_stage_device import _raw, _token_rows
from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import load_tensors
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter


class GreedyChat:
    def __init__(self, eps: float):
        checkpoint = Path(GLM54Adapter().hf_model_path)
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        weights = load_tensors(checkpoint, {"norm": "model.norm.weight", "head": "lm_head.weight"})
        self.norm, self.head = weights["norm"].float(), weights["head"].float()
        self.eps = eps
        self.stop_ids = {self.tokenizer.token_to_id(t) for t in ("<|endoftext|>", "<|user|>", "<|observation|>")}

    def prompt(self, country: str, background: str = "") -> list[int]:
        # GLM-5.3 single-turn format, thinking closed. The FP8 checkpoint omits the chat template.
        return self.tokenizer.encode(
            f"[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>{background}"
            f"What is the capital of {country}?<|assistant|><think></think>"
        ).ids

    def next_token(self, mesh, hidden, start: int, end: int) -> int:
        # A full replay is contiguous across SP shards. Rewound tails stay on the first shard.
        assert 0 <= start < end <= hidden.shape[-2] * (mesh.shape[0] if start == 0 else 1)
        row = _token_rows(mesh, _raw(hidden))[end - start - 1]
        normed = torch.nn.functional.rms_norm(row, self.norm.shape, self.norm, self.eps)
        logits = self.head @ normed
        assert torch.isfinite(logits).all()
        return int(logits.argmax())

    def complete(self, tokens: list[int]) -> bool:
        return tokens[-1] in self.stop_ids or self.tokenizer.decode(tokens).rstrip().endswith((".", "!", "?"))
