# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 on a mesh from ``FunctionalLayer``: 78 layers, 106 passes, prefill of one user, decode of all users together.

The correctness path, see ``functional_decoder.py``.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.glm54.reference.checkpoint_layout import PREFIX
from models.demos.glm54.reference.weights import Checkpoint
from models.demos.glm54.tt.functional_decoder import (
    TILE,
    CacheLayout,
    DampGate,
    DecodeInputs,
    FunctionalLayer,
    Ops,
    PrefillInputs,
    StepInputs,
    copied,
)


class FunctionalModel(LightweightModule):
    """``cache``: a folder for the converted weights (about 0.8 TB for the full model with bfp8 experts). ``layers``: a part of
    the layers, see ``GLM54Config.layer_passes``. ``max_seq`` is rounded up to whole prefill chunks of ``chunk`` tokens.
    """

    def __init__(
        self,
        device,
        checkpoint: Checkpoint,
        *,
        max_seq: int,
        chunk: int = 1024,
        users: int = 1,
        cache: Path | None = None,
        layers: Collection[int] | None = None,
        **dtypes,
    ):
        cfg = self.cfg = checkpoint.cfg
        self.users = users
        self.device, chips = device, device.shape[0] * device.shape[1]
        self.layout = CacheLayout(chips, ttnn.core.roundup(max_seq, chunk), chunk // chips)
        at = lambda name: None if cache is None else Path(cache) / name
        read = lambda name: checkpoint.read([name])[name]
        self.ops = Ops(device, cfg, ttnn.bfloat16, at("model"))
        # the embedding is split over the hidden size, the head over the vocabulary (filled up to whole tiles per chip)
        self.embedding = self.ops.weight("embedding", lambda: read(PREFIX + "embed_tokens.weight"), shard=3)
        self.embedding = ttnn.to_layout(self.embedding, ttnn.ROW_MAJOR_LAYOUT)
        self.norm = self.ops.weight("norm", lambda: read(PREFIX + "norm.weight"))

        def head() -> torch.Tensor:
            weight = read("lm_head.weight").t()
            return torch.nn.functional.pad(weight, (0, -weight.shape[1] % (TILE * self.ops.chips)))

        self.head = self.ops.weight("head", head, shard=3)
        self.gates = [DampGate(device, *checkpoint.gate(cycle)) for cycle in range(cfg.loop_cycles)]
        self.passes = cfg.layer_passes(layers)
        self.layers = {}
        for layer in sorted({p.layer for p in self.passes}):
            weights = checkpoint.lazy_layer(layer)
            name = at(f"layer{layer:02d}")
            self.layers[layer] = FunctionalLayer(
                device, cfg, layer, weights, layout=self.layout, users=users, cache=name, **dtypes
            )
            logger.info(f"GLM-5.4: layer {layer} of {cfg.num_hidden_layers} is on the device")

    def tokens(self, ids: torch.Tensor, on_device: bool = True) -> ttnn.Tensor:
        """ids [S] -> [1, S] on every chip"""
        ids = ids.reshape(1, -1).to(torch.int32)
        return copied(ids, self.device, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, on_device)

    def run(self, tokens: ttnn.Tensor, step: StepInputs, on_pass=None) -> ttnn.Tensor:
        """-> the output of the last layer [1, 1, S, hidden]"""
        x = ttnn.embedding(tokens, self.embedding, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        x = cycle_input = self.ops.gather(ttnn.reshape(x, (1, 1, tokens.shape[-1], x.shape[-1])), dim=3)
        cycle = None
        for p in self.passes:
            if p.cycle is not None and p.cycle != cycle:
                cycle, cycle_input = p.cycle, x
            shared = self.layers[p.topk_from].selection if p.topk_from != p.layer else None
            x = self.layers[p.layer].forward(x, step, p.cycle or 0, shared)
            if p.gate_after is not None:
                x = self.gates[p.gate_after].forward(cycle_input, x)
            if on_pass is not None:
                on_pass(p, x)
        return x

    def logits(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """-> [1, 1, S, vocab / chips], each chip its part of the vocabulary"""
        return self.ops.linear(self.ops.norm(x, self.norm, self.cfg.rms_norm_eps), self.head, dtype=ttnn.float32)

    def prefill(self, ids: torch.Tensor, start: int, on_pass=None, user: int = 0) -> ttnn.Tensor:
        """ids [S] of a user's chunk at ``start``, filled up to a whole chunk -> the output of the last layer"""
        step = PrefillInputs.build(self.device, self.cfg, start, self.layout, user)
        ids = torch.nn.functional.pad(ids, (0, self.layout.chunk - ids.numel()))
        return self.run(self.tokens(ids), step, on_pass)

    def decode(self, tokens: Sequence[int], positions: Sequence[int]) -> torch.Tensor:
        """One token of each user, position -1 for a user without one -> logits [users, vocab], without a trace"""
        step = DecodeInputs.build(self.device, self.cfg, positions, self.layout)
        return self.read_rows(self.every_logit(self.run(self.tokens(torch.tensor(tokens)), step)))

    def row_logits(self, x: ttnn.Tensor, row: int) -> torch.Tensor:
        """-> logits [vocab] of one row on the host. The row is an input of the matmul, so each row uses the same program."""
        pick = torch.zeros(1, 1, 1, x.shape[2])
        pick[0, 0, 0, row] = 1.0
        return self.read_rows(self.every_logit(self.ops.linear(copied(pick, self.device), x)))[0]

    def every_logit(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, 1, S, hidden] -> logits for the whole vocabulary on every chip, in row-major layout"""
        return ttnn.to_layout(self.ops.gather(self.logits(x), dim=3), ttnn.ROW_MAJOR_LAYOUT)

    def read_rows(self, logits: ttnn.Tensor) -> torch.Tensor:
        """-> [S, vocab], from the first chip"""
        return ttnn.to_torch(ttnn.get_device_tensors(logits)[0])[0, 0, :, : self.cfg.vocab_size]

    def to_host(self, logits: ttnn.Tensor) -> torch.Tensor:
        """-> [S, vocab]"""
        parts = [ttnn.to_torch(chip) for chip in ttnn.get_device_tensors(logits)]
        return torch.cat(parts, dim=-1)[0, 0, :, : self.cfg.vocab_size]

    def forward(self, ids: torch.Tensor, start: int, on_pass=None) -> torch.Tensor:
        """The prefill chunk at ``start``, ids [S] -> logits [S, vocab] on the host. ``on_pass(layer_pass, x)`` sees the output
        of every layer pass."""
        return self.to_host(self.logits(self.prefill(ids, start, on_pass)))[: ids.numel()]

    def generate(self, prompt: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Greedy: (the prompt's logits [S, vocab], the new ids [steps])"""
        chunk = self.layout.chunk
        logits = torch.cat([self.forward(ids, n * chunk) for n, ids in enumerate(prompt.split(chunk))])
        new = [int(logits[-1].argmax())]
        for start in range(len(prompt), len(prompt) + steps - 1):
            new.append(int(self.decode(new[-1:], [start])[0].argmax()))
        return logits, torch.tensor(new)


class DecodeTrace:
    """One decode step as a trace: a call writes the tokens and positions into fixed buffers and replays the step."""

    def __init__(self, model: FunctionalModel):
        """Compiles and captures a step without tokens, so no cache changes."""
        self.model, device = model, model.device
        self.step = DecodeInputs.build(device, model.cfg, [-1] * model.users, model.layout)
        self.tokens = model.tokens(torch.zeros(model.users))
        model.every_logit(model.run(self.tokens, self.step))
        self.trace = ttnn.begin_trace_capture(device, cq_id=0)
        self.step.set_masks()
        self.logits = model.every_logit(model.run(self.tokens, self.step))
        ttnn.end_trace_capture(device, self.trace, cq_id=0)

    def __call__(self, tokens: Sequence[int], positions: Sequence[int]) -> torch.Tensor:
        """As ``FunctionalModel.decode``"""
        model = self.model
        ttnn.copy_host_to_device_tensor(model.tokens(torch.tensor(tokens), on_device=False), self.tokens)
        self.step.move(model.device, model.cfg, positions)
        ttnn.execute_trace(model.device, self.trace, cq_id=0, blocking=True)
        return model.read_rows(self.logits)

    def release(self) -> None:
        ttnn.release_trace(self.model.device, self.trace)
