# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 on a mesh from ``FunctionalLayer``: 78 layers, 106 passes, prefill and decode of one user.

The correctness path, see ``functional_decoder.py``: every chip holds a copy of the caches, so it is for short contexts.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.glm54.reference.checkpoint_layout import PREFIX
from models.demos.glm54.reference.weights import Checkpoint
from models.demos.glm54.tt.functional_decoder import TILE, DampGate, FunctionalLayer, Ops, StepInputs


class FunctionalModel(LightweightModule):
    """``cache``: a folder for the converted weights (about 0.8 TB for the full model with bfp8 experts). ``layers``: a part of
    the layers, see ``GLM54Config.layer_passes``."""

    def __init__(
        self,
        device,
        checkpoint: Checkpoint,
        *,
        max_seq: int,
        cache: Path | None = None,
        layers: Collection[int] | None = None,
        **dtypes,
    ):
        cfg = self.cfg = checkpoint.cfg
        self.device, self.max_seq = device, max_seq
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
            self.layers[layer] = FunctionalLayer(device, cfg, layer, weights, max_seq=max_seq, cache=name, **dtypes)
            logger.info(f"GLM-5.4: layer {layer} of {cfg.num_hidden_layers} is on the device")

    def embed(self, ids: torch.Tensor) -> ttnn.Tensor:
        """ids [S] -> [1, 1, S, hidden]"""
        tokens = ttnn.from_torch(
            ids.reshape(1, -1).to(torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.device),
        )
        x = ttnn.embedding(tokens, self.embedding, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        return self.ops.gather(ttnn.reshape(x, (1, 1, ids.numel(), x.shape[-1])), dim=3)

    def forward(self, ids: torch.Tensor, start: int, on_pass=None) -> torch.Tensor:
        """ids [S] at positions ``start``... -> logits [S, vocab] on the host. A prefill chunk (``start`` and ``S`` multiples
        of 32, or the last chunk) or one decode token. ``on_pass(layer_pass, x)`` sees the output of every layer pass.
        """
        step = StepInputs.build(self.device, self.cfg, start, ids.numel(), self.max_seq)
        x = cycle_input = self.embed(ids)
        cycle = None
        for p in self.passes:
            if p.cycle is not None and p.cycle != cycle:
                cycle, cycle_input = p.cycle, x
            shared = self.layers[p.topk_from].topk_mask if p.topk_from != p.layer else None
            x = self.layers[p.layer].forward(x, step, p.cycle or 0, shared)
            if p.gate_after is not None:
                x = self.gates[p.gate_after].forward(cycle_input, x)
            if on_pass is not None:
                on_pass(p, x)
        logits = self.ops.linear(self.ops.norm(x, self.norm, self.cfg.rms_norm_eps), self.head, dtype=ttnn.float32)
        parts = [ttnn.to_torch(chip) for chip in ttnn.get_device_tensors(logits)]
        return torch.cat(parts, dim=-1)[0, 0, :, : self.cfg.vocab_size]

    def generate(self, prompt: torch.Tensor, steps: int, chunk: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
        """Greedy: (the prompt's logits [S, vocab], the new ids [steps])"""
        logits = torch.cat([self.forward(ids, n * chunk) for n, ids in enumerate(prompt.split(chunk))])
        new = [int(logits[-1].argmax())]
        for start in range(len(prompt), len(prompt) + steps - 1):
            new.append(int(self.forward(torch.tensor(new[-1:]), start)[-1].argmax()))
        return logits, torch.tensor(new)
