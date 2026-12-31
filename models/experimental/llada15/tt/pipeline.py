# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LLaDA 1.5 text generation: chat messages in, text out, with every denoising step on device.

A request writes the prompt, the padding mask and the sampler's state, then replays one trace ``gen_length`` times.
Nothing is read back until the last step. The prompt is left-padded to ``input_length``, so one trace serves every
prompt and every ``block_length``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast

import ttnn
from models.experimental.llada15.tt.sampler import MASK_TOKEN_ID, LLaDASampler
from models.experimental.llada15.tt.transformer import (
    LOSSLESS,
    LLaDAConfig,
    LLaDATransformer,
    Precision,
    padding_mask,
    rope_tables,
)
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.tensor import from_torch, to_torch

EOS_TOKEN_ID = 126081  # also the pad token
EOT_TOKEN_ID = 126348  # ends a chat turn
END_TOKEN_IDS = (EOS_TOKEN_ID, EOT_TOKEN_ID)


def load_checkpoint(directory: Path, prefix: str = "") -> dict[str, torch.Tensor]:
    """Checkpoint tensors whose key starts with ``prefix``, without the prefix, in the stored dtype."""
    weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    keys_by_file = defaultdict(list)
    for key, file in weight_map.items():
        if key.startswith(prefix):
            keys_by_file[file].append(key)
    state = {}
    for file, keys in keys_by_file.items():
        with safe_open(directory / file, framework="pt") as tensors:
            state.update({key.removeprefix(prefix): tensors.get_tensor(key) for key in keys})
    return state


class LLaDAPipeline:
    """Reference sampling: temperature 0, no guidance, low-confidence remasking, one token per step.

    Open the mesh with a ``trace_region_size``; the first request compiles and captures the trace.
    """

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        checkpoint_dir: str | Path,
        *,
        input_length: int = 512,
        gen_length: int = 256,
        num_links: int = 2,
        topology: ttnn.Topology = ttnn.Topology.Ring,
        precision: Precision = LOSSLESS,
    ) -> None:
        checkpoint_dir = Path(checkpoint_dir)
        self.mesh_device = mesh_device
        self.input_length = input_length
        self.gen_length = gen_length
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint_dir)

        config = LLaDAConfig(precision=precision)
        ccl_manager = CCLManager(mesh_device, num_links=num_links, topology=topology)
        self.transformer = LLaDATransformer(config, mesh_device=mesh_device, ccl_manager=ccl_manager)
        self.transformer.load_torch_state_dict(load_checkpoint(checkpoint_dir, "model.transformer."))
        self.sampler = LLaDASampler(mesh_device, ccl_manager=ccl_manager, gen_length=gen_length)

        # The trace reads these buffers; each request rewrites them in place.
        self._rope = rope_tables(config, input_length + gen_length, device=mesh_device)
        self._prompt = self._prompt_tensor([], on_host=False)
        self._mask = self._mask_tensor(0, on_host=False)
        self._trace = None

    def _prompt_tensor(self, prompt_ids: Sequence[int], *, on_host: bool) -> ttnn.Tensor:
        padded = [EOS_TOKEN_ID] * (self.input_length - len(prompt_ids)) + list(prompt_ids)
        return from_torch(
            torch.tensor(padded).reshape(1, 1, 1, -1),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_axes=[None] * 4,
            on_host=on_host,
        )

    def _mask_tensor(self, prompt_length: int, *, on_host: bool) -> ttnn.Tensor:
        keep = torch.ones(self.input_length + self.gen_length)
        keep[: self.input_length - prompt_length] = 0
        return padding_mask(keep, device=self.mesh_device, on_host=on_host)

    def encode(self, messages: list[dict[str, str]]) -> list[int]:
        text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, token_ids: Sequence[int]) -> str:
        """Text up to the first end token. A mask token that was never replaced stays visible."""
        token_ids = list(token_ids)
        end = next((i for i, token in enumerate(token_ids) if token in END_TOKEN_IDS), len(token_ids))
        return self.tokenizer.decode(token_ids[:end], skip_special_tokens=False)

    def start(self, prompt_ids: Sequence[int], *, block_length: int) -> None:
        """Write a request's inputs: the prompt, its padding mask and an all-masked answer."""
        if not 0 < len(prompt_ids) <= self.input_length:
            raise ValueError(f"prompt has {len(prompt_ids)} tokens; the limit is {self.input_length}")
        if MASK_TOKEN_ID in prompt_ids:
            raise ValueError("prompt contains the mask token")
        ttnn.copy_host_to_device_tensor(self._prompt_tensor(prompt_ids, on_host=True), self._prompt)
        ttnn.copy_host_to_device_tensor(self._mask_tensor(len(prompt_ids), on_host=True), self._mask)
        self.sampler.reset(block_length=block_length)

    def _step(self) -> None:
        ids = ttnn.concat([self._prompt, self.sampler.token_ids()], dim=-1)
        ids = ttnn.reshape(ids, (1, self.input_length + self.gen_length))
        self.sampler.step(
            self.transformer.forward(ids, rope=self._rope, mask=self._mask, gen_length=self.gen_length)
        )

    def step(self) -> None:
        """Queue one denoising step. Compiles and captures the trace on first use, without touching the request."""
        if self._trace is None:
            state = [self.sampler.tokens, self.sampler.step_index]
            saved = [ttnn.clone(tensor) for tensor in state]
            self._step()
            for before, tensor in zip(saved, state):
                ttnn.copy(before, tensor)
                ttnn.deallocate(before)
            self._trace = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
            self._step()
            ttnn.end_trace_capture(self.mesh_device, self._trace, cq_id=0)
        ttnn.execute_trace(self.mesh_device, self._trace, cq_id=0, blocking=False)

    def generated_ids(self) -> list[int]:
        """The answer so far, read from the first chip. Waits for the queued steps."""
        return to_torch(self.sampler.tokens).flatten()[: self.gen_length].long().tolist()

    def generate(self, prompt_ids: Sequence[int], *, block_length: int = 256) -> list[int]:
        """The ``gen_length`` generated ids. ``block_length`` below ``gen_length`` fills blocks from left to right."""
        self.start(prompt_ids, block_length=block_length)
        for _ in range(self.gen_length):
            self.step()
        return self.generated_ids()

    def __call__(self, messages: list[dict[str, str]], *, block_length: int = 256) -> str:
        return self.decode(self.generate(self.encode(messages), block_length=block_length))

    def release(self) -> None:
        """Free the trace. Call before closing the mesh."""
        if self._trace is not None:
            ttnn.release_trace(self.mesh_device, self._trace)
            self._trace = None
