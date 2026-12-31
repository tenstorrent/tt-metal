# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LLaDA 1.5 text generation: chat messages in, text out, with every denoising step on device.

A request writes the prompt, the padding mask and the sampler's state, then replays one trace ``gen_length`` times.
Nothing is read back until the last step. The prompt is left-padded to ``input_length``, so one trace serves every
prompt and every ``block_length``.

``FastMode`` is an opt-in sampler that writes several tokens per step, and can reuse the prompt's keys and values between
steps. It has its own traces, and reads the answer back after every step to know when to stop.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast

import ttnn
from models.experimental.llada15.tt.fast_sampler import FastSampler
from models.experimental.llada15.tt.prompt_kv import PromptKV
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


@dataclass(frozen=True)
class FastMode:
    """Settings of the fast mode; see ``FastSampler``. Text differs from the reference unless ``threshold`` is above 1."""

    threshold: float
    end_tokens_last: bool = False
    prompt_refresh: int = 1  # the prompt is recomputed every this many steps; 1 is every step, no reuse

    def __post_init__(self):
        if self.prompt_refresh < 1:
            raise ValueError(f"prompt_refresh is {self.prompt_refresh}; it counts steps, from 1")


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
        self.fast_sampler = FastSampler(
            mesh_device, ccl_manager=ccl_manager, gen_length=gen_length, end_token_ids=END_TOKEN_IDS
        )

        # The trace reads these buffers; each request rewrites them in place.
        self._rope = rope_tables(config, input_length + gen_length, device=mesh_device)
        self._prompt = self._prompt_tensor([], on_host=False)
        self._mask = self._mask_tensor(0, on_host=False)
        self._trace = None
        self._fast_traces = {}
        # The generated positions' rows, and what a full step leaves for the short steps after it.
        start, end = input_length, input_length + gen_length
        self._gen_rope = tuple(
            ttnn.slice(t, [0, 0, start, 0], [1, 1, end, config.head_dim], memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for t in self._rope
        )
        self._prompt_kv = [
            PromptKV(
                num_local_heads=config.n_heads // mesh_device.shape[1],
                head_dim=config.head_dim,
                prompt_length=input_length,
                total_length=end,
                dtype=precision.activations,
                mesh_device=mesh_device,
            )
            for _ in range(config.n_layers)
        ]
        self.forwards = 0  # of the last request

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

    def start(self, prompt_ids: Sequence[int], *, block_length: int, fast: FastMode | None = None) -> None:
        """Write a request's inputs: the prompt, its padding mask and an all-masked answer."""
        if not 0 < len(prompt_ids) <= self.input_length:
            raise ValueError(f"prompt has {len(prompt_ids)} tokens; the limit is {self.input_length}")
        if MASK_TOKEN_ID in prompt_ids:
            raise ValueError("prompt contains the mask token")
        ttnn.copy_host_to_device_tensor(self._prompt_tensor(prompt_ids, on_host=True), self._prompt)
        ttnn.copy_host_to_device_tensor(self._mask_tensor(len(prompt_ids), on_host=True), self._mask)
        if fast is None:
            self.sampler.reset(block_length=block_length)
        else:
            self.fast_sampler.reset(
                block_length=block_length, threshold=fast.threshold, end_tokens_last=fast.end_tokens_last
            )

    def _step(self) -> None:
        self._full_step(self.sampler)

    def _full_step(self, sampler: LLaDASampler, prompt_kv: list[PromptKV] | None = None) -> None:
        total = self.input_length + self.gen_length
        ids = ttnn.reshape(ttnn.concat([self._prompt, sampler.token_ids()], dim=-1), (1, total))
        mask = self._mask
        if prompt_kv is not None:  # ttnn's attention takes its mask from DRAM only
            mask = ttnn.to_memory_config(mask, ttnn.DRAM_MEMORY_CONFIG)
        sampler.step(
            self.transformer.forward(
                ids, rope=self._rope, mask=mask, gen_length=self.gen_length, prompt_kv=prompt_kv
            )
        )

    def _short_step(self, sampler: LLaDASampler) -> None:
        total = self.input_length + self.gen_length
        sampler.step(
            self.transformer.forward(
                ttnn.reshape(sampler.token_ids(), (1, self.gen_length)),
                rope=self._gen_rope,
                mask=ttnn.slice(
                    self._mask,
                    [0, 0, self.input_length, 0],
                    [1, 1, total, total],
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,  # ttnn's attention takes its mask from there only
                ),
                gen_length=self.gen_length,
                prompt_kv=self._prompt_kv,
            )
        )

    def step(self) -> None:
        """Queue one denoising step. Compiles and captures the trace on first use, without touching the request."""
        if self._trace is None:
            self._trace = self._capture(self._step, self.sampler)
        ttnn.execute_trace(self.mesh_device, self._trace, cq_id=0, blocking=False)

    def fast_step(self, step: int = 0, prompt_refresh: int = 1) -> None:
        """``step`` for step number ``step`` of a request started with a ``FastMode``."""
        if prompt_refresh == 1:
            kind = "full"
        else:
            kind = "store" if step % prompt_refresh == 0 else "short"
        if kind not in self._fast_traces:
            # A capture runs its step, so it would leave the other kinds' keys and values wrong: "store" comes first in
            # every request, and "short" only reads them.
            sampler = self.fast_sampler
            run = {
                "full": lambda: self._full_step(sampler),
                "store": lambda: self._full_step(sampler, self._prompt_kv),
                "short": lambda: self._short_step(sampler),
            }[kind]
            self._fast_traces[kind] = self._capture(run, sampler)
        ttnn.execute_trace(self.mesh_device, self._fast_traces[kind], cq_id=0, blocking=False)

    def _capture(self, run: Callable[[], None], sampler: LLaDASampler):
        state = [sampler.tokens, sampler.step_index]
        saved = [ttnn.clone(tensor) for tensor in state]
        run()
        for before, tensor in zip(saved, state):
            ttnn.copy(before, tensor)
            ttnn.deallocate(before)
        trace = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        run()
        ttnn.end_trace_capture(self.mesh_device, trace, cq_id=0)
        return trace

    def generated_ids(self) -> list[int]:
        """The answer so far, read from the first chip. Waits for the queued steps."""
        return self._read_ids(self.sampler)

    def _read_ids(self, sampler: LLaDASampler) -> list[int]:
        return to_torch(sampler.tokens).flatten()[: self.gen_length].long().tolist()

    def generate(
        self, prompt_ids: Sequence[int], *, block_length: int = 256, fast: FastMode | None = None
    ) -> list[int]:
        """The ``gen_length`` generated ids. ``block_length`` below ``gen_length`` fills blocks from left to right."""
        self.start(prompt_ids, block_length=block_length, fast=fast)
        if fast is not None:
            return self._generate_fast(fast.prompt_refresh)
        for _ in range(self.gen_length):
            self.step()
        self.forwards = self.gen_length
        return self.generated_ids()

    def _generate_fast(self, prompt_refresh: int) -> list[int]:
        # The read costs far less than the forward that queueing a step ahead of it would waste.
        for step in range(self.gen_length):
            self.fast_step(step, prompt_refresh)
            self.forwards = step + 1
            ids = self._read_ids(self.fast_sampler)
            if MASK_TOKEN_ID not in ids:
                break
        return ids

    def __call__(
        self, messages: list[dict[str, str]], *, block_length: int = 256, fast: FastMode | None = None
    ) -> str:
        return self.decode(self.generate(self.encode(messages), block_length=block_length, fast=fast))

    def release(self) -> None:
        """Free the traces. Call before closing the mesh."""
        for trace in (self._trace, *self._fast_traces.values()):
            if trace is not None:
                ttnn.release_trace(self.mesh_device, trace)
        self._trace = None
        self._fast_traces = {}
