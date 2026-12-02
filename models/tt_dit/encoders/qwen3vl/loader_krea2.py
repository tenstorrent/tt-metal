# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Krea-2 text encoder: the Qwen3-VL-4B language model bundled in the Krea-2-Turbo repo (`text_encoder/`),
layers 0..34, with the raw hidden states (no final norm) after layers 1, 4, ..., 34 stacked into 12 taps.

Mirrors `reference/krea2/encoder.py` `Qwen3VLConditioner`: a fixed system/user prefix is put before each
prompt, the text is padded to 512 + 34 - 5 = 541 tokens, the 5 assistant-suffix tokens are appended after the
padding (so the attention mask has a hole between prompt and suffix), and the 34 prefix rows are dropped.
Positions follow the reference's (HF `get_rope_index`) mask cumsum, so the suffix continues right after the
last prompt token. Sequence parallelism rejects masks, so the decoder runs tensor-parallel only.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open

import ttnn

from ...parallel.config import EncoderParallelConfig
from ...parallel.manager import CCLManager
from ...utils import cache, tensor
from .model_qwen3vl import Qwen3VlTextEncoder

SUBFOLDER = "text_encoder"
TOKENIZER_SUBFOLDER = "tokenizer"
MAX_LENGTH = 512
# hidden_states[i] of the reference is the output of decoder layer i - 1.
SELECT_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
TAP_LAYERS = tuple(i - 1 for i in SELECT_LAYERS)
NUM_LAYERS = max(TAP_LAYERS) + 1  # 35 of the checkpoint's 36: the last layer feeds no tap
PROMPT_PREFIX = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
)
PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
PREFIX_TOKENS = 34
SUFFIX_TOKENS = 5
_CHECKPOINT_PREFIX = "language_model."


def krea2_text_config(snapshot: str | os.PathLike) -> dict:
    return json.loads((Path(snapshot) / SUBFOLDER / "config.json").read_text())["text_config"]


def _rope_params(config: dict) -> tuple[float, list[int]]:
    params = config.get("rope_parameters") or config.get("rope_scaling") or {}
    theta = params.get("rope_theta", config.get("rope_theta"))
    return float(theta), list(params["mrope_section"])


def load_krea2_text_state_dict(snapshot: str | os.PathLike) -> dict[str, torch.Tensor]:
    """The `language_model.*` sub-tree, layers [0, NUM_LAYERS), prefix stripped (read lazily)."""
    path = Path(snapshot) / SUBFOLDER / "model.safetensors"
    layer_re = re.compile(rf"^{re.escape(_CHECKPOINT_PREFIX)}layers\.(\d+)\.")
    state: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if not key.startswith(_CHECKPOINT_PREFIX):
                continue
            match = layer_re.match(key)
            if match is not None and int(match.group(1)) >= NUM_LAYERS:
                continue
            state[key[len(_CHECKPOINT_PREFIX) :]] = handle.get_tensor(key)
    logger.info(f"Krea-2 text encoder: {len(state)} tensors from {path}")
    return state


def tokenize_krea2(tokenizer, suffix_tokenizer, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids and attention mask `[B, 546]` exactly as the reference builds them (mask has a hole)."""
    text = [PROMPT_PREFIX + p for p in prompts]
    suffix = suffix_tokenizer(text=[PROMPT_SUFFIX] * len(text), return_tensors="pt")
    inputs = tokenizer(
        text,
        truncation=True,
        return_length=False,
        return_overflowing_tokens=False,
        padding="max_length",
        max_length=MAX_LENGTH + PREFIX_TOKENS - SUFFIX_TOKENS,
        return_tensors="pt",
    )
    input_ids = torch.cat([inputs["input_ids"], suffix["input_ids"]], dim=1)
    mask = torch.cat([inputs["attention_mask"].bool(), suffix["attention_mask"].bool()], dim=1)
    return input_ids, mask


def load_krea2_tokenizers(snapshot: str | os.PathLike):
    """The reference's two tokenizers: `AutoTokenizer` for the prompt, `Qwen2TokenizerFast` for the suffix."""
    from transformers import AutoTokenizer

    try:
        from transformers import Qwen2TokenizerFast as SuffixTokenizer
    except ImportError:
        SuffixTokenizer = AutoTokenizer

    path = str(Path(snapshot) / TOKENIZER_SUBFOLDER)
    return (
        AutoTokenizer.from_pretrained(path, max_length=MAX_LENGTH),
        SuffixTokenizer.from_pretrained(path, max_length=MAX_LENGTH),
    )


def build_krea2_text_encoder(
    snapshot: str | os.PathLike,
    *,
    mesh_device: ttnn.MeshDevice,
    parallel_config: EncoderParallelConfig,
    ccl_manager: CCLManager,
    is_fsdp: bool = False,
) -> Qwen3VlTextEncoder:
    config = krea2_text_config(snapshot)
    rope_theta, mrope_section = _rope_params(config)
    encoder = Qwen3VlTextEncoder(
        vocab_size=config["vocab_size"],
        hidden_size=config["hidden_size"],
        intermediate_size=config["intermediate_size"],
        hidden_act=config.get("hidden_act", "silu"),
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=config["num_attention_heads"],
        num_key_value_heads=config["num_key_value_heads"],
        rms_norm_eps=config["rms_norm_eps"],
        rope_theta=rope_theta,
        mrope_section=mrope_section,
        head_dim=config["head_dim"],
        activation_layers=TAP_LAYERS,
        device=mesh_device,
        parallel_config=parallel_config,
        ccl_manager=ccl_manager,
        is_fsdp=is_fsdp,
        high_fidelity_linears=True,
    )
    weights = Path(snapshot) / SUBFOLDER / "model.safetensors"
    cache.load_model(
        encoder,
        model_name=f"krea2_text_encoder_{cache.checkpoint_id(weights)}",
        subfolder=f"text_encoder_L{NUM_LAYERS}",
        parallel_config=parallel_config,
        mesh_shape=tuple(mesh_device.shape),
        mesh_device=mesh_device,
        is_fsdp=is_fsdp,
        get_torch_state_dict=lambda: load_krea2_text_state_dict(snapshot),
    )
    return encoder


class Krea2TextEncoder:
    """`encode(prompts) -> (taps [B, 512, 12, 2560] bf16, mask [B, 512] bool)` on the host, like the reference.

    The decoder runs on `mesh_device` with TP on `tp_axis` and is replicated on the other axis; every chip ends
    up with the full taps. `encode_device` returns them on the device instead.
    """

    def __init__(
        self,
        snapshot: str | os.PathLike,
        *,
        mesh_device: ttnn.MeshDevice,
        tp_axis: int = 0,
        num_links: int = 2,
        topology: ttnn.Topology = ttnn.Topology.Ring,
        ccl_manager: CCLManager | None = None,
    ) -> None:
        from ...parallel.config import ParallelFactor

        self._device = mesh_device
        self._tokenizer, self._suffix_tokenizer = load_krea2_tokenizers(snapshot)
        parallel_config = EncoderParallelConfig(
            tensor_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[tp_axis], mesh_axis=tp_axis)
        )
        self._ccl_manager = ccl_manager or CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
        self.encoder = build_krea2_text_encoder(
            snapshot, mesh_device=mesh_device, parallel_config=parallel_config, ccl_manager=self._ccl_manager
        )

    def tokenize(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        return tokenize_krea2(self._tokenizer, self._suffix_tokenizer, prompts)

    def encode_device(self, input_ids: torch.Tensor, mask: torch.Tensor) -> list[ttnn.Tensor]:
        """One sequence (`[1, 546]` ids and mask): the 12 taps `[1, 546, 2560]` bf16, replicated on every chip,
        prefix rows included (slice `[:, 34:]` to match the reference's output rows)."""
        assert input_ids.shape[0] == 1 and mask.shape == input_ids.shape
        cos, sin = self.encoder.create_rope_tensors(1, input_ids.shape[1], mask)
        tt_ids = ttnn.from_torch(input_ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self._device)
        tt_mask = tensor.from_torch(mask, device=self._device)
        pos = (tensor.bf16_tensor(cos, device=self._device), tensor.bf16_tensor(sin, device=self._device))
        taps = self.encoder.forward(tt_ids, attention_mask=tt_mask, pos_embeds=pos)
        for t in (tt_ids, tt_mask, *pos):
            ttnn.deallocate(t)
        return taps

    def encode_device_compact(self, input_ids: torch.Tensor, mask: torch.Tensor) -> tuple[list[ttnn.Tensor], int]:
        """One sequence with the mask hole removed: the valid tokens only (prefix, prompt, suffix), causal, no mask,
        positions 0..n-1 (= the mask cumsum of the valid rows). Every valid row's result equals the masked run's,
        since no valid query attends a padded key. Padded after the suffix to a tile multiple (causal: no effect).
        Returns the 12 taps `[1, n_pad, 2560]` replicated, and n (the valid token count)."""
        assert input_ids.shape[0] == 1 and mask.shape == input_ids.shape
        ids = input_ids[:, mask[0]]
        n = ids.shape[1]
        n_pad = -(-n // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        pad_id = int(input_ids[0, ~mask[0]][0]) if bool((~mask).any()) else 0
        ids = torch.cat([ids, torch.full((1, n_pad - n), pad_id, dtype=ids.dtype)], dim=1)
        cos, sin = self.encoder.create_rope_tensors(1, n_pad, None)
        tt_ids = ttnn.from_torch(ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self._device)
        pos = (tensor.bf16_tensor(cos, device=self._device), tensor.bf16_tensor(sin, device=self._device))
        taps = self.encoder.forward(tt_ids, attention_mask=None, pos_embeds=pos)
        for t in (tt_ids, *pos):
            ttnn.deallocate(t)
        return taps, n

    def encode(self, prompts: list[str], *, compact: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """`compact` runs only the valid tokens (see `encode_device_compact`); the padded rows of the output are then
        zeros rather than the reference's (unused, masked) values."""
        input_ids, mask = self.tokenize(prompts)
        outputs = []
        for b in range(len(prompts)):
            ids_b, mask_b = input_ids[b : b + 1], mask[b : b + 1]
            if compact:
                taps, n = self.encode_device_compact(ids_b, mask_b)
            else:
                taps = self.encode_device(ids_b, mask_b)
            host = torch.stack([tensor.to_torch(t, mesh_axes=[None, None, None]) for t in taps], dim=2)
            for t in taps:
                ttnn.deallocate(t)
            if compact:
                full = torch.zeros(1, ids_b.shape[1], *host.shape[2:], dtype=host.dtype)
                full[:, mask_b[0]] = host[:, :n]
                host = full
            outputs.append(host[:, PREFIX_TOKENS:])
        return torch.cat(outputs, dim=0), mask[:, PREFIX_TOKENS:]
