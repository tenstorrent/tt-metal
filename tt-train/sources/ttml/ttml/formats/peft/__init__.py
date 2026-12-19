# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""LoRA adapters between ttml and HuggingFace PEFT (``adapter_config.json`` + ``adapter_model.safetensors``).

Built on ``ttml.formats`` (:class:`~ttml.formats.FormatSpec` / :class:`~ttml.formats.WeightRule`) and
``ttml.distributed_checkpointing``'s public canonical API, with no private DCP or ``formats.hf`` imports.

A model's HF spec (``Llama.hf_spec``, ``Qwen3.hf_spec``, ...) declares which HF tensors each base weight holds as row
blocks, and any invertible row transforms (e.g. :class:`~ttml.formats.RopePermute`: ``W = M @ W_hf``). A LoRA layer
adapts one such weight:

- With ``LoraBlocks`` (``ttml.modules.LoraBlocks``) each adapted projection has its own adapter: ``A``
  (``[n*r, in]``) stacks their ``A_i``, and ``B`` (``[out, r]``) holds each ``B_i`` in its projection's rows (zero for
  unadapted projections).
- Without, the layer has one adapter over all its rows: its projections share ``A``, which PEFT gives each of them a
  copy of. Reading such an adapter back requires the copies to be equal.

``B``'s rows are mapped by the same linear row transforms as the base weight, since
``M @ W_hf + s * B @ A == M @ (W_hf + s * M^-1 @ B @ A)``. Rules that map more than linear row blocks (1-D norms,
3-D stacked experts, ``Transpose`` Conv1D weights, ``AddOffset``, embeddings, or raw non-``/weight`` parameters)
cannot hold a PEFT linear adapter.
"""

from __future__ import annotations

from ._reader import load_peft
from ._spec import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    PEFT_PREFIX,
    LoraLayer,
    _adapted_weight,
    _check_config,
    _lora_layers,
    adapter_config,
    lora_layers,
    lora_targets,
    lora_to_peft,
    peft_keys,
    peft_to_lora,
    with_peft_prefix,
)
from ._writer import _write_adapter, export_peft, export_peft_from_checkpoint

__all__ = [
    "ADAPTER_CONFIG_NAME",
    "ADAPTER_WEIGHTS_NAME",
    "LoraLayer",
    "PEFT_PREFIX",
    "adapter_config",
    "export_peft",
    "export_peft_from_checkpoint",
    "load_peft",
    "lora_layers",
    "lora_targets",
    "lora_to_peft",
    "peft_keys",
    "peft_to_lora",
    "with_peft_prefix",
]
