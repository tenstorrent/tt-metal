# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 CPU oracle and host checkpoint reader.

``ML4Dims`` (torch-free) is imported eagerly. The oracle and the reader load on first use, so
importing this package, or its ``config`` module, does not load the CPU reference stack.
"""

from models.demos.deepseek_v3_d_p.reference.mistral_large_4.config import ML4Dims

_LAZY = {
    "ML4Checkpoint": "checkpoint",
    "AttentionResult": "attention",
    "AttentionState": "attention",
    "KVLatent": "attention",
    "ml4_attention": "attention",
    "ml4_attention_state": "attention",
    "ml4_dense_ffn": "ffn",
    "ml4_final_logits": "ffn",
    "ml4_moe": "ffn",
    "ml4_route": "ffn",
    "LayerResult": "block",
    "ml4_decoder_layer": "block",
    "ml4_decoder_layer_state": "block",
    "ml4_layer_streamed_forward": "block",
}

__all__ = ["ML4Dims", *_LAZY]


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(f"{__name__}.{_LAZY[name]}"), name)
