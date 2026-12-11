# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 CPU oracle and host checkpoint reader, both read from the model's one config
(``reference/mistral_large_4_config.py``). They load on first use, so importing this package does not load the CPU
reference stack.
"""

_LAZY = {
    "ML4Checkpoint": "checkpoint",
    "AttentionResult": "attention",
    "AttentionState": "attention",
    "KVLatent": "attention",
    "ml4_attention": "attention",
    "ml4_attention_state": "attention",
}

__all__ = [*_LAZY]


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(f"{__name__}.{_LAZY[name]}"), name)
