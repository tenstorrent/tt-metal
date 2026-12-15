# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Deprecated compatibility shim — use ``ttml.models.nanogpt.hf_format`` (or ``NanoGPT.hf_spec`` / ``ttml.formats.hf``)."""

from __future__ import annotations

import warnings
from typing import Any

from .hf_format import load_from_safetensors, load_gpt2_from_safetensors, patch_hf_config

warnings.warn(
    "ttml.models.nanogpt.safetensors_loader is deprecated; import from ttml.models.nanogpt.hf_format "
    "or use NanoGPT.hf_spec() with ttml.formats.hf instead",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "LoadResult",
    "load_from_safetensors",
    "load_gpt2_from_safetensors",
    "patch_hf_config",
]


def __getattr__(name: str) -> Any:
    if name == "LoadResult":
        from ttml.formats.hf import LoadResult

        return LoadResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
