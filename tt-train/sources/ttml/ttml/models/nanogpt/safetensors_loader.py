# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Deprecated compatibility shim — use ``ttml.models.nanogpt.hf_format`` (or ``NanoGPT.hf_spec`` / ``ttml.formats.hf``)."""

from __future__ import annotations

import warnings

from .hf_format import load_from_safetensors, patch_hf_config

load_gpt2_from_safetensors = load_from_safetensors

warnings.warn(
    "ttml.models.nanogpt.safetensors_loader is deprecated; import from ttml.models.nanogpt.hf_format "
    "or use NanoGPT.hf_spec() with ttml.formats.hf instead",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "load_from_safetensors",
    "load_gpt2_from_safetensors",
    "patch_hf_config",
]
