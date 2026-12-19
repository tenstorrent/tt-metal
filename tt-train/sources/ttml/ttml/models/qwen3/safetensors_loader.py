# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Deprecated compatibility shim — use ``ttml.models.qwen3.hf_format`` (or ``Qwen3.hf_spec`` / ``ttml.formats.hf``)."""

from __future__ import annotations

import os
import warnings
from functools import partial

import ml_dtypes

from .hf_format import _build_hf_spec, load_from_safetensors, patch_hf_config

warnings.warn(
    "ttml.models.qwen3.safetensors_loader is deprecated; import from ttml.models.qwen3.hf_format "
    "or use Qwen3.hf_spec() with ttml.formats.hf instead",
    DeprecationWarning,
    stacklevel=2,
)


def export_hf_model(model, config, out_dir, hf_source_dir=None, *, dtype=ml_dtypes.bfloat16) -> str:
    """Deprecated wrapper — call ``ttml.formats.hf.export`` directly.

    Defaults to ``dtype=ml_dtypes.bfloat16`` and ignores a non-existent *hf_source_dir* to preserve the legacy
    ``export_hf_model`` contract.
    """
    from ttml.formats import hf

    warnings.warn(
        "ttml.models.qwen3.safetensors_loader.export_hf_model is deprecated; use ttml.formats.hf.export instead",
        DeprecationWarning,
        stacklevel=2,
    )
    source_dir = hf_source_dir if (hf_source_dir is not None and os.path.isdir(hf_source_dir)) else None
    return str(hf.export(model, out_dir, hf_source_dir=source_dir, dtype=dtype, spec=partial(_build_hf_spec, config)))


__all__ = [
    "export_hf_model",
    "load_from_safetensors",
    "patch_hf_config",
]
