# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Deprecated compatibility shim — use ``ttml.models.qwen3.hf_format`` (or ``Qwen3.hf_spec`` / ``ttml.formats.hf``)."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ttml.formats.hf import LoadResult

from . import hf_format
from .hf_format import load_from_safetensors, patch_hf_config

warnings.warn(
    "ttml.models.qwen3.safetensors_loader is deprecated; import from ttml.models.qwen3.hf_format "
    "or use Qwen3.hf_spec() with ttml.formats.hf instead",
    DeprecationWarning,
    stacklevel=2,
)


def export_hf_model(model, config, out_dir, hf_source_dir=None) -> str:
    """Deprecated wrapper — call ``ttml.formats.hf.export`` directly."""
    from ttml.formats import hf as hf_format

    warnings.warn(
        "ttml.models.qwen3.safetensors_loader.export_hf_model is deprecated; use ttml.formats.hf.export instead",
        DeprecationWarning,
        stacklevel=2,
    )
    return str(hf_format.export(model, out_dir, hf_source_dir=hf_source_dir, spec=(type(model), config)))


__all__ = [
    "LoadResult",
    "export_hf_model",
    "load_from_safetensors",
    "patch_hf_config",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        return getattr(hf_format, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
