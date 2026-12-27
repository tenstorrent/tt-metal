# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Quasar dtype resolution helpers for GPT-OSS (opt-in native MXFP4 / MXFP8P / MXFP8R).

By default, Quasar promotes both block-float formats (``bfloat8_b``, ``bfloat4_b``) to ``bfloat16``
(preserving the existing Quasar bring-up behavior). Opt-in environment switches allow targeting
native Quasar OCP microscaling (MX) formats:

  * ``QSR_NATIVE_MXFP4=1`` or ``QSR_BFP4_DTYPE=mxfp4``: map ``bfloat4_b`` (MoE experts) to ``ttnn.mxfp4``.
  * ``BF8_AS_MXFP8P=1`` or ``QSR_BFP8_DTYPE=mxfp8p``: map ``bfloat8_b`` to ``ttnn.mxfp8_e4m3``.
  * ``BF8_AS_MXFP8R=1`` or ``QSR_BFP8_DTYPE=mxfp8r``: map ``bfloat8_b`` to ``ttnn.mxfp8_e5m2``.
  * ``QSR_BFP4_DTYPE`` / ``QSR_BFP8_DTYPE`` also accept ``bf16``, ``mxfp8_e4m3``, ``mxfp8_e5m2``, ``mxint8``.
"""

from __future__ import annotations

import os

import ttnn

_DTYPE_ALIASES: dict[str, tuple[str, str]] = {
    "bf16": ("bfloat16", "bf16"),
    "bfloat16": ("bfloat16", "bf16"),
    "mxfp4": ("mxfp4", "mxfp4"),
    "mxfp8": ("mxfp8_e4m3", "mxfp8p"),
    "mxfp8p": ("mxfp8_e4m3", "mxfp8p"),
    "mxfp8_e4m3": ("mxfp8_e4m3", "mxfp8p"),
    "mxfp8r": ("mxfp8_e5m2", "mxfp8r"),
    "mxfp8_e5m2": ("mxfp8_e5m2", "mxfp8r"),
    "mxint8": ("mxint8", "mxint8"),
}

_MX_ATTRS = (
    "mxfp4",
    "mxfp8_e4m3",
    "mxfp8_e5m2",
    "mxfp6_e3m2",
    "mxfp6_e2m3",
    "mxint8",
    "mxint4",
    "mxint2",
)


def _flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes"}


def _resolve_alias(raw: str, env_name: str):
    key = raw.strip().lower()
    if key not in _DTYPE_ALIASES:
        valid = ", ".join(sorted(_DTYPE_ALIASES))
        raise ValueError(f"{env_name}={raw!r} is not recognized; expected one of: {valid}")
    attr, tag = _DTYPE_ALIASES[key]
    dtype = getattr(ttnn, attr, None)
    if dtype is None:
        raise RuntimeError(f"{env_name}={raw!r} requires ttnn.{attr}, which is not available in this build")
    return dtype, tag


def resolve_quasar_block_float_dtypes():
    """Return ``(bfp8_target, bfp4_target, bfp8_tag, bfp4_tag)`` for Quasar."""
    raw_bfp8 = os.environ.get("QSR_BFP8_DTYPE", "").strip()
    if raw_bfp8:
        bfp8_dtype, bfp8_tag = _resolve_alias(raw_bfp8, "QSR_BFP8_DTYPE")
    elif _flag("BF8_AS_MXFP8P"):
        bfp8_dtype, bfp8_tag = _resolve_alias("mxfp8p", "BF8_AS_MXFP8P")
    elif _flag("BF8_AS_MXFP8R"):
        bfp8_dtype, bfp8_tag = _resolve_alias("mxfp8r", "BF8_AS_MXFP8R")
    else:
        bfp8_dtype, bfp8_tag = ttnn.bfloat16, "bf16"

    raw_bfp4 = os.environ.get("QSR_BFP4_DTYPE", "").strip()
    if raw_bfp4:
        bfp4_dtype, bfp4_tag = _resolve_alias(raw_bfp4, "QSR_BFP4_DTYPE")
    elif _flag("QSR_NATIVE_MXFP4"):
        bfp4_dtype, bfp4_tag = _resolve_alias("mxfp4", "QSR_NATIVE_MXFP4")
    else:
        bfp4_dtype, bfp4_tag = ttnn.bfloat16, "bf16"

    return bfp8_dtype, bfp4_dtype, bfp8_tag, bfp4_tag


def resolve_quasar_dtype(dtype):
    """Map block-float weight dtype requests on Quasar according to the active env switches."""
    bfp8_dtype, bfp4_dtype, _, _ = resolve_quasar_block_float_dtypes()
    if dtype == ttnn.bfloat8_b:
        return bfp8_dtype
    if dtype == ttnn.bfloat4_b:
        return bfp4_dtype
    return dtype


def resolve_quasar_activation_dtype(dtype):
    """Map block-float activation / KV-cache requests on Quasar to bfloat16.

    SwiGLU scalar ops and SDPA/KV cache do not accept MXFP8/MXFP4 block-float outputs yet, so
    opt-in weight flags (``BF8_AS_MXFP8P``, ``BF8_AS_MXFP8R``, ``QSR_NATIVE_MXFP4``) apply to
    weight tensors while block-float activation and KV-cache requests stay in ``bfloat16``.
    Explicit native MX dtypes (e.g. ``ttnn.mxfp4`` from ``_align_mxfp4_input_a``) pass through.
    """
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        return ttnn.bfloat16
    return dtype


def quasar_cache_suffix() -> str:
    """Cache directory suffix isolating Quasar BF16 vs opt-in MX weight caches."""
    _, _, bfp8_tag, bfp4_tag = resolve_quasar_block_float_dtypes()
    if bfp8_tag == "bf16" and bfp4_tag == "bf16":
        return "_quasar_bf16"
    return f"_quasar_bfp8_{bfp8_tag}_bfp4_{bfp4_tag}"


def is_mx_dtype(dtype) -> bool:
    """True when ``dtype`` is one of Quasar's OCP microscaling (MX) data types."""
    if dtype is None:
        return False
    return any(dtype == getattr(ttnn, attr, None) for attr in _MX_ATTRS)
