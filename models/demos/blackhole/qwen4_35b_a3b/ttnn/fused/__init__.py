# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 fused decode kernels over ``ttnn.generic_op`` (B2-QSA). Minimal package init: ``program`` (generic_op helpers, copied from main's
``qwen38_flash_next/ttnn/fused/program.py`` with KERNEL_ROOT pointed here) and ``registry`` (verbatim). Sub-packages register on import."""

from . import program  # noqa: F401
