# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The row-indexed combine of gpt-oss's routed prefill as a ttnn.generic_op op (op.py), running the
post_combine_reduce device kernels copied into ./kernels."""

from .op import post_combine_reduce

__all__ = ["post_combine_reduce"]
