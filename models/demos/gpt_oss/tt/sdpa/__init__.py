# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gpt-oss's chunked (resumed-prefill) SDPA with a K split as a model-local ttnn.generic_op op (see op.py)."""

from .op import chunked_scaled_dot_product_attention, chunked_sdpa_ksplit, plan

__all__ = ["chunked_scaled_dot_product_attention", "chunked_sdpa_ksplit", "plan"]
