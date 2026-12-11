# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The routed expert FFN of gpt-oss's routed prefill as a ttnn.generic_op op (op.py), running the
unified_routed_expert_ffn device kernels copied into ./kernels."""

from .op import unified_routed_expert_moe

__all__ = ["unified_routed_expert_moe"]
