# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3 MoE helpers.

Routed + shared MoE layers run on ``TtMoEBlockFfn`` (``ttnn.experimental.moe_block``) via ``tt/mlp.py``.
``activation.py`` holds the clamped gpt-oss SwiGLU used by ``DenseMLP`` (dense layers 0-2).
"""
