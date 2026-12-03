# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""LEAN_PY (P.66): the per-layer Python glue trimmed (host only; the same ops, the same order, the same bytes), the
only path since CU.1. ``ON[0]`` is read on the hot path by tt/moe_block_v2_adapter.py (MoE code, left as is);
every other reader was folded in CU.3."""

from __future__ import annotations

ON = [True]
