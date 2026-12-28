# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3.1 adds a sparse index to the hybrid Kimi K3 table."""

from models.demos.deepseek_v3_d_p.tests.prefill_cases import kimi_k3

INDEXED = True
TABLE_LAYERS = kimi_k3.TABLE_LAYERS
hybrid_cache = kimi_k3.hybrid_cache
