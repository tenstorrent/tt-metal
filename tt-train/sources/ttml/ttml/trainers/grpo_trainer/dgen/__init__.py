# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated weight staging and chunk address table utilities for GRPO training."""

from .kvm_weight_bridge import KvmWeightReceiver, KvmWeightSender, WeightTransferStats
from .weight_table import (
    DEFAULT_MAX_CHUNK_BYTES,
    WeightTableSummary,
    allocate_weight_pads,
    build_weight_kv_chunk_table,
    extract_weight_manifest,
    validate_weight_tensor,
)

__all__ = [
    "DEFAULT_MAX_CHUNK_BYTES",
    "KvmWeightReceiver",
    "KvmWeightSender",
    "WeightTransferStats",
    "allocate_weight_pads",
    "build_weight_kv_chunk_table",
    "extract_weight_manifest",
    "validate_weight_tensor",
]
