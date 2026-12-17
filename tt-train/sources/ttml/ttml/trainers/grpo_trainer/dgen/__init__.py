# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""TT-D-Gen integration for GRPO RL training (zero-MPI weight & rollout transport).

- :mod:`.weight_table`: maps fixed-address DRAM-interleaved weight staging pads
  onto ``ttnn.experimental.disaggregation.KvChunkAddressTable`` protobufs so
  unmodified ``tt-d-gen`` ``kv_manager`` transfers model weights directly chip-to-chip
  via DRISC ``DmkDeviceIO`` + Mooncake ``TransferEngine``.
"""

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
    "WeightTableSummary",
    "allocate_weight_pads",
    "build_weight_kv_chunk_table",
    "extract_weight_manifest",
    "validate_weight_tensor",
]
