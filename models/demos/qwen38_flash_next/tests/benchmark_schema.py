# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""benchmark result schema; measurements supplied by hardware tests."""

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class PrefillBenchmarkResult:
    tokens: int
    layers: int
    chunk_size: int
    sparse_moe: bool
    traced: bool
    ttft_ms: Optional[float] = None
    prefill_ms: Optional[float] = None
    tokens_per_second: Optional[float] = None
    peak_memory_bytes: Optional[int] = None
    pcc: Optional[float] = None
    validated: bool = False

    def to_dict(self):
        return asdict(self)
