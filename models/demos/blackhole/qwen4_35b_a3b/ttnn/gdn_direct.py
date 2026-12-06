# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn F-GDN P-A: drop the three layout-glue programs around ``gdn_step`` in the plain decode path (default OFF).

``QWEN4_GDN_DIRECT`` is a bitmask (``0`` = off = the old chain; ``7`` = all three):

* ``HC``   (1) the HC read (``gr_read``) writes the block straight into the in-projection's activation shard  -> no ``to_memory_config`` before the matmul
* ``PROJ`` (2) ``gdn_step`` reads the in-projection's sharded output as is                                       -> no ``to_memory_config`` to L1 interleaved
* ``OUT``  (4) ``gdn_step`` writes straight into the out-projection's activation shard                           -> no ``to_memory_config`` before the matmul

Same kernels, same math, only the memory configs differ, so the hidden state, the candidates and the GDN states must be bit-identical to flag-off
(``tests/perf/model/p3_compare.py cmp``).  Only ``GdnShard.mixer`` (the plain step) uses ``PROJ`` / ``OUT``; the MTP mixers keep the interleaved
path (``shift.up`` / ``ttnn.add`` need it).  ``HC`` also works for them: ``GdnShard.project`` takes an already-sharded block as is.

L1 budget owners: ``OUT`` needs ONE persistent output buffer in the out-projection's activation shard (``[1,1,32,1024]`` bf16 over the 16 shard cores =
4 KB per core), SHARED by every GDN layer of a model through ``BuildContext.shared`` (a per-layer buffer would be 30 x 4 KB = 120 KB on those 16
cores, against ~11-16 KB of headroom).  ``HC`` / ``PROJ`` add no persistent L1 (the block and the projection are transient and replace the copies).
"""

from __future__ import annotations

import os

ENV = "QWEN4_GDN_DIRECT"
HC, PROJ, OUT = 1, 2, 4


def flags() -> int:
    """The bitmask (default 0 = off); a value outside 0..7 raises."""
    v = int(os.environ.get(ENV, "0") or "0", 0)
    if not 0 <= v <= HC | PROJ | OUT:
        raise ValueError(f"{ENV} must be a bitmask 0..7 (1 hc, 2 proj, 4 out), got {v}")
    return v
