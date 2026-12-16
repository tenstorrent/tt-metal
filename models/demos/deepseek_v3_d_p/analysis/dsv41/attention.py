# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""DJ-like scheduling sensitivity in device ns per call. Evidence and scope in attention.md."""

from math import ceil

from models.demos.deepseek_v3_d_p.analysis.dsv41 import ops
from models.demos.deepseek_v3_d_p.analysis.dsv41.layouts import scenario


def times_ns(
    tokens: int, prefix: int = 0, *, lanes: int = 1, tp: int | None = None, cut: int | None = None, staged: bool = False
) -> dict[str, float]:
    """Replace sparse SDPA (L2–19 only) and source score times, leaving transfers outside intact."""
    source = scenario(tokens, prefix, lanes=lanes, tp=tp, cut=cut).stages[0].layers[2]
    rows = tokens * lanes // (16 if cut else 32)
    joint = rows * (tp or 1)
    heads = 64 // (tp or 1)

    # SP.2 synthetic off: window and four compressed chunks over three whole-token waves.
    # Project work across 32-head tiles. Assume late-chip saturation for the wave term.
    waves = ceil(joint / 110)
    chunks = min(4, ceil((prefix + tokens) / 256))
    wave_ns = (194900 + chunks * (409200 - 194900) / 4) * waves / 3 * ceil(heads / 32) / 2
    sdpa = source["sdpa"]
    picks = dict(sdpa.untimed)["selected KV pairs"]
    # SP.2 real in-chunk off as an effective pick throughput stress. Every head
    # partition still gathers its own window and records, even below 32 heads.
    if type(staged) is not bool:
        raise ValueError("expected boolean staging flag")
    # Interpolate L2 only as a sensitivity, holding endpoints beyond the probes.
    fraction = min(1, max(0, (prefix - 131072) / (1024000 - 131072)))
    anchor = 441400 + fraction * (544400 - 441400) if staged else 567900
    cluster_ns = anchor * picks / (256 * 512)
    traffic = ops.Work(
        read_bytes=joint * (heads * 1024 + 640 * 4 + 128 * 1024) + picks * 320, write_bytes=joint * heads * 1024
    )

    # IX.5 WD.6 fit, per 256 query rows. Probe uses the full chunk extent.
    # Scale variable work with score tiles, including one partial tile at a tail.
    chunk = tokens * lanes
    # Match layouts.scenario slot rounding and packed_glued.py:1087 lane cap.
    capacity = ((prefix + tokens + chunk - 1) // chunk) * chunk // 2
    keys = 32 * ceil((prefix + chunk) / 64)
    if lanes > 1:
        keys = min(capacity, keys)
    score_ns = 170000 + 9.82 * keys * ceil(rows / 32) / 8
    return {
        "sdpa": max(wave_ns, cluster_ns, traffic.bounds().dram_ns, sdpa.bounds().ideal_ns),
        "ring_indexer_score": max(score_ns, source["ring_indexer_score"].bounds().ideal_ns),
    }
