# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The host's allocator books around every trace capture of a build (goal50/short/NOTES.md sections 6, 7).

A trace's temporaries are freed when its capture ends and their addresses are handed out again, while every replay
still writes through them (model/reserve.py). The stack's capture is fenced by address (DramReserve) and checked
(PrefillDecodeModel.work_area_check). This records the same for the decode side's captures (the restore, the step and
its tail, the three copies), which are made one after another inside the reserved range with allocations between them:

    books = CaptureBooks(mesh)
    tracing.books = books                # common/tracing.py: every capture() / noted() of the build reports here
    ... the decode side is built and captured ...
    tracing.books = None
    books.report()                       # per capture: what was allocated after it, against where its temporaries were

Per capture: the DRAM of a bank that was free before it (first chip; every chip allocates alike), the most it held
beyond its start (model/kv_store DramPeak: the allocator's statistics sampled from a second thread, a LOWER bound: an
allocation made and freed inside one op call is not seen), and the buffers it left allocated. Nothing here sends
anything to a device or allocates on one: it reads the allocator's books of the host.
"""

from __future__ import annotations

import time

import ttnn
from models.experimental.hy4_preview.fused.kv_store.dram_peak import DramPeak
from models.experimental.hy4_preview.fused.model import reserve as RS
from models.experimental.hy4_preview.fused.model import work_area as WA


class CaptureBooks:
    def __init__(self, mesh):
        self.mesh = mesh
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        self.banks, self.bank_bytes = int(view.num_banks), int(view.total_bytes_per_bank)
        self.records = []
        self.seconds = 0.0  # the host's time in the books (not the sampler's thread)

    # ---- common/tracing.py's hooks
    def begin(self, mesh, label: str):
        t0 = time.perf_counter()
        taken = RS.buffers(mesh, "DRAM")
        blocks = WA.free_blocks([(a, size) for (_, a), size in taken.items()], self.bank_bytes)
        self.seconds += time.perf_counter() - t0
        peak = DramPeak(mesh)
        peak.__enter__()
        return label, taken, blocks, peak

    def end(self, token) -> None:
        label, taken, blocks, peak = token
        peak.__exit__(None, None, None)
        t0 = time.perf_counter()
        after = RS.buffers(self.mesh, "DRAM")
        self.records.append(
            {
                "label": label,
                "blocks": blocks,
                "peak": max(0, int(peak.peak) - int(peak.base)),  # bytes a chip
                "samples": int(peak.samples),
                "after": frozenset(after),
                "left": sorted((a, size) for (name, a), size in after.items() if (name, a) not in taken),
            }
        )
        self.seconds += time.perf_counter() - t0

    # ---- the report
    def report(self, now=None) -> list:
        """Per capture, in order: {"label", "free_blocks", "free_mb" (a chip, before it), "peak_mb" (its temporaries,
        sampled), "samples", "left" (buffers it left allocated), "later" (buffers allocated after it, alive now),
        "in_free" / "in_used": WA.brief of those in DRAM that was free before it / in the footprint of its peak}."""
        if now is None:
            now = RS.buffers(self.mesh, "DRAM")
        out = []
        for r in self.records:
            later = sorted((a, size) for (name, a), size in now.items() if (name, a) not in r["after"])
            found = WA.later_in(r["blocks"], r["peak"] // self.banks, later)
            out.append(
                {
                    "label": r["label"],
                    "free_blocks": len(r["blocks"]),
                    "free_mb": round(sum(hi - lo for lo, hi in r["blocks"]) * self.banks / (1 << 20), 1),
                    "peak_mb": round(r["peak"] / (1 << 20), 3),
                    "samples": r["samples"],
                    "left": len(r["left"]),
                    "later": len(later),
                    "in_free": WA.brief(found["free"], self.banks),
                    "in_used": WA.brief(found["used"], self.banks),
                }
            )
        return out

    def summary(self, now=None) -> dict:
        """The /stats form: {"captures", "with_temporaries": labels of the captures whose sampled peak is not 0,
        "buffers" / "mb" / "first": the later buffers that lie where a capture's temporaries were (WA.brief over all
        captures; 0 is the expected line)}."""
        rows = self.report(now)
        used = [r for r in rows if r["in_used"]["buffers"]]
        return {
            "captures": len(rows),
            "with_temporaries": [r["label"] for r in rows if r["peak_mb"] > 0],
            "buffers": sum(r["in_used"]["buffers"] for r in used),
            "mb": round(sum(r["in_used"]["mb"] for r in used), 3),
            "first": [[r["label"]] + r["in_used"]["first"][0] for r in used][:8],
        }
