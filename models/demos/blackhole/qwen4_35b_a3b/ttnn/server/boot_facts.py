# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-S first-boot facts (SERVE_SPEC_WINDOWS.md): ``QWEN4_BOOT_FACTS=1`` logs one ``[qwen4-fact] {json}`` line per milestone of the spec server's boot (allocator views of DRAM / TRACE / L1 per bank, the pool's layer
count, the dram_budget terms).  Unset: nothing is read from the device and nothing is logged.  The window's collector (tests/perf/serve_spec/serve_spec_facts_v1.py) turns the lines into ONE JSON: drafter resident bytes =
DRAM(drafter_built) - DRAM(model_built), trace-region high-water = TRACE after the model's / the drafter's captures, DRAM headroom = free bytes per chip next to the budget."""

from __future__ import annotations

import json
import os

ENV = "QWEN4_BOOT_FACTS"
TAG = "[qwen4-fact]"
MAX_BINDS = (
    8  # ponytail: the first 8 binds only (the allocator after real requests); the boot milestones are not counted
)
_binds = [0]


def on(environ=None) -> bool:
    return (os.environ if environ is None else environ).get(ENV) == "1"


def views(mesh, ttnn) -> dict:
    """Allocator view per buffer type: bytes PER BANK (``banks`` of them per chip); the collector multiplies."""
    out = {}
    for name in ("DRAM", "TRACE", "L1", "L1_SMALL"):
        try:
            v = ttnn.get_memory_view(mesh, getattr(ttnn.BufferType, name))
            out[name] = dict(
                banks=v.num_banks,
                per_bank=v.total_bytes_per_bank,
                allocated=v.total_bytes_allocated_per_bank,
                free=v.total_bytes_free_per_bank,
                largest_free=v.largest_contiguous_bytes_free_per_bank,
            )
        except Exception as e:  # a buffer type this build cannot view: say so, never fail the boot for a diagnostic
            out[name] = dict(error=f"{type(e).__name__}: {e}"[:200])
    return out


def pool_layers(model) -> int:
    """QSA layers that hold pool pages: ``mtp_v2._wire_paged``'s own filter (10 trunk layers; the MTP layer only when the model has the in-model head)."""
    return sum(1 for ly in [*model.layers, model.draft.layer] if ly.kind == "qsa")


def budget_terms(dram, o) -> dict:
    """The dram_budget items of this entry (bytes per chip) next to the budget and their headroom."""
    u = dram.usage(o)
    items = (
        "pool",
        "slab",
        "block_map",
        "transient",
        "arena",
        "other",
        "idx_pool",
        "idx_table",
        "idx_score",
        "idx_transient",
        "draft",
        "ring_arena",
    )
    budget = int(os.environ.get(dram.ENV) or 0)
    total = sum(u.get(k, 0) for k in items)
    return dict(
        terms={k: u[k] for k in items if k in u},
        pages=u["pages"],
        page_bytes=u["page_bytes"],
        total=total,
        budget=budget,
        headroom=budget - total,
    )


def note(logger, mesh, what: str, ttnn=None, bind: bool = False, **extra):
    """Log (and return) one fact line; None when the flag is off.  ``bind`` lines stop after ``MAX_BINDS``."""
    if not on():
        return None
    if bind:
        if _binds[0] >= MAX_BINDS:
            return None
        _binds[0] += 1
    if ttnn is None:
        import ttnn
    rec = dict(what=what, **views(mesh, ttnn), **extra)
    logger.info("%s %s", TAG, json.dumps(rec, sort_keys=True, default=str))
    return rec
