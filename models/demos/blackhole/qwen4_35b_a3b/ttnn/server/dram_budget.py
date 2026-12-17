# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Boot-time DRAM budget of the prefix-cache server (no device, no vllm): fail with a clear message BEFORE any weight is loaded when what the server allocates per chip cannot fit.

Per chip, from ``d-p5/T2_T8_POOL_ARITHMETIC.md`` (sections 3 and 6): the paged KV pool (pages x 11 layers x 128 tokens x row bytes), the per-lane index slab (``QsaShape.index_bytes`` x 11), the fp32 block map, the
chain transient, the prefix record arena (``QWEN4_PREFIX_RECORD_SLOTS`` x 16,244,736 B = 15.49 MiB) and the other items the decode-only W0 build lacks (SP4 prefill weights, MTP weights, trace, vision, prefill
transients, reserve: 4.165 GiB).  The sum must stay at or under ``QWEN4_DRAM_BUDGET_BYTES``: the free DRAM per chip of the shipped decode build before any QSA KV / index slab (W0 table 6.1: 24.425 / 24.543 / 20.381
GiB at B = 16 / 8 / 4; the 0.177 GiB QSA constant is already deducted there), set by the catalog entry next to ``QWEN4_PAGED_KV_PAGES``.  On by default when ``QWEN4_PREFIX_CACHE=1`` (the arena exists only then);
only ``QWEN4_DRAM_CHECK=0`` skips it (any other value keeps it on).  A missing budget is a refusal (a catalog entry that forgot it would boot a pool nobody sized), like a stale lever table.

``QWEN4_PAGED_IDX=1`` (``o.pidx`` set; ``ttnn/PAGED_IDX_INTERFACE.md``): the per-lane index slab is gone (``slab`` = 0) and the paged index pool takes its place, ``pages x paged_idx.page_bytes()`` (90,112 B per page: 11 layers x 8,192 B,
the SAME page count as the KV pool, so every page costs ``page_bytes + idx_page_bytes`` and the ``QWEN4_PAGED_KV_PAGES`` the message suggests is computed with both), plus the persistent S1 table (``paged_idx.table_bytes``), the shared S1
score buffer (``lanes x s1_width x 2`` B, lanes <= 32) and the transients of the pool path (the ``[1,1,32,W]`` pad of the stock top-k input and the prefill staging slab ``paged_idx.stage_bytes``, one lane / layer at a time).  The static
``transient`` term is kept as it was (conservative: it over-counts the static scores tensor until a window measures the paged chain).  Flag off, ``usage`` / ``check`` are byte for byte what they were.

K-S (``QWEN4_DFL_K`` >= 2, the served Dflash2 spec mode, SERVE_SPEC_DESIGN.md 2.3): the K-draft model has NO MTP head (``mtp_wide.NoDraft``: ``mtp_v2._wire_paged`` wires the 10 trunk QSA layers only), so the KV pool, the index slab and the
paged-index pool hold ``LAYERS - 1`` = 10 layers per page, and two terms are added: ``draft`` (the mesh drafter resident per chip: ``shard_weights`` of g0/draft at tp 4 + the lm_head shard + its rings + a margin) and ``ring_arena``
(``QWEN4_PREFIX_RECORD_SLOTS`` x one ring image per chip: the SPMD rank keeps ONE kv head per chip, ``iface.ring_bytes_per_chip(1)``; ``QWEN4_DRAFT_RING_IMAGES=2`` for the two-image case).  ``other`` is NOT credited with the 0.18 GiB of MTP weights the
spec build does not load (a margin).  The refusal also names the pool that fits, and says so when even that cannot hold one full-context request (the e4m3 pool and the full context are not negotiable).
"""

from __future__ import annotations

import os

GIB = 1 << 30
ENV = "QWEN4_DRAM_BUDGET_BYTES"  # free DRAM per chip before any KV pool / slab / arena (bytes), from the catalog entry
CHECK_ENV = "QWEN4_DRAM_CHECK"  # 0: skip the check (default on under QWEN4_PREFIX_CACHE=1)
OTHER_ENV = "QWEN4_DRAM_OTHER_BYTES"  # items outside this check (default OTHER_BYTES)
ROW_ENV = "QWEN4_PAGED_KV_ROW_BYTES"  # KV bytes per user-token-layer when the pool is not bf16 (the F1 e4m3 pool of P2: 512 plain / 576 K-split); default bf16
SLOTS_ENV = "QWEN4_PREFIX_RECORD_SLOTS"
SLOTS = 197
LAYERS = 11  # 10 QSA layers + the MTP draft layer (it shares the page table)
RECORD_BYTES = 16_244_736  # what ``DeviceRecordStore.prepare`` allocates per chip: 30 GDN states x 524,288 (fp32 tile [1,8,128,128]) + 30 conv histories x 12,288 + one PLE window 147,456 (P3H_PLAN decision 3: no QSA ring; the 81,920 B of PREFIX_CACHE_PLAN.md are not stored; audit W-3)
OTHER_BYTES = round(
    4.165 * GIB
)  # SP4 weights 0.8 + MTP weights 0.18 + trace 0.75 + vision 0.935 + prefill transients 0.5 + reserve 1.0 GiB
PLAIN_ROW, KSPLIT_ROW = 1024, 1088  # bf16 [v | k] of one kv head x 256 x 2 B; K-split adds the ones column (544 wide)
IDX_ROW = 256  # one compressed index key: 128 x bf16
TILE = 32
DRAFT_WEIGHTS_BYTES = (
    253_577_728  # per chip: ``weights.shard_weights`` of g0/draft at tp 4, every rank the same [M, host]
)
DRAFT_HEAD_BYTES = 62080 * 2048 * 2  # the lm_head shard: vocab / 4 rows x hidden x bf16
DRAFT_EXTRA_BYTES = 64 << 20  # per-K tables, the words / top-16 buffers, the merge constants: not measured, a margin
RING_IMAGES_ENV = "QWEN4_DRAFT_RING_IMAGES"  # ring images one record holds PER CHIP: 1 (SPMD: each chip keeps its own rank's kv head) | 2 (the lockstep layout)


def enabled() -> bool:
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import enabled as prefix_enabled

    return prefix_enabled() and os.environ.get(CHECK_ENV, "1") != "0"


def slots() -> int:
    return int(os.environ.get(SLOTS_ENV, str(SLOTS)))


def spec_on() -> bool:
    """K-S: the K-draft (Dflash2) model with its drafter (``QWEN4_DFL_K`` >= 2)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide

    return wide.spec_k() is not None


def draft_bytes(B: int = 4) -> int:
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface

    return DRAFT_WEIGHTS_BYTES + DRAFT_HEAD_BYTES + iface.ring_bytes_per_chip(B) + DRAFT_EXTRA_BYTES


def gdn_round_bytes(B: int, W: int, strategy: str = "chunk") -> int:
    """D-796: per-chip DRAM of the GDN state a W-row round of B users keeps for its commit, 30 layers.  ``chunk`` (V2: ``ring_stack`` + pending records, what every spec window boots with ``QWEN4_WIDE_GDN=chunk``;
    ``ring_stack`` is 32 rows x (W + 3) pages per tile, so it scales with the 32-row tiles of the carrier, the records with B): 0.048 GiB at (4, 8), 0.096 GiB at (8, 8), 0.19 GiB at (16, 8).
    ``dense`` (V1 snapshot slab, the serial-GDN fallback): (W - 1) x B x 8 x 64 KiB x 30 = 0.41 GiB at (4, 8), 0.82 at (8, 8), 1.64 at (16, 8): at (8, 8) it is 0.47 GiB more than (8, 4), the whole headroom of the B = 8 spec entry.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import chunk_plan, iface

    if strategy == "dense":
        return iface.snapshot_bytes_per_chip(W, B)
    if strategy != "chunk":
        raise ValueError(f"GDN round strategy {strategy!r}: chunk | dense")
    b = chunk_plan.buffer_bytes(B, W)
    return iface.GDN_LAYERS * (b["ring_stack"] * -(-B * W // TILE) + b["rec"])


def ring_record_bytes() -> int:
    """One record's ring image(s) on one chip."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface

    n = int(os.environ.get(RING_IMAGES_ENV, "1"))
    if n not in (1, 2):
        raise ValueError(f"{RING_IMAGES_ENV}={n}: 1 or 2")
    return n * iface.ring_bytes_per_chip(1)


def usage(o) -> dict:
    """Bytes per chip of each item for the ``ModelOptions`` ``o`` (``pages`` / ``page_bytes`` too: the pool is ``pages x page_bytes``)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import pair_users
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PAGES_ENV, chain_pool_users
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, reserved_pages

    users = chain_pool_users(o.users // 4, pair_users(o.live, o.mtp_pair_users))
    ctx = o.context + 128
    pages = int(os.environ.get(PAGES_ENV) or reserved_pages(users) + users * (ctx // PAGE))
    row = int(os.environ.get(ROW_ENV) or (KSPLIT_ROW if qsa_flag.ksplit_on() else PLAIN_ROW))
    w = ctx // 4 + TILE  # block map width = index rows per lane
    spec = spec_on()
    layers = LAYERS - 1 if spec else LAYERS  # K-S: no MTP draft layer in the K-draft model
    page_bytes = layers * PAGE * row
    u = dict(
        pages=pages,
        page_bytes=page_bytes,
        pool=pages * page_bytes,
        slab=layers * users * (w + TILE) * IDX_ROW,
        block_map=TILE * w * 4,
        transient=TILE * users * w * 2 + 2 * TILE * w * 2,
        arena=slots() * RECORD_BYTES,
        other=int(os.environ.get(OTHER_ENV) or OTHER_BYTES),
    )
    if (
        getattr(o, "pidx", None) is not None
    ):  # QWEN4_PAGED_IDX: the pool replaces the slab (A-2 slice 3b); the helpers are the allocating code's own (paged_idx)
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi

        width = pi.s1_width(w)
        u.update(
            slab=0,
            idx_page_bytes=pi.page_bytes(layers),
            idx_pool=pi.pool_bytes(pages, layers),
            idx_table=pi.table_bytes(w),
            idx_score=TILE * width * 2,
            idx_transient=TILE * width * 2 + pi.stage_bytes(w),
        )
    if spec:
        u.update(
            draft=draft_bytes(o.live),
            ring_arena=slots() * ring_record_bytes(),
            min_pages=reserved_pages(users) + ctx // PAGE,
        )
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide

        k = wide.spec_k()
        if (
            o.live * (1 + k) > TILE
        ):  # multi-tile verify (QWEN4_WIDE_ROWS64 / ROWS128): the chunk GDN state is charged to ``other`` (flag off: unchanged)
            u["gdn_round"] = gdn_round_bytes(o.live, 1 + k)
            u["other"] += u["gdn_round"]
    return u


def check(o) -> dict:
    """Refuse the boot when the items of ``usage(o)`` exceed ``QWEN4_DRAM_BUDGET_BYTES``; returns the usage."""
    raw = os.environ.get(ENV)
    if not raw:
        raise ValueError(
            f"{CHECK_ENV} is on (QWEN4_PREFIX_CACHE=1) but {ENV} is not set: the catalog entry must pass the free DRAM per chip before any KV (bytes; W0 table 6.1: B=16 26226144051, B=8 26352845586, B=4 21883932115), or set {CHECK_ENV}=0"
        )
    budget, u = int(raw), usage(o)
    items = ("pool", "slab", "block_map", "transient", "arena", "other")
    if "idx_pool" in u:
        items += ("idx_pool", "idx_table", "idx_score", "idx_transient")
    if "draft" in u:
        items += ("draft", "ring_arena")
    total = sum(u[k] for k in items)
    if total > budget:
        fit = (budget - total + u["pool"] + u.get("idx_pool", 0)) // (u["page_bytes"] + u.get("idx_page_bytes", 0))
        gib = lambda n: f"{n / GIB:.3f}"  # noqa: E731
        if "min_pages" in u and fit < u["min_pages"]:
            raise ValueError(
                f"spec mode ({RING_IMAGES_ENV} = {os.environ.get(RING_IMAGES_ENV, '1')}, {slots()} records): {ENV}={budget} ({gib(budget)} GiB) is exceeded by {gib(total - budget)} GiB per chip "
                + " + ".join(f"{k} {gib(u[k])}" for k in items)
                + f" = {gib(total)} GiB, and even the pool that fits ({max(fit, 0)} pages) cannot hold one full-context request ({u['min_pages']} pages: the e4m3 pool and the full context stay): "
                + f"lower {SLOTS_ENV} (each record costs {(RECORD_BYTES + ring_record_bytes()) / (1 << 20):.2f} MiB per chip) or fix the budget; {CHECK_ENV}=0 skips this check"
            )
        raise ValueError(
            f"{ENV}={budget} ({gib(budget)} GiB) is exceeded by {gib(total - budget)} GiB per chip: "
            + " + ".join(f"{k} {gib(u[k])}" for k in items)
            + f" = {gib(total)} GiB (pool = {u['pages']} pages x {u['page_bytes'] // 1024} KiB"
            + (f" + {u['idx_page_bytes'] // 1024} KiB of paged index" if "idx_pool" in u else "")
            + f", arena = {slots()} records); "
            + (f"set QWEN4_PAGED_KV_PAGES <= {fit}" if fit > 0 else "no pool fits")
            + f", lower {SLOTS_ENV}, or fix the budget; {CHECK_ENV}=0 skips this check"
        )
    return u
