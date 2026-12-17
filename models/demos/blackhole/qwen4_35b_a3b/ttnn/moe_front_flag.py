# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-moeblock: the fused ``moe_front`` (router + shared expert + x rows in ONE program) and b2-experts' R1 (the fused routed tail) in the model.

The front is the DEFAULT for every ``MoeShard`` (fp32 partials = the strict router-id gate, ``RESULT.md`` of b2-moeblock section 9);
``QWEN4_MOE_FRONT=0`` keeps the stock chain.  With the front on, the stock chain's router / shared weights are NOT uploaded (``front_keep_stock=False``:
DRAM x1, not x2) and the front's per-layer output tensors are shared across the layers of a model (they are consumed before the next layer's
front runs, in one command queue): ``QWEN4_MOE_FRONT_KEEP_STOCK=1`` keeps the stock chain built too (``MoeBlock.use_front`` A/B in one process).

``QWEN4_EXPERTS_R1=1`` (default off; independent of the front) replaces fill + fast reduce + combine add by the ONE fused tail op (``fused/experts_tail``, the
shared partial is folded in) and runs the experts in LoFi with the 1/0.991 gain trim; the tail's persistent output (= the block partial) is shared
by the layers of a model.

``QWEN4_MF_DEAD_FOLD=1`` (default OFF; needs the front and ``QWEN4_V2_DEAD_ROWS=moe``): the V2 dead rows (>= 2B) take token 0's router logits inside the front's token workers
(``live_tokens`` of ``fused/moe_front``): their idx / scores equal row 0's bit for bit and the per-layer 0/1 fill matmul is gone (``V2Ctx.fold_dead``).

``QWEN4_R1_FOLD=1`` (default OFF; needs R1 and B <= 8 live users, ``QWEN4_B``): the tail's reader builds its act tiles from the B live rows of the RM
combine buffer, so the ``ttnn.tilize`` program between ``moe_compute`` and the tail is gone (F-MOE b-fold; dead rows get the shared partial only).
"""

from __future__ import annotations

import os

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb

ENV = "QWEN4_MOE_FRONT"
ENV_R1 = "QWEN4_EXPERTS_R1"
ENV_FOLD = "QWEN4_R1_FOLD"
ENV_DEAD_FOLD = "QWEN4_MF_DEAD_FOLD"
ENV_STREAM = "QWEN4_MOE_STREAM"
ENV_STREAM_ROWS = "QWEN4_MOE_STREAM_ROWS"
ENV_MOE32 = "QWEN4_MOE32"
STREAM_ROWS_OK = (
    2,
    4,
    8,
    16,
    32,
)  # rows the flag accepts; rows > mb.STREAM_MAX_ROWS (16, 32) run the STOCK block (D-253), said in the effective print
FOLD_MAX_LIVE = 8
OUTPUTS = (
    "idx",
    "scores",
    "idx_l1",
    "scores_l1",
    "x_rows",
    "shared",
    "dbg",
)  # status stays per layer (its records are the diagnosis)


def enabled() -> bool:
    return os.environ.get(ENV, "1") == "1"


def r1_enabled() -> bool:
    return os.environ.get(ENV_R1, "1") == "1"  # coordinator: R1 default ON (D-25); QWEN4_EXPERTS_R1=0 = stock tail


def fold_live(live) -> int:
    """F-MOE b-fold (``QWEN4_R1_FOLD=1``, default OFF; needs R1): B live rows for the R1 reader to build its act tiles from, 0 = off.
    Only B <= 8 (the shard-core fan-in of the small reads grows with B; B = 32 keeps the tilize op)."""
    if os.environ.get(ENV_FOLD, "0") != "1" or not r1_enabled() or live is None or not 1 <= live <= FOLD_MAX_LIVE:
        return 0
    return live


def dead_fold_enabled() -> bool:
    """``QWEN4_MF_DEAD_FOLD=1`` (default OFF; needs the fused front and the V2 ``moe`` dead-row mode): the front routes the dead rows (>= 2B) like row 0 by itself,
    so ``V2Ctx.fill_dead``'s 0/1 matmul (one program per layer, 40 per round) is skipped."""
    return os.environ.get(ENV_DEAD_FOLD, "0") == "1" and enabled()


def stream_enabled() -> bool:
    """``QWEN4_MOE_STREAM=1`` (default OFF, except B = 4 in the V2 ring round where ``model.apply_lever_defaults`` sets it, D-274; =0 opts out; needs the fused front): the routed experts run as the K2 stream path (``fused/experts_stream/block.py``: gate|up + down on
    the front's L1 routing shards, the shared partial folded into the down program) instead of moe_compute + tilize + the R1 tail.  Needs ``QWEN4_MOE_STREAM_ROWS``
    = the live rows (k + 1) B and LoFi experts + the R1 trim (like R1).  Only rows <= 8 run the stream path (D-253); rows 16 / 32 keep the stock block (``block_opts``).
    Default-on only for the gated B = 4 V2 ring round (D-274, GSM8K relative gate PASS); every other batch keeps it off until its own gate.
    """
    on = os.environ.get(ENV_STREAM, "0") == "1"
    if (
        on
    ):  # the wide W-row round (32 rows) never runs the stream experts (``wide_plan.moe_stream_forced_off``): without this the block would build with the 8-row env default and drop the routed experts of rows >= 8
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan

        on = not wide_plan.moe_stream_forced_off()
    if on and not enabled():  # never a silent stock fallback in a measured cell
        raise ValueError(
            f"{ENV_STREAM}=1 needs the fused front ({ENV}=1, the default): the routing shards are its outputs"
        )
    return on


def moe32_enabled() -> bool:
    """``QWEN4_MOE32=1`` (default OFF; K-M, D-759; needs ``QWEN4_MOE_STREAM=1``): a 32-live-row build (B W = 32) runs the row-group stream experts (``experts_stream.cmm`` rows 32: 4 cores per
    DRAM reader, one 8-row block each, the weights multicast) instead of the stock ``moe_compute`` block.  Needs the stream-layout weight copy (+4.22 GiB / chip at B >= 8).
    """
    return os.environ.get(ENV_MOE32, "0") == "1"


def tiles_for(rows) -> int:
    """K-V (``QWEN4_K7_ROWS``, default OFF): 32-row tiles of a live-row count: 1 for every frozen geometry; 64 / 128 rows need the flag at that level AND ``QWEN4_MOE32`` (the per-tile call is the row-group kernel)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface

    if rows is None or int(rows) <= 32:
        return 1
    n = int(rows)
    if n % 32 or n > iface.rows_cap():
        raise ValueError(
            f"stream rows {n}: more than 32 rows need {iface.ENV_K7_ROWS}=1 (64) / 2 (128) and whole 32-row tiles (cap {iface.rows_cap()})"
        )
    if not moe32_enabled():
        raise ValueError(f"stream rows {n}: the per-tile call is the K-M row-group kernel: set {ENV_MOE32}=1")
    return n // 32


def stream_rows(rows=None) -> int:
    """Live rows of the stream ops: the caller's (the model derives (k + 1) B) or the ``QWEN4_MOE_STREAM_ROWS`` test override; a value the ops do not support raises
    (never a silent stock fallback in a measured cell)."""
    n = int(rows) if rows is not None else int(os.environ.get(ENV_STREAM_ROWS, "8"))
    if n > 32 and tiles_for(n) > 1:  # K-V: the stream ops compute 32 rows per tile call
        return n
    if n not in STREAM_ROWS_OK:
        raise ValueError(f"stream rows {n}: the stream ops support {STREAM_ROWS_OK} live rows")
    return n


def experts_fidelity(requested: str) -> str:
    """R1 needs LoFi experts (the fused tail trims LoFi's 0.991 gain); an explicit non-default request is kept."""
    return "LoFi" if r1_enabled() and requested == "HiFi4" else requested


def block_opts(live=None, rows=None) -> mb.BlockOpts:
    """The ``BlockOpts`` of one ``MoeShard``'s block (``live`` = the model's live users B, for ``QWEN4_R1_FOLD``; ``rows`` = the live rows (k + 1) B for ``QWEN4_MOE_STREAM``)."""
    kw = dict(r1=r1_enabled(), r1_fold=fold_live(live))
    if enabled():
        kw.update(
            fused_front=True, front_partial="fp32", front_keep_stock=os.environ.get(ENV + "_KEEP_STOCK", "0") == "1"
        )
    if stream_enabled():
        n = stream_rows(rows)
        if n > 32:  # K-V: n = 32 x tiles live rows, the 32-row row-group kernel per tile
            kw.update(
                stream=True,
                stream_rows=32,
                stream32=True,
                tiles=n // 32,
                stream_drop_xrm=os.environ.get(ENV_STREAM + "_DROP_XRM", "0") == "1",
                stream_only=os.environ.get(ENV_STREAM + "_ONLY", "0") == "1",
            )
        elif n == 32 and moe32_enabled():  # K-M row-group kernel (the NBLK 4 program of D-253's loss is never built)
            kw.update(
                stream=True,
                stream_rows=n,
                stream32=True,
                stream_drop_xrm=os.environ.get(ENV_STREAM + "_DROP_XRM", "0") == "1",
                stream_only=os.environ.get(ENV_STREAM + "_ONLY", "0") == "1",
            )
        elif (
            n > mb.STREAM_MAX_ROWS
        ):  # D-253: rows 16 is correct but slower than the stock block: the stock block runs (no stream weights built), the effective print says so
            kw.update(stream_off_rows=n)
        else:
            kw.update(
                stream=True,
                stream_rows=n,
                stream_drop_xrm=os.environ.get(ENV_STREAM + "_DROP_XRM", "0") == "1",
                stream_only=os.environ.get(ENV_STREAM + "_ONLY", "0") == "1",
            )
    return mb.BlockOpts(**kw)


_REPORTED: set = set()


def effective(blk) -> dict:
    """What a built ``MoeBlock`` really runs (read off the block, not the env): the K2 stream path on / off and its rows, whether the moe_compute weights are held, the front's x rows."""
    s = getattr(blk, "stream", None)
    return dict(
        stream=bool(s is not None and blk.use_stream),
        stream_rows=int(s.rows) if s is not None else 0,
        stream_only=bool(blk.opts.stream_only),
        stream_drop_xrm=bool(blk.opts.stream_drop_xrm),
        stream_off=int(blk.opts.stream_off_rows),
        trim_k=int(s.gu.trim_k) if s is not None else 0,
        front=blk.front is not None,
        r1=blk.tail is not None,
    )


def report_effective(blk) -> dict:
    """Startup print (once per process per distinct set, like ``v2_absorb_effective``): the ``moe_stream_effective`` phase line (``QWEN4_PHASE_LOG=1``) always, one plain line when the stream is on.
    Called by ``MoeShard`` after the block is built, so the demo's lever defaults and the env have reached the build (the flag is read at layer build, never at import).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.phase_log import phase

    eff = effective(blk)
    key = tuple(sorted(eff.items()))
    if key not in _REPORTED:
        _REPORTED.add(key)
        phase("moe_stream_effective", **eff)
        if eff["stream"] or eff["stream_off"]:  # on, or requested and guarded off: "stream=off (rows 16)"
            shown = {k: v for k, v in eff.items() if k != "stream_off"}
            if eff["stream_off"]:
                shown["stream"] = f"off (rows {eff['stream_off']})"
            print(
                "moe_stream_effective: "
                + " ".join(f"{k}={int(v) if isinstance(v, bool) else v}" for k, v in shown.items()),
                flush=True,
            )
    return eff


def _alias(pool, key, obj, names) -> None:
    first = pool.get(key)
    if first is None:
        pool[key] = {n: getattr(obj, n) for n in names}
        return
    for n in names:
        ttnn.deallocate(getattr(obj, n))
        setattr(obj, n, first[n])


def share_outputs(build, blk) -> None:
    """Alias the persistent output tensors of ``blk`` (a ``MoeBlock``) onto the first layer's.  The front's (scratch consumed inside the block: 40 layers x
    ~0.3 MB DRAM and 80 L1 shards on the drain core -> one set) are shared by every slice model of the build; R1's tail output IS the block's partial (an
    all-reduce seam reads it, and the lockstep harness holds the 4 slice models' partials at once): one per chip, shared by the layers of that model.
    """
    if blk.front is not None:
        _alias(build.shared, "front_out", blk.front, OUTPUTS)
    for t, f in enumerate(
        getattr(getattr(blk, "front_tiles", None), "fronts", ())
    ):  # K-V (D-796): tile t of every layer -> tile t of the first (4 x 512 B L1 shards per layer otherwise: 156 of them put the persistent L1 into the GDN CB region, boot16_b8_1217_1054Z)
        _alias(build.shared, ("front_out_tile", t), f, OUTPUTS)
    if blk.tail is not None:
        _alias(build.shared, ("tail_out", build.chip), blk.tail, ("out",))
    if (
        getattr(blk, "stream", None) is not None
    ):  # K2 stream experts: the block partial per chip, the scratch (act / ids / sc / identity) once (consumed inside a block call)
        _alias(build.shared, ("stream_out", build.chip), blk.stream, ("out",))
        _alias(build.shared, "stream_scratch", blk.stream, ("ids", "sc", "ident", "act"))
