# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which regime a fold call runs: the regimes the op can build, the calls each can take, and the one the op
picks for a call.

The program builder (fold_program_artifacts.plan_call) picks its regime through `pick`.
"""

from __future__ import annotations

# The regimes, by name (fold_program_artifacts.py describes the program of each).
REGIMES = (
    # Channels-first rows regrouped by three 32x32 tile transposes per element on the NEOs; one remote read per
    # input row into the NEO's stripe; the result written as runs of whole result rows.
    "TripleTranspose",
    # TripleTranspose with the whole width in one unit and each stripe read as the consecutive input rows at the
    # input's own pitch: one read per run of rows contiguous in one shard.
    "ContiguousStripe",
    # ContiguousStripe with every stripe that lies in the consuming cluster's own input shard consumed in place:
    # the NEO tilizes it straight from the shard, the reader copies only the other stripes.
    "LocalStripes",
    # LocalStripes with stage C taking a unit's j-tiles in pairs and packing each output row-group that lies in the
    # computing core's own result shard straight there; the other row-groups go through a writer.
    "LocalStripes+OwnerPacks",
    # A channels-last input, no compute engine: the reader assembles each unit's result rows from runs of input
    # pages over zeros, the writer writes runs of whole result rows.
    "ChannelsLastRuns",
    # A channels-last input whose 16-B pages sit in 64-B DRAM slots dealt over as many banks as stride_w, DRAM to
    # DRAM: one bank-run read per (image row, bank), regrouped on the NEOs, one bank-run write per 32 result rows.
    "ChannelsLastSlots",
)

# Limits of TripleTranspose's mechanism: the stride column `a` of one X_c entry is packed in one DEST section
# (16 bf16 tiles with full sync), and a stripe is at most one tile height of padded rows.
MAX_STRIDE_W = 16
MAX_STRIDE_H = 32

# LocalStripes' selection: the input bytes a cluster must consume in place (not copy) before the in-place code of the
# reader and of the compute kernel, which runs once a call on the way to every NEO's first stripe, pays for itself.
LOCAL_MIN_BYTES_PER_CLUSTER = 22_080

# OwnerPacks' selection: the pairs rewrite their buffer descriptors every round after the first (behind a drain of
# the packer) and pack in place once per row-group, and save the writer's transfers only where the result rows lie
# in the computing core's own shard. So: at least OWNER_MIN_SHARE of the result's rows packed in place, and no NEO
# running more than OWNER_MAX_ROUNDS units. (ResNet-50's stem at batch 16 and 32 with the result on every core is
# inside both; at batch 64 a NEO runs four rounds, at batch 4 few rows are in place: LocalStripes or
# ContiguousStripe is faster there. Three rounds, and shares between a few percent and 90%, were not tried: the
# thresholds sit on the tried side of both.)
OWNER_MIN_SHARE = 0.9
OWNER_MAX_ROUNDS = 2

# LocalStripes' in-place set with pad rows: a stripe whose data rows lie in the shard is consumed in place pad rows
# or not, its window starting at its first pad row (up to min(top, 31) rows below the shard) and its pad rows zeroed
# in DEST. With one round a NEO, the NEO's only stage A waits on its stripes, so every copy saved shortens the call.
# With two rounds the data-movement harts run ahead of the NEOs (the copies hide behind the first round) and the zeroing
# lands on the NEOs' path. So: at most PAD_ROWS_MAX_ROUNDS rounds on the busiest NEO.
PAD_ROWS_MAX_ROUNDS = 1


def takes(
    regime: str,
    *,
    nchw: bool,
    stride_h: int,
    stride_w: int,
    row_aligned: bool,
    fits: bool,
    row_fits: bool = True,
    slots: bool = False,
    contiguous: bool = False,
    local: bool = False,
    local_wins: bool = False,
    owner: bool = False,
    owner_wins: bool = False,
) -> bool:
    """Whether `regime` can take the call: its predicate. `contiguous`: an input row is whole tiles (W % 32 = 0) and
    ContiguousStripe's rings fit with the whole width in one unit (one j-block). `local`: the input is height-sharded
    in L1 with pages of W elements, every engaged cluster holds a shard whose allocation holds cb_in_shard's C
    entries, and at least one stripe lies in place (fold_program_artifacts.local_facts). `owner`: stage C can pack
    into the computing core's own result shard: faces mode (C' = 16), a result height-sharded in L1, an even jbt,
    b_depth 2, a pair in half a DEST section, at most 16 row-groups a unit (fold_program_artifacts.owner_facts)."""
    if regime == "TripleTranspose":
        return nchw and stride_w <= MAX_STRIDE_W and stride_h <= MAX_STRIDE_H and row_aligned and fits
    if regime == "ContiguousStripe":
        return nchw and stride_w <= MAX_STRIDE_W and stride_h <= MAX_STRIDE_H and row_aligned and contiguous
    if regime == "LocalStripes":
        return nchw and stride_w <= MAX_STRIDE_W and stride_h <= MAX_STRIDE_H and row_aligned and contiguous and local
    if regime == "LocalStripes+OwnerPacks":
        return (
            takes(
                "LocalStripes",
                nchw=nchw,
                stride_h=stride_h,
                stride_w=stride_w,
                row_aligned=row_aligned,
                fits=fits,
                contiguous=contiguous,
                local=local,
            )
            and owner
        )
    if regime == "ChannelsLastRuns":
        return not nchw and row_fits
    if regime == "ChannelsLastSlots":
        return not nchw and slots
    raise ValueError(f"fold: unknown split {regime!r}; the op has {sorted(REGIMES)}")


def why_not(
    regime: str,
    *,
    nchw: bool,
    stride_h: int,
    stride_w: int,
    row_aligned: bool,
    fits: bool,
    row_fits: bool = True,
    slots: bool = False,
    contiguous: bool = False,
    local: bool = False,
    local_wins: bool = False,
    owner: bool = False,
    owner_wins: bool = False,
) -> str:
    """The predicate of `regime` that fails for the call, in words."""
    if regime == "LocalStripes+OwnerPacks":
        rest = why_not(
            "LocalStripes",
            nchw=nchw,
            stride_h=stride_h,
            stride_w=stride_w,
            row_aligned=row_aligned,
            fits=fits,
            contiguous=contiguous,
            local=local,
        )
        if rest:
            return rest
        if not owner:
            return (
                "stage C cannot pack into the own result shard: the result is not height-sharded in L1 with "
                "faces-mode rows (C' = 16), or the j-tiles do not pair (odd jbt, b_depth != 2), or a unit has more "
                "than 16 row-groups"
            )
        return ""
    if regime == "LocalStripes":
        rest = why_not(
            "ContiguousStripe",
            nchw=nchw,
            stride_h=stride_h,
            stride_w=stride_w,
            row_aligned=row_aligned,
            fits=fits,
            contiguous=contiguous,
        )
        if rest:
            return rest
        if not local:
            return (
                "no stripe lies in place: the input is not height-sharded in L1 with pages of W elements on every "
                "engaged cluster, or every stripe holds a pad row, straddles a shard or overruns its allocation"
            )
        return ""
    if regime == "ContiguousStripe":
        rest = why_not(
            "TripleTranspose", nchw=nchw, stride_h=stride_h, stride_w=stride_w, row_aligned=row_aligned, fits=True
        )
        if rest:
            return rest
        if not contiguous:
            return (
                "an input row is not whole tiles (W % 32 != 0), or the rings do not fit with the whole width in "
                "one unit (one j-block)"
            )
        return ""
    if regime == "ChannelsLastSlots":
        if nchw:
            return "the input is channels first (use_transpose_as_fold=True)"
        if not slots:
            return (
                "the call is not DRAM-interleaved to DRAM-interleaved with one tile row a DRAM slot, unpadded "
                "channels, stride_w equal to the DRAM bank count, whole-tile result rows and rings that fit "
                "(fold_program_artifacts.slots_facts)"
            )
        return ""
    if regime == "ChannelsLastRuns":
        if nchw:
            return "the input is channels first (use_transpose_as_fold=True)"
        if not row_fits:
            return "a result row is larger than one NoC transfer (one ring entry holds at least one result row)"
        return ""
    if not nchw:
        return "the input is not channels first (use_transpose_as_fold=False)"
    if stride_w > MAX_STRIDE_W:
        return f"stride_w {stride_w} > {MAX_STRIDE_W} (one DEST section per X_c entry)"
    if stride_h > MAX_STRIDE_H:
        return f"stride_h {stride_h} > {MAX_STRIDE_H} (one tile height of padded rows per stripe)"
    if not row_aligned:
        return "an input or output row is not a multiple of the L1 alignment"
    if not fits:
        return "the rings do not fit one ring's capacity or the cluster's L1 budget at one j-tile per unit"
    return ""


def select(
    *,
    nchw: bool,
    slots: bool = False,
    contiguous: bool = False,
    local: bool = False,
    local_wins: bool = False,
    owner: bool = False,
    owner_wins: bool = False,
    **facts,
) -> str:
    """The rule: a channels-first input is regrouped on the engines, its stripes read as runs of whole input rows
    where they can be (ContiguousStripe: no more work than TripleTranspose in any term, and `Y - runs` fewer
    transfers a stripe), else row by row (TripleTranspose); where stripes lie in the consuming cluster's own shard
    and the input bytes they save pay for the in-place code (`local_wins`: in-place bytes a cluster >
    LOCAL_MIN_BYTES_PER_CLUSTER), consumed in place (LocalStripes); and, of those, where stage C can pack into the
    own result shard and enough of the result lies there at few rounds (`owner_wins`: share >= OWNER_MIN_SHARE,
    rounds <= OWNER_MAX_ROUNDS), packed in place (LocalStripes+OwnerPacks); a channels-last input whose pages sit
    one to a DRAM slot with a bank a stride column is read by bank runs and regrouped on the engines
    (ChannelsLastSlots: one transfer an image row and bank, where Runs pays one a page); any other channels-last
    input moves whole runs (ChannelsLastRuns)."""
    if nchw:
        if not (contiguous and takes("ContiguousStripe", nchw=nchw, contiguous=contiguous, **facts)):
            return "TripleTranspose"
        if not (local and local_wins):
            return "ContiguousStripe"
        return "LocalStripes+OwnerPacks" if owner and owner_wins else "LocalStripes"
    return "ChannelsLastSlots" if slots else "ChannelsLastRuns"


def pick(
    *,
    nchw: bool,
    stride_h: int,
    stride_w: int,
    row_aligned: bool,
    fits: bool,
    row_fits: bool = True,
    slots: bool = False,
    contiguous: bool = False,
    local: bool = False,
    local_wins: bool = False,
    owner: bool = False,
    owner_wins: bool = False,
    split: str | None = None,
) -> str:
    """The regime of a call: `split` (a test pinning one), else the selection. A regime whose predicate does not
    hold raises ValueError (the op's validate() refuses such a call first, with NotImplementedError)."""
    facts = dict(
        nchw=nchw,
        stride_h=stride_h,
        stride_w=stride_w,
        row_aligned=row_aligned,
        fits=fits,
        row_fits=row_fits,
        slots=slots,
        contiguous=contiguous,
        local=local,
        local_wins=local_wins,
        owner=owner,
        owner_wins=owner_wins,
    )
    wanted = split or select(**facts)
    if wanted not in REGIMES:
        raise ValueError(f"fold: unknown split {wanted!r}; the op has {sorted(REGIMES)}")
    if not takes(wanted, **facts):
        raise ValueError(f"fold: split {wanted!r} cannot take this call: {why_not(wanted, **facts)}")
    return wanted
