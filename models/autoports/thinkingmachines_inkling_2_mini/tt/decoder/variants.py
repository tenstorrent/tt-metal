# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Explicitly selectable diagnostic builds for full and isolated decoder probes."""

# Prefill consumes the padded width before per-visit flags are lowered.
WIDE_W13_ROWS = {"INK_WIDE_W13_64": 64, "INK_WIDE_W13_1024": 1024, "INK_WIDE_W13_2048": 2048}

# Only paired wide visits consume these stages. Keep their order stable
# across command lines and drop them together at the unpaired boundary.
WIDE_FLOAT_STAGES = {
    "INK_WIDE_FLOAT_THREE": "three",
    "INK_WIDE_FLOAT_EDGE": "edge",
    "INK_WIDE_FLOAT_EDGE4": "edge4",
    "INK_WIDE_FLOAT_MASS": "mass",
    "INK_WIDE_FLOAT_EARLY_GATE": "early_gate",
    "INK_WIDE_FLOAT_EARLY_QUERY": "early_query",
    "INK_WIDE_FLOAT_CACHE_ROWS": "cache_rows",
    "INK_WIDE_FLOAT_ONCE": "once",
    "INK_WIDE_FLOAT_VECTOR_UPDATE": "vector_update",
    "INK_WIDE_FLOAT_SHARE": "share",
}

VARIANTS = (
    "INK_COMBINE_FOUR",
    "INK_TP_SIGNS",
    "INK_CONTEXT_RNE",
    "INK_PAIR_FIRST",
    "INK_PAIR_TWO",
    "INK_PAIR_THREE",
    "INK_PAIR_FOUR",
    "INK_PAIR_FIVE",
    "INK_PAIR_SIX",
    "INK_PAIR_SEVEN",
    "INK_MIXED_CACHE",
    "INK_LIGHT_LATE",
    "INK_LIGHT_POST",
    "INK_DENSE_POST",
    "INK_POST_EXPERT",
    "INK_POST_CTRL",
    "INK_POST_WO",
    "INK_COMPACT_PLAIN_MOE",
    "INK_PLAIN_EXPERTS_24",
    "INK_PLAIN_EXPERTS_30",
    "INK_PAIR_ALL",
    "INK_BYTE_KV",
    "INK_BYTE_WINDOW",
    "INK_NINTH_BIT",
    "INK_OFFSET_KV",
    "INK_PIPE_BYTES",
    "INK_WIDE_BYTES",
    "INK_CARRY_BYTES",
    "INK_SAT_BYTES",
    "INK_WIDE_FLOAT_TILED",
    "INK_WIDE_FLOAT_ROW",
    "INK_WIDE_FLOAT_WORD8",
    *WIDE_FLOAT_STAGES,
    "INK_FLOAT_ATTN",
    "INK_PRECISE_TAU",
    "INK_WIDE_FLOAT_PIPE",
    "INK_ROUTE_SUM",
    "INK_ROUTE_SIGNS",
    "INK_MOE_GROUP",
    "INK_GROUP_AHEAD",
    "INK_MOE_PLANES",
    "INK_ORDERED_DIRECT",
    "INK_ORDERED_W2",
    *WIDE_W13_ROWS,
    "INK_ORDERED_EXPERTS_6",
    "INK_ORDERED_EXPERTS_12",
    "INK_ORDERED_EXPERTS_18",
    "INK_MOE_FOLD",
    "INK_WIDE_FOLD_DOWN",
    "INK_WIDE_FOLD_DUO",
    "INK_WIDE_FOLD_TUNE",
    "INK_MOE_ALL_ACT",
    "INK_MOE_FINE_A",
    "INK_MOE_MASK_LOW",
    "INK_MOE_WEIGHT_MASK",
    "INK_MOE_WIDE_LOAD",
    "INK_MOE_SEPARATE_LOW",
    "INK_MOE_FIRST_LOW",
    "INK_MOE_MASK_BATCH",
    "INK_MOE_CACHE",
    "INK_MOE_SUM",
    "INK_MOE_AHEAD",
    "INK_WIDE_GATE_PAIR",
    "INK_LOCAL_QKV",
    "INK_HALF_QKV",
    "INK_SIX_QKV",
    "INK_QKV_SIGNS",
    "INK_QKV_PAIR",
    "INK_WIDE_QKV_TILE",
    "INK_QKV_LOAD",
    "INK_HALF_MLP",
    "INK_HALF_WO",
    "INK_LANE_QKV",
    "INK_FOLD_QKV",
    "INK_FOLD_BATCH",
    "INK_FOLD_COMPACT",
    "INK_MASK_QKV_ROWS",
    "INK_MASK_QKV_FACES",
    "INK_QKV_PIPE",
    "INK_QKV_FOUR",
    "INK_FOLD_RUN",
    "INK_EXPAND_LOOP",
    "INK_EXPAND_MASK",
    "INK_EXPAND_UNROLL",
    "INK_LOCAL_CTRL",
    "INK_CTRL_BLOCK",
    "INK_CTRL_SPLIT_DOWN",
    "INK_CTRL_FOLD",
    "INK_WO_FOLD",
    "INK_MASK_FOLD_ROWS",
    "INK_CTRL_UP_BLOCK",
    "INK_CTRL_UP_INPUT",
    "INK_CTRL_UP_VECTOR",
    "INK_CTRL_REUSE",
    "INK_LOCAL_WO",
    "INK_WO_MASK_BLOCK",
    "INK_WO_MASK_PAIR",
    "INK_WO_MASK_WAVE",
    "INK_WO_MASK_PIPE",
    "INK_WO_FUSE",
    "INK_WO_GRID",
    "INK_LOW_REL",
    "INK_POST_RESIDENT",
    "INK_WIDE_SFEXP",
    "INK_WIDE_SFCAST",
    "INK_WIDE_SFSHIFT",
    "INK_WIDE_SFACCUM",
    "INK_WIDE_SFMASK",
    "INK_RESIDENT_ATTN",
    "INK_SHARED_PAGES",
    "INK_PREFETCH_LOCAL",
    "INK_HALF_RNE",
    "INK_HEAD_PLANES",
    "INK_HEAD_VECTOR",
    "INK_TYPED_PLANES",
    "INK_TINY_HEADS",
    "INK_HEAD_CACHE",
    "INK_PREFETCH_HEAD_PLANES",
    "INK_DENSE_HEADS",
    "INK_HEAD_LOOP",
    "INK_REL_AHEAD",
    "INK_ALIGNED_HALF_RNE",
    "INK_DUAL_COEFF",
    "INK_STRIPE_ROWS",
    "INK_CTRL_SFPU",
    "INK_CTRL_STREAM",
    "INK_CTRL_SHORT",
    "INK_CTRL_PACKET",
    "INK_CTRL_PULL",
    "INK_CTRL_FACES",
    "INK_CTRL_BANDS",
    "INK_CTRL_NORM",
    "INK_CTRL_APPLY",
    "INK_STRIPE_ACT",
    "INK_CTRL_STAGE",
    "INK_CTRL_BALANCE",
    "INK_CTRL_PRIORITY",
    "INK_CTRL_TINY",
    "INK_STRIPE_TREE",
    "INK_STRIPE_SHARE",
    "INK_STRIPE_MIRROR",
    "INK_STRIPE_ROTATE",
    "INK_STRIPE_QUERY_CAST",
    "INK_STRIPE_QUERY_ROWS",
    "INK_STRIPE_KV_SEND",
    "INK_STRIPE_COLUMNS",
    "INK_STRIPE_COLUMN_CAST",
    "INK_STRIPE_COLUMN_FAN",
    "INK_STRIPE_REVERSE",
    "INK_STRIPE_SPLIT_READS",
    "INK_STRIPE_PIPE",
    "INK_STRIPE_CLOCK",
    "INK_STRIPE_FETCH_ROWS",
    "INK_STRIPE_PRODUCT_ROWS",
    "INK_STRIPE_DOT4",
    "INK_STRIPE_TRIPLE",
    "INK_STRIPE_LINE_CAST",
    "INK_STRIPE_PLANES",
    "INK_STRIPE_WIDE_RNE",
    "INK_STRIPE_WIDE_SUM",
    "INK_BATCH_STRIPES",
    "INK_BATCH_READ",
    "INK_STRIPE_LINEAR",
    "INK_DENSE_PAGES",
    "INK_HEAD_WORKERS",
    "INK_HEAD_SHORT",
    "INK_HEAD_ARRIVAL",
    "INK_HEAD_SEND",
    "INK_NEW_PARTIAL",
    "INK_EARLY_PAD",
    "INK_RNE_PACK",
    "INK_WIDE_PARALLEL",
    "INK_WIDE_OVERLAP",
    "INK_WIDE_RESIDENT",
    "INK_WIDE_TEAM",
    "INK_ROUTER_BANK",
    "INK_ROUTER_SHORT",
    "INK_ROUTER_BLOCK",
    "INK_DISTRIBUTE_ROWS",
    "INK_ROW_PLAIN",
    "INK_ROW_MASKED",
    "INK_ROW_LOCAL",
    "INK_PACK_PROMPTS",
    "INK_PROMPT_SLOTS",
    "INK_SUM_FOUR",
    "INK_SUM_EIGHT",
    "INK_SUM_ACK",
    "INK_WO_SUM",
    "INK_SUM_VECTOR",
    "INK_WO_BLOCK",
    "INK_WO_SHARE",
    "INK_ROW_CAST",
    "INK_ROW_PULL",
    "INK_ROW_SPLIT",
    "INK_ROW_STREAM",
    "INK_ROW_TEAM",
    "INK_ROW_ACK",
    "INK_ROW_SQUARE",
    "INK_ROW_PAIRS",
    "INK_ROW_BLOCK",
    "INK_ROW_OWNER",
    "INK_ROW_PREFETCH",
    "INK_WIDE_BLOCK_K",
    "INK_WIDE_SHARE_W",
    "INK_WIDE_HIDE_W",
    "INK_DECODE_BLOCK_K",
    "INK_STRIPE",
    "INK_TILED_PAIR",
    "INK_CORRECT_CTRL",
    "INK_LOW_QKV",
    "INKLING_LOW_WO",
    "INK_TP_CONV",
    "INK_TP_PHASES",
    "INK_TP_BURST",
    "INK_TP_ACK",
    "INK_TP_FORWARD",
    "INK_TP_LOCAL",
    "INK_TP_CLOCK",
    "INK_CTRL_AHEAD",
    "INK_ROUTER_AHEAD",
    "INK_TP_EARLY",
    "INK_TP_LATE",
    "INK_TP_FANOUT",
    "INK_FAST_RELEASE",
    "INK_PULL_STRIPES",
    "INK_FACECAST",
    "INK_LOCAL_SYNC",
    "INK_MULTICAST",
    "INK_DIRECT",
    "INKLING_FIXED_SPLITS",
    "INKLING_FAST_DECODE",
    "INKLING_POLY_EXP",
    "INKLING_TEAM_REDUCE",
    "INKLING_PIPELINED_QK",
    "INKLING_DUAL_KV",
    "INK_MOE_DUAL",
    "INK_MOE_SITU",
    "INK_MOE_NORM",
    "INK_MOE_ROUTE",
    "INK_MOE_BLOCK",
    "INK_MOE_SINGLE",
    "INK_MOE_ROWSEND",
    "INK_MOE_PUSH",
    "INK_MOE_SIX",
    "INK_MOE_SPLIT",
    "INK_MOE_EARLY",
    "INK_MOE_TRIM",
    "INK_STRIPE_VECTOR",
    "INK_STRIPE_REUSE",
    "INK_KEEP_STRIPES",
    "INK_SHARED_COEFF",
    "INKLING_PROLOGUE_GROUPS",
    "INKLING_LOW_GATE",
    "INKLING_FP16_KV",
    "INK_PRECISE_HISTORY",
    "INK_FLOAT_RING",
    "INK_STRIPE_RATIONAL",
    "INK_RESIDENT",
    "INK_MOE_OUTER",
    "INK_MOE_LOW_X",
    "INK_MOE_LOW_A",
    "INK_KEY_GLOBAL",
    "INK_SLIDING_KV",
    "INK_FOLD_SEND_B1",
)


def signed_scaled_front(variant):
    """A shared full-tile FP16 projection bank usable on both sides of a cache transition."""
    return {
        "INK_HALF_QKV",
        "INK_SIX_QKV",
        "INK_QKV_SIGNS",
        "INK_LANE_QKV",
        "INK_LOCAL_QKV",
        "INK_LOW_QKV",
        "INK_STRIPE",
    }.issubset(variant) and not {"INK_LIGHT_LATE", "INK_HALF_MLP"}.intersection(variant)


def expert_schedule(variant):
    """Folded expert groups occupy the sparse product scratch and supply both terms."""
    widths = WIDE_W13_ROWS.keys() & set(variant)
    if widths and (len(widths) != 1 or "INK_ORDERED_DIRECT" not in variant):
        raise ValueError("Choose one W13 prefill threshold with direct ordered experts")
    if "INK_WIDE_FOLD_TUNE" in variant and "INK_WIDE_FOLD_DUO" not in variant:
        raise ValueError("Tuned prefill requires the cooperative W13 schedule")
    if "INK_WIDE_FOLD_DUO" in variant and "INK_WIDE_FOLD_DOWN" not in variant:
        raise ValueError("Cooperative W13 scheduling requires the shared W2 schedule")
    if "INK_MOE_FOLD" not in variant:
        if "INK_WIDE_FOLD_DOWN" in variant:
            raise ValueError("Sharing expanded W2 tiles requires folded expert products")
        return variant
    required = {
        "INK_MOE_PLANES",
        "INK_MOE_LOW_X",
        "INK_MOE_LOW_A",
        "INK_MOE_OUTER",
        "INK_MOE_DUAL",
        "INK_MOE_EARLY",
        "INK_MOE_TRIM",
        "INK_MOE_SITU",
        "INK_MOE_NORM",
    }
    conflicts = {
        "INK_HALF_MLP",
        "INK_MOE_MASK_LOW",
        "INK_MOE_FINE_A",
        "INK_MOE_SUM",
        "INK_MOE_WEIGHT_MASK",
        "INK_MOE_WIDE_LOAD",
        "INK_MOE_SEPARATE_LOW",
        "INK_MOE_DIRECT_LOW",
        "INK_MOE_FIRST_LOW",
        "INK_MOE_MASK_BATCH",
    }
    if not required.issubset(variant) or conflicts.intersection(variant):
        raise ValueError("Folded experts require scaled, trimmed XA with dual reads and eight high lanes")
    skip = {"INK_MOE_CACHE", "INK_MOE_AHEAD", "INK_MOE_PUSH", "INK_MOE_SIX", "INK_MOE_SPLIT"}
    return tuple(k for k in variant if k not in skip)


PLAIN_BANKS = {"INK_PLAIN_EXPERTS_24": 24, "INK_PLAIN_EXPERTS_30": 30}
ORDERED_BANKS = {"INK_ORDERED_EXPERTS_6": 6, "INK_ORDERED_EXPERTS_12": 12, "INK_ORDERED_EXPERTS_18": 18}


def schedule(variant, rows):
    """Row-dependent transfers and reductions leave the arithmetic unchanged."""
    if "INK_FOLD_SEND_B1" in variant:
        if not {"INK_MOE_FOLD", "INK_MOE_SINGLE", "INK_MOE_GROUP", "INK_MOE_ROUTE", "INK_MOE_BLOCK"}.issubset(variant):
            raise ValueError("Compact activation sends require single-token folded experts")
        if rows != 1:
            variant = tuple(k for k in variant if k != "INK_FOLD_SEND_B1")
    if "INK_SLIDING_KV" in variant and "INK_KEY_GLOBAL" not in variant:
        raise ValueError("Sliding helpers extend the resident global key helper schedule")
    if "INK_KEY_GLOBAL" in variant:
        required = {
            "INK_MIXED_CACHE",
            "INK_SAT_BYTES",
            "INK_HEAD_CACHE",
            "INK_RESIDENT",
            "INKLING_FIXED_SPLITS",
            "INKLING_DUAL_KV",
            "INKLING_FAST_DECODE",
        }
        if not required.issubset(variant):
            raise ValueError("Global key helpers require resident mixed SAT with dual readers and fixed cached heads")
    if ORDERED_BANKS.keys() & set(variant) and rows == 1 and "INK_MOE_SINGLE" not in variant:
        raise ValueError("Ordered single-row experts require the single-row dataflow")
    variant = expert_schedule(variant)
    if "INK_QKV_FOUR" in variant:
        # The full vector expansion saved time at four rows but cost
        # more than the scalar expansion at two. Choose by trace width.
        required = {"INK_BATCH_STRIPES", "INK_BATCH_READ", "INK_FOLD_BATCH", "INK_FOLD_COMPACT"}
        if not required.issubset(variant):
            raise ValueError("Four-row QKV scheduling requires folded compact stripe reads")
        variant = tuple(k for k in variant if k != "INK_QKV_FOUR")
        if rows == 4:
            options = ("INK_MASK_QKV_ROWS", "INK_QKV_PIPE", "INK_FOLD_RUN", "INK_MASK_QKV_FACES")
            variant += tuple(k for k in options if k not in variant)
    expansion = {"INK_EXPAND_LOOP", "INK_EXPAND_MASK", "INK_EXPAND_UNROLL"}.intersection(variant)
    if "INK_CTRL_UP_VECTOR" in variant and "INK_CTRL_UP_INPUT" not in variant:
        raise ValueError("Vectorized gate masks require masked controller inputs")
    if "INK_CTRL_UP_INPUT" in variant and "INK_LOCAL_CTRL" not in variant:
        raise ValueError("Gate input masks require local controller weights")
    if expansion and ("INK_FOLD_QKV" not in variant or len(expansion) > 1):
        raise ValueError("Select a single expansion for folded QKV")
    if "INK_HEAD_SEND" in variant and "INK_HEAD_ARRIVAL" not in variant:
        raise ValueError("Head placement requires independent arrivals")
    if "INK_HEAD_ARRIVAL" in variant:
        required = {
            "INKLING_TEAM_REDUCE",
            "INKLING_DUAL_KV",
            "INKLING_FAST_DECODE",
            "INK_MULTICAST",
            "INKLING_FIXED_SPLITS",
        }
        if not required.issubset(variant) or "INK_PREFETCH_LOCAL" in variant:
            raise ValueError("Independent head arrivals require direct broadcast and the dual KV streams")
    if "INK_ROUTE_SIGNS" in variant and ("INK_ROUTE_SUM" not in variant or "INK_HALF_MLP" in variant):
        raise ValueError("Router signs require four BF16 lane pairs")
    if "INK_WO_GRID" in variant and "INK_WO_FUSE" not in variant:
        raise ValueError("An extended output grid requires paired high and low terms")
    if "INK_WO_FUSE" in variant and (
        not {"INK_LOCAL_WO", "INKLING_LOW_WO"}.issubset(variant) or "INK_WO_MASK_PIPE" in variant
    ):
        raise ValueError("The fused output needs local masks and a dedicated input ring")
    if "INK_WIDE_QKV_TILE" in variant and not {"INK_LANE_QKV", "INK_LOCAL_QKV", "INK_LOW_QKV"}.issubset(variant):
        raise ValueError("Four-column QKV requires local lane products for both input terms")
    if "INK_QKV_SIGNS" in variant:
        required = {"INK_LANE_QKV", "INK_LOCAL_QKV", "INK_LOW_QKV"}
        if not required.issubset(variant) or "INK_LIGHT_LATE" in variant:
            raise ValueError("Signed QKV requires lane partials across all visits")
    if "INK_HALF_WO" in variant:
        required = {"INK_LOCAL_WO", "INKLING_LOW_WO", "INK_FLOAT_ATTN", "INK_PAIR_ALL"}
        conflicts = {"INK_WO_MASK_PIPE", "INK_LIGHT_LATE"}
        if not signed_scaled_front(variant):
            conflicts.add("INK_TINY_HEADS")
        if not required.issubset(variant) or conflicts.intersection(variant):
            raise ValueError("Scaled WO needs paired attention and ordinary local masks")
    if "INK_HALF_MLP" in variant:
        required = {
            "INK_SIX_QKV",
            "INK_HALF_QKV",
            "INK_MOE_LOW_X",
            "INK_MOE_PLANES",
            "INK_ROUTE_SUM",
            "INK_ROUTE_SIGNS",
            "INK_MOE_OUTER",
            "INK_DIRECT",
        }
        if not required.issubset(variant) or {"INK_MOE_FOLD", "INK_TINY_HEADS", "INK_LIGHT_LATE"}.intersection(variant):
            raise ValueError("Half expert inputs need paired, separately summed W13 and router products")
    if "INK_MOE_WIDE_LOAD" in variant and "INK_MOE_WEIGHT_MASK" not in variant:
        raise ValueError("Four-row loads require masking the expert weights")
    if "INK_MOE_FIRST_LOW" in variant and "INK_MOE_SEPARATE_LOW" not in variant:
        raise ValueError("The first high lane requires separate low products")
    if "INK_MOE_SEPARATE_LOW" in variant and ("INK_MOE_WEIGHT_MASK" not in variant or "INK_MOE_MASK_LOW" in variant):
        raise ValueError("Separate low faces require high-only weight masks")
    if "INK_MOE_MASK_BATCH" in variant and "INK_MOE_WEIGHT_MASK" not in variant:
        raise ValueError("Batched masks require masking the expert weights")
    if "INK_MOE_MASK_LOW" in variant and "INK_MOE_PLANES" not in variant:
        raise ValueError("Masking the lower expert term requires eight planes")
    if "INK_MOE_WEIGHT_MASK" in variant:
        lower = "INK_MOE_SEPARATE_LOW" if "INK_MOE_SEPARATE_LOW" in variant else "INK_MOE_MASK_LOW"
        needed = {lower, "INK_MOE_CACHE", "INK_MOE_AHEAD", "INK_MOE_LOW_X", "INK_MOE_LOW_A", "INK_MOE_PLANES"}
        if not needed.issubset(variant) or "INK_MOE_FINE_A" in variant:
            raise ValueError("Weight masks need a pipelined cache and both ordinary lower terms")
    if "INK_MASK_QKV_FACES" in variant and not {"INK_MASK_QKV_ROWS", "INK_BATCH_READ"}.issubset(variant):
        raise ValueError("Face-major stripes require compact multirow QKV pulls")
    if "INK_MASK_QKV_ROWS" in variant and not {"INK_FOLD_COMPACT", "INK_FOLD_BATCH", "INK_BATCH_STRIPES"}.issubset(
        variant
    ):
        raise ValueError("Vector QKV masks require compact folded inputs")
    if "INK_MASK_FOLD_ROWS" in variant:
        if not {"INK_CTRL_FOLD", "INK_WO_FOLD"}.intersection(variant):
            raise ValueError("Vector masks need folded controller or WO projections")
        for projection in ("CTRL", "WO"):
            if f"INK_{projection}_FOLD" in variant and f"INK_LOCAL_{projection}" not in variant:
                raise ValueError(f"Folded {projection} needs local masks")
    skip = set() if rows == 1 else expansion
    if "INK_QKV_PIPE" in variant:
        single = "INK_FOLD_QKV" in variant
        compact = "INK_FOLD_COMPACT" in variant
        if not (single or compact) or (compact and "INK_BATCH_READ" not in variant):
            raise ValueError("Pipelined QKV needs folded stripes pulled into disjoint regions")
        if not ((rows == 1 and single) or (rows in (2, 4) and compact)):
            skip.add("INK_QKV_PIPE")
    if rows not in (2, 4):
        skip.update(
            (
                "INK_FOLD_BATCH",
                "INK_FOLD_COMPACT",
                "INK_BATCH_STRIPES",
                "INK_BATCH_READ",
                "INK_MASK_FOLD_ROWS",
                "INK_MASK_QKV_ROWS",
                "INK_MASK_QKV_FACES",
            )
        )
    if "INK_LOCAL_WO" in variant:
        skip.add("INK_WO_SUM")
    if "INK_LOCAL_CTRL" in variant:
        skip.add("INK_CTRL_TINY")
    if rows == 1:
        # Only a single row needs the two operand terms. Masking two
        # rows is cheaper than expanding every weight in this case.
        skip.update(
            (
                "INK_MOE_ROWSEND",
                "INK_MOE_WEIGHT_MASK",
                "INK_MOE_MASK_BATCH",
                "INK_MOE_SEPARATE_LOW",
                "INK_MOE_FIRST_LOW",
                "INK_MOE_WIDE_LOAD",
            )
        )
    else:
        skip.update(("INK_PREFETCH_LOCAL", "INK_FOLD_QKV"))
        if rows not in (2, 4) or "INK_MASK_FOLD_ROWS" not in variant:
            skip.update(("INK_CTRL_FOLD", "INK_WO_FOLD"))
        skip.update(
            (
                "INK_PULL_STRIPES",
                "INK_STRIPE_LINEAR",
                "INK_CTRL_STAGE",
                "INK_CTRL_TINY",
                "INK_STRIPE_SHARE",
                "INK_FAST_RELEASE",
                "INK_MOE_SINGLE",
                "INK_MOE_PUSH",
                "INK_MOE_SIX",
                "INK_MOE_SPLIT",
            )
        )
    if rows < 4:
        if "INK_CTRL_SHORT" not in variant:
            skip.update(("INK_CTRL_SFPU", "INK_CTRL_STREAM"))
        skip.update(("INK_STRIPE_REUSE", "INK_SHARED_COEFF", "INK_KEEP_STRIPES"))
        if "INK_CORRECT_CTRL" not in variant:
            skip.add("INK_TILED_PAIR")
    return tuple(k for k in variant if k not in skip)


def float_history(variant):
    """The raw FP32 ring stores identity taps separately from the convolution."""
    active = "INK_FLOAT_RING" in variant
    if active and "INK_PRECISE_HISTORY" not in variant:
        raise ValueError("FP32 history requires unfolded K and V coefficients")
    return active


BYTE_OPTIONS = (
    "INK_NINTH_BIT",
    "INK_OFFSET_KV",
    "INK_PIPE_BYTES",
    "INK_WIDE_BYTES",
    "INK_CARRY_BYTES",
    "INK_SAT_BYTES",
)


def wide_attention_options(variant, paired):
    """Propagate the same physical layout to wide prefill and fused decode."""
    options = {}
    if not paired:
        return options
    if "INK_WIDE_FLOAT_PIPE" in variant:
        stages = ("cache", "store", "aligned", "exp8", "cast", "mop", "double", "rel", "ahead")
        if "INK_WIDE_FLOAT_TILED" in variant:
            stages += ("tile", "bias", "fold", "cross")
        if "INK_WIDE_FLOAT_ROW" in variant:
            stages += ("row", "defer", "ahead_pv")
        if "INK_WIDE_FLOAT_WORD8" in variant:
            stages += ("word8",)
        options["float_options"] = stages + tuple(stage for flag, stage in WIDE_FLOAT_STAGES.items() if flag in variant)
    if "INK_BYTE_KV" in variant:
        options["byte_kv"] = True
        options["ninth_bit"] = "INK_NINTH_BIT" in variant
        options["offset_kv"] = "INK_OFFSET_KV" in variant
        options["byte_options"] = tuple(key for key in ("wide", "pipe") if "INK_" + key.upper() + "_BYTES" in variant)
    return options


def paired_visits(variant):
    """Choose whole groups of six visits, matching the hybrid buffer mapping."""
    lengths = {
        "INK_PAIR_FIRST": 6,
        "INK_PAIR_TWO": 12,
        "INK_PAIR_THREE": 18,
        "INK_PAIR_FOUR": 24,
        "INK_PAIR_FIVE": 30,
        "INK_PAIR_SIX": 36,
        "INK_PAIR_SEVEN": 42,
        "INK_PAIR_ALL": 48,
    }
    selected = [count for key, count in lengths.items() if key in variant]
    if len(selected) > 1:
        raise ValueError("Select just one paired-cache extent")
    if selected and not {"INKLING_FIXED_SPLITS", "INKLING_FP16_KV"}.issubset(variant):
        raise ValueError("The paired schedule extends the fixed FP16 KV path")
    if "INK_BYTE_KV" in variant and (not selected or "INK_FLOAT_ATTN" not in variant or "INK_LIGHT_LATE" in variant):
        raise ValueError("Byte corrections require precise paired attention with a uniform compute schedule")
    if "INK_BYTE_WINDOW" in variant and not {"INK_BYTE_KV", "INK_WIDE_FLOAT_TILED"}.issubset(variant):
        raise ValueError("A shared correction window requires compact KV and tiled prefill")
    if "INK_SAT_BYTES" in variant and "INK_CARRY_BYTES" not in variant:
        raise ValueError("Saturating byte expansion requires the high-word carry")
    if "INK_CARRY_BYTES" in variant and not {"INK_OFFSET_KV", "INK_NINTH_BIT"}.issubset(variant):
        raise ValueError("The high-word carry is defined only for nine-bit offset corrections")
    if "INK_BYTE_KV" not in variant and any(k in variant for k in BYTE_OPTIONS):
        raise ValueError("Compact expansion options require the six-plane layout")
    if "INK_BYTE_KV" in variant and {"INK_BURST_KV", "INK_BURST_PAIR", "INK_TAGGED_KV"}.intersection(variant):
        raise ValueError("Alternate transfer layouts do not accept compact corrections")
    if {"INK_HEAD_LOOP", "INK_REL_AHEAD"}.intersection(variant):
        required = {"INK_TINY_HEADS", "INK_HEAD_CACHE", "INKLING_DUAL_KV", "INKLING_PIPELINED_QK"}
        if not required.issubset(variant) or "INK_STREAM_QK" in variant:
            raise ValueError("Narrow page scheduling needs independent reads and cached small heads")
    if WIDE_FLOAT_STAGES.keys() & set(variant):
        if not selected or not {"INK_FLOAT_ATTN", "INK_WIDE_FLOAT_WORD8"}.issubset(variant):
            raise ValueError("The extra wide stages require the paired WORD8 schedule")
        if "INK_WIDE_FLOAT_EDGE" in variant and "INK_WIDE_FLOAT_THREE" not in variant:
            raise ValueError("Edge masks require three direct probability tiles")
        if "INK_WIDE_FLOAT_EDGE4" in variant and "INK_WIDE_FLOAT_EDGE" not in variant:
            raise ValueError("The fourth mask needs the first three edge masks")
        if "INK_WIDE_FLOAT_ONCE" in variant and "INK_BYTE_WINDOW" not in variant:
            raise ValueError("Expansion reuse requires the compact correction workspace")
    if "INK_WIDE_FLOAT_WORD8" in variant and "INK_WIDE_FLOAT_ROW" not in variant:
        raise ValueError("Word loads require pipelined probability products")
    if "INK_WIDE_FLOAT_ROW" in variant and "INK_WIDE_FLOAT_TILED" not in variant:
        raise ValueError("Row conversion requires tiled QK and two banks of probability planes")
    if "INK_WIDE_FLOAT_TILED" in variant and not {"INK_WIDE_FLOAT_PIPE", "INK_PRECISE_TAU"}.issubset(variant):
        raise ValueError("Tiled scores require the full pipeline and Q28 tau")
    # The native 13/14-bit shifts round even ties upwards on Blackhole.
    # Use the verified 16-bit aligned pair or the explicit conversion.
    if ("INK_HALF_RNE" in variant) != ("INK_ALIGNED_HALF_RNE" in variant):
        raise ValueError("FP16 round-to-even needs alignment to the BF16 shift")
    if "INK_TINY_HEADS" in variant and "INK_TYPED_PLANES" in variant:
        raise ValueError("The matrix row MOP requires 32 by 32 tiles")
    if "INK_TINY_HEADS" in variant:
        required = {"INK_HEAD_PLANES", "INK_FLOAT_ATTN", "INK_FLOAT_RING", "INKLING_LOW_GATE", "INKLING_LOW_WO"}
        conflicts = {"INK_HALF_MLP", "INK_BURST_PAIR"}
        if not signed_scaled_front(variant):
            conflicts.update(("INK_HALF_QKV", "INK_HALF_WO"))
        elif "INK_HALF_WO" in variant and not {"INK_LOCAL_WO", "INK_PAIR_ALL"}.issubset(variant):
            raise ValueError("Small heads with scaled output require all paired visits and local WO")
        if not selected or not required.issubset(variant) or conflicts.intersection(variant):
            raise ValueError("Small attention operands require paired attention and compatible full-tile projections")
        if selected[0] != 48 and not {"INK_LIGHT_LATE", "INK_LIGHT_POST", "INK_BYTE_KV"}.intersection(variant):
            raise ValueError("Small attention operands must be disabled with unpaired KV pages")
    elif {"INK_HEAD_CACHE", "INK_DENSE_HEADS", "INK_PREFETCH_HEAD_PLANES"}.intersection(variant):
        raise ValueError("Cached and dense 8-row schedules require small attention operands")
    if "INK_MIXED_CACHE" in variant:
        if selected not in ([30], [36], [42]) or "INK_BYTE_KV" not in variant:
            raise ValueError("Mixed cache needs five to seven paired banks and byte corrections")
        conflicts = {"INK_LIGHT_LATE", "INK_LIGHT_POST"}
        if not signed_scaled_front(variant):
            conflicts.add("INK_HALF_QKV")
        if conflicts.intersection(variant):
            raise ValueError("Mixed cache selects its own signed late schedule")
    return selected[0] if selected else 0


def expanded_prefix(variant):
    """Number of visits with expanded corrections before the first compact page."""
    # Trade one eight-plane bank and one four-plane bank for two
    # six-plane banks, preserving exactly 48 planes per physical ID.
    return 48 - paired_visits(variant) if "INK_MIXED_CACHE" in variant else 0


def cache_planes(variant, visit):
    """Physical 128 × 128 matrices per page on one chip."""
    if visit >= paired_visits(variant):
        return 4
    return 6 if "INK_BYTE_KV" in variant and visit >= expanded_prefix(variant) else 8


EXPERT_MASKS = frozenset(
    {
        "INK_MOE_PLANES",
        "INK_MOE_FOLD",
        "INK_WIDE_FOLD_DOWN",
        "INK_WIDE_FOLD_DUO",
        "INK_WIDE_FOLD_TUNE",
        "INK_MOE_ALL_ACT",
        "INK_MOE_CACHE",
        "INK_MOE_AHEAD",
        "INK_MOE_SUM",
        "INK_MOE_FINE_A",
        "INK_MOE_MASK_LOW",
        "INK_MOE_WEIGHT_MASK",
        "INK_MOE_SEPARATE_LOW",
        "INK_MOE_DIRECT_LOW",
        "INK_MOE_FIRST_LOW",
        "INK_MOE_WIDE_LOAD",
        "INK_MOE_MASK_BATCH",
        "INK_WIDE_GATE_PAIR",
    }
)


def visit_schedule(variant, visit):
    """Use smaller products after a fixed number of complete hybrid banks.

    The two segments share ordinary weights, the masked router, the raw
    history format and the same FP32 residual blocks. Keep the extent flag
    on both so descriptor generation still validates every cache stride.
    """
    if "INK_POST_RESIDENT" in variant:
        # The paired kernel implements its own precise softmax. Only
        # the unpaired suffix may use resident scores and shared reads.
        if not {"INK_LIGHT_POST", "INK_MIXED_CACHE"}.intersection(variant):
            raise ValueError("Late resident scores require a split attention schedule")
        late = (
            "INK_WIDE_SFEXP",
            "INK_WIDE_SFCAST",
            "INK_WIDE_SFSHIFT",
            "INK_WIDE_SFACCUM",
            "INK_WIDE_SFMASK",
            "INK_RESIDENT_ATTN",
            "INK_SHARED_PAGES",
        )
        if set(late).intersection(variant) or "INK_DENSE_PAGES" not in variant:
            raise ValueError("Use dense pages without global SFPU overrides for late resident scores")
        variant = tuple(k for k in variant if k != "INK_POST_RESIDENT")
        if visit >= paired_visits(variant):
            variant += late
    plain = PLAIN_BANKS.keys() & set(variant)
    if plain:
        required = {"INK_MIXED_CACHE", "INK_PAIR_SIX", "INK_MOE_FOLD", "INK_MOE_PLANES"}
        if (
            len(plain) != 1
            or not required.issubset(variant)
            or {"INK_POST_EXPERT", "INK_COMPACT_PLAIN_MOE"}.intersection(variant)
        ):
            raise ValueError("Use one expert cutoff within the four compact KV banks")
        # This changes only the arithmetic over existing high and low
        # operands. Keep the physical layout and compact KV correction.
        plain_limit = PLAIN_BANKS[next(iter(plain))]
    ordered = ORDERED_BANKS.keys() & set(variant)
    if "INK_ORDERED_DIRECT" in variant and not ordered:
        raise ValueError("Direct low products require an ordered expert prefix")
    if "INK_ORDERED_W2" in variant and not {
        "INK_ORDERED_EXPERTS_12",
        "INK_ORDERED_DIRECT",
        "INK_MOE_PLANES",
        "INK_MOE_LOW_A",
        "INK_MOE_TRIM",
    }.issubset(variant):
        raise ValueError("Separate W2 dots require twelve ordered expert visits with direct low products")
    if ordered:
        if len(ordered) != 1:
            raise ValueError("Choose exactly one ordered expert boundary")
        limit = ORDERED_BANKS[next(iter(ordered))]
        if (
            not {"INK_MOE_FOLD", "INK_PROMPT_SLOTS"}.issubset(variant)
            or paired_visits(variant) < 24
            or ("INK_BYTE_KV" in variant and expanded_prefix(variant) < limit)
        ):
            raise ValueError("Ordered expert visits must fit entirely on expanded banks")
        # Limit changes to a whole number of six-visit banks.
        drop = ordered | {"INK_ORDERED_DIRECT", "INK_ORDERED_W2", *WIDE_W13_ROWS}
        restore = ()
        if visit < limit:
            drop.update(
                (
                    "INK_MOE_FOLD",
                    "INK_WIDE_FOLD_DOWN",
                    "INK_WIDE_FOLD_DUO",
                    "INK_WIDE_FOLD_TUNE",
                    "INK_MOE_ROWSEND",
                    "INK_MOE_ALL_ACT",
                )
            )
            restore = ("INK_MOE_CACHE", "INK_MOE_AHEAD")
            if "INK_ORDERED_W2" in variant:
                restore += ("INK_MOE_W2_PARTIALS",)
            if "INK_MOE_SINGLE" not in variant:
                low = "INK_MOE_DIRECT_LOW" if "INK_ORDERED_DIRECT" in variant else "INK_MOE_SEPARATE_LOW"
                restore += ("INK_MOE_WEIGHT_MASK", low, "INK_MOE_WIDE_LOAD")
        variant = (*(k for k in variant if k not in drop), *(k for k in restore if k not in variant))
    if plain:
        if visit >= plain_limit:
            plain.update(EXPERT_MASKS)
            plain.add("INK_MOE_ROWSEND")
        variant = tuple(k for k in variant if k not in plain)
    if "INK_COMPACT_PLAIN_MOE" in variant and "INK_MIXED_CACHE" not in variant:
        raise ValueError("A distinct middle expert path requires mixed KV")
    if {"INK_POST_WO", "INK_POST_CTRL", "INK_POST_EXPERT"}.intersection(variant):
        if not {"INK_MIXED_CACHE", "INK_LIGHT_POST"}.intersection(variant) or "INK_DENSE_POST" in variant:
            raise ValueError("Select late stages only for a shared masked QKV bank")
    dense = "INK_DENSE_POST" in variant
    if dense and (not signed_scaled_front(variant) or "INK_LIGHT_POST" not in variant):
        raise ValueError("Dense post-boundary QKV needs a signed split with shared binary16 weights")
    if "INK_MIXED_CACHE" in variant:
        if expanded_prefix(variant) <= visit < paired_visits(variant):
            if "INK_COMPACT_PLAIN_MOE" in variant:
                return tuple(k for k in variant if k not in EXPERT_MASKS)
            return variant
        # Both outer segments use standard paired and unpaired kernels.
        compact = {"INK_MIXED_CACHE", "INK_BYTE_KV", "INK_BYTE_WINDOW", "INK_WIDE_FLOAT_ONCE", *BYTE_OPTIONS}
        variant = (*(k for k in variant if k not in compact), "INK_LIGHT_POST")
    retain = "INK_LIGHT_POST" in variant
    if not retain and "INK_LIGHT_LATE" not in variant:
        return variant
    if retain:
        needed = {"INK_QKV_SIGNS", "INK_LANE_QKV", "INK_LOCAL_QKV", "INK_LOW_QKV"}
        conflicts = {"INK_LIGHT_LATE", "INK_HALF_WO", "INK_HALF_MLP", "INK_BYTE_KV"}
        if not needed.issubset(variant) or conflicts.intersection(variant):
            raise ValueError("A signed split needs four lane sums and ordinary dense and expert operands")
    n = paired_visits(variant)
    use_shared_half = retain and signed_scaled_front(variant)
    if not 0 < n < 48 or ("INK_HALF_QKV" in variant and not use_shared_half):
        raise ValueError("A split needs an interior boundary and a compatible shared QKV weight bank")
    if visit < n:
        return variant
    drop = {
        "INK_CTRL_FOLD",
        "INK_CTRL_UP_INPUT",
        "INK_CTRL_UP_VECTOR",
        "INK_WO_FOLD",
        "INK_LOCAL_CTRL",
        "INK_LOCAL_WO",
        "INK_WO_MASK_BLOCK",
        "INK_WO_MASK_PAIR",
        "INK_WO_MASK_WAVE",
        "INK_WO_MASK_PIPE",
        "INK_WO_FUSE",
        "INK_WO_GRID",
        "INK_FLOAT_ATTN",
        "INK_HEAD_PLANES",
        "INK_HEAD_VECTOR",
        "INK_TYPED_PLANES",
        "INK_TINY_HEADS",
        "INK_HEAD_CACHE",
        "INK_PREFETCH_HEAD_PLANES",
        "INK_DENSE_HEADS",
        "INK_HEAD_LOOP",
        "INK_REL_AHEAD",
        "INK_HALF_RNE",
        "INK_ALIGNED_HALF_RNE",
        "INK_WIDE_FLOAT_PIPE",
        "INK_WIDE_FLOAT_TILED",
        "INK_WIDE_FLOAT_ROW",
        "INK_WIDE_FLOAT_WORD8",
        *WIDE_FLOAT_STAGES,
    }
    if "INK_POST_EXPERT" not in variant:
        drop.update(EXPERT_MASKS)
    if "INK_POST_WO" in variant:
        drop.difference_update(
            (
                "INK_LOCAL_WO",
                "INK_WO_FOLD",
                "INK_WO_MASK_BLOCK",
                "INK_WO_MASK_PAIR",
                "INK_WO_MASK_WAVE",
                "INK_WO_MASK_PIPE",
                "INK_WO_FUSE",
                "INK_WO_GRID",
            )
        )
    if "INK_POST_CTRL" in variant:
        drop.difference_update(("INK_LOCAL_CTRL", "INK_CTRL_FOLD", "INK_CTRL_UP_INPUT", "INK_CTRL_UP_VECTOR"))
    if not any(k in variant and k not in drop for k in ("INK_CTRL_FOLD", "INK_WO_FOLD")):
        drop.add("INK_MASK_FOLD_ROWS")
    if not retain or dense:
        drop.update(
            {
                "INK_LOCAL_QKV",
                "INK_LANE_QKV",
                "INK_FOLD_QKV",
                "INK_FOLD_BATCH",
                "INK_FOLD_COMPACT",
                "INK_MASK_QKV_ROWS",
                "INK_MASK_QKV_FACES",
                "INK_QKV_PIPE",
                "INK_EXPAND_LOOP",
                "INK_EXPAND_MASK",
                "INK_EXPAND_UNROLL",
                "INK_QKV_PAIR",
                "INK_WIDE_QKV_TILE",
                "INK_QKV_LOAD",
                "INK_ROW_LOCAL",
                "INK_ROW_MASKED",
            }
        )
    if dense:
        # Odd columns change sign on the activations instead of in
        # the partial-sum tree. The weight bank stays signed.
        variant = (*variant, "INK_ALTERNATE_X")
    return tuple(k for k in variant if k not in drop)


def paired_cache(variant, visit, raw, kv):
    """Validate the physical stride before emitting any paired kernel."""
    planes = cache_planes(variant, visit)
    if planes > 4 and (raw.shape[0] % 12 or kv.shape[0] != planes * (raw.shape[0] // 12)):
        raise ValueError(f"Paired attention requires {planes} KV planes per physical page")
    return planes > 4


def worker_l1_bytes(variant):
    """The six-tile controller scratch on the extended history path releases text space."""
    return (1328 if float_history(variant) else 1368) * 1024


def small_l1_bytes(variant):
    """Reserve worker space for wide mask rings and live per-trace semaphores."""
    if "INK_PROMPT_SLOTS" in variant and float_history(variant):
        return 4096
    separate = "INK_MOE_SEPARATE_LOW" in variant and "INK_MOE_FIRST_LOW" not in variant
    return 8192 if separate and float_history(variant) else 24576
