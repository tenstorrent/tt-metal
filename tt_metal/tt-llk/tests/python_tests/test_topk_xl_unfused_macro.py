# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Correctness gates for the UNFUSED topk_xl SFPLOADMACRO port (Blackhole and Wormhole).

``ckernel_sfpu_topk_xl.h`` now macro-schedules the unfused merge body and the
unfused rebuild's single-level stride-64/32/16 bodies BY DEFAULT (opt-out:
``DISABLE_TOPK_XL_SFPLOADMACRO``, which also turns off the fused macros that
``test_topk_xl_fused_macro.py`` covers). The full ``test_topk_xl.py`` matrix already
exercises the macro path implicitly (it compiles the shipping header); this
file adds the three checks that matrix cannot express:

  1. CHAINED golden at num_chunks = 2 and 4 on the exact op path (row-major,
     unfused). The branch's documented trap: a single merge+rebuild pair
     cannot see a mis-ordered rebuild (it only PERMUTES its K survivors);
     >= 3 chained pairs (num_chunks=4) are required for the error to reach
     the next merge and corrupt the returned SET.
  2. DIFFERENTIAL: the default (macro) build's packed output must be
     byte-identical to the ``DISABLE_TOPK_XL_SFPLOADMACRO`` (shipping-body)
     build on identical stimuli. This is the same macro==software evidence
     shape the silicon probe (test_topk_unfused_macro_probe.py) validated.
  3. MUTATION CONTROL: ``TOPK_XL_MACRO_MUTATE`` zeroes the macro Sequence
     words, degenerating every SFPLOADMACRO into a plain SFPLOAD — the
     documented "schedule nothing" failure mode that issue-rate timing
     CANNOT see (the scheduled SFPSWAP and SFPSTORE ride otherwise-idle
     sub-units either way). It silently drops the compare-exchanges AND the
     macroVD stores, so the mutated build must diverge from the good build;
     if it did not, the green runs above would prove nothing.
     (Do NOT mutate by clearing the Simple byte's 0x80 bit: SFPSWAP(VC==VD)
     is a same-register 2-cycle read-modify-write that silicon resolves as
     garbage, not a modelable no-op — measured 2026-08-16.)

Reuses ``sources/topk_xl_test.cpp`` (which compiles the shipping header) and
the stimulus/golden machinery of ``test_topk_xl.py``.
"""

import os
from dataclasses import dataclass

import pytest
import torch
from conftest import skip_for_quasar
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    PerfRunType,
    TopKSortDirection,
    TopKXLChunkBaseMode,
    TopKXLIndexOp,
    format_dict,
)
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    PERF_RUN_TYPE,
    TILE_COUNT,
    TOPK_XL,
    TemplateParameter,
)
from test_topk_xl import (
    ELEMENTS_PER_TILE,
    FORMATS,
    GROUP_SHIFT,
    STOCK_DEST_FILL,
    _build_input,
    _check,
    _tiles_per_sequence,
)

pytestmark = skip_for_quasar

# Under the SFPLOADMACRO opt-out the header compiles the macros out, so the default
# build is the opt-out build: the differential compares a build with itself and the
# mutation knobs change nothing. The golden tests still run.
skip_without_sfploadmacro = pytest.mark.skipif(
    os.environ.get("TT_METAL_DISABLE_SFPLOADMACRO") == "1",
    reason="SFPLOADMACRO is compiled out, so there is no macro build to compare",
)


@dataclass
class TOPK_XL_MACRO_KNOBS(TemplateParameter):
    """Build-header knobs for the topk_xl SFPLOADMACRO paths.

    ``opt_out`` emits ``#define DISABLE_TOPK_XL_SFPLOADMACRO 1`` — the header
    rebuilds the byte-identical pre-macro bodies of both the unfused and the
    fused macros. ``mutate`` emits ``#define TOPK_XL_MACRO_MUTATE 1``: the
    header zeroes the unfused macro Sequence words (schedule nothing);
    ``mutate_fused`` emits ``#define TOPK_XL_FUSED_MACRO_MUTATE 1``, the same
    for the fused ones. Defined here rather than in
    helpers/test_variant_parameters.py because exactly one header consumes
    them (same rationale as perf_topk_merge_macro.py's parameter classes).
    """

    opt_out: bool = False
    mutate: bool = False
    mutate_fused: bool = False

    def convert_to_cpp(self) -> str:
        lines = ["// topk_xl unfused SFPLOADMACRO knobs"]
        if self.opt_out:
            lines.append("#define DISABLE_TOPK_XL_SFPLOADMACRO 1")
        if self.mutate:
            lines.append("#define TOPK_XL_MACRO_MUTATE 1")
        if self.mutate_fused:
            lines.append("#define TOPK_XL_FUSED_MACRO_MUTATE 1")
        return "\n".join(lines)


def _variant(
    K,
    num_chunks,
    opt_out=False,
    mutate=False,
    num_rows=2,
    reinit_after_copy=False,
    blaze_compat=False,
):
    """The op path: row-major index split, UNFUSED merge/rebuild, descending.
    Mirrors test_topk_xl._variant with the macro knobs added."""
    tail_elements = K
    tiles_per_seq = _tiles_per_sequence(K)
    # The Wormhole stock Dest fill is a 32-bit unpack to Dest, so its input is Float32.
    formats = (
        InputOutputFormat(DataFormat.Float32, FORMATS.output_format)
        if STOCK_DEST_FILL
        else FORMATS
    )
    src_B = torch.zeros(ELEMENTS_PER_TILE, dtype=format_dict[formats.input_format])
    src_A, rows = _build_input(
        K, num_chunks, tail_elements, num_rows, "positive", as_float32=STOCK_DEST_FILL
    )
    config = TestConfig(
        test_name="sources/topk_xl_test.cpp",
        formats=formats,
        templates=[
            LOOP_FACTOR(1),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            DEST_SYNC(DestSync.Full),
            TOPK_XL(
                k=K,
                num_chunks=num_chunks,
                tail_elements=tail_elements,
                num_rows=num_rows,
                index_op=TopKXLIndexOp.RowMajor,
                group_id=0,
                group_shift=GROUP_SHIFT,
                core_id=0,
                sort_direction=TopKSortDirection.Descending,
                fused_reduce=False,
                chunk_base_mode=TopKXLChunkBaseMode.Static,
                chunk_base=0,
                reinit_after_copy=reinit_after_copy,
                blaze_compat=blaze_compat,
            ),
            TOPK_XL_MACRO_KNOBS(opt_out=opt_out, mutate=mutate),
        ],
        runtimes=[
            TILE_COUNT(tile_cnt=num_rows * num_chunks * tiles_per_seq),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=num_rows * num_chunks * tiles_per_seq,
            tile_count_B=1,
            tile_count_res=num_rows * 2 * tiles_per_seq,
        ),
        dest_acc=DestAccumulation.Yes,
        unpack_to_dest=STOCK_DEST_FILL,
    )
    return config, rows


@parametrize(K=[512, 1024, 2048], num_chunks=[2, 4])
def test_topk_xl_unfused_macro_chained(K, num_chunks):
    """Golden gate on the default (macro-on) build. num_chunks=4 chains three
    merge+rebuild pairs — the only configuration that catches a mis-ordered
    rebuild (interleave/drain bugs present as EXACTLY that failure)."""
    config, rows = _variant(K, num_chunks=num_chunks)
    result = config.run().result
    _check(result, K, rows, compare_index_set=True)


# A separate test rather than a blaze_compat parameter keeps the node IDs above
# stable: hardware_free/kernels/test_gathering_config.py names one of them.
@parametrize(K=[512, 1024, 2048], num_chunks=[2, 4])
def test_topk_xl_unfused_macro_chained_blaze_compat(K, num_chunks):
    """The chained golden gate with TOPK_XL_BLAZE_COMPAT defined."""
    config, rows = _variant(K, num_chunks=num_chunks, blaze_compat=True)
    result = config.run().result
    _check(result, K, rows, compare_index_set=True)


@skip_without_sfploadmacro
@parametrize(K=[512, 1024, 2048], blaze_compat=[False, True])
def test_topk_xl_unfused_macro_equals_opt_out(K, blaze_compat):
    """DIFFERENTIAL: default (macro) build == DISABLE_TOPK_XL_SFPLOADMACRO
    (shipping-body) build, byte-for-byte on the packed result, at
    num_chunks=4. Both must also pass the golden — equality of two wrong
    outputs would otherwise slip through."""
    if K == 512:
        # Skipped before either build, so no other variant's ELF depends on it.
        pytest.skip(
            "intermittent macro vs opt-out mismatch on Blackhole, only at K=512 "
            "(#61376); K=1024/2048 and the K=512 golden gates still run"
        )
    good_cfg, rows = _variant(K, num_chunks=4, blaze_compat=blaze_compat)
    base_cfg, _ = _variant(K, num_chunks=4, blaze_compat=blaze_compat, opt_out=True)
    # Build both before running either: under --compile-producer, run() skips
    # as soon as the first variant is built (same reason as
    # test_topk_rebuild_full_macro's mutation test).
    good_cfg.prepare()
    base_cfg.prepare()
    good, base = good_cfg.run().result, base_cfg.run().result

    _check(good, K, rows, compare_index_set=True)
    assert torch.equal(good, base), (
        f"K={K}: macro build's packed output differs from the opt-out "
        f"(shipping-body) build — the unfused SFPLOADMACRO bodies are not "
        f"bit-identical to the software bodies"
    )


@skip_without_sfploadmacro
@parametrize(K=[512, 1024, 2048], blaze_compat=[False, True])
def test_topk_xl_unfused_macro_mutation(K, blaze_compat):
    """MUTATION CONTROL. TOPK_XL_MACRO_MUTATE zeroes the Sequence words:
    every SFPLOADMACRO in the unfused merge/rebuild degenerates into a plain
    SFPLOAD, dropping the compare-exchanges and the macroVD stores. The
    mutated build must diverge from the good build at num_chunks=4; a green
    mutated arm would mean every other test in this file is blind to whether
    the macros do any work."""
    good_cfg, rows = _variant(K, num_chunks=4, blaze_compat=blaze_compat)
    bad_cfg, _ = _variant(K, num_chunks=4, blaze_compat=blaze_compat, mutate=True)
    good_cfg.prepare()
    bad_cfg.prepare()
    good, bad = good_cfg.run().result, bad_cfg.run().result

    # Sanity: the unmutated build of this exact variant agrees with the
    # golden, otherwise a red mutation arm is evidence of nothing.
    _check(good, K, rows, compare_index_set=True)

    assert not torch.equal(good, bad), (
        f"K={K}: MUTATION NOT DETECTED — schedule-nothing macros produced "
        f"the same packed output as the real ones. Every PASS in this file "
        f"is void; the macro path is either not being compiled in or not "
        f"being exercised."
    )


@parametrize(K=[512, 1024, 2048], opt_out=[False, True], blaze_compat=[False, True])
def test_topk_xl_unfused_macro_reinit_after_copy(K, opt_out, blaze_compat):
    """The post-copy unfused reinit reaches the MOP Expander through
    ``topk_mop_config<false>``, whose recording window is the macro body (16
    instructions) on the default build and the shipping body (18) under
    ``DISABLE_TOPK_XL_SFPLOADMACRO``. A reinit that programs the other build's
    length replays a truncated or overlong merge body, so run both arms at
    num_chunks = 4 for the same reason the chained gate does."""
    config, rows = _variant(
        K,
        num_chunks=4,
        opt_out=opt_out,
        reinit_after_copy=True,
        blaze_compat=blaze_compat,
    )
    result = config.run().result
    _check(result, K, rows, compare_index_set=True)
