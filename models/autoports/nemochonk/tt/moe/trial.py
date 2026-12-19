# SPDX-License-Identifier: Apache-2.0
"""Apply candidate MoE schedules to a full benchmark or correctness probe in this process."""

import argparse
import runpy
import sys

from ..dense import Dense, Wide
from ..gdp.connection import Exchange
from ..mixer import GDP
from ..model import Model
from ..prefill import Prefill
from . import MoE
from .prompt.front import Prompt
from .prompt.grouped import Pipeline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ordered-layers",
        type=int,
        choices=range(73),
        help="Use the selected ordered GDP mode up to this layer, then split accumulation",
    )
    p.add_argument("--shadow-v", action="store_true", help="Protect GDP value stripes with ordered mixed prompt inputs")
    p.add_argument("--direct-unpack", action=argparse.BooleanOptionalAction, default=Wide.direct_unpack)
    p.add_argument("--prompt-precise", action=argparse.BooleanOptionalAction, default=Exchange.precise)
    p.add_argument("--precise-mix", action=argparse.BooleanOptionalAction, default=Wide.precise)
    p.add_argument("--accum-update", action=argparse.BooleanOptionalAction, default=Wide.accum_update)
    p.add_argument("--wide-fp32", action=argparse.BooleanOptionalAction, default=Model.wide_fp32)
    p.add_argument("--reuse", type=int, default=MoE.reuse)
    p.add_argument("--evict", action=argparse.BooleanOptionalAction, default=MoE.evict)
    p.add_argument("--cache-level", type=int, choices=range(7), default=MoE.cache_level)
    p.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=MoE.pipeline)
    p.add_argument("--overlap-gdp", action=argparse.BooleanOptionalAction, default=Model.overlap_gdp)
    p.add_argument("--padded-route", action=argparse.BooleanOptionalAction, default=MoE.padded_route)
    p.add_argument("--parallel-shortcut", action=argparse.BooleanOptionalAction, default=MoE.parallel_shortcut)
    p.add_argument("--row-activation", action=argparse.BooleanOptionalAction, default=MoE.row_activation)
    p.add_argument("--tail-tiles", action=argparse.BooleanOptionalAction, default=MoE.tail_tiles)
    p.add_argument("--striped", action=argparse.BooleanOptionalAction, default=MoE.striped)
    p.add_argument("--precise", action=argparse.BooleanOptionalAction, default=MoE.precise)
    p.add_argument("--correction", action=argparse.BooleanOptionalAction, default=MoE.correction)
    p.add_argument("--wide-shared", action="store_true")
    p.add_argument("--shared-tp", action="store_true")
    p.add_argument("--dense-tp", action="store_true")
    p.add_argument("--wide-dense", action="store_true")
    p.add_argument("--routed-precision", type=int, choices=range(8), default=0)
    p.add_argument(
        "--gate-fraction",
        type=int,
        choices=(0, 2, 3, 4, 7),
        default=MoE.gate_fraction,
        help="Use a separate latent and split-FP32 gate, with this many high fraction bits",
    )
    p.add_argument(
        "--gate-accumulators",
        type=int,
        choices=(1, 2, 4),
        default=MoE.gate_accumulators,
        help="Decode gate FP32 sums: one, separate high/low, or three high chunks plus low",
    )
    p.add_argument("--batch-routing", type=int, default=MoE.batch_routing, choices=range(16))
    p.add_argument("--prompt-routing", type=int, default=Prompt.routing, choices=range(16))
    p.add_argument("--decode-vc", type=int, choices=range(10), default=MoE.weight_vc)
    p.add_argument("--schedule", type=int, default=MoE.schedule)
    p.add_argument("--single-readers", type=int, choices=range(32), default=MoE.single_readers)
    p.add_argument("--reader-mode", type=int, choices=range(8), default=MoE.reader_mode)
    p.add_argument("--expert-vc", choices=Pipeline.vc_modes, default=Pipeline.expert_vc)
    p.add_argument("--balance", type=int, choices=range(17), default=Pipeline.balance)
    p.add_argument("--prompt-readers", type=int, choices=range(8), default=Pipeline.reader_mode)
    p.add_argument("--bank-mode", type=int, choices=range(10), default=MoE.bank_mode)
    p.add_argument("--tagged-reads", type=int, choices=range(4), default=MoE.tagged_reads)
    p.add_argument("--half-row", action=argparse.BooleanOptionalAction, default=MoE.half_row)
    p.add_argument(
        "--emulate-shared",
        choices=("w1", "shared", "all"),
        help="Round weights before BF16 upload in this accuracy study only",
    )
    p.add_argument("--bfp8-w1", action="store_true", help="Native W1 at B1 and rounded weights for other shapes")
    p.add_argument("--sort-shared", action="store_true", help="Sort W1 and W2 within each TP shard by W1 norm")
    p.add_argument("--protect-shared", action="store_true", help="Keep the four most sensitive W1 projections in BF16")
    p.add_argument("--test-w1", action="store_true", help="Layer-only BFP8_B shared W1 reader")
    p.add_argument(
        "--bf16-million",
        action="store_true",
        help="Use split weight savings for the single-user BF16 million-token pool",
    )
    p.add_argument("--dual", action=argparse.BooleanOptionalAction, default=MoE.dual)
    p.add_argument("--input-groups", action=argparse.BooleanOptionalAction, default=MoE.input_groups)
    p.add_argument("--small-groups", type=int, choices=(0, 16, 32), default=Pipeline.small_groups)
    p.add_argument("--group-rows", type=int, choices=(16, 32), default=Pipeline.group_rows)
    p.add_argument("--stage-mix", type=int, choices=range(8), default=Prompt.stage_mix)
    p.add_argument("--prompt-activation", action=argparse.BooleanOptionalAction, default=Pipeline.prompt_activation)
    p.add_argument("--assemble-up", action=argparse.BooleanOptionalAction, default=Pipeline.assemble_up)
    p.add_argument("--networks", type=int, choices=range(4), default=Pipeline.networks)
    p.add_argument("--input-passes", type=int, choices=(2, 4), default=4)
    p.add_argument("--decode-phases", type=int, choices=(2, 3, 4), default=MoE.dual_phases)
    p.add_argument(
        "--source-only", action="store_true", help="Reconfigure only the weight source on split operand changes"
    )
    p.add_argument("--phases", type=int, choices=(2, 3, 4), default=Pipeline.phases)
    p.add_argument("--block", type=int, choices=range(16), default=Pipeline.block)
    p.add_argument("--long-layout", action=argparse.BooleanOptionalAction, default=Prefill.long_layout)
    p.add_argument("--pairs", type=int, choices=range(7), default=Pipeline.pairs)
    p.add_argument("--pack-rows", action=argparse.BooleanOptionalAction, default=Pipeline.pack_rows)
    p.add_argument("--stages", type=int, choices=range(4), default=Pipeline.stages)
    p.add_argument("--partition", action=argparse.BooleanOptionalAction, default=Pipeline.partition)
    p.add_argument("--ahead", type=int, choices=range(24), default=Pipeline.ahead)
    p.add_argument("--rotate", type=int, default=Pipeline.rotate)
    p.add_argument("--issue", type=int, choices=(1, 2), default=Pipeline.issue)
    p.add_argument("--pull-rows", type=int, choices=(1, 2, 4, 8, 16), default=Prompt.pull_rows)
    p.add_argument("--window", type=int, choices=(64, 128, 256), default=Prompt.window)
    for option in (
        "precise_read",
        "precise_stat",
        "projection_ahead",
        "pair_tail",
        "gate_panels",
        "share_tiles",
        "overlap_sum",
        "stream_plan",
        "stream_tail",
        "parallel",
        "fast_projection",
        "panel_projection",
        "l1_projection",
    ):
        p.add_argument(
            "--" + option.replace("_", "-"), action=argparse.BooleanOptionalAction, default=getattr(Prompt, option)
        )
    p.add_argument(
        "check",
        choices=(
            "tt.bench",
            "tt.bench_prompt",
            "tt.check_chunks",
            "tt.check_packed",
            "tt.teacher",
            "tt.moe.check",
            "tt.moe.check_multi",
            "tt.trace_long",
            "tt.moe.prompt.check",
            "tt.gdp.precision",
            "serving.accuracy",
        ),
    )
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.gate_accumulators != 1 and not a.correction:
        p.error("--gate-accumulators 2 or 4 requires gate correction")
    if a.shadow_v:
        if (
            a.check not in ("tt.bench", "tt.bench_prompt", "tt.check_packed", "serving.accuracy")
            or a.ordered_layers is not None
        ):
            p.error("The combined GDP trial requires ordered full-model runs")
        GDP.bfp8_from = 1
        GDP.protect_v = GDP.shadow_v = GDP.pace_output = True
        print("Ordered GDP shadow with paced output from layer 1", flush=True)
    if a.ordered_layers is not None:
        Prefill.later_gdp_mode = 81915
        Prefill.ordered_layers = a.ordered_layers
    Prefill.long_layout = a.long_layout
    Exchange.precise = a.prompt_precise
    Wide.direct_unpack = a.direct_unpack
    Wide.precise, Wide.accum_update = a.precise_mix, a.accum_update
    Model.wide_fp32 = a.wide_fp32
    MoE.weight_vc = a.decode_vc
    MoE.schedule = a.schedule
    MoE.batch_routing = a.batch_routing
    Prompt.routing = a.prompt_routing
    MoE.reuse, MoE.striped, MoE.precise = a.reuse, a.striped, a.precise
    Model.overlap_gdp = a.overlap_gdp
    MoE.tagged_reads = a.tagged_reads
    MoE.bank_mode = a.bank_mode
    MoE.evict = a.evict
    MoE.cache_level = a.cache_level
    MoE.single_readers = a.single_readers
    MoE.reader_mode = a.reader_mode
    Pipeline.reader_mode = a.prompt_readers
    Pipeline.expert_vc = a.expert_vc
    Pipeline.balance = a.balance
    print("prompt balance", Pipeline.balance, flush=True)
    print("expert VC", Pipeline.expert_vc, flush=True)
    MoE.half_row = a.half_row
    if a.half_row or not a.pipeline:
        MoE.skip_inactive = False
    if a.emulate_shared:
        if a.check != "serving.accuracy":
            p.error("Weight emulation is reserved for accuracy runs")
        MoE.emulate_shared = a.emulate_shared
        print("BFP8_B shared-weight emulation in BF16 buffers", a.emulate_shared, flush=True)
    if a.bf16_million:
        if not a.dual or a.check not in ("tt.bench", "tt.bench_prompt", "serving.accuracy"):
            p.error("Million-token BF16 cache tests require split weights on a full-model run")
        Model.bf16_million = True
    if not a.dual and (a.decode_phases != 4 or a.source_only):
        p.error("Decode phase and format trials require split expert operands")
    if a.dual:
        if a.check not in (
            "tt.moe.check",
            "tt.moe.check_multi",
            "tt.bench",
            "tt.bench_prompt",
            "tt.check_packed",
            "serving.accuracy",
        ):
            p.error("Split expert operands need matching kernels throughout the pipeline")
        if a.half_row or a.bank_mode not in (None, 0, 1):
            p.error("Split experts need full activation rows and conventional bank assignment")
        if a.check in ("tt.bench_prompt", "tt.check_packed", "serving.accuracy") and not (
            a.partition
            and a.small_groups == a.group_rows == 32
            and a.phases in (2, 3, 4)
            and a.projection_ahead == 4
            and not (a.pairs or a.block)
        ):
            p.error("Split expert prefill needs 32-row partition groups, 2–4 phases and four projection panels")
    if a.test_w1 and a.check != "tt.moe.check":
        p.error("Shadow W1 weights are only available for the single-token layer test")
    if a.bfp8_w1:
        if a.check not in ("tt.moe.check", "tt.bench", "serving.accuracy") or a.emulate_shared or a.test_w1:
            p.error("Native W1 study requires direct benchmark, layer check or accuracy run without other W1 options")
    if a.protect_shared and not a.bfp8_w1:
        p.error("--protect-shared requires --bfp8-w1")
    if a.sort_shared and not a.bfp8_w1:
        p.error("--sort-shared requires --bfp8-w1")
    MoE.sort_shared = a.sort_shared
    MoE.protect_shared = a.protect_shared
    MoE.bfp8_w1 = a.bfp8_w1
    MoE.test_w1 = a.test_w1
    if a.input_passes != 4 and (
        a.dual or not a.input_groups or a.half_row or a.check not in ("tt.bench", "serving.accuracy")
    ):
        p.error("Two-pass single-plane decode requires aligned expert inputs and full activation rows")
    MoE.input_phases = a.input_passes
    MoE.dual_phases = a.decode_phases
    MoE.fast_dual = Pipeline.fast_dual = a.source_only
    MoE.dual = a.dual
    MoE.input_groups = a.input_groups
    MoE.pipeline = a.pipeline
    MoE.parallel_shortcut = a.parallel_shortcut
    MoE.padded_route = a.padded_route
    MoE.row_activation = a.row_activation
    MoE.tail_tiles = a.tail_tiles
    MoE.correction = a.correction
    if a.gate_fraction and not a.correction:
        p.error("--gate-fraction requires gate correction")
    if a.routed_precision and not (a.gate_fraction == 3 and a.dual and a.precise and a.correction):
        p.error("--routed-precision requires split experts and a corrected three-bit gate")
    MoE.wide_shared = a.wide_shared
    MoE.shared_tp = a.shared_tp
    Dense.dense_tp = a.dense_tp
    Dense.wide_dense = a.wide_dense
    MoE.routed_precision = a.routed_precision
    MoE.gate_fraction = a.gate_fraction
    MoE.gate_accumulators = a.gate_accumulators
    Pipeline.prompt_activation = a.prompt_activation
    Pipeline.assemble_up = a.assemble_up
    Pipeline.networks = a.networks
    Pipeline.block = a.block
    Pipeline.phases = a.phases
    Pipeline.pairs = a.pairs
    Pipeline.pack_rows = a.pack_rows
    Pipeline.stages = a.stages
    Pipeline.partition = a.partition
    Pipeline.group_rows = a.group_rows
    Pipeline.small_groups = a.small_groups
    Pipeline.ahead, Pipeline.rotate, Pipeline.issue = a.ahead, a.rotate, a.issue
    Prompt.stage_mix = a.stage_mix
    Prompt.precise_read = a.precise_read
    Prompt.precise_stat = a.precise_stat
    Prompt.projection_ahead = a.projection_ahead
    Prompt.pair_tail = a.pair_tail
    Prompt.pull_rows = a.pull_rows
    Prompt.gate_panels = a.gate_panels
    Prompt.share_tiles = a.share_tiles
    Prompt.overlap_sum = a.overlap_sum
    Prompt.stream_tail = a.stream_tail
    Prompt.stream_plan = a.stream_plan
    Prompt.parallel, Prompt.fast_projection, Prompt.panel_projection = a.parallel, a.fast_projection, a.panel_projection
    Prompt.l1_projection, Prompt.window = a.l1_projection, a.window
    print(a, flush=True)
    sys.argv = [a.check, *a.arguments]
    runpy.run_module("models.autoports.nemochonk." + a.check, run_name="__main__")


if __name__ == "__main__":
    main()
