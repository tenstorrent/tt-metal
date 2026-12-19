# SPDX-License-Identifier: Apache-2.0
"""Run a stock check with optional nearest source rounding and GDP/LM projection precision controls."""

import argparse
import os
import runpy
import sys

from ..mixer import GDP
from ..model import Model
from ..terminal.plan import PRECISIONS
from .mixer import ProjectionPair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protect-v", action="store_true", help="keep one stripe of V columns per bank in BF16")
    parser.add_argument(
        "--shadow-v", action="store_true", help="Protect V and keep three rounded copies per bank for ordered prompts"
    )
    parser.add_argument(
        "--pace-output", action="store_true", help="Delay B1 GDP W2 reads until the protected W1 reader finishes"
    )
    parser.add_argument(
        "--gdp-input",
        choices=("off", "decode", "prompt", "both"),
        help="Deliver normalized GDP inputs with ten fraction bits before W1",
    )
    parser.add_argument(
        "--gdp-control",
        choices=("off", "decode", "prompt", "both"),
        help="Preserve binary16 beta and decay projections through the GDP control broadcasts",
    )
    parser.add_argument(
        "--gdp-history",
        choices=("off", "native", "explicit", "nearest"),
        help="Scaled binary16 GDP W1 output, convolution taps and history for both decode and prompt",
    )
    parser.add_argument(
        "--gdp-prompt-tp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Transfer GDP helper Wo partials as binary16 in prompt windows",
    )
    parser.add_argument(
        "--gdp-tp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Transfer GDP Wo partials as binary16 in decode",
    )
    parser.add_argument("--head", choices=PRECISIONS, default=Model.head_precision)
    parser.add_argument(
        "--tp-plan", choices=ProjectionPair.tp_plans, default=ProjectionPair.tp_plan, help="streamed GDP TP transfer"
    )
    parser.add_argument(
        "--short-w1-depth",
        type=int,
        choices=ProjectionPair.short_w1_choices,
        default=ProjectionPair.short_w1_depth,
        help="weight ring depth for the wide 128-row GDP projection trial (0 disables)",
    )
    parser.add_argument(
        "--short-compact", action="store_true", help="round only active rows of compact GDP with overlapped input"
    )
    parser.add_argument(
        "--wide-gate",
        choices=("off", "decode", "prompt", "both"),
        help="Keep GDP gated activations at ten fraction bits through fused W2",
    )
    parser.add_argument(
        "--pack-round",
        choices=("off", "decode", "prompt", "both"),
        help="Round GDP packer sources to ten fraction bits on selected paths",
    )
    parser.add_argument("--round-compact", action="store_true", help="round compact GDP FPU sources to nearest")
    parser.add_argument(
        "--first",
        type=int,
        help="first BFP8_B layer (default 0, disabled with --round-compact unless explicitly specified)",
    )
    parser.add_argument(
        "check",
        choices=(
            "tt.check_mixer",
            "tt.batch.check_mixer",
            "tt.gdp.check_pair",
            "tt.gdp.check_alignment",
            "tt.gdp.check_dynamic",
            "tt.gdp.check_windows",
            "tt.gdp.check_drift",
            "serving.accuracy",
            "tt.bench",
            "tt.teacher",
            "tt.bench_prompt",
        ),
    )
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    os.environ["NEMO_GDP_TP"] = str(int(args.gdp_tp))
    os.environ["NEMO_GDP_PROMPT_TP"] = str(int(args.gdp_prompt_tp))
    if args.gdp_prompt_tp:
        print("GDP binary16 prompt partials", flush=True)
    os.environ["NEMO_GDP_INPUT"] = args.gdp_input or "off"
    if args.gdp_input not in (None, "off"):
        print("GDP wide input", args.gdp_input, flush=True)
    if args.gdp_control not in (None, "off") and args.gdp_history in (None, "off"):
        parser.error("--gdp-control needs binary16 --gdp-history")
    os.environ["NEMO_GDP_CONTROL"] = args.gdp_control or "off"
    os.environ["NEMO_GDP_HISTORY"] = args.gdp_history or "off"
    if args.gdp_history not in (None, "off"):
        if args.check == "tt.gdp.check_dynamic":
            parser.error("--gdp-history needs ordered GDP, incompatible with the T32 spare-slot control")
        print("GDP scaled half history", args.gdp_history, flush=True)
    if args.gdp_tp:
        print("Binary16 GDP TP in decode", flush=True)
    if args.wide_gate is not None:
        os.environ["NEMO_GDP_WIDE_GATE"] = args.wide_gate
        print("GDP wide gate", args.wide_gate, flush=True)
    if args.pack_round is not None:
        os.environ["NEMO_GDP_PACK_ROUND"] = args.pack_round
        print("GDP source pack rounding", args.pack_round, flush=True)
    if args.pace_output and not (args.protect_v or args.shadow_v):
        parser.error("--pace-output requires --protect-v or --shadow-v")
    ProjectionPair.short_w1_depth = args.short_w1_depth
    ProjectionPair.tp_plan = args.tp_plan
    if args.tp_plan != "control":
        print("Streamed GDP TP plan", args.tp_plan, flush=True)
    if args.short_w1_depth:
        print("GDP 128-row W1 ring depth", args.short_w1_depth, flush=True)
    GDP.short_compact = args.short_compact
    GDP.round_compact = args.round_compact or args.short_compact
    if GDP.round_compact:
        print("Compact GDP with nearest TF32 FPU sources", flush=True)
    elif args.first is None:
        args.first = 0
    if args.first is not None:
        print(f"GDP input projections in BFP8_B from layer {args.first}", flush=True)
    Model.head_precision = args.head
    print(f"LM head {args.head}", flush=True)
    GDP.bfp8_from = args.first
    GDP.shadow_v = args.shadow_v
    GDP.protect_v = args.protect_v or args.shadow_v
    GDP.pace_output = args.pace_output
    if GDP.pace_output:
        print("Pace B1 GDP W2 reads after protected W1", flush=True)
        if args.check == "tt.check_mixer" and "--pace-output" not in args.arguments:
            # This isolated check also has its own per-layer switch.
            args.arguments.append("--pace-output")
    if GDP.shadow_v:
        print("Ordered mixed GDP with three BFP8_B shadows per bank", flush=True)
    if GDP.protect_v:
        print("One BF16 stripe per bank", flush=True)
    sys.argv = [args.check, *args.arguments]
    runpy.run_module("models.autoports.nemochonk." + args.check, run_name="__main__")


if __name__ == "__main__":
    main()
