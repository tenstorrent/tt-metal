# SPDX-License-Identifier: Apache-2.0
"""Launch the pinned vLLM TT plugin. Even --standin opens the QB2 mesh."""

import argparse
import importlib
import json
import os
import shlex
import sys
import tempfile
from pathlib import Path

from ..tt import dispatch, million_scan, read_channels, window_kv
from ..tt.cache_size import ExtendedConversationPool, prefix_features, service_pool
from ..tt.dispatch import resolve_service, ring_option, service_options, shared_environment, worker_l1_size
from ..tt.page_order import check_order

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[3]
SPEC = json.loads((BASE.parent / "run_spec.json").read_text())
NAME = SPEC["hf_model"]
HF = Path(os.getenv("HF_HOME", Path(os.getenv("TT_METAL_HOME", ROOT)).parent / "hf"))
DEFAULT_PATH = HF / "hub" / ("models--" + NAME.replace("/", "--")) / "snapshots" / SPEC["hf_revision"]
ARCH = "NemoChonkForCausalLM"
TARGET = f"models.autoports.nemochonk.serving.adapter:{ARCH}"


def interleave_options(parser):
    parser.add_argument(
        "--protect-gdp",
        choices=("half", "wide", "full"),
        help="Restore full input precision by GDP layer using isolated residual error",
    )
    parser.add_argument(
        "--shadow-v",
        action=argparse.BooleanOptionalAction,
        help="Use ordered mixed GDP inputs with BF16 value stripes from layer 1",
    )
    parser.add_argument(
        "--dual", action=argparse.BooleanOptionalAction, help="Split routed expert tiles into BFP4_B and BFP2_B"
    )
    parser.add_argument(
        "--overlap-decode",
        action=argparse.BooleanOptionalAction,
        help="Retain B1 residuals, place value readers near DRAM and pipeline B16 GDP and DSA with --shadow-v",
    )
    parser.add_argument(
        "--conversation-pool",
        action=argparse.BooleanOptionalAction,
        help="Reserve a larger BF16 KV pool for 16 concurrent sessions with split experts",
    )
    parser.add_argument(
        "--gdp-gains",
        type=int,
        choices=(1, 2),
        help="Split the B1 GDP residual over three cores, using one or two helper NoC ports",
    )
    parser.add_argument(
        "--row-decode",
        action=argparse.BooleanOptionalAction,
        help="Place B1 GDP projection readers in rows and split recurrent state responses by head and row pair",
    )
    parser.add_argument(
        "--prompt-precision",
        choices=("standard", "compute", "fp32", "fp32-direct"),
        help="Keep prompt sums in FP32 (compute), widen storage (fp32), or also retain sums in DST (fp32-direct)",
    )
    parser.add_argument(
        "--rms-scale",
        choices=("decode", "prompt", "both"),
        help="Use the full precision reciprocal in the selected wide residual reads",
    )
    parser.add_argument(
        "--batch-transfer",
        type=int,
        choices=(1, 2, 4, 6, 8, 10, 12, 14),
        help="B16 expert transfers. Add 2 for half-row activation release, 4 for shared down and 8 for expansion. Use 1 for distributed release only.",
    )
    parser.add_argument(
        "--batch-idle",
        type=int,
        choices=(1, 2),
        help="B16 inactive rows: shorten reads (1) or skip both routed products (2)",
    )
    parser.add_argument(
        "--gdp-short",
        choices=("fold", "lag"),
        help="Fold short GDP preparation and overlap projections on 128-row chunks",
    )
    parser.add_argument(
        "--sample-region",
        type=int,
        choices=(64, 128),
        help="Find the winning sampler score before the first matching token ID. Rotate batch reads over workers.",
    )
    parser.add_argument(
        "--vocab-stream",
        choices=("narrow", "short", "split"),
        help="BFP8 head reader schedule. Split uses short on a single row, narrow on larger batches",
    )
    parser.add_argument(
        "--batch-startup",
        type=int,
        choices=(1, 2, 3),
        help="For B16 experts, overlap gate selection (1), prime the weight cache (2), or both (3)",
    )
    parser.add_argument(
        "--batch-stage",
        type=int,
        choices=(1, 2),
        help="Stage B16 expert shortcut normalization (1) or tiles (2) on preceding GDP workers",
    )
    parser.add_argument(
        "--batch-return",
        type=int,
        choices=(1, 7, 15),
        help="B16 attention return mask for duplex sends, paired reads, row scatter and packet state",
    )
    parser.add_argument(
        "--batch-shared-depth",
        type=int,
        choices=(1, 2, 3),
        help="BF16 shared down-projection stripes buffered on each 16-row expert reader",
    )
    parser.add_argument(
        "--batch-attention-depth",
        choices=(4, 6, 8),
        type=int,
        help="Weight queue depth for 16-row attention projections",
    )
    parser.add_argument(
        "--batch-projection",
        choices=("row10", "row12", "row12_stripe", "row12_tall"),
        help="Select 16-user recurrent projection placement and read depth",
    )
    parser.add_argument(
        "--reuse-mixed",
        action=argparse.BooleanOptionalAction,
        help="Share scratch across mixer and expert programs on the 16-user server",
    )
    parser.add_argument(
        "--retain-batch",
        action=argparse.BooleanOptionalAction,
        help="Retain the three residual streams locally through the final update at physical batch 16",
    )
    parser.add_argument(
        "--wide-dense",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Round dense decode activations to nearest TF32 before W2",
    )
    parser.add_argument(
        "--wide-shared",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Round the decoded shared expert activation to nearest TF32 before W2",
    )
    parser.add_argument(
        "--shared-tp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Transfer shared expert W2 partials as binary16 in decode",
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
    parser.add_argument(
        "--dense-tp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Transfer dense FFN W2 partials as binary16 in decode",
    )
    parser.add_argument(
        "--routed-rms",
        choices=("off", "decode", "prompt", "both"),
        help="Keep the routed TP sum in FP32 registers through RMSNorm",
    )
    parser.add_argument(
        "--routed-precision",
        type=int,
        choices=range(8),
        help="Decode precision bits, 1 for paired latent input, 2 for a ten-bit fraction at W1, 4 for scaled FP16 partials",
    )
    parser.add_argument(
        "--gate-fraction",
        type=int,
        choices=(2, 3, 4, 7),
        help="Split FP32 shortcut for decode gate products using this many leading fraction bits",
    )
    parser.add_argument(
        "--deep-experts",
        action=argparse.BooleanOptionalAction,
        help="Reuse more expert weight stripes at B16 with split weights",
    )
    parser.add_argument(
        "--sparse-experts",
        type=int,
        choices=(28, 48),
        help="Start B1 expert reads on sparse attention workers after this many thousand cycles",
    )
    parser.add_argument(
        "--index-overlap",
        choices=tuple(dispatch.INDEX_OVERLAP),
        help="Read B1 sparse index keys as projection workers finish the index query",
    )
    parser.add_argument(
        "--sparse-waves",
        type=int,
        choices=(24, 32, 40, 48),
        help="Split sparse expert reads on compatible index layouts. The extended pool uses one delayed read.",
    )
    parser.add_argument(
        "--b1-tail",
        type=int,
        choices=(94, 96, 98, 100),
        help="Run expert residuals on three idle B1 workers and stage GDP input at this many thousand cycles",
    )
    parser.add_argument(
        "--b1-input",
        type=int,
        choices=(1, 2, 3),
        help="B1 input preparation, 1 for scaler fill, 2 for folded mix, 3 to add register RMS",
    )
    parser.add_argument(
        "--stagger-input",
        action=argparse.BooleanOptionalAction,
        help="Use bank-seven GDP replicas with staggered B1 input windows and a 50k-cycle gate lead",
    )
    parser.add_argument(
        "--stage-input",
        type=int,
        choices=(4, 6),
        help="B1 trailing GDP input blocks to load on each preceding expert worker",
    )
    parser.add_argument(
        "--early-experts",
        action=argparse.BooleanOptionalAction,
        help="Prefetch the B1 expert gate and latent projection into spare GDP worker pages",
    )
    parser.add_argument(
        "--stripe-decode",
        action=argparse.BooleanOptionalAction,
        help="B1 full expert stripes with four projection VCs or split key reads at BF16 million",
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
        "--gdp-pack-round",
        choices=("off", "decode", "prompt", "both"),
        help="Round GDP sources to nearest before unpacking to ten fraction bits",
    )
    parser.add_argument(
        "--gdp-wide-gate",
        choices=("off", "decode", "prompt", "both"),
        help="Keep GDP gated activations at ten fraction bits through fused W2",
    )
    parser.add_argument(
        "--gdp-transport",
        choices=("lead8", "direct8", "direct8lead8", "wave64", "wave64_lag_compact_x24"),
        help="4096-row GDP output transfer and next input release schedule",
    )
    parser.add_argument(
        "--rolling-gdp",
        action=argparse.BooleanOptionalAction,
        help="Rotate GDP output helpers and release half panels on the 4096-row prompt trace",
    )
    parser.add_argument(
        "--local-plans",
        action=argparse.BooleanOptionalAction,
        help="Use per-lane routing plans and delayed expert reads on split 4096-row prompts",
    )
    parser.add_argument(
        "--expert-read",
        choices=tuple(read_channels.available()),
        help="Reorder local 4096-row expert activations before DRAM reads",
    )
    for rows in (1024, 2048):
        parser.add_argument(
            f"--expert-read-{rows}",
            choices=tuple(read_channels.medium_schedules()),
            help=f"Select lane-local expert schedules for the {rows}-row prompt trace",
        )
    parser.add_argument(
        "--short-read",
        choices=tuple(read_channels.short_schedules()),
        help="T128 expert plan and delayed W1 activation schedule",
    )
    parser.add_argument(
        "--route-input",
        type=int,
        choices=(2, 6),
        help="Publish eight-row gate and latent inputs separately (2) or only gate inputs (6)",
    )
    parser.add_argument(
        "--early-tp",
        type=int,
        choices=range(1, 8),
        help="Release expert results after rows 8, 12, 14 (mask bits 0, 1, 2) during batch 16 decode",
    )
    parser.add_argument(
        "--split-expansion",
        type=int,
        choices=(10, 12, 14, 16),
        help="Begin the first eight output transfers after this many B16 expert activation rows",
    )
    parser.add_argument(
        "--short-fourth",
        action=argparse.BooleanOptionalAction,
        help="Use four expert streams after the first three groups on the T128 trace",
    )
    parser.add_argument(
        "--dense-alias", action=argparse.BooleanOptionalAction, help="Share dense W2 scratch with its remote address"
    )
    parser.add_argument(
        "--dense-pipeline",
        type=int,
        choices=(1, 9, 18),
        help="Dense prompt FFN with ordinary packets (1), whole panels (9), or fused activation and earlier W1 reads (18)",
    )
    parser.add_argument(
        "--window-kv",
        type=window_kv.parse,
        help="Comma-separated 4096-row gather options from " + ", ".join(window_kv.FEATURES),
    )
    parser.add_argument(
        "--retain-down",
        action=argparse.BooleanOptionalAction,
        help="Keep DSA down weights on the projection workers at 512 to 4096 prompt rows",
    )
    parser.add_argument(
        "--tiled-up",
        action=argparse.BooleanOptionalAction,
        help="Reuse DSA input weights for adjacent 384-row projections in a 4096-row prompt",
    )
    parser.add_argument(
        "--join-first",
        action=argparse.BooleanOptionalAction,
        help="Start the first 384-row DSA projection beside the preceding 256-row output",
    )
    parser.add_argument(
        "--four-scatter",
        action=argparse.BooleanOptionalAction,
        help="Scatter index winners on four data movers in standard 384-row attention windows",
    )
    parser.add_argument(
        "--short-projection",
        action=argparse.BooleanOptionalAction,
        help="Use 38 GDP readers and eight W1 tiles per ring on the 128-row prompt trace",
    )
    parser.add_argument(
        "--extended-scan",
        action=argparse.BooleanOptionalAction,
        help="Use six ordered index shards on 512-row windows of the 240K BF16 conversation pool",
    )
    parser.add_argument(
        "--extended-route",
        choices=("both14",),
        help="Keep both expert unpack stripes and switched networks on the 240K conversation profile",
    )
    parser.add_argument(
        "--batch-route",
        choices=("down", "both", "down14", "both14"),
        help="B16 lookup digits and tagged histograms, with full-stripe unpack on the down or both expert projections. Suffix 14 swaps the expert, gate and shared networks.",
    )
    parser.add_argument(
        "--batch-unpack",
        action=argparse.BooleanOptionalAction,
        help="Unpack both expert projections one full stripe at a time in batched split decode",
    )
    parser.add_argument(
        "--pack-join",
        action=argparse.BooleanOptionalAction,
        help="Overlap adjacent output and input projections of grouped cold attention",
    )
    parser.add_argument(
        "--pack-dsa",
        action=argparse.BooleanOptionalAction,
        help="Run packed attention on groups of four independent 128-row prompts",
    )
    parser.add_argument(
        "--pack-head", action=argparse.BooleanOptionalAction, help="Project packed last-token states together"
    )
    parser.add_argument(
        "--kv-phase",
        action="store_true",
        help="Distribute BF16 KV rows over the eight banks using the physical page",
    )
    parser.add_argument(
        "--tp-packets",
        action="store_true",
        help="Assemble 16 KiB index candidate packets in place before TP exchange",
    )
    parser.add_argument(
        "--tp-history",
        type=int,
        choices=(4, 8, 12, 16),
        help="Historical index pages per worker to read before a distributed bitmap scan",
    )
    parser.add_argument(
        "--resident-options",
        type=million_scan.resident_options,
        help="Comma-separated modifiers for the four-group scan from " + ", ".join(million_scan.RESIDENT_OPTIONS),
    )
    parser.add_argument(
        "--million-scan",
        choices=million_scan.MODES,
        help="Transport and cutoff schedule for BF16 million-token attention",
    )
    parser.add_argument(
        "--bf16-million",
        action=argparse.BooleanOptionalAction,
        help="Use BF16 KV for a single million-token sequence with --dual",
    )
    parser.add_argument(
        "--pack-gdp",
        action=argparse.BooleanOptionalAction,
        help="Share GDP projections across independent cold segments at the selected packing width",
    )
    parser.add_argument(
        "--pack-mixed",
        action=argparse.BooleanOptionalAction,
        help="Gather cold requests across longer rows. With --pack-gdp, use width 16 from nine eligible requests",
    )
    parser.add_argument(
        "--coalesce-ms",
        type=int,
        help="At idle, allow this many ms for concurrent short arrivals. Defaults to 8 for width 16 with "
        "room for a complete batch, otherwise 0. Set 0 to disable.",
    )

    parser.add_argument(
        "--decode-clock",
        action=argparse.BooleanOptionalAction,
        help="Record device cycles alongside --stats on sampled HTTP steps",
    )
    parser.add_argument(
        "--finish-burst",
        action=argparse.BooleanOptionalAction,
        help="Let one response finish using its budget across remaining chunks of an in-progress prompt",
    )

    parser.add_argument(
        "--cold-finish",
        action=argparse.BooleanOptionalAction,
        help="Spend up to 128 decode steps before a long waiting prompt when a lone reply fits its allowance",
    )
    parser.add_argument(
        "--cohort-decode",
        action=argparse.BooleanOptionalAction,
        help="Plan short decode intervals across queued single-chunk prompts",
    )

    def steps(raw):
        value = int(raw)
        if value < 1:
            raise argparse.ArgumentTypeError("Interleave step counts must be positive")
        return value

    parser.add_argument(
        "--interleave",
        nargs=2,
        type=steps,
        metavar=("PREFILL", "DECODE"),
        help="While both queues are ready, insert DECODE iterations after PREFILL iterations (plugin default 2 1)",
    )


def sampling_options(parser):
    parser.add_argument(
        "--device-prefill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Sample eligible first tokens on device by default, except for stand-in, device penalties and page audit",
    )
    parser.add_argument(
        "--device-seeded-companions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep compatible seeded draws on device in mixed host batches (default when eligible)",
    )
    parser.add_argument(
        "--seeded-sampling-policy",
        choices=("auto", "host"),
        default="auto",
        help="Force host RNG for every batch containing a seeded request",
    )


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=os.environ.get("NEMO_MODEL_PATH", DEFAULT_PATH))
    parser.add_argument("--cache", type=Path, help="existing or new TT packed-weight cache")
    parser.add_argument("--port", type=int, default=8187)
    parser.add_argument("--dev-mode", action="store_true", help="Enable local vLLM development routes for reset tests")
    parser.add_argument("--device-penalties", action="store_true", help="Experimental resident decode penalty history")
    parser.add_argument("--standin", action="store_true", help="exercise TT scheduler with a CPU random model")
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--users", type=int, default=16)
    parser.add_argument("--kv-tokens", type=int, help="shared token budget before plugin output reservation")
    parser.add_argument("--chunk", type=int, help="Scheduler token budget, defaults to the largest prefill trace")
    ring_option(parser)
    sampling_options(parser)
    parser.add_argument(
        "--no-parser-cache", action="store_true", help="Rebuild Mistral special-token regexes per parser"
    )
    interleave_options(parser)
    prefix_features(parser, served=True)
    parser.add_argument("--no-prefix-prompt-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-replay-generated", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-resume-hit-cap", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--audit-prefix-pages", type=Path, help="Write diagnostic KV ownership and final logit hashes")
    service_options(parser)
    parser.add_argument(
        "--prefix-slots", type=int, choices=range(33), default=0, help="Enable vLLM APC and this many GDP snapshots"
    )
    parser.add_argument("--stats", type=Path, help="append JSON counters to this file")
    parser.add_argument("--log-replies", action="store_true", help="log evaluation requests and replies")
    parser.add_argument(
        "--log-token-ids", action="store_true", help="Record exact non-streaming chat IDs for teacher replay"
    )
    parser.add_argument("--dry-run", action="store_true", help="print command without importing vLLM")
    args = parser.parse_args(argv)
    if not 1 <= args.users <= 16 or not 32 <= args.context <= 1048576:
        parser.error("users must be in [1,16] and context in [32,1048576]")
    try:
        resolve_service(args)
        shared_environment(args)
        if args.sort_shared and args.standin:
            raise ValueError("--sort-shared requires the real model")
        if args.protect_shared and args.standin:
            raise ValueError("--protect-shared requires the real model")
        check_order(args.page_order, args.users, args.context)
        if args.page_order and args.standin:
            raise ValueError("Page ordering requires the full model")
    except ValueError as exc:
        parser.error(str(exc))
    if (args.prefill_4096 or args.prefill_1024 or args.prefill_256) and args.standin:
        parser.error("Extra prompt traces require the real model")
    if args.pack_prefill and (args.users < args.pack_prefill or args.standin or args.prefix_slots):
        parser.error(
            f"Packed prefill needs at least {args.pack_prefill} users with prefix caching and the stand-in disabled"
        )
    if args.protect_gdp and not args.shadow_v:
        parser.error("--protect-gdp requires --shadow-v")
    if args.shadow_v and args.standin:
        parser.error("--shadow-v requires the real model")
    if args.dual and args.standin:
        parser.error("--dual requires the real model")
    if args.overlap_decode and not args.shadow_v:
        parser.error("--overlap-decode requires --shadow-v")
    if args.gdp_gains and not args.row_decode:
        parser.error("--gdp-gains requires --row-decode")
    if args.row_decode and not args.overlap_decode:
        parser.error("--row-decode requires --overlap-decode")
    if args.rms_scale and not (args.dual and args.shadow_v):
        parser.error("--rms-scale needs --dual --shadow-v")
    if args.batch_shared_depth and not (args.dual and args.users == 16 and args.overlap_decode):
        parser.error("--batch-shared-depth requires 16 users with --dual and --overlap-decode")
    if args.batch_attention_depth and not (args.dual and args.users == 16 and args.overlap_decode):
        parser.error("--batch-attention-depth needs 16 users with --dual and --overlap-decode")
    if args.batch_projection and not (args.dual and args.users == 16 and args.overlap_decode and args.shadow_v):
        parser.error("--batch-projection needs 16 users, --dual --overlap-decode and --shadow-v")
    if args.reuse_mixed and not (args.dual and args.users == 16):
        parser.error("--reuse-mixed requires a 16-user server and --dual")
    if args.retain_batch and not (args.dual and args.users == 16 and args.overlap_decode):
        parser.error("--retain-batch needs 16 users with --dual and --overlap-decode")
    if args.routed_precision and (not args.dual or args.gate_fraction != 3):
        parser.error("--routed-precision needs --dual and --gate-fraction 3")
    if args.gate_fraction and not args.dual:
        parser.error("--gate-fraction needs --dual")
    if args.deep_experts and not (args.users == 16 and args.batch_unpack):
        parser.error("--deep-experts requires --batch-unpack and 16 users")
    if args.sparse_experts and not (args.stage_input == 6 and args.early_experts and args.row_decode):
        parser.error("--sparse-experts requires --stage-input 6, --early-experts and --row-decode")
    if args.index_overlap and not (
        args.dual and args.stripe_decode and 4096 <= args.context <= 131072 and not service_pool(args).compact
    ):
        parser.error("--index-overlap requires --dual --stripe-decode and a 4K to 128K BF16 context")
    if args.sparse_waves and args.sparse_experts != 48:
        parser.error("--sparse-waves needs --sparse-experts 48")
    if (args.b1_tail or args.b1_input) and not (
        args.stagger_input and args.dual and args.gate_fraction == 3 and not args.shared_tp
    ):
        parser.error("--b1-tail and --b1-input need --stagger-input --dual --gate-fraction 3 without --shared-tp")
    if args.stagger_input and not (args.stage_input == 6 and args.sparse_experts == 48 and not args.protect_gdp):
        parser.error("--stagger-input needs --stage-input 6 --sparse-experts 48 and standard GDP precision")
    if args.stage_input and not (args.early_experts and args.row_decode):
        parser.error("--stage-input requires --early-experts and --row-decode")
    if args.early_experts and not (args.stripe_decode and args.overlap_decode):
        parser.error("--early-experts requires --stripe-decode and --overlap-decode")
    if args.stripe_decode and not args.dual:
        parser.error("--stripe-decode requires --dual")
    if args.gdp_transport == "wave64_lag_compact_x24" and args.gdp_input in ("prompt", "both"):
        parser.error("Striped normalized X in wave64_lag_compact_x24 needs BF16 prompt inputs")
    if args.gdp_control not in (None, "off") and args.gdp_history in (None, "off"):
        parser.error("--gdp-control needs binary16 --gdp-history")
    if args.gdp_transport and not args.rolling_gdp:
        parser.error("--gdp-transport needs --rolling-gdp")
    if args.rolling_gdp and not (args.dual and args.shadow_v and args.prefill_4096):
        parser.error("--rolling-gdp needs --dual --shadow-v and the 4096-row trace")
    if args.local_plans and not (args.dual and args.prefill_4096):
        parser.error("--local-plans requires split weights and 4096-row prefill")
    if args.expert_read and not args.local_plans:
        parser.error("--expert-read requires --local-plans")
    if (args.expert_read_1024 or args.expert_read_2048) and not args.local_plans:
        parser.error("Medium expert schedules require --local-plans")
    if args.expert_read_1024 and not args.prefill_1024:
        parser.error("--expert-read-1024 requires --prefill-1024")
    if args.short_read and (not args.dual or args.short_fourth):
        parser.error("--short-read requires split weights with three streams at T128")
    if args.batch_route and not (
        args.users == 16
        and args.batch_unpack
        and args.overlap_decode
        and 4096 <= args.context <= 131072
        and not service_pool(args).compact
    ):
        parser.error(
            "--batch-route requires --batch-unpack --overlap-decode on a 16-user BF16 server with 4K to 128K context"
        )
    if args.extended_scan and not args.extended_route:
        parser.error("--extended-scan requires --extended-route")
    if args.extended_route:
        if not (
            args.batch_route is None
            and args.conversation_pool
            and args.users == 16
            and args.context == ExtendedConversationPool.length
            and args.kv_tokens == ExtendedConversationPool.token_count
            and args.batch_unpack
            and args.overlap_decode
            and args.four_scatter
        ):
            parser.error(
                "--extended-route requires the 240K conversation pool, --four-scatter, --batch-unpack and --overlap-decode, without --batch-route"
            )
        args.batch_route = args.extended_route
    if args.gdp_short and not args.short_projection:
        parser.error("--gdp-short requires --short-projection")
    if args.batch_transfer and not (
        args.batch_route == "both14"
        and args.batch_shared_depth == 3
        and args.dual
        and args.stripe_decode
        and args.deep_experts
        and args.early_tp
        and args.users == 16
    ):
        parser.error(
            "--batch-transfer needs B16 both14 routing, shared depth 3, early TP and striped split deep experts"
        )
    if args.batch_idle and not (
        args.batch_route and args.dual and args.stripe_decode and args.deep_experts and args.early_tp
    ):
        parser.error("--batch-idle requires early TP, split experts, striped decode, deep experts and B16 routing")
    if args.batch_return and not (args.batch_route and args.dual and args.stripe_decode):
        parser.error("--batch-return needs split experts, striped decode and B16 BF16 routing")
    if (args.batch_startup or args.batch_stage) and not (
        args.batch_route and args.dual and args.stripe_decode and args.deep_experts
    ):
        parser.error("B16 startup and staging need split experts, striped decode, deep experts and B16 routing")
    if args.batch_stage and not (args.route_input == 2 and args.gate_fraction):
        parser.error("--batch-stage requires --route-input 2 and --gate-fraction")
    if (args.route_input or args.early_tp) and not args.batch_route:
        parser.error("--route-input and --early-tp need --batch-route")
    if args.split_expansion and not (args.users == 16 and args.batch_route and args.early_tp and args.early_tp & 1):
        parser.error("--split-expansion requires --users 16, --batch-route, and the 8-row bit of --early-tp")
    if args.short_fourth and not args.dual:
        parser.error("--short-fourth requires split expert storage")
    if args.dense_alias and not args.dense_pipeline:
        parser.error("--dense-alias requires --dense-pipeline")
    if args.dense_pipeline and not (args.dual and args.shadow_v):
        parser.error("--dense-pipeline requires --dual and --shadow-v")
    if args.window_kv and not (
        args.users == 16
        and args.early_experts
        and args.retain_down
        and args.join_first
        and args.prompt_precision in (None, "standard")
        and not args.extended_scan
    ):
        parser.error(
            "--window-kv needs a 16-slot standard attention worker with --early-experts --retain-down --join-first"
        )
    if args.retain_down and not (args.four_scatter and args.prefill_4096):
        parser.error("--retain-down requires --four-scatter and --prefill-4096")
    if args.tiled_up and not (args.four_scatter and args.prefill_4096):
        parser.error("--tiled-up requires --four-scatter and --prefill-4096")
    if args.join_first and not args.tiled_up:
        parser.error("--join-first requires --tiled-up")
    if args.four_scatter and not (
        args.dual and args.shadow_v and 32768 <= args.context < 262144 and not args.bf16_million
    ):
        parser.error("--four-scatter needs --dual --shadow-v and a standard 32K to <256K context")
    if args.short_projection and not (args.dual and args.shadow_v):
        parser.error("--short-projection needs --dual --shadow-v")
    if args.batch_unpack and not args.dual:
        parser.error("--batch-unpack requires --dual")
    if args.pack_join and not (args.pack_dsa and args.pack_prefill in (8, 16)):
        parser.error("--pack-join requires --pack-dsa and --pack-prefill 8 or 16")
    if (args.pack_head or args.pack_dsa) and not args.pack_prefill:
        parser.error("--pack-head and --pack-dsa require short prompt packing")
    if args.kv_phase and not (args.tp_history == 8 and args.page_order == "xor"):
        parser.error("--kv-phase requires --tp-history 8 and --page-order xor on the BF16 million-token profile")
    if args.tp_packets and args.tp_history != 8:
        parser.error("--tp-packets requires --tp-history 8")
    if args.tp_history and not (args.bf16_million and args.stripe_decode and args.users == 1):
        parser.error("--tp-history requires --bf16-million --stripe-decode and one user")
    if args.resident_options and args.million_scan not in million_scan.RESIDENT_MODES:
        parser.error("--resident-options requires a resident --million-scan")
    if args.million_scan and not args.bf16_million:
        parser.error("--million-scan requires --bf16-million")
    if args.bf16_million and not args.dual:
        parser.error("--bf16-million requires --dual")
    if args.pack_gdp and not args.pack_prefill:
        parser.error("--pack-gdp needs short prompt packing")
    if args.pack_mixed and not args.pack_prefill:
        parser.error("--pack-mixed needs short prompt packing")
    if args.coalesce_ms is None:
        eligible = (
            args.pack_prefill == 16 and args.chunk >= 2048 and not (args.device_penalties or args.audit_prefix_pages)
        )
        args.coalesce_ms = 8 if eligible else 0
    if not 0 <= args.coalesce_ms <= 20:
        parser.error("--coalesce-ms must be in [0,20]")
    if args.coalesce_ms and (not args.pack_prefill or args.chunk < args.pack_prefill * 128):
        parser.error("--coalesce-ms needs short prompt packing and room for a complete packed batch")
    if args.decode_clock and args.standin:
        parser.error("--decode-clock needs the hardware model")
    if args.finish_burst and not (
        args.coalesce_ms and args.chunk == 4096 and args.interleave and args.interleave[0] == 1
    ):
        parser.error("--finish-burst requires coalescing, --chunk 4096 and one prefill step per burst")
    if args.cold_finish and not (
        args.finish_burst and args.users == 16 and list(args.interleave) == [1, 16] and not args.prefix_slots
    ):
        parser.error("--cold-finish requires --finish-burst, 16 users, --interleave 1 16 and no prefix slots")
    if args.cohort_decode and not (
        args.finish_burst and args.users == 16 and list(args.interleave) == [1, 16] and not args.prefix_slots
    ):
        parser.error("--cohort-decode requires --finish-burst, 16 users, --interleave 1 16 and no prefix slots")
    if args.chunk < args.users:
        parser.error("chunk must cover at least one token per user")
    if args.kv_tokens < args.context:
        parser.error("KV pool must fit at least one complete sequence")
    if args.prefix_prompt_only and args.prefix_generated:
        parser.error("Generated snapshots require generated KV pages")
    if args.no_prefix_prompt_only and (
        not args.dev_mode or not args.audit_prefix_pages or args.prefix_prompt_only or args.prefix_generated
    ):
        parser.error("Use --no-prefix-prompt-only only for the audited development control")
    if args.no_resume_hit_cap and (
        not args.dev_mode or not args.prefix_slots or args.prefix_generated or args.no_replay_generated
    ):
        parser.error("Disabling the resume hit cap requires the development prompt-only replay control")
    if args.no_replay_generated and not args.dev_mode:
        parser.error("Disabling generated-token replay is for development pressure controls only")
    if args.audit_prefix_pages and not args.dev_mode:
        parser.error("Page diagnostics require --dev-mode")
    if (
        args.prefix_tail or args.prefix_generated or args.prefix_prompt_only or args.audit_prefix_pages
    ) and not args.prefix_slots:
        parser.error("Select a nonzero --prefix-slots count for prefix features")
    # A generated diagnostic explicitly opts into the original publication
    # policy. Otherwise every enabled snapshot must come from prefill KV.
    args.prefix_prompt_only = bool(args.prefix_slots and not args.prefix_generated and not args.no_prefix_prompt_only)
    if args.prefix_reserve and not (args.conversation_pool and args.prefix_slots):
        parser.error("--prefix-reserve requires an active conversation pool and prefix slots")
    if args.prefix_inline and not (args.conversation_pool and args.prefix_prompt_only and not args.prefix_tail):
        parser.error("--prefix-inline requires the conversation pool with ordinary prompt-only snapshots")
    if args.prefix_consumed and (args.prefix_retire or not args.prefix_prompt_only):
        parser.error("--prefix-consumed requires prompt-only snapshots without early retirement")
    if args.prefix_retire and (args.users < 12 or not args.prefix_prompt_only):
        parser.error("Single-reader retirement requires 12 to 16 users and prompt-only snapshot caching")
    compatible = not (args.standin or args.device_penalties or args.audit_prefix_pages)
    if args.device_prefill is None:
        args.device_prefill = compatible
    if args.device_prefill and not compatible:
        parser.error("Device prefill requires the full model, host penalties and disabled logit auditing")
    mixed = args.device_prefill and args.seeded_sampling_policy == "auto" and not args.prefix_generated
    if args.device_seeded_companions is None:
        args.device_seeded_companions = mixed
    if args.device_seeded_companions and not mixed:
        parser.error("Mixed draws require device prefill, automatic seeding and no generated prefix snapshots")
    if args.device_penalties and args.standin:
        parser.error("Device penalties require the full model")
    if args.prefix_slots and args.standin:
        parser.error("Prefix snapshots require the full model")
    try:
        if args.conversation_pool and not (
            args.dual
            and args.shadow_v
            and args.prefill_4096
            and args.prefill_1024
            and args.prefix_prompt_only
            and not (args.bf16_million or args.device_penalties)
        ):
            raise ValueError(
                "Conversation pool requires split experts, shadow V, 4096/1024 traces and prompt-only snapshots"
            )
        service_pool(args).check_prefix(args.prefix_slots, args.chunk)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def weight_environment(args):
    # Extended B1 uses dual_group so its winner order agrees with B2–B16.
    # It has no all_digits relay signals. Keep the delayed sparse producer
    # and dispatch the two-wave schedule only on layouts with that relay.
    waves = 0 if getattr(args, "extended_route", None) else getattr(args, "sparse_waves", None)
    return dict(
        **shared_environment(args),
        NEMO_PROTECT_GDP=getattr(args, "protect_gdp", None) or "",
        NEMO_SHADOW_V=str(int(bool(args.shadow_v))),
        NEMO_DUAL=str(int(bool(args.dual))),
        NEMO_ROLLING_GDP=str(int(bool(getattr(args, "rolling_gdp", False)))),
        NEMO_GDP_TRANSPORT=getattr(args, "gdp_transport", None) or "control",
        NEMO_GDP_INPUT=getattr(args, "gdp_input", None) or "off",
        NEMO_GDP_CONTROL=getattr(args, "gdp_control", None) or "off",
        NEMO_GDP_HISTORY=getattr(args, "gdp_history", None) or "off",
        NEMO_GDP_WIDE_GATE=getattr(args, "gdp_wide_gate", None) or "off",
        NEMO_GDP_PACK_ROUND=getattr(args, "gdp_pack_round", None) or "off",
        NEMO_EXPERT_READ=getattr(args, "expert_read", None) or "",
        NEMO_EXPERT_READ_1024=getattr(args, "expert_read_1024", None) or "",
        NEMO_EXPERT_READ_2048=getattr(args, "expert_read_2048", None) or "",
        NEMO_LOCAL_PLANS=str(int(bool(args.local_plans))),
        NEMO_SHORT_READ=getattr(args, "short_read", None) or "",
        NEMO_ROUTE_INPUT=str(getattr(args, "route_input", None) or 0),
        NEMO_EARLY_TP=str(getattr(args, "early_tp", None) or 0),
        **({"NEMO_SPLIT_EXPANSION": str(args.split_expansion)} if getattr(args, "split_expansion", None) else {}),
        NEMO_SHORT_FOURTH=str(int(bool(getattr(args, "short_fourth", False)))),
        NEMO_WINDOW_KV=getattr(args, "window_kv", None) or "",
        NEMO_RETAIN_DOWN=str(int(bool(getattr(args, "retain_down", False)))),
        NEMO_TILED_UP=str(int(bool(getattr(args, "tiled_up", False)))),
        NEMO_JOIN_FIRST=str(int(bool(getattr(args, "join_first", False)))),
        NEMO_DENSE_ALIAS=str(int(bool(getattr(args, "dense_alias", False)))),
        NEMO_DENSE_PIPELINE=str(getattr(args, "dense_pipeline", None) or 1),
        NEMO_FOUR_SCATTER=str(int(bool(getattr(args, "four_scatter", False)))),
        NEMO_SHORT_PROJECTION=str(int(bool(getattr(args, "short_projection", False)))),
        NEMO_REUSE_MIXED=str(int(bool(getattr(args, "reuse_mixed", False)))),
        NEMO_RETAIN_BATCH=str(int(bool(getattr(args, "retain_batch", False)))),
        NEMO_PROMPT_PRECISION=getattr(args, "prompt_precision", None) or "standard",
        NEMO_RMS_SCALE=getattr(args, "rms_scale", None) or "",
        **(
            {"NEMO_BATCH_ATTENTION_DEPTH": str(args.batch_attention_depth)}
            if getattr(args, "batch_attention_depth", None)
            else {}
        ),
        **(
            {"NEMO_BATCH_SHARED_DEPTH": str(args.batch_shared_depth)}
            if getattr(args, "batch_shared_depth", None)
            else {}
        ),
        NEMO_BATCH_PROJECTION=getattr(args, "batch_projection", None) or "control",
        NEMO_GATE_FRACTION=str(getattr(args, "gate_fraction", None) or 0),
        NEMO_WIDE_DENSE=str(int(bool(getattr(args, "wide_dense", False)))),
        NEMO_WIDE_SHARED=str(int(bool(getattr(args, "wide_shared", False)))),
        NEMO_GDP_TP=str(int(bool(getattr(args, "gdp_tp", False)))),
        NEMO_GDP_PROMPT_TP=str(int(bool(getattr(args, "gdp_prompt_tp", False)))),
        NEMO_SHARED_TP=str(int(bool(getattr(args, "shared_tp", False)))),
        NEMO_DENSE_TP=str(int(bool(getattr(args, "dense_tp", False)))),
        NEMO_ROUTED_RMS=getattr(args, "routed_rms", None) or "off",
        NEMO_ROUTED_PRECISION=str(getattr(args, "routed_precision", None) or 0),
        NEMO_BATCH_ROUTE=getattr(args, "batch_route", None) or "",
        NEMO_BATCH_STAGE=str(getattr(args, "batch_stage", None) or 0),
        NEMO_BATCH_TRANSFER=str(getattr(args, "batch_transfer", None) or 0),
        NEMO_BATCH_IDLE=str(getattr(args, "batch_idle", None) or 0),
        NEMO_GDP_SHORT=getattr(args, "gdp_short", None) or "control",
        NEMO_SAMPLE_REGION=str(getattr(args, "sample_region", None) or 0),
        NEMO_VOCAB_STREAM=getattr(args, "vocab_stream", None) or "control",
        NEMO_BATCH_STARTUP=str(getattr(args, "batch_startup", None) or 0),
        NEMO_BATCH_RETURN=str(getattr(args, "batch_return", None) or 0),
        NEMO_BATCH_UNPACK=str(int(bool(args.batch_unpack))),
        NEMO_DEEP_EXPERTS=str(int(bool(getattr(args, "deep_experts", False)))),
        NEMO_GDP_GAINS=str(getattr(args, "gdp_gains", None) or 0),
        NEMO_ROW_DECODE=str(int(bool(getattr(args, "row_decode", False)))),
        **({"NEMO_STAGE_INPUT": str(args.stage_input)} if getattr(args, "stage_input", None) else {}),
        NEMO_B1_TAIL=str(getattr(args, "b1_tail", None) or 0),
        NEMO_B1_INPUT=str(getattr(args, "b1_input", None) or 0),
        NEMO_STAGGER_INPUT="1" if getattr(args, "stagger_input", False) else "0",
        NEMO_INDEX_OVERLAP=getattr(args, "index_overlap", None) or "",
        NEMO_SPARSE_WAVES=str(waves or 0),
        NEMO_SPARSE_EXPERTS=str(getattr(args, "sparse_experts", None) or 0),
        NEMO_EARLY_EXPERTS=str(int(bool(getattr(args, "early_experts", False)))),
        NEMO_STRIPE_DECODE=str(int(bool(getattr(args, "stripe_decode", False)))),
        NEMO_OVERLAP_DECODE=str(int(bool(args.overlap_decode))),
        NEMO_CONVERSATION_POOL=str(int(bool(getattr(args, "conversation_pool", False)))),
        NEMO_BF16_MILLION=str(int(bool(args.bf16_million))),
        NEMO_EXTENDED_SCAN=str(int(bool(getattr(args, "extended_scan", False)))),
        NEMO_KV_PHASE=str(int(bool(getattr(args, "kv_phase", False)))),
        **({"NEMO_TP_PACKETS": "1"} if getattr(args, "tp_packets", False) else {}),
        **({"NEMO_TP_HISTORY": str(args.tp_history)} if getattr(args, "tp_history", None) else {}),
        NEMO_MILLION_SCAN=getattr(args, "million_scan", None) or "striped",
        NEMO_RESIDENT_OPTIONS=getattr(args, "resident_options", None) or "",
    )


def command(args, directory):
    if args.decode_clock and not args.stats:
        raise ValueError("--decode-clock requires the HTTP step log (--stats)")
    model = args.path.resolve()
    for file in ("params.json", "tekken.json"):
        if not (model / file).is_file():
            raise FileNotFoundError(model / file)
    # vLLM also probes the tokenizer directory for model configuration.
    # Show it only the scheduler config and the unchanged Tekken vocabulary.
    view = Path(directory).resolve()
    (view / "tekken.json").symlink_to(model / "tekken.json")
    (view / "config.json").symlink_to(BASE / "text/config.json")
    env = {
        "MESH_DEVICE": SPEC["target"]["mesh_device"],
        "TT_METAL_TRACE_ALLOC_TRACKING": "1",
        "TT_MODEL_CLASS_OVERRIDES": f"{ARCH}={TARGET}",
        "VLLM_PLUGINS": "tt,tt_model_registry",
        "VLLM_SERVER_DEV_MODE": str(int(args.dev_mode)),
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": str(HF.resolve()),
        "NEMO_MODEL_PATH": str(model),
        "NEMO_PAGE_ORDER": args.page_order or "",
        "NEMO_CACHE_DIR": str(args.cache.resolve()) if args.cache else "",
        "NEMO_DEVICE_PENALTIES": str(int(args.device_penalties)),
        "NEMO_RESUME_HIT_CAP": str(int(not args.no_resume_hit_cap)),
        "NEMO_REPLAY_GENERATED": str(int(not args.no_replay_generated)),
        "NEMO_STANDIN": str(int(args.standin)),
        "NEMO_KV_TOKENS": str(args.kv_tokens),
        **weight_environment(args),
        "NEMO_PACK_PREFILL": str(args.pack_prefill),
        "NEMO_PACK_GDP": str(int(bool(args.pack_gdp))),
        "NEMO_PACK_JOIN": str(int(bool(args.pack_join))),
        "NEMO_PACK_DSA": str(int(bool(args.pack_dsa))),
        "NEMO_PACK_HEAD": str(int(bool(args.pack_head))),
        "NEMO_PACK_MIXED": str(int(bool(args.pack_mixed))),
        "NEMO_PREFILL_256": str(int(args.prefill_256)),
        "NEMO_PREFILL_1024": str(int(args.prefill_1024)),
        "NEMO_PREFIX_SLOTS": str(args.prefix_slots),
        "NEMO_DEVICE_SEEDED_COMPANIONS": str(int(args.device_seeded_companions)),
        "NEMO_DEVICE_PREFILL": str(int(args.device_prefill)),
        **({"NEMO_PREFIX_INLINE": "1"} if args.prefix_inline else {}),
        "NEMO_PREFIX_RETIRE": str(int(args.prefix_retire)),
        "NEMO_PREFIX_CONSUMED": str(int(args.prefix_consumed)),
        "NEMO_PREFIX_TAIL": str(int(args.prefix_tail)),
        "NEMO_PREFIX_PROMPT_ONLY": str(int(args.prefix_prompt_only)),
        "NEMO_PREFIX_AUDIT": str(args.audit_prefix_pages.resolve()) if args.audit_prefix_pages else "",
        "NEMO_PREFIX_GENERATED": str(int(args.prefix_generated)),
        "NEMO_STATS": str(args.stats.resolve()) if args.stats else "",
        "NEMO_DECODE_CLOCK": str(args.stats.resolve()) + ".cycles" if args.decode_clock else "",
        "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.getenv("PYTHONPATH")))),
    }
    if args.prefill_4096:
        env["NEMO_PREFILL_CHUNK"] = "8192" if args.prefill_8192 else "4096"
    tt = {
        "trace_mode": "decode_only",
        "trace_region_size": args.trace_bytes,
        "sample_on_device_mode": "all" if args.device_prefill else "decode_only",
        "seeded_sampling_policy": args.seeded_sampling_policy,
        "enable_model_warmup": True,
        # Absolute prefill offsets can resume at any token, including inside a KV page.
        "prefill_chunk_alignment": 32 if args.prefix_slots else 0,
        "fabric_config": "FABRIC_1D_RING",
        "l1_small_size": 24576,
        "worker_l1_size": worker_l1_size(args.ring_kib),
    }
    if args.interleave is not None:
        tt["decode_interleave_prefill_steps"], tt["decode_interleave_decode_steps"] = args.interleave
    # Keep the original snapshot for the tokenizer and weights. The separate
    # config exposes only the text model dimensions needed by the scheduler.
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.launchers.api_server.entry",
        "--model",
        str(view),
        "--tokenizer",
        str(view),
        "--tokenizer-mode",
        "mistral",
        "--config-format",
        "hf",
        "--served-model-name",
        "nemochonk-standin" if args.standin else NAME,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--max-model-len",
        str(args.context),
        "--max-num-seqs",
        str(args.users),
        "--max-num-batched-tokens",
        str(args.chunk),
        "--block-size",
        "32",
        "--shutdown-timeout",
        "45",
        "--enable-chunked-prefill",
        "--enable-prefix-caching" if args.prefix_slots else "--no-enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--async-scheduling",
        # Tekken V15 rejects request-level chat_template_kwargs. A native
        # renderer default preserves explicit top-level reasoning_effort.
        "--default-chat-template-kwargs",
        json.dumps({"reasoning_effort": "low", "enable_thinking": False}),
        "--reasoning-parser",
        "mistral",
        "--tool-call-parser",
        "mistral",
        "--enable-auto-tool-choice",
        "--generation-config",
        "vllm",
        "--override-generation-config",
        json.dumps({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}),
        "--additional-config",
        json.dumps({"tt": tt}),
    ]
    if args.prefix_reserve:
        argv += ["--scheduler-cls", "models.autoports.nemochonk.serving.burst_scheduler.ReserveScheduler"]
    if args.coalesce_ms:
        hint = view / ".pending"
        hint.write_bytes(bytes(1))
        env.update(
            NEMO_BURST_HINT=str(hint),
            NEMO_COALESCE_MS=str(args.coalesce_ms),
            NEMO_COLD_FINISH=str(int(bool(args.cold_finish))),
        )
        argv += [
            "--scheduler-cls",
            "models.autoports.nemochonk.serving.burst_scheduler."
            + (
                "CohortScheduler"
                if args.cohort_decode
                else "FinishScheduler"
                if args.finish_burst
                else "BurstScheduler"
            ),
            "--middleware",
            "models.autoports.nemochonk.serving.burst.PendingReplies",
        ]
    if args.log_replies:
        env["NEMO_REPLY_DIR"] = str((Path.cwd() / "replies").resolve())
        argv += [
            "--enable-log-requests",
            "--enable-log-outputs",
            "--middleware",
            "models.autoports.nemochonk.serving.replies.ReplyLog",
        ]
    if getattr(args, "teacher_replay", False):
        argv += ["--logits-processors", "models.autoports.nemochonk.serving.teacher_processor:Forced"]
    return env, argv


def worker_environment(environment):
    os.environ.pop("NEMO_PREFILL_CHUNK", None)
    os.environ.pop("NEMO_TP_HISTORY", None)
    os.environ.pop("NEMO_TP_PACKETS", None)
    os.environ.pop("NEMO_BATCH_ATTENTION_DEPTH", None)
    os.environ.pop("NEMO_BATCH_SHARED_DEPTH", None)
    os.environ.pop("NEMO_PREFIX_INLINE", None)
    os.environ.pop("NEMO_SPLIT_EXPANSION", None)
    os.environ.pop("NEMO_STAGE_INPUT", None)
    os.environ.update(environment)
    # The CLI defaults to spawn, but a fork inherits the launcher's
    # imports. Refresh the CPU-only constants before vLLM imports MoE.
    if dispatch.W1_MODE != os.environ["NEMO_BFP8_W1"]:
        importlib.reload(dispatch)


def serve(opt):
    with tempfile.TemporaryDirectory(prefix="nemochonk-") as directory:
        environment, arguments = command(opt, directory)
        print(shlex.join(["env", *(f"{key}={value}" for key, value in environment.items()), *arguments]), flush=True)
        if not opt.dry_run:
            worker_environment(environment)
            sys.argv = arguments[2:]
            from vllm.entrypoints.launchers.api_server.entry import main

            from .chat import install

            install(parser_cache=not opt.no_parser_cache)
            if opt.log_token_ids or opt.log_replies:
                from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

                from .trajectory import install_token_log

                install_token_log(
                    OpenAIServingChat,
                    Path("token-ids.jsonl") if opt.log_token_ids else None,
                    timings=Path("request-metrics.jsonl") if opt.log_replies else None,
                )
            main()


if __name__ == "__main__":
    serve(options())
