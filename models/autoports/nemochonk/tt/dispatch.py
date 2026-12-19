# SPDX-License-Identifier: Apache-2.0
"""QB2 Tensix kernel configuration ring and worker L1 budget, shared with vLLM."""

import argparse
import os

from .cache_size import CacheSize, default_tokens
from .page_order import page_option

# Blackhole get_max_worker_l1_unreserved_size(), before the config ring.
# Keep this available to the launch process without hardware discovery.
UNRESERVED = 1_530_976
DEFAULT_RING_KIB = 149
# B1 index lookahead. Values give the number of output tiles to fetch
# before releasing the index workers and the late packet cap in bytes.
INDEX_OVERLAP = {"late16": (0, 16384), "early0": (0, 4096), "early32": (32, 4096), "early64": (64, 4096)}
HEAD_PRECISION = "bfp8"
# 1 selects the single-row kernel only. 2 also reads native columns
# in the batched decoder. Both use the same rounded BF16 prompt copy.
W1_MODE = os.environ.get("NEMO_BFP8_W1", "0")
if W1_MODE not in ("0", "1", "2"):
    raise ValueError("NEMO_BFP8_W1 must be 0, 1, or 2")
BFP8_W1 = W1_MODE != "0"
BATCH_BFP8_W1 = W1_MODE == "2"
# Highest isolated shared W1 residual errors on fixed short inputs.
SENSITIVE_W1 = frozenset((45, 32, 36, 41))
# reference.protection on the contiguous 4096-row projection trace.
# Cover at least 80% of the sum of squared relative residual errors.
CONTEXT_W1 = frozenset((23, 25, 27, 30, 32, 34, 36, 41, 43, 45, 59, 61, 64, 66))
DEFAULT_TRACE_BYTES = 64_000_000
INTERMEDIATE_TRACE_BYTES = 16_000_000
PACKED_TRACE_BYTES = 96_000_000
WIDE_TRACE_BYTES = 160_000_000
TRACE_BYTES_4096 = {0: 96_000_000, 4: 128_000_000, 8: 160_000_000, 16: 192_000_000}


def prompt_gdp_mode(mode, rows, rolling):
    if rolling and rows == 4096:
        if mode != 5658840892669947:
            raise ValueError("Rotating output helpers require ordered GDP input and direct groups")
        return mode | (1 << 36) | (1 << 62)
    return mode


def protected_w1(extended):
    return CONTEXT_W1 if extended else SENSITIVE_W1


def prompt_buckets(*, prefill_256=False, prefill_1024=False, prefill_4096=False, prefill_8192=False):
    sizes = [128, 512, 2048]
    if prefill_256:
        sizes.insert(1, 256)
    if prefill_1024:
        sizes.insert(-1, 1024)
    if prefill_4096 or prefill_8192:
        sizes.append(4096)
    if prefill_8192:
        sizes.append(8192)
    return tuple(sizes)


def shared_environment(args):
    if args.protect_shared and not args.shared_w1:
        raise ValueError("--protect-shared requires --shared-w1 1 or 2")
    trace = getattr(args, "protect_4k", False)
    sort_shared = getattr(args, "sort_shared", False)
    if trace and not (args.protect_shared and not sort_shared):
        raise ValueError("--protect-4k needs --protect-shared and original channel order")
    if sort_shared and not args.shared_w1:
        raise ValueError("--sort-shared requires --shared-w1 1 or 2")
    return dict(
        NEMO_BFP8_W1=str(args.shared_w1),
        NEMO_PROTECT_SHARED=str(int(args.protect_shared)),
        NEMO_SORT_SHARED=str(int(sort_shared)),
        NEMO_PROTECT_4K=str(int(bool(trace))),
    )


def service_options(parser):
    page_option(parser)
    parser.add_argument(
        "--shared-w1",
        type=int,
        choices=(0, 1, 2),
        default=int(W1_MODE),
        help="Shared expert W1. Use 0 for BF16, 1 for native BFP8_B at B1, 2 for native BFP8_B at all decode sizes. Both BFP8 modes round prompt weights.",
    )
    parser.add_argument(
        "--sort-shared",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Order native shared W1 channels by norm within each TP rank, including matching W2 columns.",
    )
    parser.add_argument(
        "--protect-4k",
        action=argparse.BooleanOptionalAction,
        help="Extend BF16 W1 coverage to the sensitive projections measured on the 4096-row trace",
    )
    parser.add_argument(
        "--protect-shared",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Preserve the four most sensitive shared expert W1 matrices in BF16.",
    )
    parser.add_argument(
        "--prefill-256",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add an experimental trace for 129–256 prompt rows and reserve 16 MB more trace space.",
    )
    parser.add_argument(
        "--prefill-1024",
        action="store_true",
        help="Add an experimental intermediate trace for 513–1024 prompt rows and 16 MB of trace space.",
    )
    parser.add_argument(
        "--prefill-4096",
        action=argparse.BooleanOptionalAction,
        help="Force or disable the 4096-row prefill trace. Set --chunk separately for admission.",
    )
    parser.add_argument(
        "--prefill-8192",
        action="store_true",
        help="Add a full 8192-row trace with local expert plans on the standard BF16 cache.",
    )
    parser.add_argument("--trace-bytes", type=int, help="Per-chip trace reserve, selected automatically by default")
    parser.add_argument(
        "--pack-prefill",
        type=int,
        choices=(0, 4, 8, 16),
        help="Short cold prompt packing. 0 disables, 8 is experimental, 16 includes a four-lane fallback",
    )


def resolve_service(args):
    if args.kv_tokens is None:
        args.kv_tokens = default_tokens(args.users, args.context)
    normal = not (args.standin or args.prefix_slots or args.device_penalties)
    bf16 = not CacheSize(args.kv_tokens, args.users).compact

    extra = INTERMEDIATE_TRACE_BYTES * (bool(args.prefill_256) + bool(args.prefill_1024))

    def fits(size):
        return args.trace_bytes is None or args.trace_bytes >= size + extra

    # Keep the existing four-lane fallback within explicit small budgets.
    # Smaller scheduler slices do not need the larger physical trace.
    standard = normal and bf16 and 4096 <= args.context <= 131072
    if args.prefill_8192:
        if not (standard and args.context >= 32768 and args.dual and args.local_plans):
            raise ValueError(
                "--prefill-8192 needs --dual --local-plans, standard BF16 cache, no snapshots and 32K to 128K context"
            )
        if args.prefill_4096 is False or args.chunk not in (None, 8192):
            raise ValueError("--prefill-8192 requires the 4096 trace and --chunk 8192")
        # Another eight DSA layers each run sixteen sets of window
        # programs. Keep 48 MB beyond the existing four-bucket reserve.
        extra += 48_000_000
        args.chunk = 8192
        args.prefill_4096 = True
    if args.prefill_4096 is None:
        width = args.pack_prefill if args.pack_prefill is not None else (4 if args.users >= 4 else 0)
        args.prefill_4096 = standard and (args.chunk is None or args.chunk >= 4096) and fits(TRACE_BYTES_4096[width])
    if args.chunk is None:
        args.chunk = 4096 if args.prefill_4096 else 2048
    reserves = (
        TRACE_BYTES_4096
        if args.prefill_4096
        else {0: DEFAULT_TRACE_BYTES, 4: PACKED_TRACE_BYTES, 8: 128_000_000, 16: WIDE_TRACE_BYTES}
    )
    # A caller reserving the smaller historical arena can retain that
    # memory budget without also needing to disable packing explicitly.
    if args.pack_prefill is None:
        eligible = args.users >= 4 and not args.prefix_slots and not args.standin
        if normal and bf16 and args.users == 16 and args.chunk >= 14 * 128 and fits(reserves[16]):
            args.pack_prefill = 16
        else:
            args.pack_prefill = 4 if eligible and fits(reserves[4]) else 0
    reserve = reserves[args.pack_prefill] + extra
    if args.trace_bytes is None:
        args.trace_bytes = reserve
    elif (args.prefill_4096 or extra) and args.trace_bytes < reserve:
        profile = " ".join(f"--prefill-{n}" for n in (256, 1024, 4096, 8192) if getattr(args, f"prefill_{n}"))
        raise ValueError(f"{profile} with --pack-prefill {args.pack_prefill} needs --trace-bytes >= {reserve}")


def ring_option(parser):
    parser.add_argument(
        "--ring-kib", type=int, default=DEFAULT_RING_KIB, help="Blackhole kernel config reservation in KiB"
    )


def worker_l1_size(ring_kib):
    size = UNRESERVED - 1024 * ring_kib
    if ring_kib < 69 or size <= 0:
        raise ValueError("Ring must cover the 69 KiB Blackhole reservation and leave worker L1")
    return size


def configure_sampler(sampler):
    """Configure this runtime's sampler before either prefill or decode is traced."""
    region = int(os.getenv("NEMO_SAMPLE_REGION", "0"))
    if region not in (0, 64, 128):
        raise ValueError(f"Unsupported sample region {region}")
    sampler.region = region or 128
    sampler.score_first = sampler.rotate = bool(region)
