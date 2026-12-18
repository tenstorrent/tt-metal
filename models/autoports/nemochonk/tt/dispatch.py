# SPDX-License-Identifier: Apache-2.0
"""QB2 Tensix kernel configuration ring and worker L1 budget, shared with vLLM."""

# Blackhole get_max_worker_l1_unreserved_size(), before the config ring.
# Keep this available to the launch process without hardware discovery.
UNRESERVED = 1_530_976
DEFAULT_RING_KIB = 149
HEAD_PRECISION = "bfp8"
DEFAULT_TRACE_BYTES = 64_000_000
PACKED_TRACE_BYTES = 96_000_000
WIDE_TRACE_BYTES = 160_000_000


def service_options(parser):
    parser.add_argument(
        "--prefill-4096",
        action="store_true",
        help="Warm a 4096-row physical prefill trace. Set --chunk separately for admission.",
    )
    parser.add_argument("--trace-bytes", type=int, help="Per-chip trace reserve, selected automatically by default")
    parser.add_argument(
        "--pack-prefill",
        type=int,
        choices=(0, 4, 16),
        help="Short cold prompt packing. 16 adds an experimental large trace, 0 disables",
    )


def resolve_service(args):
    # A caller reserving the smaller historical arena can retain that
    # memory budget without also needing to disable packing explicitly.
    if args.pack_prefill is None:
        room = args.trace_bytes is None or args.trace_bytes >= PACKED_TRACE_BYTES
        eligible = args.users >= 4 and not args.prefix_slots and not args.standin
        args.pack_prefill = 4 if eligible and room else 0
    if args.trace_bytes is None:
        args.trace_bytes = {0: DEFAULT_TRACE_BYTES, 4: PACKED_TRACE_BYTES, 16: WIDE_TRACE_BYTES}[args.pack_prefill]


def ring_option(parser):
    parser.add_argument(
        "--ring-kib", type=int, default=DEFAULT_RING_KIB, help="Blackhole kernel config reservation in KiB"
    )


def worker_l1_size(ring_kib):
    size = UNRESERVED - 1024 * ring_kib
    if ring_kib < 69 or size <= 0:
        raise ValueError("Ring must cover the 69 KiB Blackhole reservation and leave worker L1")
    return size
