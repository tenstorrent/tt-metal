# SPDX-License-Identifier: Apache-2.0
"""QB2 Tensix kernel configuration ring and worker L1 budget, shared with vLLM."""

# Blackhole get_max_worker_l1_unreserved_size(), before the config ring.
# Keep this available to the launch process without hardware discovery.
UNRESERVED = 1_530_976
DEFAULT_RING_KIB = 133
DEFAULT_TRACE_BYTES = 64_000_000


def ring_option(parser):
    parser.add_argument(
        "--ring-kib", type=int, default=DEFAULT_RING_KIB, help="Blackhole kernel config reservation in KiB"
    )


def worker_l1_size(ring_kib):
    size = UNRESERVED - 1024 * ring_kib
    if ring_kib < 69 or size <= 0:
        raise ValueError("Ring must cover the 69 KiB Blackhole reservation and leave worker L1")
    return size
