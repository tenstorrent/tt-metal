# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate prefill cost of 48 serialized visits on 2048-row prompt chunks."""

import argparse
from functools import lru_cache

from .work import costs

ROWS = 2048
LONG = 1048576
# Six visits per bank, of which one is global. Entries are expanded,
# compact (window for the global visit) and late unpaired, respectively.
BANKS = {"mixed12": (2, 4, 2), "mixed18": (3, 2, 3)}

# First two columns are mean stage milliseconds for 2048-row chunks
# of the integrated 32768-row mixed12 replay (sliding and global).
# The third is the corresponding isolated global last 512 on physical KV.
# Use a single cost for sliding and a linear function of the *center*
# query position for global. Four tail waves represent one full chunk.
WORD8 = (
    (3.589018, 24.354020, 337.911976),
    (4.922224, 25.058444, 350.358636),
)
RESIDENT = (3.456548, 11.141450, 105.4171615)


def global_ms(start, timing):
    _, mean_32k, tail = timing
    first_mid = 32768 / 2
    tail_mid = LONG - 512 / 2
    return mean_32k + (start + ROWS / 2 - first_mid) * (4 * tail - mean_32k) / (tail_mid - first_mid)


@lru_cache(maxsize=None)
def chunk_work(start, kind, full, share):
    return costs(
        start,
        ROWS,
        full,
        grouped=kind == 2,
        paired=kind != 2,
        float_attn=kind != 2,
        byte_kv=kind == 1,
        low_wo=True,
        float_ring=True,
        dynamic=True,
        window=kind == 1 and (full or share),
        share=share and kind != 2,
        once=share,
    )


def estimate(length, schedule, base_ms, timing, *, share=False):
    """Compute decimal TB read per chip, floors and extrapolations, all in seconds."""
    if not ROWS <= length <= LONG or length % ROWS:
        raise ValueError(length)
    read = dram = math = floor = attention = 0.0
    for start in range(0, length, ROWS):
        chunk_ms = base_ms
        for kind, count in enumerate(BANKS[schedule]):
            for full, visits in ((True, count), (False, count * 5)):
                work = chunk_work(start, kind, full, share)
                read += visits * work["kv_read_bytes"] / 1e12
                traffic = visits * work["dram_us"] / 1e6
                compute = visits * work["tiled_fpu_cycles_96"] / 1.35e9
                dram += traffic
                math += compute
                floor += max(traffic, compute)
                elapsed = visits * (global_ms(start, timing[kind]) if full else timing[kind][0])
                attention += elapsed / 1000
                chunk_ms += elapsed
    prompt = attention + length // ROWS * base_ms / 1000
    return read, dram, math, floor, attention, prompt, chunk_ms / 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ms", type=float, default=1299.037986, help="Time per chunk outside attention")
    parser.add_argument(
        "--share", action="store_true", help="Only traffic and bounds with shared paired readers and sliding expansion"
    )
    args = parser.parse_args()
    timing = (*WORD8, RESIDENT)
    titles = ["Schedule", "Tokens", "KV TB", "DRAM s", "FPU s", "Floor s"]
    if not args.share:
        titles.extend(("Attention s", "Prompt s", "Last 2K s"))
    print("| " + " | ".join(titles) + " |")
    print("|---|" + "---:|" * (len(titles) - 1))
    for schedule in BANKS:
        for length in (4096, 32768, 131072, 262144, 524288, LONG):
            numbers = estimate(length, schedule, args.base_ms, timing, share=args.share)[: len(titles) - 2]
            print(f"| {schedule} | {length} | " + " | ".join(f"{x:.3f}" for x in numbers) + " |")


if __name__ == "__main__":
    main()
