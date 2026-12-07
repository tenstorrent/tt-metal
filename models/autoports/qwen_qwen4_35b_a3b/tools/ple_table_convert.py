# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""One-time converter of the layer-1 PLE n-gram table (128 safetensors shards, 160M rows x 128 bf16, ~41 GB) into
per-chip device-ready shards on local disk (doc/MK_DESIGN.md "PLE stage").

Sharding: by head. The table is the concatenation of 16 per-head tables (head h = rows [offs[h], offs[h] + sizes[h]),
sizes ~1e7 primes); chip c owns heads 4c .. 4c + 3 (chips 0, 1: bigram heads, 2, 3: trigram heads). Head slot j of
chip c (head 4c + j) is one row-major [RMAX, 128] bf16 DRAM tensor per chip (page = one 256-byte row, interleaved
over the 8 banks), RMAX = the largest head size (rows past a head's size are zero, never addressed).
Output: <out>/slot{j}.bin = .npy bf16 bits [4 chips, RMAX, 128] (chip-major: the mesh upload shards dim 0) + meta.json.
Runs in the reference env (numpy only, no device):
  /home/ubuntu/bringup/ref_env/bin/python -m models.autoports.qwen_qwen4_35b_a3b.tools.ple_table_convert
"""

import argparse
import json
import os
import time

import numpy as np

from models.autoports.qwen_qwen4_35b_a3b.reference.common import cache_dir  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint, NgramTable

OUT = cache_dir("ple_cache", "/home/ubuntu/bringup/ple_cache")
DIM, CHIPS, HPC = 128, 4, 4


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=OUT)
    args = p.parse_args()
    convert(args.out)


def table_meta(ck=None):
    """(sizes, offsets, rmax) of the 16 n-gram heads, from the checkpoint."""
    ck = ck or Checkpoint()
    pre = "layers.1.ple.ple_embedding."
    sizes = ck.text(pre + "ngram_heads_vocab_sizes", None).tolist()
    offs = ck.text(pre + "ngram_heads_offsets", None).tolist()
    return sizes, offs, max(sizes)


def fill_slot(out, j, tab, sizes, offs, log=None, t0=None):
    """Copies head slot j (chip c = head HPC c + j) from the checkpoint's n-gram table into out [CHIPS, rmax, DIM]
    uint16 (bf16 bits; a memmap or a host array); rows past a head's size are zeroed."""
    rps, rmax = tab.rows_per_shard, out.shape[1]
    for c in range(CHIPS):
        h = HPC * c + j
        r0, n = offs[h], sizes[h]
        done = 0
        while done < n:  # copy shard by shard
            g = r0 + done
            s, r = g // rps, g % rps
            k = min(n - done, rps - r)
            out[c, done : done + k] = tab.maps[s][r : r + k]
            done += k
        if n < rmax:
            out[c, n:] = 0
        if log:
            log(f"slot {j} chip {c}: head {h} rows {n} ({time.time() - (t0 or 0):.0f}s)")
    return out


def convert(out_dir=OUT):
    """Writes the per-chip PLE table shards to out_dir (meta.json last: its presence marks a complete table)."""
    args = argparse.Namespace(out=out_dir)
    os.makedirs(args.out, exist_ok=True)
    ck = Checkpoint()
    tab = NgramTable(ck)
    sizes, offs, rmax = table_meta(ck)
    t0 = time.time()
    for j in range(HPC):
        path = os.path.join(args.out, f"slot{j}.bin")
        out = np.lib.format.open_memmap(path + ".npy", mode="w+", dtype=np.uint16, shape=(CHIPS, rmax, DIM))
        fill_slot(out, j, tab, sizes, offs, log=lambda m: print(m, flush=True), t0=t0)
        out.flush()
        del out
        os.replace(path + ".npy", path)
    meta = dict(rmax=rmax, dim=DIM, sizes=sizes, offsets=offs, chips=CHIPS, heads_per_chip=HPC, dtype="bf16",
                layout="slot{j}.bin: .npy uint16 [chips, rmax, dim] (np.load mmap_mode=r)",
                seconds=time.time() - t0)  # fmt: skip
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s: {CHIPS * HPC} heads, {CHIPS * rmax * DIM * 2 * HPC / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
