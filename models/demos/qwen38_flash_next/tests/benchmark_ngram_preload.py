# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host time of the slot decode's n-gram lookup per decode step, before and after the page-cache preload
(QWEN38_NGRAM_PRELOAD, weight_mapping.NgramPreload). Host only: no device is opened.

One step is the slot decode's batched lookup (Qwen38FlashNextDecoderLayer.decode_ngram_values): one forward_host of
every user of the mesh (--users, 32 on the Galaxy), each user's context carried to the next step. Phases, in order:

  before_preload   fresh random tokens; rows come from wherever they are (with --drop-cache: from the disk)
  preload          NgramTable.preload, waited for: seconds, bytes read, page-cache residency before / after
  after_preload    fresh random tokens again (other rows than before_preload)
  repeat           the before_preload tokens again

--drop-cache first asks the kernel to drop the table's pages from the page cache (posix_fadvise DONTNEED, no root
needed), so before_preload is a cold start. It drops only pages no other process maps or uses, and it also makes any
other process on the host read them again: run it only when nothing else uses the checkpoint. Reading the table
(~95 GiB) takes the disk's sequential read time; residency needs the host to have that much memory free for the
page cache.

  python -m models.demos.qwen38_flash_next.tests.benchmark_ngram_preload --ckpt "$HF_MODEL" --drop-cache \
      --output ngram_preload.json
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding

GALAXY_USERS = 32  # one user per chip of the (8, 4) mesh
DEFAULT_STEPS = 100
P90 = 0.9


def summarize(ms):
    """{median_ms, p90_ms, max_ms, steps} of per-step times in ms."""
    ordered = sorted(ms)
    return {
        "median_ms": statistics.median(ordered),
        "p90_ms": ordered[min(len(ordered) - 1, int(len(ordered) * P90))],
        "max_ms": ordered[-1],
        "steps": len(ordered),
    }


def lookup_steps(ngram, tokens):
    """Time one batched lookup per step. tokens: [steps, users] -> ms per step. Every user's n-gram context starts at
    EOS (a new user) and advances by its token each step, as in decode."""
    cfg = ngram.cfg
    users = tokens.shape[1]
    context = torch.full((users, cfg.ngram_size - 1), cfg.eos_token_id, dtype=torch.long)
    ms = []
    for step in tokens:
        t0 = time.perf_counter()
        _, context = ngram.forward_host(step[:, None], previous_context=context)
        ms.append((time.perf_counter() - t0) * 1e3)
    return ms


def drop_page_cache(ranges):
    """posix_fadvise(DONTNEED) on every (path, offset, bytes) range: the kernel drops the clean pages of the range that
    no process maps."""
    for path, offset, nbytes in ranges:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def measure(ngram, steps=DEFAULT_STEPS, users=GALAXY_USERS, drop_cache=False, seed=0):
    """The phases of the module docstring on a Qwen38NGramEmbedding over a memory-mapped NgramTable -> dict."""
    table = ngram.table
    g = torch.Generator().manual_seed(seed)
    before_tokens = torch.randint(0, ngram.cfg.vocab_size, (steps, users), generator=g)
    after_tokens = torch.randint(0, ngram.cfg.vocab_size, (steps, users), generator=g)
    if drop_cache:
        drop_page_cache(table.byte_ranges())
    result = {"users": users, "drop_cache": drop_cache, "resident_before": table.resident_fraction()}
    result["before_preload"] = summarize(lookup_steps(ngram, before_tokens))
    resident_after_lookups = table.resident_fraction()
    preload = ngram.preload()
    preload.wait()
    result["preload"] = {
        "state": preload.state(),
        "seconds": preload.seconds,
        "bytes_read": preload.bytes_read,
        "total_bytes": preload.total_bytes,
        "resident_before": resident_after_lookups,
        "resident_after": table.resident_fraction(),
    }
    result["after_preload"] = summarize(lookup_steps(ngram, after_tokens))
    result["repeat"] = summarize(lookup_steps(ngram, before_tokens))
    return result


def checkpoint_ngram(ckpt):
    """The PLE n-gram embedding of the first PLE layer of a Flash-Next checkpoint directory (memory-mapped table)."""
    from models.demos.qwen38_flash_next.tt.weight_mapping import Qwen4ExpCheckpoint

    config = json.loads((Path(ckpt) / "config.json").read_text())
    text = SimpleNamespace(**config.get("text_config", config))
    if getattr(text, "seed", None) is None:
        text.seed = 0  # the hash seed only changes which rows a token reads, not how many
    return Qwen38NGramEmbedding(None, NGramConfig.from_args(text), Qwen4ExpCheckpoint(ckpt))


def _print(result):
    gib = 1 << 30
    p = result["preload"]
    print(f"page cache before: {result['resident_before']}, drop_cache={result['drop_cache']}, users {result['users']}")
    print(
        f"preload: {p['state']}, {p['bytes_read'] / gib:.1f} of {p['total_bytes'] / gib:.1f} GiB in "
        f"{p['seconds']:.1f} s, resident {p['resident_before']} -> {p['resident_after']}"
    )
    for phase in ("before_preload", "after_preload", "repeat"):
        s = result[phase]
        print(
            f"{phase:15s} median {s['median_ms']:8.2f} ms  p90 {s['p90_ms']:8.2f} ms  max {s['max_ms']:8.2f} ms "
            f"({s['steps']} steps)"
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", default=os.environ.get("HF_MODEL"), help="checkpoint directory (default: $HF_MODEL)")
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="decode steps per phase")
    p.add_argument("--users", type=int, default=GALAXY_USERS, help="users per step")
    p.add_argument("--drop-cache", action="store_true", help="drop the table's pages first (cold start; see above)")
    p.add_argument("--output", type=Path, help="write the result as JSON")
    a = p.parse_args(argv)
    if not a.ckpt or not Path(a.ckpt).is_dir():
        p.error(f"--ckpt {a.ckpt!r}: not a checkpoint directory")
    result = measure(checkpoint_ngram(a.ckpt), steps=a.steps, users=a.users, drop_cache=a.drop_cache)
    _print(result)
    if a.output:
        a.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
