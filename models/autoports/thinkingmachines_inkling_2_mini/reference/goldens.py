# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Generate teacher-forced fp32 CPU logits and optional per-visit inputs / outputs."""

import argparse
import json
import resource
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .corpus import chat, score_mask
from .model import Reference
from .weights import Checkpoint


def run(snapshot, dest, ids, positions, layers, chunk=None):
    start = time.monotonic()
    reference = Reference(Checkpoint(snapshot))
    dest.mkdir(parents=True, exist_ok=False)

    def save_layer(visit, index, p, data):
        torch.save(dict(visit=visit, layer=index, pass_index=p, **data), dest / f"layer_{visit:02d}.pt")

    def progress(visit, index, p):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(
            f"{visit=:02d} {index=:02d} {p=} elapsed={time.monotonic()-start:.2f}s peak={rss/2**20:.2f} GiB", flush=True
        )

    def chunk_progress(index, rows, length):
        if rows % 65536 == 0 and rows < length:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            print(
                f"{index=:02d} rows={rows}/{length} elapsed={time.monotonic()-start:.2f}s peak={rss/2**20:.2f} GiB",
                flush=True,
            )

    torch.save(ids, dest / "ids.pt")
    torch.save(positions, dest / "positions.pt")
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    mask = torch.tensor(score_mask(ids.tolist(), tokenizer))[positions]
    torch.save(mask, dest / "mask.pt")
    hidden, logits = reference.forward(
        ids,
        positions,
        save_layer=save_layer if layers else None,
        progress=progress,
        chunk=chunk,
        chunk_progress=chunk_progress,
    )
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite CPU logits")
    torch.save(hidden, dest / "hidden.pt")
    torch.save(logits, dest / "logits.pt")
    valid = (positions + 1 < len(ids)) & mask
    next_ids = ids[positions[valid] + 1]
    nll = torch.nn.functional.cross_entropy(logits[valid], next_ids).item() if valid.any() else None
    info = dict(
        snapshot=snapshot.name,
        sequence_length=len(ids),
        num_logits=len(positions),
        scored=mask.sum().item(),
        visits=list(reference.visits()),
        saved_layers=layers,
        chunk=chunk,
        threads=torch.get_num_threads(),
        mean_nll=nll,
        elapsed_s=time.monotonic() - start,
        peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )
    (dest / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print({k: v for k, v in info.items() if k != "visits"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("dest", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--chat", action="store_true")
    group.add_argument("--ids", type=Path, help="JSON array of unpadded input token IDs")
    parser.add_argument("--layers", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--chunk", type=int, help="Rows per CPU layer chunk, a multiple of 256")
    parser.add_argument("--start", type=int, help="First logit position, default prefill - 1 or 0")
    parser.add_argument("--prefill", type=int, default=0, help="Length of prior context to insert with --chat")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.prefill and not args.chat:
        parser.error("--prefill requires --chat")
    if args.start is None:
        args.start = max(0, args.prefill - 1)
    if args.chat:
        ids = chat(args.snapshot, args.prefill)
    elif args.ids:
        ids = json.loads(args.ids.read_text())
    else:
        tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
        text = "We know that two plus three equals five. The sum of the first four positive integers is 1 + 2 + 3 + 4 = 10."
        ids = tokenizer.encode(text, add_special_tokens=False).ids[:32]
    ids = torch.tensor(ids, dtype=torch.long)
    if ids.ndim != 1 or not 0 <= args.start < len(ids):
        parser.error("Expected a nonempty 1-D sequence with start inside it")
    run(args.snapshot, args.dest, ids, torch.arange(args.start, len(ids)), args.layers, args.chunk)


if __name__ == "__main__":
    main()
