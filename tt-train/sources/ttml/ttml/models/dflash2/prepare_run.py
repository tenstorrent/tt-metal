"""Turn data generation's records into the run layout ``train.py`` reads.

    python -m ttml.models.dflash2.prepare_run --data <generation run dir> --run <training run dir> \
        [--train 5120 --heldout 256 --heldout-from-train --max-total 8192 --min-loss-tokens 32]

Reads ``<data>/{train,heldout}/generations/<line>.json`` (``prompt_ids``, ``response_ids``, ``loss_start``,
``finish_reason``), keeps sequences with ``len(prompt) + len(response) <= max_total`` and at least ``min_loss_tokens``
response tokens (TorchSpec's ``min_loss_tokens``; the loss mask is the assistant's turn, ``[loss_start, length)``:
TorchSpec's ``last_turn_loss_only`` for single-turn prompts), takes the first ``--train`` / ``--heldout`` by line
number, and writes ``<run>/index.jsonl`` and ``<run>/generations/<seq_id>.npy`` (int64 token ids). Train sequence ids
are their line numbers; held-out ids are ``HELDOUT_BASE + line``. Writes ``<run>/data.json`` with the counts and what
was dropped.

``--heldout-from-train`` is for data with no held-out split: the held-out sequences are then the last ``--heldout``
kept train lines, and training takes its ``--train`` from the lines before them, so the two never share a line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HELDOUT_BASE = 1_000_000


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--train", type=int, default=5120)
    p.add_argument("--heldout", type=int, default=256)
    p.add_argument("--max-total", type=int, default=8192)
    p.add_argument("--min-loss-tokens", type=int, default=32)
    p.add_argument(
        "--heldout-from-train",
        action="store_true",
        help="take the held-out sequences from the end of the train split (data with no held-out split)",
    )
    a = p.parse_args(argv)
    (a.run / "generations").mkdir(parents=True, exist_ok=True)
    report = {}
    rows = []

    def scan(split, want, reverse=False):
        """The first ``want`` usable records of ``split`` by line (the last ones with ``reverse``), the file count
        and what was dropped."""
        files = sorted((a.data / split / "generations").glob("*.json"), key=lambda f: int(f.stem), reverse=reverse)
        kept, dropped = [], {"too_long": 0, "few_loss_tokens": 0}
        for f in files:
            if len(kept) == want:
                break
            r = json.load(open(f))
            tok = np.asarray(r["prompt_ids"] + r["response_ids"], dtype=np.int64)
            start = int(r["loss_start"])
            if len(tok) > a.max_total:
                dropped["too_long"] += 1
                continue
            if len(tok) - start < a.min_loss_tokens:
                dropped["few_loss_tokens"] += 1
                continue
            kept.append((int(r["line"]), tok, start, r.get("finish_reason")))
        return kept, len(files), dropped

    if a.heldout_from_train:
        held, n_files, held_dropped = scan("train", a.heldout, reverse=True)
        first_held = min((line for line, *_ in held), default=None)
        train, _, train_dropped = scan("train", a.train)
        train = [k for k in train if first_held is None or k[0] < first_held]
        splits = [
            ("train", a.train, 0, train, n_files, train_dropped),
            ("heldout", a.heldout, HELDOUT_BASE, held[::-1], n_files, held_dropped),
        ]
    else:
        splits = [
            (split, want, base, *scan(split, want))
            for split, want, base in (("train", a.train, 0), ("heldout", a.heldout, HELDOUT_BASE))
        ]
    for split, want, base, kept, n_files, dropped in splits:
        for line, tok, start, fin in kept:
            sid = base + line
            np.save(a.run / "generations" / f"{sid}.npy", tok)
            rows.append(
                {
                    "seq_id": sid,
                    "split": split,
                    "length": int(len(tok)),
                    "loss_start": start,
                    "loss_end": int(len(tok)),
                    "finish_reason": fin,
                }
            )
        lens = [len(t) for _, t, _, _ in kept]
        report[split] = {
            "available": n_files,
            "kept": len(kept),
            "wanted": want,
            "dropped": dropped,
            "mean_length": float(np.mean(lens)) if lens else 0.0,
            "max_length": max(lens, default=0),
            "loss_tokens": int(sum(len(t) - s for _, t, s, _ in kept)),
        }
    with open(a.run / "index.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(report, open(a.run / "data.json", "w"), indent=1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
