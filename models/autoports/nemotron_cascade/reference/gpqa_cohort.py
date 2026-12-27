# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-force a fixed GPQA diagnostic cohort, reusing one loaded model."""

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import torch

from .compare import compare
from .gpqa_diagnostic import scores
from .gpqa_stream import capture, session, trace

REVISION = "a92c409a7b69b5978cbe5c0cd0323d93df52fa80"
STREAMS = "d641a335833253f741701c290d76d525e6ae469e844f632051fbbf1d8eb157a2"
LOOP = 26
ONSET = 34352
PERIOD = 46
LETTERS = [1349, 1398, 1359, 1407]  # A through D, space-prefixed


def cohort(folder):
    run = json.loads((folder / "run.json").read_text())
    if run["git"] != REVISION or run["server_git"] != REVISION or run["suite"] != "gpqa198":
        raise ValueError("Expected pinned 198-task capture")
    with (folder / "replies.jsonl").open() as f:
        lengths = [(len(r["token_ids"]), int(r["task"])) for r in map(json.loads, f) if r["task"] != "probe"]
    if sorted(i for n, i in lengths) != list(range(198)):
        raise ValueError("Incomplete cohort population")
    rows = []
    for length, task in lengths:
        item = json.loads((folder / str(task) / "outcome.json").read_text())
        rows.append((length, task, item["domain"], item["pass"]))
    wrong = sorted(row for row in rows if not row[3])
    # Exclude the shortest miss, cap, strict format miss and two
    # script flags from the random sample of ordinary errors.
    ordinary = [row for row in wrong if row[1] not in (120, LOOP, 173, 8, 66)]
    if len(wrong) != 42 or len(ordinary) != 37:
        raise ValueError("Changed failure set")

    def pick(part):
        return min(part, key=lambda row: hashlib.sha256(f"{REVISION[:11]}:{row[1]}".encode()).digest())

    half = len(ordinary) // 2
    tasks = []
    for n, task, domain, _ in (wrong[0], pick(ordinary[:half]), pick(ordinary[half:])):
        _, control = min((abs(m - n), i) for m, i, d, passed in rows if d == domain and passed)
        tasks.extend([task, control])
    tasks.append(LOOP)
    expected = [120, 25, 38, 47, 162, 168, LOOP]
    if tasks != expected:
        raise ValueError("Changed cohort")
    digest = hashlib.sha256()
    cases = {}
    for task in tasks:
        ids, prompt, positions = capture(folder, task, ONSET - 32 if task == LOOP else None)
        digest.update(struct.pack("<3q", task, prompt, len(ids) - prompt))
        digest.update(ids.numpy().astype("<i8", copy=False).tobytes())
        target = ids[positions + 1]
        if task == LOOP:
            gen = ids[prompt:]
            if not torch.equal(gen[ONSET:-PERIOD], gen[ONSET + PERIOD :]) or gen[ONSET - 1] == gen[ONSET + PERIOD - 1]:
                raise ValueError("Changed repetition boundary")
        elif target[-4:].tolist() != [31106, 1058, int(target[-2]), 11] or int(target[-2]) not in LETTERS:
            raise ValueError("Expected answer letter and stop at the recorded positions")
        cases[task] = ids, prompt, positions
    if digest.hexdigest() != STREAMS:
        raise ValueError("Changed input or output ID sequence")
    return cases


def verify_source(folder):
    # The original archived model accompanies job.py output. Compare
    # runtime code byte-for-byte, ignoring documentation and bytecode.
    pinned = folder.parent / "models/autoports/nemotron_cascade/tt"
    local = Path(__file__).resolve().parents[1] / "tt"

    def files(root):
        return {
            f.relative_to(root): f.read_bytes()
            for f in root.rglob("*")
            if f.suffix in (".py", ".hpp", ".cpp", ".h", ".cc")
        }

    source = files(pinned)
    if not source or files(local) != source:
        raise ValueError("Runtime files differ from the archived server")
    for key, default in (("CASCADE_BFP8_HEAD", "mixed"), ("CASCADE_EXPERT_PRECISION", "tail")):
        if os.getenv(key, default) != default:
            raise ValueError(f"Expected the pinned default for {key}")
    print(json.dumps(dict(source=REVISION, equal_files=len(source), head="mixed", experts="tail")), flush=True)


def reference(directory, task, ids, prompt, positions):
    ref = torch.load(directory / f"{task}.pt", weights_only=True, mmap=True)
    if not (
        torch.equal(ref["tokens"], ids[: int(positions[-1]) + 1])
        and torch.equal(ref["positions"], positions)
        and torch.equal(ref["score_mask"], torch.ones_like(positions, dtype=torch.bool))
        and ref["logits"].shape == (len(positions), 131072)
        and ref["logits"].dtype == torch.float32
        and torch.isfinite(ref["logits"]).all()
    ):
        raise ValueError("Teacher and complete stream window differ")
    return ref


def describe(logits, target, task):
    result = scores(logits, target, [2, 11], {})
    if task == LOOP:
        for part, lo, hi in (("lead", 0, 32), ("first", 32, 78), ("repeat", 78, 124)):
            result[part] = scores(logits[lo:hi], target[lo:hi], [2, 11], {})
    else:
        p = logits[-2].double().softmax(0)
        result.update(
            letter_p=float(p[target[-2]]),
            letter_match=bool(target[-2] == p.argmax()),
            other_letters=float(p[LETTERS].sum() - p[target[-2]]),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("goldens", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Only verify the pinned runtime, cohort and streams")
    modes.add_argument("--adapter", type=Path, help="Save adapter logits in this directory in a device job")
    modes.add_argument("--compare", type=Path, help="Reanalyze previously saved adapter logits on CPU")
    args = parser.parse_args()
    torch.set_num_threads(2)
    verify_source(args.folder)
    cases = cohort(args.folder)
    if args.check:
        return
    refs = {i: reference(args.goldens, i, *case) for i, case in cases.items()}

    def report(task, candidate=None):
        ids, _, positions = cases[task]
        ref = refs[task]
        target = ids[positions + 1]
        row = dict(task=task, fp32=describe(ref["logits"], target, task))
        if candidate is not None:
            row.update(device=describe(candidate, target, task), **compare(candidate, ref, aggregate=True))
        print(json.dumps(row), flush=True)

    if args.adapter:
        args.adapter.mkdir(parents=True, exist_ok=True)
        if any((args.adapter / f"{i}.pt").exists() for i in cases):
            raise FileExistsError("Choose an unused directory for this replay")
        with session() as (model, cache):
            for task, case in cases.items():
                logits = trace(model, cache, *case, chunk=1024)
                torch.save(logits, args.adapter / f"{task}.pt")
                report(task, logits)
    else:
        for task in cases:
            report(task, torch.load(args.compare / f"{task}.pt", weights_only=True) if args.compare else None)


if __name__ == "__main__":
    main()
