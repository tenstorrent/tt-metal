# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced distribution checks through the serving adapter, including session restore."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ..reference.score import score
from .trajectory import overlap


class Tokens:
    """Same sequence and weak ownership as Request.all_token_ids."""

    def __init__(self, tokens):
        self.ids = tokens.tolist()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        return self.ids[key]


@dataclass
class Case:
    name: str
    inputs: torch.Tensor
    start: int
    mask: torch.Tensor
    reference: dict | None = None

    @property
    def prompt(self):
        return self.inputs[: self.start + 1]


def fixed(name, data, ref, limit):
    positions = ref["positions"]
    first = int(positions[0])
    if not torch.equal(positions, torch.arange(first, first + len(positions))):
        raise ValueError("Fixed session requires contiguous reference positions")
    start = first if first >= 32 else max(128, first)
    stop = min(first + len(positions), start + limit)
    if start >= stop:
        raise ValueError("Reference needs at least one full prefix page and a scorable suffix")
    target = {k: ref[k][start - first : stop - first] for k in ("positions", "logits")}
    return Case(name, data["input_ids"][:stop], start, data["score_mask"], target)


def horizon_tail(case):
    """Retain the original IDs and mask, including the last prompt token's prediction."""
    if not (
        case.name == "long_245248"
        and case.start == 245248
        and case.inputs.shape == case.mask.shape == (245760,)
        and case.mask.dtype == torch.bool
        and int(case.mask[case.start :].sum()) == 482
        and case.mask[245630:].all()
        and case.reference is not None
        and torch.equal(case.reference["positions"], torch.arange(245248, 245760))
        and case.reference["logits"].shape == (512, 262144)
        and case.reference["logits"].dtype == torch.float32
    ):
        raise ValueError("Expected the complete 245248 teacher and its original scoring mask")
    tail = {k: case.reference[k][-130:] for k in ("positions", "logits")}
    return Case("capacity_245630", case.inputs, 245630, case.mask, tail)


def trajectory(turns, limit):
    result = []
    for i, turn in enumerate(turns):
        # Final prompt position predicts the first generated token. Tool results
        # are already present in the next exact prompt and are never scored.
        prompt = turn["prompt"]
        generated = turn["output"][:limit]
        inputs = torch.tensor(prompt + generated[:-1], dtype=torch.int64)
        start = len(prompt) - 1
        result.append(Case(f"agent_{i:04d}", inputs, start, torch.arange(len(inputs)) >= start))
    return result


def admit(model, prompt, table, start, chunk, final):
    result = None
    for pos in range(start, len(prompt), chunk):
        end = min(len(prompt), pos + chunk)
        result = model.prefill_forward(
            tokens=prompt[:end][None],
            start_pos=[pos],
            prompt_lens=[end],
            page_table=table,
            kv_cache=model.cache,
            enable_trace=False,
            prefill_sampling_mask=[final and end == len(prompt)],
            empty_slots=[0],
        )
    return result[0, 0] if final else None


def forced(model, case, table, start, chunk):
    x = case.inputs
    p = case.start
    scores = torch.empty((len(x) - p, model.vocab_size), dtype=torch.float32)
    scores[0] = admit(model, case.prompt, table, start, chunk, True)
    for i in range(p + 1, len(x)):
        result = model.decode_forward(
            tokens=x[i : i + 1].reshape(1, 1),
            start_pos=[i],
            page_table=table,
            kv_cache=model.cache,
            enable_trace=True,
            read_from_device=True,
            reload_inputs=True,
            reload_page_table=False,
            reload_sampling_params=False,
            reset_sampling_state=False,
        )
        scores[i - p] = result[0, 0]
    model.release_request(0)
    return dict(input_ids=x, positions=torch.arange(p, len(x)), logits=scores)


def compare(expected, candidate, mask):
    if "input_ids" in expected and not torch.equal(expected["input_ids"], candidate["input_ids"]):
        raise ValueError("Teacher input IDs differ")
    result = score(expected, candidate, mask)
    left = expected["logits"]
    right = candidate["logits"]
    # Keep every row, including masked reference positions, for bitwise checks.
    equal = (left.view(torch.int32) == right.view(torch.int32)).all(1)
    top = left.argmax(1) == right.argmax(1)
    mismatch = (~equal).nonzero().flatten()
    result.update(
        exact_rows=int(equal.sum()),
        rows=len(equal),
        terminal_exact=bool(equal[0]),
        first_logit_mismatch=int(candidate["positions"][mismatch[0]]) if len(mismatch) else None,
        first_top1_mismatch=int(candidate["positions"][(~top).nonzero()[0, 0]]) if not top.all() else None,
    )
    return result


def session(model, cases, chunk, *, output=Path("."), accepted=None, clip=None, prime=False):
    if not cases or chunk < 32 or chunk % 32:
        raise ValueError("Use at least one case and a positive whole-page chunk size")
    gen = model.generator
    cache = gen.prefix
    assert cache is not None
    clip = clip or cache.clip
    pages = gen.pages - 1
    table = (1 + torch.randperm(pages, generator=torch.Generator().manual_seed(173), dtype=torch.int32))[None]
    previous = []
    restored = cache.restores
    if prime:
        n = cases[0].start // 32 * 32
        if n < 32:
            raise ValueError("Cannot prime an empty prefix")
        prompt = cases[0].prompt[:n]
        admit(model, prompt, table, 0, chunk, False)
        model.release_request(0)
        previous = prompt.tolist()
    expected = len(previous) // 32 * 32
    reports = {}
    for case in cases:
        if len(case.inputs) > gen.max_seq_len:
            raise ValueError(f"{case.name} needs at least {len(case.inputs)} positions")
        owner = Tokens(case.prompt)
        available = overlap(previous, owner.ids)
        start = int(clip(owner, available))
        if not 0 <= start <= available or start % 32:
            raise AssertionError(f"Invalid restored prefix {start} of {available}")
        if previous and expected and available >= expected and start < expected:
            raise AssertionError(f"Lost restorable prefix {start} of {expected}")
        before = cache.reused
        result = forced(model, case, table, start, chunk)
        if cache.reused - before != start:
            raise AssertionError("Scheduler hit and restoration counters differ")
        del owner
        previous = case.inputs.tolist() if cache.generated else case.prompt.tolist()
        expected = cache.boundary(len(case.prompt), True)
        if cache.generated and len(previous) // 32 > len(case.prompt) // 32:
            expected = len(previous) // 32 * 32
        path = output / f"session_{case.name}.pt"
        torch.save(result, path)
        entry = dict(available=available, restored=start, positions=len(result["positions"]))
        if case.reference is not None:
            entry["fp32"] = compare(case.reference, result, case.mask)
        if accepted is not None:
            baseline = torch.load(accepted / path.name, map_location="cpu", weights_only=True, mmap=True)
            entry["accepted"] = compare(baseline, result, case.mask)
        reports[case.name] = entry
        print("session", case.name, json.dumps(entry), flush=True)
        del result
    if cache.restores == restored:
        raise AssertionError("No recurrent state restore observed")
    failed = []
    for case in cases:
        # A zero start forces complete prefill, exactly as after a vLLM cache reset.
        cold = forced(model, case, table, 0, chunk)
        warm = torch.load(output / f"session_{case.name}.pt", map_location="cpu", weights_only=True, mmap=True)
        metrics = compare(cold, warm, case.mask)
        reports[case.name]["cold"] = metrics
        print("cold", case.name, json.dumps(metrics), flush=True)
        torch.save(
            dict(prompt=case.prompt.clone(), cold=cold["logits"][0].clone(), restored=warm["logits"][0].clone()),
            output / f"terminal_{case.name}.pt",
        )
        if metrics["exact_rows"] != metrics["rows"]:
            failed.append(case.name)
        del cold, warm
    (output / f"session_{cases[0].name}.json").write_text(json.dumps(reports, indent=2) + "\n")
    if failed:
        raise AssertionError(f"Exact logits differ between restored and cold sessions at {failed}")
    return reports
