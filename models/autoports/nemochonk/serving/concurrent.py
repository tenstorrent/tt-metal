# SPDX-License-Identifier: Apache-2.0
"""Compare heterogeneous full-batch teacher logits with the solo adapter and fp32."""

import json

import torch

from ..reference.score import score


def pages(starts, steps, available, rng):
    sizes = [(n + steps + 31) // 32 for n in starts]
    if sum(sizes) >= available:
        raise ValueError("Insufficient pages for simultaneous teacher replay")
    pool = 1 + torch.randperm(available - 1, generator=rng, dtype=torch.int32)
    result = torch.zeros((len(starts), max(sizes)), dtype=torch.int32)
    for i, width in enumerate(sizes):
        result[i, :width] = pool[:width]
        pool = pool[width:]
    return result


def order_for_step(previous, step):
    # Remap at page boundaries and one token before/after a boundary.
    n = len(previous)
    permutation = torch.arange(n)
    if step % 32 in (0, 1, 31):
        permutation = permutation.roll(5 if step % 32 == 0 else -1)
    return previous[permutation], permutation.tolist()


def read(path):
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


@torch.inference_mode()
def replay(model, directories, solo, chunk):
    cases = []
    for directory in directories:
        data, ref = read(directory / "tokens.pt"), read(directory / "logits.pt")
        first = int(ref["positions"][0])
        for start in [0, 128] if directory.name == "short" else [first]:
            tag = f"teacher_{directory.name}_{start}"
            control = read(solo / (tag + ".pt"))
            length = len(control["positions"])
            sl = slice(start - first, start - first + length)
            golden = {k: ref[k][sl] for k in ("positions", "logits")}
            assert torch.equal(control["positions"], torch.arange(start, start + length))
            assert torch.equal(golden["positions"], control["positions"])
            cases.append((tag, start, data, golden, control))
    count = model.capacity
    assert 1 <= len(cases) <= count
    steps = max(len(case[-1]["positions"]) for case in cases)
    rng = torch.Generator().manual_seed(5325)
    starts = [max(1, case[1]) for case in cases]
    starts += [1 + 31 * i % 128 for i in range(count - len(cases))]
    assert max(starts) + steps <= model.generator.max_seq_len
    table = pages(starts, steps, model.generator.pages, rng)
    streams = []
    observed = [torch.empty_like(case[-1]["logits"]) for case in cases]
    # Use real, shifted text for the remaining requests and for live
    # companions after their reference window has ended.
    for i, start in enumerate(starts):
        data = cases[i][2] if i < len(cases) else cases[0][2]
        ids = data["input_ids"]
        offset = 0 if i < len(cases) else i * 53
        tokens = ids[(torch.arange(start + steps) + offset) % len(ids)]
        if i < len(cases):
            end = int(cases[i][-1]["positions"][-1]) + 1
            assert torch.equal(tokens[:end], ids[:end]) and end <= len(ids)
        streams.append(tokens[start:])
        for begin in range(0, start, chunk):
            end = min(begin + chunk, start)
            first_token = i < len(cases) and not cases[i][1]
            output = model.prefill_forward(
                tokens=tokens[None, :end],
                start_pos=[begin],
                prompt_lens=[end],
                page_table=table[i : i + 1],
                kv_cache=model.cache,
                enable_trace=False,
                prefill_sampling_mask=[first_token],
                empty_slots=[i],
            )
            if first_token:
                observed[i][0] = output[0, 0]
    model.generator.runtime.sync()
    print("concurrent teacher", count, starts, steps, flush=True)
    data = torch.stack(streams)
    positions = torch.tensor(starts)
    order = torch.arange(count)
    for step in range(steps):
        order, perm = order_for_step(order, step)
        output = model.decode_forward(
            tokens=data[order, step : step + 1].contiguous(),
            start_pos=(positions[order] + step).tolist(),
            page_table=table[order],
            kv_cache=model.cache,
            enable_trace=True,
            read_from_device=True,
            slot_remap=perm,
            reload_inputs=True,
            reload_page_table=False,
            reload_sampling_params=False,
            reset_sampling_state=False,
        )
        for j, i in enumerate(order.tolist()):
            if i < len(cases):
                index = step + starts[i] - cases[i][1]
                if index < len(observed[i]):
                    observed[i][index] = output[j, 0]
        if (step + 1) % 128 == 0:
            print("concurrent teacher step", step + 1, flush=True)
    for slot in range(count):
        model.release_request(slot)
    mismatches = 0
    for pred, (tag, _, inputs, golden, control) in zip(observed, cases):
        trial = {"positions": golden["positions"], "logits": pred}
        torch.save(trial, tag + ".pt")
        diff = (pred != control["logits"]).any(-1)
        mismatches += int(diff.sum())
        print(tag, "mismatched rows", int(diff.sum()), "first", diff.nonzero().flatten()[:10].tolist(), flush=True)
        print("concurrent accuracy", tag, json.dumps(score(golden, trial, inputs["score_mask"])), flush=True)
    assert not mismatches, f"{mismatches} concurrent teacher rows differ from solo"
