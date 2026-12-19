# SPDX-License-Identifier: Apache-2.0
"""Replay a restored long teacher through every decode bucket with short companions."""

import json

import torch

from .concurrent import order_for_step, pages, read
from .session import Tokens, admit


def inputs(case, available, capacity):
    start = case.start + 1
    steps = len(case.inputs) - start
    if steps < 32 or case.start < 4096 or case.start % 32 or capacity != 16:
        raise ValueError("Need an aligned long teacher with at least 32 decode steps and a B16 server")
    # Match the solo session's page permutation. Only row zero reuses
    # populated pages. Every companion owns fresh physical KV storage.
    rng = torch.Generator().manual_seed(173)
    starts = [start] + [2 * slot + 1 for slot in range(1, capacity)]
    table = pages(starts, steps, available, rng)
    data = [case.inputs]
    for slot, length in enumerate(starts[1:], 1):
        offset = slot * 71
        data.append(case.inputs[offset : offset + length + steps])
    return torch.tensor(starts), table, data


def verify(model, case, clip, chunk, output):
    solo = read(output / f"session_{case.name}.pt")
    gen = model.generator
    starts, table, data = inputs(case, gen.pages, model.capacity)
    assert torch.equal(case.inputs, solo["input_ids"])
    assert torch.equal(solo["positions"], torch.arange(case.start, len(case.inputs)))
    assert torch.isfinite(solo["logits"]).all()
    assert gen.prefix and not gen.prefix.generated
    steps = len(solo["positions"]) - 1
    tokens = torch.stack([row[-steps:] for row in data])
    records = []
    for count in (2, 4, 8, 9, 16):
        owner = Tokens(case.prompt)
        hit = clip(owner, case.start)
        if hit != case.start:
            raise AssertionError((count, hit, case.start))
        before = gen.prefix.reused
        first = admit(model, case.prompt, table[:1], hit, chunk, True)
        if gen.prefix.reused - before != hit:
            raise AssertionError("Long prefix was not restored")
        del owner
        if not torch.equal(first.view(torch.int32), solo["logits"][0].view(torch.int32)):
            raise AssertionError("Restored final prompt logits differ")
        for slot in range(1, count):
            n = int(starts[slot])
            model.prefill_forward(
                tokens=data[slot][None, :n],
                start_pos=[0],
                prompt_lens=[n],
                page_table=table[slot : slot + 1],
                kv_cache=model.cache,
                enable_trace=False,
                prefill_sampling_mask=[True],
                empty_slots=[slot],
            )
        order = torch.arange(count)
        seen = set()
        for i in range(steps):
            order, remap = order_for_step(order, i)
            j = order.tolist().index(0)
            seen.add(j)
            logits = model.decode_forward(
                tokens=tokens[order, i : i + 1].contiguous(),
                start_pos=(starts[order] + i).tolist(),
                page_table=table[order],
                slot_remap=remap + list(range(count, model.capacity)),
                kv_cache=model.cache,
                enable_trace=True,
                read_from_device=True,
                reload_inputs=True,
                reload_page_table=False,
                reload_sampling_params=False,
                reset_sampling_state=False,
            )[j, 0]
            expected = solo["logits"][i + 1]
            if not torch.equal(logits.view(torch.int32), expected.view(torch.int32)):
                difference = (logits - expected).abs()
                raise AssertionError(
                    (count, j, case.start + i + 1, int(difference.count_nonzero()), float(difference.max()))
                )
        for slot in range(count):
            model.release_request(slot)
        row = dict(active=count, start=case.start, final=len(case.inputs) - 1, exact=steps + 1, rows=sorted(seen))
        records.append(row)
        print("bucket teacher", json.dumps(row), flush=True)
    (output / f"buckets_{case.name}.json").write_text(json.dumps(records, indent=2) + "\n")
