# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay a multi-turn SWE prompt with vLLM's first-inserted KV page selection."""

import argparse
import json
from pathlib import Path

import torch

from ..serving.replay import validate
from ..tt.prefix import PromptCache


def pages(turns, include_decode):
    # In this fixture each prompt extends the preceding prompt. A page
    # contributed by the reply needs an exact match with later input IDs.
    target = turns[-1]["prompt"]
    available = {}
    next_page = 1
    start = 0
    for case in turns:
        prompt = case["prompt"]
        assert target[: len(prompt)] == prompt
        inputs = prompt + case["reply"][:-1]
        count = (len(inputs) + 127) // 128
        live = [available[i] for i in range(start // 128)]
        ids = [p for p, _ in live] + list(range(next_page, next_page + count - len(live)))
        next_page += count - len(live)
        assert len(set(ids)) == count and next_page <= 8192
        yield start, torch.tensor([ids], dtype=torch.int32), [i for i, (_, decoded) in enumerate(live) if decoded]
        limit = len(inputs) if include_decode else len(prompt)
        for i in range(start // 128, limit // 128):
            through = (i + 1) * 128
            if inputs[:through] != target[:through]:
                break
            available.setdefault(i, (ids[i], through > len(prompt)))
        start = ((len(prompt) - 1) // 128) * 128


def request(adapter, cache, case, start, table):
    end = len(case["prompt"])
    tokens = torch.tensor([case["prompt"] + case["reply"][:-1]], dtype=torch.int32)
    assert adapter.generator.prefix.clip(case["prompt"], end - 1) == start
    while start < end:
        stop = min(end, start + 1024)
        logits = adapter.prefill_forward(
            tokens[:, :stop],
            [start],
            [stop],
            table,
            cache,
            empty_slots=[0],
            original_prompt_lens=[end],
            prefill_sampling_mask=[stop == end],
        )
        start = stop
    parts = [logits[0, 0].bfloat16().clone()]
    for i in range(end, tokens.shape[1]):
        item = adapter.decode_forward(tokens[:, i : i + 1], torch.tensor([i], dtype=torch.int32), table, cache)
        parts.append(item[0, 0].bfloat16().clone())
    adapter.release_request(0)
    return torch.stack(parts)


def difference(a, b):
    return dict(
        mismatched_logits=int((a != b).sum()),
        max_abs=float((a.float() - b.float()).abs().max()),
        mismatched_ids=int((a.argmax(-1) != b.argmax(-1)).sum()),
    )


def probe(adapter, cache, turns, http, legacy):
    generator = adapter.generator
    cold = []
    for case in turns:
        generator.prefix = PromptCache(16, 128)
        start, table, _ = next(pages([case], False))
        cold.append(request(adapter, cache, case, start, table))
    for include_decode in (True, False):
        generator.prefix = PromptCache(16, 128)
        offset = 0
        for i, (start, table, decoded) in enumerate(pages(turns, include_decode)):
            scores = request(adapter, cache, turns[i], start, table)
            served = http[offset : offset + len(scores)]
            result = dict(
                include_decode=include_decode,
                turn=i,
                start=start,
                decoded_pages=decoded,
                vs_cold=difference(scores, cold[i]),
                vs_http=difference(scores, served),
            )
            print(json.dumps(result), flush=True)
            if not include_decode:
                torch.testing.assert_close(scores, cold[i], atol=0, rtol=0)
            if include_decode == legacy:
                torch.testing.assert_close(scores, served, atol=0, rtol=0)
            offset += len(scores)


def main():
    from transformers import AutoConfig

    import ttnn

    from ..tt.generator_vllm import PromptCascadeForCausalLM
    from ..tt.layer import Weights

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("http", type=Path)
    parser.add_argument("--legacy", action="store_true", help="Expect the recorded run to reuse generated pages")
    options = parser.parse_args()
    torch.set_num_threads(4)
    cases = [json.loads(line) for line in (options.http / "teacher-plan.jsonl").read_text().splitlines()]
    n = validate(cases)
    turns = cases[:9]
    assert len(turns[-1]["prompt"]) == 12693 and len(turns[-1]["reply"]) == 488
    path = options.http / "teacher-logits.bf16"
    assert path.stat().st_size == n * 131072 * 2
    http = torch.from_file(str(path), size=n * 131072, dtype=torch.bfloat16).view(n, -1)
    cfg = AutoConfig.from_pretrained(Weights().path, local_files_only=True)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=192000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        adapter = PromptCascadeForCausalLM.initialize_vllm_model(cfg, mesh, 16, 1048576)
        try:
            cache = adapter.allocate_kv_cache((8225, 1, 128, 128), None, 6)
            adapter.generator.prepare_traces([1], sample=False)
            probe(adapter, cache, turns, http, options.legacy)
        finally:
            adapter.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
