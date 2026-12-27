# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Score one GPQA window with the original prompt and all recorded decode inputs."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from ..evals.gpqa_protocol import validate_request, validate_stream_ids
from .compare import compare
from .gpqa_diagnostic import scores
from .trajectory import generate


def capture(folder, task, start=None, count=128):
    run = json.loads((folder / "run.json").read_text())
    if "gpqa_protocol" not in run:
        raise ValueError("This capture has no raw stream protocol")
    with (folder / "replies.jsonl").open() as source:
        (row,) = (r for r in map(json.loads, source) if str(r["task"]) == str(task))
    validate_request(run, row)
    validate_stream_ids(row)
    if row["status"] != 200 or row["finish_reason"] not in ("stop", "length"):
        raise ValueError("Expected a complete GPQA response")
    prompt = len(row["prompt_suffix_ids"])
    generated = len(row["token_ids"])
    first = max(generated - count, 0) if start is None else start
    if not 0 <= first < generated or count < 1:
        raise ValueError("Empty scoring window")
    end = min(first + count, generated)
    # The captured stop-bearing chunk is part of the trajectory. Add
    # no special IDs and never concatenate a previous prompt.
    ids = torch.tensor(row["prompt_suffix_ids"] + row["token_ids"], dtype=torch.long)
    if ids.max() >= 131072 or len(ids) > 1048576:
        raise ValueError("Unexpected Cascade stream dimensions")
    positions = torch.arange(prompt - 1 + first, prompt - 1 + end)
    print(
        json.dumps(
            dict(
                task=task,
                prompt=prompt,
                generated=generated,
                first=first,
                end=end,
                finish=row["finish_reason"],
                sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
            )
        ),
        flush=True,
    )
    return ids, prompt, positions


def trace(adapter, cache, ids, prompt, positions, *, chunk=None):
    # Only the original prompt is a prefill. Replaying every intervening
    # input exercises the same recurrent update count as generation.
    lo, hi = int(positions[0]), int(positions[-1])
    assert 0 < prompt <= lo + 1 <= hi + 1 < len(ids) and torch.equal(positions, torch.arange(lo, hi + 1))
    ids = ids.int().view(1, -1)
    pages = (ids.shape[1] + 127) // 128
    table = torch.arange(1, pages + 1, dtype=torch.int32).view(1, -1)
    rows = []
    try:
        stride = chunk if chunk is not None else prompt
        for start in range(0, prompt, stride):
            end = min(start + stride, prompt)
            out = adapter.prefill_forward(
                ids[:, :end],
                [start],
                [end],
                table,
                cache,
                empty_slots=[0],
                original_prompt_lens=[prompt],
                prefill_sampling_mask=[end == prompt],
            )
        if lo == prompt - 1:
            rows.append(out[0, 0].float().clone())
        for i in range(prompt, hi + 1):
            out = adapter.decode_forward(ids[:, i : i + 1], torch.tensor([i], dtype=torch.int32), table, cache)
            if i >= lo:
                rows.append(out[0, 0].float().clone())
            if i % 512 == 0:
                print(f"Decode input position {i} of {hi}", flush=True)
    finally:
        adapter.release_request(0)
    assert len(rows) == len(positions)
    return torch.stack(rows)


@contextmanager
def session():
    from transformers import AutoConfig

    import ttnn

    from ..tt.generator_vllm import PromptCascadeForCausalLM
    from ..tt.layer import Weights

    config = AutoConfig.from_pretrained(Weights().path, local_files_only=True)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=256000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        model = PromptCascadeForCausalLM.initialize_vllm_model(config, mesh, 16, 1048576)
        try:
            pages = model.get_max_tokens_all_users() // 128 + 16
            cache = model.allocate_kv_cache((pages, 1, 128, 128), None, 6)
            model.generator.prepare_traces([1], sample=False)
            yield model, cache
        finally:
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


def device(ids, prompt, positions):
    with session() as (model, cache):
        return trace(model, cache, ids, prompt, positions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--start", type=int, help="Zero-based generation index. Default selects the last window.")
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--threads", type=int, default=2)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--weights", type=Path, help="Generate FP32 teacher on CPU")
    mode.add_argument("--adapter", type=Path, help="Save full logits at scored rows via the adapter in a device job")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    ids, prompt, positions = capture(args.folder, args.task, args.start, args.count)
    if args.check:
        return
    tokens = ids[: int(positions[-1]) + 1].clone()
    mask = torch.zeros(len(tokens), dtype=torch.bool)
    mask[positions] = True
    if args.weights:
        generate(args.weights, args.golden, tokens, mask, positions)
    golden = torch.load(args.golden, weights_only=True, mmap=True)
    if not (
        torch.equal(tokens, golden["tokens"])
        and torch.equal(positions, golden["positions"])
        and torch.equal(mask[positions], golden["score_mask"])
    ):
        raise ValueError("Teacher and recorded stream windows differ")
    targets = ids[positions + 1]
    eos = [2, 11]
    print(json.dumps(dict(fp32=scores(golden["logits"], targets, eos, {}))), flush=True)
    if args.adapter:
        logits = device(ids, prompt, positions)
        result = compare(logits, golden, aggregate=True)
        torch.save(logits, args.adapter)
        print(json.dumps(dict(**result, device=scores(logits, targets, eos, {}))), flush=True)


if __name__ == "__main__":
    main()
