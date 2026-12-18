# SPDX-License-Identifier: Apache-2.0
"""Isolate the first SWE prefix mismatch between prefill, decode and state transport."""

import argparse
import json
import os
from pathlib import Path

import torch

import ttnn

from ..tt.cache_size import CacheSize
from ..tt.dispatch import DEFAULT_RING_KIB, DEFAULT_TRACE_BYTES, worker_l1_size
from .accuracy import decode, initialize
from .session import Tokens, admit
from .trajectory import load_turns


def snapshot(model):
    """Read the active lane on every TP rank, including all recurrent layers."""
    model.generator.runtime.sync()
    result = {}
    for layer, pair in model.cache.items():
        if len(pair) != 2:
            continue
        for role, tensor, count in zip(("history", "state"), pair, (6, 48), strict=True):
            result[layer, role] = torch.stack([ttnn.to_torch(t)[:count] for t in ttnn.get_device_tensors(tensor)])
    assert len(result) == 64
    return result


def delta(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    integer = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    different = a.view(integer) != b.view(integer)
    if not different.any():
        return None
    return dict(changed=int(different.sum()), max_abs=(a.float() - b.float()).abs().max().item())


def compare(a, b):
    out = {}
    for key, x in a.items():
        change = delta(x, b[key])
        if change:
            out[f"{key[0]}_{key[1]}"] = change
    return out


def run(model, prompt, chunk):
    g = model.generator
    store = g.prefix.store
    # Drive prefill intervals explicitly. All other warmup and decode
    # bindings come from the standard adapter and use the same page table.
    g.prefix = None
    table = (1 + torch.randperm(g.pages - 1, generator=torch.Generator().manual_seed(173), dtype=torch.int32))[None]
    notes = {}

    def record(name, details):
        notes[name] = details
        print(name, len(details), list(details.items())[:3], flush=True)
        Path("split.json").write_text(json.dumps(notes, indent=2) + "\n")

    def submit(start, end, final=False):
        return admit(model, prompt[:end], table, start, chunk, final)

    def check_copy(name):
        before = snapshot(model)
        store.copy(0, 0, save=True)
        store.copy(0, 1, save=False)
        store.copy(0, 0, save=False)
        diff = compare(before, snapshot(model))
        record("copy_" + name, diff)
        assert not diff, name

    def finish(name, start):
        submit(start, 4096)
        state = snapshot(model)
        logits = submit(4096, 4103, True).clone()
        model.release_request(0)
        torch.save(logits, f"terminal_{name}.pt")
        return state, logits

    baseline, expected = finish("cold", 0)
    store.copy(0, 1, save=True)
    # Compare the generated route at the very first consumed token with a
    # one-token-longer ragged prefill. Both start at precisely row 1152.
    submit(0, 1152)
    first_prefill = submit(1152, 1168, True)
    first_state = snapshot(model)
    model.release_request(0)
    cold_1280 = None
    for name, cut in (("grid", 1024), ("prompt", 1152), ("prefill", 1280), ("generated", 1280)):
        if name == "generated":
            submit(0, 1152)
            submit(1152, 1167, True)
            first_decode = decode(model, prompt, table, 1167)
            record("first_token_state", compare(first_state, snapshot(model)))
            record("first_token_logits", {"difference": delta(first_prefill, first_decode)})
            for pos in range(1168, 1280):
                decode(model, prompt, table, pos)
            record("generated_state_1280", compare(cold_1280, snapshot(model)))
        else:
            submit(0, cut)
            if cut == 1280:
                cold_1280 = snapshot(model)
        check_copy(name)
        state, logits = finish(name, cut)
        record(name + "_state_4096", compare(baseline, state))
        record(
            name + "_terminal",
            dict(difference=delta(expected, logits), cold_top1=int(expected.argmax()), top1=int(logits.argmax())),
        )
    if notes["grid_state_4096"] or notes["grid_terminal"]["difference"]:
        raise AssertionError("Aligned replay differs from cold")


def tails(model, prompt, chunk):
    """Fresh APC and restored APC must use the same prompt math for tiny tails."""
    g = model.generator
    prefix = g.prefix
    table = (1 + torch.randperm(g.pages - 1, generator=torch.Generator().manual_seed(173), dtype=torch.int32))[None]
    rows = []
    try:
        for cut in (1184, 2048):
            for size in (1, 2, 3, 4):
                ids = prompt[: cut + size]
                g.prefix = None
                expected = admit(model, ids, table, 0, chunk, True).clone()
                state = snapshot(model)
                model.release_request(0)
                g.prefix = prefix
                for mode in ("fresh", "restore"):
                    request = Tokens(ids)
                    start = 0 if mode == "fresh" else prefix.clip(request, cut)
                    if mode == "restore" and start != cut:
                        raise RuntimeError(f"Expected {cut} cached prompt rows, received {start}")
                    actual = admit(model, ids, table, start, chunk, True)
                    changed = compare(state, snapshot(model))
                    difference = delta(expected, actual)
                    model.release_request(0)
                    row = dict(cut=cut, size=size, mode=mode, changed=changed, logits=difference)
                    rows.append(row)
                    print(
                        "APC tail", cut, size, mode, "changed tensors", len(changed), "logits", difference, flush=True
                    )
                    Path("tails.json").write_text(json.dumps(rows, indent=2) + "\n")
                    del request
    finally:
        g.prefix = prefix
    if any(r["changed"] or r["logits"] for r in rows):
        raise AssertionError("Prompt tails differ from cold prefill")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path, help="Original SWE easy job 1797567445-59d6729848")
    p.add_argument("--cache", type=Path)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--tails-only", action="store_true", help="Compare one to four token tails with cold prefill")
    args = p.parse_args()
    if args.chunk < 512 or args.chunk % 512:
        p.error("Use a whole number of 512-row chunks")
    turns = load_turns(args.job, "psf__requests-1142", count=2)
    a, b = turns
    assert (len(a["prompt"]), len(b["prompt"])) == (1167, 4103)
    assert b["prompt"][:1280] == (a["prompt"] + a["output"])[:1280]
    os.environ["NEMO_PREFIX_SLOTS"] = "16"
    torch.set_num_threads(5)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=DEFAULT_TRACE_BYTES,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        model = initialize(mesh, 4, 131072, args.cache, pool=CacheSize(524288, 4).slots // 32 - 1)
        prefix = model.generator.prefix
        try:
            probe = tails if args.tails_only else run
            probe(model, torch.tensor(b["prompt"], dtype=torch.int64), args.chunk)
        finally:
            model.generator.prefix = prefix
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
