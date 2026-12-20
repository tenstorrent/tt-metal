# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure the adapter's teacher-forced logits and cache resume behavior."""

import argparse
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

import ttnn

from ..reference.metrics import compare
from ..serving.launch import CHECKPOINT
from ..tt.configuration import SMALL_L1, TRACE_BYTES, WORKER_L1
from ..tt.generator_vllm import VOCAB, Inkling2ForCausalLM
from ..tt.hybrid import Inkling2ForCausalLM as Hybrid
from .alignment import population
from .history import History

DATASETS = (
    "short",
    "long",
    "long131k",
    "long512k",
    "agent_first",
    "agent10k",
    "agent32k",
    "agent_arc_cap1",
    "agent_arc_cap2",
    "agent_arc_wrong",
    "agent_arc_pass",
)


def measure(model, kv, args, pages):
    """Use the live adapter traces, including private pages and cold/resumed controls."""
    root = Path(os.environ["INKLING_LOCAL"])

    def prefill(x, lo, hi, history, user):
        for begin in range(lo, hi, 2048):
            end = min(hi, begin + 2048)
            out = model.prefill_forward(
                tokens=x[None, :end],
                start_pos=[begin],
                prompt_lens=[end],
                kv_cache=kv,
                **history.inputs([begin], [end], [user]),
            )
            assert out.shape == (1, 1, VOCAB)
            if hi - lo >= 16384 and ((end - lo) % 16384 == 0 or end == hi):
                print("cold prefill", end, "of", hi, flush=True)
        return out[0, 0].clone()

    def decode(ids, pos, history):
        out = model.decode_forward(
            tokens=ids[:, None],
            start_pos=pos,
            kv_cache=kv,
            enable_trace=True,
            **history.inputs(pos.tolist(), (pos + 1).tolist()),
        )
        assert out.shape == (len(ids), 1, VOCAB)
        return out[:, 0]

    def evaluate(name):
        directory = root.parent / "reference/artifacts" / name

        def load(tag):
            return torch.load(directory / (tag + ".pt"), weights_only=True, map_location="cpu")

        ids = load("ids").int()
        wanted = load("positions").long()
        mask = load("mask")
        start = int(wanted[0]) + 1
        assert torch.equal(wanted, torch.arange(start - 1, len(ids)))
        history = History(len(ids), 2048, 2, hybrid=args.hybrid)
        assert history.count <= pages and len(ids) <= args.context
        # Scatter the compact leases over the full physical pool, preserving page zero.
        mapping = torch.randperm(pages - 1, generator=torch.Generator().manual_seed(218)).int() + 1
        history.pages = mapping[history.pages - 1]
        results = []
        t0 = perf_counter()
        for lo in range(0, start, 2048):
            hi = min(lo + 2048, start)
            x = prefill(ids, lo, hi, history, 0)
            print(name, "prefill", hi, "elapsed", round(perf_counter() - t0, 3), flush=True)
        results.append(x)
        t1 = perf_counter()
        for p in range(start, len(ids)):
            results.append(decode(ids[p : p + 1], torch.tensor([p]), history)[0].clone())
            if p % 128 == 0:
                print(name, "decode", p, "elapsed", round(perf_counter() - t1, 3), flush=True)
        candidate = torch.stack(results)
        reference = load("logits")
        metrics = compare(reference, candidate, wanted, mask)
        print(name, "scores", json.dumps(metrics))
        label, take = population(directory, ids, wanted, mask)
        selected = compare(reference[take], candidate[take], wanted[take], mask[take])
        print(name, label, json.dumps(selected), flush=True)
        if args.save:
            target = root / "scores" / (Path.cwd().name[:10] + "_" + name + ".pt")
            target.parent.mkdir(exist_ok=True)
            torch.save(candidate, target)
        # Use the same terminal sequence with independent page IDs, then a shared full-page prefix.
        if args.resume:
            end = len(ids)
            boundary = (end // 128 - 1) * 128
            assert boundary > 0
            cold = prefill(ids, 0, end, history, 1)
            history.share(1, 0, boundary)
            partial = ids.clone()
            partial[:boundary] = 0
            resumed = prefill(partial, boundary, boundary + 17, history, 0)
            # Logits for this append predict the token after its last
            # input. Compare before issuing the second append so stale
            # rows cannot be hidden by a correct terminal projection.
            index = boundary + 16 - int(wanted[0])
            assert 0 <= index < len(wanted) and int(wanted[index]) == boundary + 16
            torch.testing.assert_close(candidate[index], resumed, rtol=0, atol=0)
            final = prefill(partial, boundary + 17, end, history, 0)
            print(
                name,
                "resume final max",
                float((cold - final).abs().max()),
                "prefill vs decode",
                float((cold - candidate[-1]).abs().max()),
                "resumed top",
                int(resumed.argmax()),
            )
            torch.testing.assert_close(cold, final, rtol=0, atol=0)
            torch.testing.assert_close(cold, candidate[-1], rtol=0, atol=0)

    for name in args.datasets:
        evaluate(name)


def run(mesh, args):
    config = SimpleNamespace(inkling_checkpoint=str(CHECKPOINT), vocab_size=VOCAB, inkling_standin=False)
    model = (Hybrid if args.hybrid else Inkling2ForCausalLM).initialize_vllm_model(config, mesh, 16, args.context)
    pages = (args.pool + 127) // 128
    if args.hybrid:
        kv = model.allocate_kv_cache_per_layer([((pages, 2, 128, 128), torch.bfloat16, i // 6) for i in range(48)])
    else:
        kv = model.allocate_kv_cache((pages, 2, 128, 128), ttnn.bfloat16, 48)

    def warmup():
        model.warmup_model_prefill(kv_cache=kv, can_sample_on_device=False, enable_trace=False)
        for trace in (False, True):
            model.warmup_model_decode(
                kv_cache=kv, can_sample_on_device=True, max_batch_size=16, num_blocks=pages, enable_trace=trace
            )

    try:
        warmup()
        measure(model, kv, args, pages)
        if args.controls:
            from .replay import run as replay

            # The generator is already warm. Recycle only our test pages
            # after finishing all independent and forked teacher checks.
            history = History(args.context, 2048, hybrid=args.hybrid)
            if history.count > pages:
                raise ValueError("Need one full prompt and five sliding groups for controls")
            args.controls.mkdir(exist_ok=False, parents=True)
            opts = SimpleNamespace(controls=True, chunk=2048, output=args.controls, profile=args.profile)
            summary = replay(model, kv, history, opts, [])
            summary.update(snapshot=Path.cwd().name, context=args.context, chunk=opts.chunk, hybrid=args.hybrid)
            (args.controls / "summary.json").write_text(json.dumps(summary, indent=2))
            print("generator checks", json.dumps(summary), flush=True)
    finally:
        model.release_persistent_capture()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=["short"],
    )
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--pool", type=int, default=131072)
    parser.add_argument("--controls", type=Path, help="Also run the offline controls for tests.served")
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--trace-bytes", type=int, default=TRACE_BYTES)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--expert-control", action="store_true", help="Isolate W2 arithmetic on the test adapter")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.expert_control:
        from ..tt import generator

        if not (args.resume and args.hybrid and args.save):
            parser.error("The W2 trial requires --hybrid --resume --save")
        generator.SERVING_VARIANT = (*generator.SERVING_VARIANT, "INK_ORDERED_W2")
        print("Experimental W2 arithmetic. Saved scores are for this trial only.", flush=True)
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(8)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=SMALL_L1,
        worker_l1_size=WORKER_L1,
        trace_region_size=args.trace_bytes,
    )
    try:
        run(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
