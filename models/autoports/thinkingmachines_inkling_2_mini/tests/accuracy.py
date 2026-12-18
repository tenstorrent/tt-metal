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
from ..tt.generator_vllm import VOCAB, Inkling2ForCausalLM


def run(mesh, args):
    root = Path(os.environ["INKLING_LOCAL"])
    config = SimpleNamespace(inkling_checkpoint=str(CHECKPOINT), vocab_size=VOCAB, inkling_standin=False)
    model = Inkling2ForCausalLM.initialize_vllm_model(config, mesh, 16, args.context)
    pages = (args.pool + 127) // 128
    kv = model.allocate_kv_cache((pages, 2, 128, 128), ttnn.bfloat16, 48)

    def warmup():
        model.warmup_model_prefill(kv_cache=kv, can_sample_on_device=False, enable_trace=False)
        for trace in (False, True):
            model.warmup_model_decode(
                kv_cache=kv, can_sample_on_device=False, max_batch_size=16, num_blocks=pages, enable_trace=trace
            )

    def prefill(x, lo, hi, table):
        out = model.prefill_forward(
            tokens=x[None, :hi], start_pos=[lo], prompt_lens=[hi], page_table=table, kv_cache=kv
        )
        assert out.shape == (1, 1, VOCAB)
        return out[0, 0]

    def decode(ids, pos, table):
        out = model.decode_forward(tokens=ids[:, None], start_pos=pos, page_table=table, kv_cache=kv, enable_trace=True)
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
        count = (len(ids) + 127) // 128
        assert 2 * count <= pages and len(ids) <= args.context
        order = torch.randperm(pages, generator=torch.Generator().manual_seed(218)).int()
        table = order[:count][None, :]
        other = order[count : count * 2][None, :]
        results = []
        t0 = perf_counter()
        for lo in range(0, start, 2048):
            hi = min(lo + 2048, start)
            x = prefill(ids, lo, hi, table)
            print(name, "prefill", hi, "elapsed", round(perf_counter() - t0, 3))
        results.append(x)
        t1 = perf_counter()
        for p in range(start, len(ids)):
            results.append(decode(ids[p : p + 1], torch.tensor([p]), table)[0].clone())
            if p % 128 == 0:
                print(name, "decode", p, "elapsed", round(perf_counter() - t1, 3))
        candidate = torch.stack(results)
        metrics = compare(load("logits"), candidate, wanted, mask)
        print(name, "scores", json.dumps(metrics))
        if args.save:
            target = root / "scores" / (Path.cwd().name[:10] + "_" + name + ".pt")
            target.parent.mkdir(exist_ok=True)
            torch.save(candidate, target)
        # Use the same terminal sequence with independent page IDs, then a shared full-page prefix.
        if args.resume:
            end = len(ids)
            boundary = (end // 128 - 1) * 128
            assert boundary > 0
            cold = prefill(ids, 0, end, other)
            shared = torch.cat((other[:, : boundary // 128], table[:, boundary // 128 :]), 1)
            partial = ids.clone()
            partial[:boundary] = 0
            resumed = prefill(partial, boundary, boundary + 17, shared)
            final = prefill(partial, boundary + 17, end, shared)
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

    try:
        warmup()
        for name in args.datasets:
            evaluate(name)
    finally:
        model.release_persistent_capture()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=("short", "long", "long131k"), default=["short"])
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--pool", type=int, default=131072)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(8)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=256 << 20
    )
    try:
        run(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
