# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Localize long-context error with the real adapter inputs and full TP residuals."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoConfig

import ttnn

from ..reference.compare import replay
from .attention import projection_mode
from .generator_vllm import PromptCascadeForCausalLM
from .layer import Weights


def tiles(tensor, columns, ranks=range(4)):
    shards = ttnn.get_device_tensors(tensor)
    return torch.stack([ttnn.to_torch(shards[r]).reshape(-1, columns) for r in ranks])


class Suffix:
    """Run traces up to the last full set of blocks, then observe the same programs."""

    def __init__(self, model, length, count, early=0):
        self.m = model
        self.first = length - count
        assert 0 <= early <= self.first and early % 1024 == 0
        self.early = torch.empty((12, early, 2688), dtype=torch.float32)

        self.offset = 0
        self.execute = ttnn.execute_trace
        self.operations = {}
        self.groups = {g.length: g for g in (model.prompt.bulk, *model.prompt.intermediate, model.prompt.wide)}
        self.x = torch.empty((52, count, 2688), dtype=torch.float32)
        self.attn = {i: dict(qkv=[], mixed=[]) for i, l in enumerate(model.layers) if l["mode"] == "ATTENTION"}

    def save_boundary(self, name="state"):
        ttnn.synchronize_device(self.m.mesh)
        for i, l in enumerate(self.m.layers):
            if l["mode"] == "MAMBA":
                entries = []
                for t, size in zip(l["aux"][-2:], (48 * 96, 32 * 4 * 1024), strict=True):
                    entries.append(tiles(t, size)[:, 1].clone())
                torch.save(entries, f"{name}-{i}.pt")
        print("Stored active state", name, self.offset, flush=True)

    def programs(self, n, head, continuation):
        # These are the persistent tensors used during trace capture.
        # Keep the observation markers interleaved with the same generic
        # operations, including multi-program prompt layers. Inputs and
        # cache addresses stay fixed. Their contents change on each step.
        key = (n, head, continuation)
        if key not in self.operations:
            commands = []
            layers = []

            def record(tensors, desc):
                commands.append((None, tensors, desc))

            def mark(i, output):
                assert commands and commands[-1][0] is None
                layers.append(i)
                commands.append((i, output, None))

            with patch.object(ttnn, "generic_op", record):
                if n == 1:
                    # Expose the layer residuals in DRAM for the observer.
                    self.m._forward(1, observe=mark, head=head)
                else:
                    self.groups[n].forward(head, observe=mark, partial=continuation, continuation=continuation)
            assert layers == list(range(52))
            if n == 1:
                assert len(commands) == 104 + int(head)
            if head:
                assert commands[-1][0] is None and commands[-1][1][-1] is self.m.logits
            self.operations[key] = commands
            print("Prepared observation", key, len(commands), flush=True)
        return self.operations[key]

    def __call__(self, mesh, trace, **kwargs):
        (key,) = [k for k, v in self.m.traces.items() if v == trace]
        n, head, *options = key
        # The diagnostic is always page aligned. A counted 128-row
        # continuation reads all the same weights as a larger chunk.
        assert not options or (n == 128 and options == ["continuation"])
        continuation = bool(options)
        start = self.offset
        self.offset += n
        if start < self.early.shape[1]:
            # Sample the first attention block and the representations
            # arriving at the second one. Keep whole leading chunks and
            # all channels without hard-coding any particular key IDs.
            assert n == 1024 and not head and not continuation
            for index, value, desc in self.programs(n, head, continuation):
                if index is None:
                    ttnn.generic_op(value, desc)
                elif index < len(self.early):
                    shard = ttnn.get_device_tensors(value)[0]
                    self.early[index, start : self.offset].copy_(ttnn.to_torch(shard).view(n, 2688))
            print("Observed leading chunk through", self.offset, flush=True)
            if self.offset == self.early.shape[1]:
                for index, rows in enumerate(self.early):
                    assert torch.isfinite(rows).all()
                    torch.save(rows.clone(), f"early-{index}.pt")
                print("Saved all leading residuals", flush=True)
            return
        if start < self.first:
            assert self.offset <= self.first
            return self.execute(mesh, trace, **kwargs)
        if start == self.first:
            self.save_boundary()
        sl = slice(start - self.first, self.offset - self.first)

        def observe(i, y):
            self.x[i, sl].copy_(ttnn.to_torch(ttnn.get_device_tensors(y)[0]).view(-1, 2688)[:n])
            if n > 1 and i in self.attn:
                g = self.groups[n]
                projection = g._operands(self.m.layers[i])[0]
                qkv = tiles(projection, projection.shape[-1])
                if qkv.shape[-1] == 2560:
                    self.attn[i].setdefault("projected_low", []).append(qkv[..., 2304:2432].clone())
                    if len(self.m.layers[i]["aux"]) == 4:
                        self.attn[i].setdefault("projected_v_low", []).append(qkv[..., 2432:2560].clone())
                if qkv.shape[-1] >= 2304:
                    qkv = torch.cat(
                        (qkv[..., :1024].float() + qkv[..., 1280:2304].float(), qkv[..., 1024:1280]), dim=-1
                    )
                self.attn[i]["qkv"].append(qkv)
                mixed = g._operands(self.m.layers[i])[1]
                value = tiles(mixed, mixed.shape[-1])
                if value.shape[-1] == 2048:
                    hi, lo = value.float().chunk(2, -1)
                    value = hi + lo
                self.attn[i]["mixed"].append(value)

        for index, value, desc in self.programs(n, head, continuation):
            if index is None:
                ttnn.generic_op(value, desc)
            else:
                observe(index, value)
        if n > 1 or not self.offset % 32:
            print("Observed through", self.offset, flush=True)

    def save(self, table):
        assert self.offset == self.first + self.x.shape[1]
        for i, row in enumerate(self.x):
            assert torch.isfinite(row).all()
            torch.save(row.clone(), f"residual-{i}.pt")
        print("Saved all residuals", flush=True)
        for i, rec in self.attn.items():
            data = {k: torch.cat(v, dim=1) for k, v in rec.items()}
            names = ("k", "v", "k_low") if "projected_low" in rec else ("k", "v")
            if "projected_v_low" in rec:
                names += ("v_low",)
            for name, t in zip(names, self.m.layers[i]["aux"], strict=True):
                # Keep just one copy of each KV head. Drop every inactive
                # physical page, which can hold uninitialized guard data.
                a = tiles(t, 128, ranks=(0, 2)).view(2, -1, 128, 128)
                keep = torch.zeros(a.shape[1], dtype=torch.bool)
                keep[table.long()] = True
                a[:, ~keep] = 0
                data[name] = a
            torch.save(dict(start=self.first, table=table, attention_mode=projection_mode(), **data), f"attn-{i}.pt")
            print("Saved", i, {k: tuple(v.shape) for k, v in data.items()}, flush=True)


def run(mesh, args):
    cfg = AutoConfig.from_pretrained(Weights().path, local_files_only=True)
    adapter = PromptCascadeForCausalLM.initialize_vllm_model(cfg, mesh, 16, 1048576)
    try:
        pages = adapter.get_max_tokens_all_users() // 128 + 16
        cache = adapter.allocate_kv_cache((pages, 1, 128, 128), None, 6)
        m = adapter.generator.model
        # Observation materializes DRAM residuals, creating eight new
        # programs with persistent storage. Warm both layouts before
        # capturing any of the ordinary adapter traces.
        m.warmup(1, sample=False)
        m._forward(1, observe=lambda *_: None)
        adapter.generator.prepare_traces([1], sample=False)
        m._trace(1, True)
        gold = torch.load(args.golden, mmap=True, weights_only=True)
        length = gold["tokens"].numel()
        assert length % 128 == 0 and (length - args.count) % 1024 == 0 and 1024 <= args.count <= length
        capture = Suffix(m, length, args.count, args.early)
        with patch.object(ttnn, "execute_trace", capture):
            result = replay(adapter, cache, gold, 1024)
        torch.save(result, "observed.pt")
        expected = torch.load(args.control, mmap=True, weights_only=True)
        print("Maximum logit delta", (result - expected).abs().max().item(), flush=True)
        capture.save_boundary("end")
        capture.save(torch.arange(1, length // 128 + 1, dtype=torch.int32))
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        print("All observed logits exact", result.numel(), flush=True)
    finally:
        adapter.release_persistent_capture()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("golden", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("--count", type=int, default=16384)
    p.add_argument("--early", type=int, default=0, help="Observe layers 0..11 on this many leading rows")
    options = p.parse_args()
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=192000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        run(dev, options)
    finally:
        ttnn.close_mesh_device(dev)
