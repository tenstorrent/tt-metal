# SPDX-License-Identifier: Apache-2.0
"""Validate penalty history and FP32 kernel math on CPU or via a --device job."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .penalties import initial_history
from .reference import VOCAB, pack, pick, words

HERE = Path(__file__).resolve().parent


def case(batch):
    rng = torch.Generator().manual_seed(178)
    logits = torch.randn((batch, VOCAB), generator=rng)
    prompts = torch.randint(VOCAB, (batch, 2047), generator=rng, dtype=torch.int32)
    outputs = torch.randint(VOCAB, (batch, 1031), generator=rng, dtype=torch.int32)
    for i in range(batch):
        prompts[i, :6] = torch.tensor([0, 65535, 65536, 131072, 196608, VOCAB - 1])
        prompts[i, 2047 - i :] = -1
        outputs[i, :6] = torch.tensor([0, 0, 65536, 3, VOCAB - 1, VOCAB - 1])
        outputs[i, 6:1007] = outputs[i, -1] = (i % 4) * 65536 + 1023
        logits[i, [0, 65535, 65536, VOCAB - 1, outputs[i, -1]]] = 8.0
    policy = SimpleNamespace(
        presence_penalty=[(1.1, -2.0, 0.0, 0.0)[i % 4] for i in range(batch)],
        frequency_penalty=[(0.0123, 0.0, -0.02, 0.0)[i % 4] for i in range(batch)],
        repetition_penalty=[(1.234, 1.0, 0.77, 1.0)[i % 4] for i in range(batch)],
        temperature=[(0.0, 1.0, 0.7)[i % 3] for i in range(batch)],
        min_p=[0.005] * batch,
        seed=[(-1) ** i * (2**61 + i) for i in range(batch)],
        top_p=[1.0] * batch,
        top_k=[VOCAB] * batch,
    )
    pos = (prompts != -1).sum(1).int() + outputs.shape[1] - 1
    return logits, policy, prompts, outputs, pos


def reference(logits, policy, prompts, outputs):
    # Independent PyTorch implementation used by the board job, cross-checked
    # against this install's vLLM implementation by the CPU job below.
    data = logits.clone()
    for i, row in enumerate(data):
        seen = torch.zeros(VOCAB, dtype=torch.bool)
        seen[prompts[i, prompts[i] >= 0].long()] = True
        counts = torch.bincount(outputs[i].long(), minlength=VOCAB)
        rep = torch.tensor(policy.repetition_penalty[i], dtype=torch.float32)
        scale = torch.where(seen | (counts > 0), rep, 1.0)
        row *= torch.where(row > 0, 1.0 / scale, scale)
        row -= policy.frequency_penalty[i] * counts
        row -= policy.presence_penalty[i] * (counts > 0)
    return data


def compare(label, got, ref):
    bad = (got.view(torch.int32) != ref.view(torch.int32)).nonzero()
    if len(bad):
        i, j = bad[0].tolist()
        raise ValueError(f"{label}: {len(bad)} mismatches, first [{i},{j}] got {got[i,j]} expected {ref[i,j]}")


def check_sampling(logits, policy, pos):
    """Compare candidate masks and token selection using the same uniform draws."""
    from vllm.v1.sample.logits_processor.builtin import MinPLogitsProcessor
    from vllm.v1.sample.ops.topk_topp_sampler import sample_with_exponential_noise

    batch = len(logits)
    packed = pack(policy)
    selected = pick(logits, packed, pos)
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=1))
    for i, row in enumerate(logits):
        if not policy.temperature[i]:
            expected = row.argmax()
        else:
            processor = MinPLogitsProcessor(config, torch.device("cpu"), False)
            added = [(0, SimpleNamespace(min_p=policy.min_p[i]), None, None)]
            processor.update_state(SimpleNamespace(added=added, removed=[], moved=[], batch_size=1))
            scores = processor.apply(row[None] / policy.temperature[i])
            got = row >= row.max() + float(packed[i].view(np.float32)[3])
            if not torch.equal(got, torch.isfinite(scores[0])):
                raise ValueError(f"B{batch} min_p membership differed at row {i}")
            # Convert the exact device Philox draw to vLLM's exponential
            # variate. Independent vLLM seeds need not yield these draws.
            draws = words(np.arange(VOCAB), int(pos[i]), *packed[i, :2])
            exp_noise = -np.log((draws.astype(np.float64) + 0.5) / 2**32)
            q = torch.from_numpy(exp_noise.astype(np.float32))[None]
            expected = sample_with_exponential_noise(scores.softmax(-1), q)[0]
        if selected[i].item() != expected.item():
            raise ValueError(f"B{batch} selected ID differed at row {i}")


def cpu(batches):
    sys.modules["ttnn"] = None
    os.environ.update(VLLM_PLUGINS="", VLLM_NO_USAGE_STATS="1")
    from vllm.model_executor.layers.utils import apply_penalties

    code = r"""
#include <cstdio>
#include "penalty.hpp"
int main() {
    static uint32_t logits[262144], history[262144];
    float p[4];
    while (std::fread(p, sizeof(p), 1, stdin)) {
        if (!std::fread(logits, sizeof(logits), 1, stdin) || !std::fread(history, sizeof(history), 1, stdin)) return 1;
        for (unsigned i = 0; i < 262144; ++i) {
            logits[i] = sample::penalize(logits[i], history[i], p[0], p[1], p[2], p[3]);
        }
        if (!std::fwrite(logits, sizeof(logits), 1, stdout)) return 1;
    }
}
"""
    with tempfile.TemporaryDirectory(dir=HERE) as workspace:
        exe = Path(workspace) / "probe"
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-I", str(HERE), "-x", "c++", "-", "-o", str(exe)],
            input=code.encode(),
            env={**os.environ, "TMPDIR": workspace},
            check=True,
        )
        for batch in batches:
            logits, policy, prompts, outputs, pos = case(batch)
            controls, counts = initial_history(batch, policy, prompts, outputs, outputs[:, -1:], pos)
            history = counts.transpose(1, 0, 2).copy().reshape(batch, VOCAB)
            for row, current in enumerate(outputs[:, -1]):
                if controls[row, 2]:
                    history[row, current.item()] += 1
            buf = b"".join(
                controls[i].tobytes() + logits[i].numpy().tobytes() + history[i].tobytes() for i in range(batch)
            )
            raw = subprocess.check_output([exe], input=buf)
            got = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(batch, VOCAB))
            ref = apply_penalties(
                logits.clone(),
                prompts.masked_fill(prompts == -1, VOCAB).long(),
                outputs.long(),
                torch.tensor(policy.presence_penalty),
                torch.tensor(policy.frequency_penalty),
                torch.tensor(policy.repetition_penalty),
            )
            compare("CPU kernel vs vLLM", got, ref)
            compare("board oracle vs vLLM", reference(logits, policy, prompts, outputs), ref)
            check_sampling(ref, policy, pos)
            print(f"B{batch} checked {ref.numel()} logits, masks and draws against vLLM", flush=True)


def device(batches):
    import ttnn

    from ...tt.probe import traced_us
    from .device import Sampler
    from .probe import check, upload

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64_000_000, l1_small_size=24576)
    try:
        sampler = Sampler(mesh, penalty_capacity=max(batches))
        for batch in batches:
            logits, policy, prompts, outputs, pos = case(batch)
            token = torch.zeros(32, dtype=torch.int32)
            position = torch.full((32,), -1, dtype=torch.int32)
            token[:batch] = outputs[:, -1]
            position[:batch] = pos
            scores_host = torch.cat(logits.chunk(4, dim=-1)).reshape(4 * batch, 64, 1024)
            scores = upload(mesh, scores_host, ttnn.float32, shard=True)
            ids = upload(mesh, token.view(1, -1), ttnn.uint32)
            positions = upload(mesh, position.view(1, -1), ttnn.int32)
            op = sampler.bind(scores, ids, positions, batch, dump=True)
            sampler.configure(policy, reset=True)
            sampler.reload_history(policy, prompts, outputs, outputs[:, -1:], pos)
            for step in range(4):
                if step:
                    host = ttnn.from_torch(
                        scores_host,
                        dtype=ttnn.float32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                    )
                    ttnn.copy_host_to_device_tensor(host, scores)
                op()
                expected = reference(logits, policy, prompts, outputs)
                got = torch.cat([ttnn.to_torch(x).reshape(batch, -1) for x in ttnn.get_device_tensors(scores)], 1)
                compare(f"device kernel B{batch} step {step}", got, expected)
                token = pick(expected, sampler.host_params, pos)
                check("penalized token", ids, token)
                pos.add_(1)
                position[:batch] = pos
                check("position", positions, position)
                outputs = torch.cat((outputs, token[:batch, None]), dim=1)
            print(f"B{batch} full FP32 logits, tokens and positions exact for 4 steps", flush=True)
            # Time the actual resident sampler with the validation write disabled.
            run = sampler.bind(scores, ids, positions, batch)
            us = traced_us(mesh, run, group=4)
            print(f"penalties B{batch} {us:.2f} us, dense DRAM floor {1.024 * batch:.3f} us", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--device", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device:
        device(args.batch)
    else:
        cpu(args.batch)


if __name__ == "__main__":
    main()
