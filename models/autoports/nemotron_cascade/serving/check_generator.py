# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare live staggered greedy IDs against independent cold generator calls."""

import argparse
import json
from pathlib import Path

import torch

from ..tt.generator import build_generator
from ..tt.generator_vllm import CascadeForCausalLM
from .measure import SERVED, probe_cases


def check(generator, cases, rows):
    count = 0
    for i, ((tokens, output), row) in enumerate(zip(cases, rows, strict=True)):
        assert row["prompt"] == len(tokens) and row["requested"] == output and len(row["tokens"]) == output
        blocks = (len(tokens) + output + 127) // 128
        table = torch.arange(1, blocks + 1, dtype=torch.int32).reshape(1, -1)
        for start in range(0, len(tokens), 1024):
            chunk = torch.tensor(tokens[start : start + 1024], dtype=torch.int32)
            logits = generator.prefill([chunk], [start], [0], table)
        for j, expected in enumerate(row["tokens"]):
            if j:
                current = torch.tensor([[actual]], dtype=torch.int32)
                positions = torch.tensor([len(tokens) + j - 1], dtype=torch.int32)
                logits = generator.decode(current, positions, [0], table)
            actual = int(logits[0, 0].argmax())
            if actual != expected:
                raise AssertionError(f"Request {i}, output {j}: served {expected} vs cold generator {actual}")
            count += 1
            if (j + 1) % 1024 == 0:
                print(f"Checked request {i} through token {j + 1}", flush=True)
        print(f"Request {i}: all {output} generated IDs matched", flush=True)
    print(f"All {count} served IDs matched the independent generator", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="JSONL from measure.py probe")
    args = parser.parse_args()
    with args.probe.open() as f:
        first = json.loads(next(f))
    if first["name"] != "staggered" or first["model"] != SERVED:
        raise ValueError("Expected Cascade staggered result on the first line")
    import ttnn

    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        generator = build_generator(mesh, None, 16, 1048576)
        try:
            pages = CascadeForCausalLM.get_max_tokens_all_users() // 128 + CascadeForCausalLM.MAX_USERS
            generator.allocate_cache(pages, 128)
            generator.prepare_traces((1,), sample=False)
            check(generator, probe_cases(), first["rows"])
        finally:
            generator.close()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
