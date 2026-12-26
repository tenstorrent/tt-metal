# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Capture T128 residuals, routes, projections and mixer outputs for the tau diagnostics."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

import ttnn
from models.autoports.nemotron_cascade.tt import prompt
from models.autoports.nemotron_cascade.tt.model import Model, host_tensor


def capture(model, directory, name):
    def load(folder, stem):
        return torch.load(directory / folder / f"{stem}.pt", weights_only=True, map_location="cpu")

    tokens = load("tau-input", name)["tokens"]
    expected = load("tau-head-mixed", f"{name}-cold")
    n = tokens.numel()
    if not 33 <= n % 128 < 128 or n >= 1024:
        raise ValueError("Expected a grouped partial-page ending without bulk prompts")
    # The diagnostic reuses the exact adapter page numbering and publishes
    # at the same prompt boundary. Slot zero processes each prompt cold.
    model._table(torch.arange(1, (n + 127) // 128 + 1, dtype=torch.int32).reshape(1, -1))
    worker = model.prompt.wide
    routes = ttnn.to_device(host_tensor(model.mesh, torch.full((128, 16), -1, dtype=torch.int32)), model.mesh)
    result = {}
    dispatch = prompt.run

    def traced(*args, **kwargs):
        if kwargs.get("mode") == "MOE":
            kwargs["routes"] = routes
        return dispatch(*args, **kwargs)

    def rank_copy(tensor, cols, replicated=False):
        shards = [ttnn.to_torch(t).reshape(128, cols)[:count].clone() for t in ttnn.get_device_tensors(tensor)]
        if replicated:
            if not all(torch.equal(first, shards[0]) for first in shards[1:]):
                raise ValueError("TP ranks disagree on a replicated operand")
            return shards[0]
        return torch.stack(shards, 1)

    def observe(i, y):
        row = result.setdefault(i, {})
        mode = model.layers[i]["mode"]
        pieces = dict(residual=rank_copy(y, 2688, True))
        if mode == "MOE":
            pieces["route"] = rank_copy(routes, 16, True)[:, :6].clone()
        else:
            width = model.layers[i]["width"] * 32
            pieces["projected"] = rank_copy(worker.projections[width], width)
            pieces["mixed"] = rank_copy(worker.mixed, 1024)
        for key, tensor in pieces.items():
            if key not in row:
                row[key] = torch.empty((n, *tensor.shape[1:]), dtype=tensor.dtype)
            row[key][start : start + count] = tensor

    with patch.object(prompt, "run", traced):
        for start in range(0, n, 128):
            count = min(128, n - start)
            save = start + 128 == (n // 128) * 128
            worker.inputs(
                tokens[start : start + count].int(), start, 0, save=18 if save else 0, through=128 if save else 0
            )
            worker.forward(start + count == n, observe)
            print(f"{name} captured through {start+count}/{n}", flush=True)
    actual = model.read(32)[(n - 1) % 32].reshape(1, -1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(result) == 52
    torch.save(result, directory / f"{name}-layers.pt")
    print(f"{name} matched all {actual.numel()} adapter logits", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=192000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        model = Model(mesh, 16, 1048576, prefix_slots=128)
        try:
            model.allocate_cache(8193, 128)
            for index in (10, 5):
                capture(model, args.directory, f"tau-{index:04d}-native")
        finally:
            model.close()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
