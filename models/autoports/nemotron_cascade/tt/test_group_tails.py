# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare shortened grouped expert traces with independent full single-page calls."""

import os
from pathlib import Path

import torch

import ttnn

from .layer import Weights, run, upload
from .model import host_tensor, load_layer


def exercise(mesh, layer, index, hidden, length):
    # Include real rows in every boundary, interleaved with changed route sets.
    x = torch.cat(
        [hidden]
        + [
            hidden[torch.randperm(128)] + 0.12 * hidden.std() * torch.randn_like(hidden)
            for _ in range(length // 128 - 1)
        ]
    )
    original = upload(mesh, torch.zeros(4, 128, 2688), True)
    batches = []
    for rows in x.split(128):
        run(
            mesh,
            32,
            x=upload(mesh, rows, dtype=ttnn.float32),
            output=original,
            prompt_groups=True,
            shared_tail=3,
            packed_rank=False,
            **layer,
        )
        batches.append(torch.stack([ttnn.to_torch(t).reshape(128, -1) for t in ttnn.get_device_tensors(original)]))
    reference = torch.cat(batches, dim=1)
    assert torch.isfinite(reference).all() and reference.abs().sum() > 0
    inp = upload(mesh, x, dtype=ttnn.float32)
    out = upload(mesh, torch.zeros(4, length, 2688), True)
    meta = ttnn.to_device(host_tensor(mesh, torch.zeros(1, 32, dtype=torch.int32)), mesh)
    routes = ttnn.to_device(host_tensor(mesh, torch.full((length, 16), -1, dtype=torch.int32)), mesh)
    clocks = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)

    def valid(n):
        host = torch.zeros(1, 32, dtype=torch.int32)
        host[0, 2] = n
        host[0, 6] = int(n < length)
        ttnn.copy_host_to_device_tensor(host_tensor(mesh, host), meta)

    def step(debug):
        run(
            mesh,
            32,
            x=inp,
            output=out,
            metadata=meta,
            prompt_groups=True,
            packed_rank=True,
            local_relay=2,
            relay_packet=2,
            ring_finish=3,
            reader_gather=3,
            early_scatter=1,
            row_offsets=3,
            share_up=3 if layer["aux"][0].dtype == ttnn.bfloat16 else 0,
            overlap_prefix=1,
            timing=clocks if debug else None,
            routes=routes if debug else None,
            **layer,
        )

    lengths = {
        129,
        159,
        160,
        161,
        191,
        192,
        193,
        255,
        256,
        257,
        287,
        288,
        289,
        321,
        511,
        512,
        513,
        639,
        640,
        641,
        length - 33,
        length - 32,
        length - 31,
        length - 1,
        length,
    }
    traces = []
    try:
        valid(length)
        for debug in (True, False):
            step(debug)
            ttnn.synchronize_device(mesh)
            tr = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                step(debug)
            finally:
                ttnn.end_trace_capture(mesh, tr, cq_id=0)
            traces.append(tr)
        # Vary the live count after capture, including shrinking to an
        # incomplete block and returning to every row of the same buffer.
        for n in [*sorted(k for k in lengths if k <= length), 129, length]:
            valid(n)
            for tr in traces:
                ttnn.execute_trace(mesh, tr, cq_id=0, blocking=True)
                for rank, t in enumerate(ttnn.get_device_tensors(out)):
                    got = ttnn.to_torch(t).view(length, 2688)
                    torch.testing.assert_close(got[:n], reference[rank, :n], rtol=0, atol=0)
                    assert not torch.count_nonzero(got[n:])
            for t, c in zip(ttnn.get_device_tensors(routes), ttnn.get_device_tensors(clocks), strict=True):
                ids = ttnn.to_torch(t).view(length, 16)[:n, :6].long()
                assert (ids >= 0).all() and (ids < 128).all()
                assert (ids[:, 1:] > ids[:, :-1]).all()
                loads = ids.flatten().bincount(minlength=128)
                touched = int((loads > 0).sum())
                slices = int(((loads + 31) // 32).sum()) + 2 * ((n + 31) // 32)
                stats = ttnn.to_torch(c).long()[0]
                assert int(stats[20]) == slices and int(stats[22]) == touched
                assert int(stats[23]) == touched + 2 and touched + 2 <= int(stats[24]) <= slices
            print("exact tail", index, length, n, touched, slices, flush=True)
    finally:
        for tr in traces:
            ttnn.release_trace(mesh, tr)


if __name__ == "__main__":
    if os.getenv("CASCADE_LONG_TAILS", "1") != "1":
        raise ValueError("Set CASCADE_LONG_TAILS=1 for grouped tail traces")
    torch.set_num_threads(4)
    torch.manual_seed(40073)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        weights = Weights()
        hidden = torch.load(Path("/tmp/cascade-reference/short.pt"), weights_only=True, mmap=True)["hidden"]
        for index in (1, 22, 51):
            layer = load_layer(dev, weights, index, "E", 16)
            for length in (256, 512, 1024):
                exercise(dev, layer, index, hidden[index], length)
    finally:
        ttnn.close_mesh_device(dev)
