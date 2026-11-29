# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic (Galaxy, ~5 min): what one device draw (tt/device_sampling.py DeviceSampler.sample, draw="token") costs,
at the row counts the Gumbel-coupled speculative step uses: 4 users per mesh row (a decode step, a chain depth) and
16 (a k = 3 verify / MTP-verify row family).

Printed per row count:
- the traced cost: one trace of the draw on fixed candidates, replayed REPLAYS times, the mean wall time per replay
  (event-synchronized; what the draw adds to a step's trace);
- the host cost of the step keys' write (write_step_inputs, as CoupledRows.prepare / write_chain_keys do per step);
- the eager per-op breakdown: every ttnn call inside sample() synchronized and timed, summed by op name, largest first
  (includes eager dispatch: the ranking, not the absolute traced cost).
No assertion beyond the draw running; the numbers decide which ops to fuse."""

import time
from collections import defaultdict

import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_device_sampling import PART
from models.demos.qwen38_flash_next.tt import device_sampling as ds
from models.demos.qwen38_flash_next.tt.device_sampling import DeviceSampler
from models.demos.qwen38_flash_next.tt.lm_head_topk import CANDIDATES_PER_CHIP
from models.demos.qwen38_flash_next.tt.sampling import UserParams
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE

REPLAYS = 50
PARAMS = UserParams(temperature=1.0, top_k=20, top_p=0.95, seed=7)


class _TimedTtnn:
    """ttnn with every call synchronized and timed (wall ms per op name)."""

    def __init__(self, mesh):
        self.mesh, self.times = mesh, defaultdict(float)
        self.counts = defaultdict(int)

    def __getattr__(self, name):
        attr = getattr(ttnn, name)
        if not callable(attr) or isinstance(attr, type) or name[0].isupper():
            return attr

        def timed(*args, **kwargs):
            ttnn.synchronize_device(self.mesh)
            t0 = time.perf_counter()
            out = attr(*args, **kwargs)
            ttnn.synchronize_device(self.mesh)
            self.times[name] += 1e3 * (time.perf_counter() - t0)
            self.counts[name] += 1
            return out

        return timed


def _candidates(mesh, users, g):
    rows, cols = mesh.shape
    K = CANDIDATES_PER_CHIP
    idx = torch.stack([torch.randperm(PART, generator=g)[:K] for _ in range(rows * cols * users)])
    val = torch.randn(rows * cols * users, K, generator=g).sort(dim=-1, descending=True).values * 3
    greedy = torch.zeros(rows, users, dtype=torch.int32)

    def up(x, dtype, dims, shape):
        return ttnn.from_torch(
            x.reshape(shape),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=dims),
        )

    return (
        up(idx.to(torch.int32), ttnn.uint32, (0, 1), (rows, cols, users, K)),  # chip (r, c): [1, 1, users, K]
        up(val.float(), ttnn.float32, (0, 1), (rows, cols, users, K)),
        up(greedy, ttnn.uint32, (0, None), (rows, users)),  # every chip of a row: [1, users]
    )


@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
def test_device_draw_cost_galaxy(mesh_device):
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(3)
    for users in (cols, 4 * cols):
        idx, val, greedy = _candidates(mesh_device, users, g)
        sampler = DeviceSampler(mesh_device, rows, cols, PART, tp_axis=1, users=users)
        sampler.set_requests({(r, c): PARAMS for r in range(rows) for c in range(cols)})
        positions = torch.full((rows, users), 1000, dtype=torch.long)
        sampler.write_step_inputs(positions)
        for t in sampler.sample(idx, val, greedy):  # compile
            ttnn.deallocate(t)
        ttnn.synchronize_device(mesh_device)

        t0 = time.perf_counter()
        for i in range(20):
            sampler.write_step_inputs(positions + 1 + i)
        ttnn.synchronize_device(mesh_device)
        write_ms = 1e3 * (time.perf_counter() - t0) / 20

        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        outs = sampler.sample(idx, val, greedy)
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(REPLAYS):
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        traced_ms = 1e3 * (time.perf_counter() - t0) / REPLAYS
        ttnn.release_trace(mesh_device, tid)
        for t in outs:
            ttnn.deallocate(t)

        timed = _TimedTtnn(mesh_device)
        saved = ds.ttnn
        ds.ttnn = timed
        try:
            for t in sampler.sample(idx, val, greedy):
                ttnn.deallocate(t)
        finally:
            ds.ttnn = saved
        total = sum(timed.times.values())
        print(f"DRAW users {users}: traced {traced_ms:.3f} ms per replay; key write {write_ms:.3f} ms (host); "
              f"eager {total:.2f} ms over {sum(timed.counts.values())} ops")  # fmt: skip
        for name, ms in sorted(timed.times.items(), key=lambda kv: -kv[1]):
            print(f"  DRAW users {users} op {name:28s} x{timed.counts[name]:3d}  {ms:8.3f} ms")
        for t in (idx, val, greedy, *sampler.tensors.values(), *sampler.constants.values()):
            ttnn.deallocate(t)
