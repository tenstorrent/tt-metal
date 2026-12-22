# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run under tt-run. Exercise real opposing sends and transits without loading weights."""

import time

import torch

import ttnn
from models.demos.common.prefill.runners import prefill_runner as runner
from models.demos.common.prefill.runners.stage_layout import StageLayout
from models.demos.common.prefill.runners.visit_plan import owner_visits
from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime, TtGlm54RuntimeConfig


class _TransportProbe(TtGlm54Runtime):
    """Use the real staging allocations. Label every shard with its input visit, segment, lane and mesh coordinate."""

    def __init__(self, mesh, plan, layout, rank):
        self.mesh_device = mesh
        self.hf_config = runner.ADAPTER.load_hf_config()
        self.plan = plan
        rows, cols = runner.GLOBAL_MESH_SHAPE
        first, stop = layout.host_rows(rank, rows)
        self.shards = range(first * cols, stop * cols)
        self.config = TtGlm54RuntimeConfig(
            num_layers=1,
            max_seq_len=81920,
            mesh_shape=runner.GLOBAL_MESH_SHAPE,
            chunk_size=runner.CHUNK_SIZE,
            mtp_levels=1,
            use_trace=True,
        )

    def indexer_indices_shape(self) -> tuple:
        return 1, 1, 160, self.hf_config.index_topk

    def capture_trace(self, caches):
        pass  # Only the socket ops are captured in this probe.

    def run_visit(self, index, lane, inputs, caches, slot, start, end, *, provided_levels):
        offset = self.generation * runner.CHUNK_SIZE
        assert (slot, start, end, provided_levels) == (lane, offset, offset + runner.CHUNK_SIZE, 1)
        visits = self.plan.visits
        if index:
            src = max(j for j in range(index) if not visits[j].transit)
            for j, t in enumerate(inputs):
                devices = ttnn.get_device_tensors(t)
                for shard in self.shards:
                    part = ttnn.to_torch(devices[shard])
                    assert (part == self._tag(src, lane, j, shard)).all(), (index, lane, j, shard)
        if index + 1 == len(visits):
            return []
        v = visits[index + 1]
        segments = [self.make_placeholder_activation(), *self._mtp_zero_ids()]
        if v.seed is not None:
            segments.append(self.make_placeholder_indices())
        if v.gate_input:
            segments.append(self.make_placeholder_activation())
        outputs = []
        for j, t in enumerate(segments):
            data = torch.cat(
                [
                    torch.full(
                        list(t.shape),
                        self._tag(index, lane, j, shard),
                        dtype=torch.float32 if not j or j == 4 else torch.int32,
                    )
                    for shard in range(self.mesh_device.get_num_devices())
                ]
            )
            outputs.append(
                ttnn.from_torch(
                    data,
                    device=self.mesh_device,
                    mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=0),
                    dtype=t.dtype,
                    layout=t.layout,
                )
            )
        return outputs

    def _tag(self, index, lane, j, shard):
        return 1 + ((self.generation * 53 + index * 37 + lane * 71 + j * 23 + shard) % 251)


def main() -> None:
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    rank = int(ttnn.distributed_context_get_rank())
    n = int(ttnn.distributed_context_get_size())
    layout = StageLayout.from_env(n)
    plan = runner.VISIT_PLAN
    if not runner.REVISITS or not runner.MTP_LEVELS:
        raise ValueError("the transport probe requires glm54_pp2 or glm54_pp8 with MTP")
    if layout.num_stages == 4 and layout.is_single_host:
        plan = owner_visits(plan.schedule, runner.ADAPTER.load_hf_config().indexer_types, (26, 33, 47), plan.depth)
    if layout.num_stages != plan.num_stages:
        raise ValueError(f"expected {plan.num_stages} stages, got {layout}")
    with runner._runner_mesh(rank, n) as mesh:
        rt = _TransportProbe(mesh, plan, layout, rank)
        io = runner._VisitIO(plan, layout, rank, rt, None, runner.CHUNK_SIZE, rt.hf_config.hidden_size)
        try:
            if rank == 0:
                io._reserve(0, [])
            io._capture(rt, None)
            # A full group at each supported depth has the same rounds as a partial group
            # of that size at maximum depth. Reuse lane zero once more after the full group.
            for generation, count in enumerate((*range(1, plan.depth + 1), 1)):
                rt.generation = generation
                offset = generation * runner.CHUNK_SIZE
                t0 = time.monotonic()
                ready, extents = {}, {}
                if rank == 0:
                    for lane in range(count):
                        ready[0, lane] = dict(
                            runner._meta_from_words([lane, offset, offset + runner.CHUNK_SIZE]), provided_levels=1
                        )
                for operations in plan.rounds(count):
                    io._step(operations, rt, None, ready, extents)
                assert not ready
                if layout.stage_of(rank) + 1 == plan.num_stages:
                    assert extents == dict.fromkeys(range(count), offset + runner.CHUNK_SIZE)
                print(f"rank {rank} checked {count} chunks in {time.monotonic()-t0:.3f}s", flush=True)
            ttnn.distributed_context_barrier()
        finally:
            io.close()
            del io, rt


if __name__ == "__main__":
    main()
