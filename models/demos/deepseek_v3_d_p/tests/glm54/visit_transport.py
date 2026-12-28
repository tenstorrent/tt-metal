# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run under tt-run. Exercise real opposing sends and transits without loading weights."""

import gc
import os
import time

import torch

import ttnn
from models.demos.common.prefill.runners import prefill_runner as runner
from models.demos.common.prefill.runners.hang_detector import TIMEOUT_ENV
from models.demos.common.prefill.runners.stage_layout import StageLayout
from models.demos.common.prefill.runners.visit_plan import owner_visits
from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime, TtGlm54RuntimeConfig


class _TransportProbe(TtGlm54Runtime):
    """Use the real staging allocations. Every element depends on its position, input visit, segment, lane, chunk and
    mesh coordinate, so a tile, shard or chunk in the wrong place shows."""

    def __init__(self, mesh, plan, layout, rank):
        self.mesh_device = mesh
        self.hf_config = runner.ADAPTER.load_hf_config()
        self.plan = plan
        rows, cols = runner.GLOBAL_MESH_SHAPE
        first, stop = layout.host_rows(rank, rows)
        self.shards = range(first * cols, stop * cols)
        # One host of each two-host stage runs late on some chunks. Its peer must wait for it without losing step.
        self.late = layout.hosts_per_stage[layout.stage_of(rank)] > 1 and stop == rows
        self.fail = None
        self.quiet = None  # outputs per visit while only the pace matters
        self.config = TtGlm54RuntimeConfig(
            num_layers=1,
            max_seq_len=81920,
            mesh_shape=runner.GLOBAL_MESH_SHAPE,
            chunk_size=runner.CHUNK_SIZE,
            mtp_levels=runner.MTP_LEVELS,
            use_trace=runner.USE_TRACE,
        )

    def indexer_indices_shape(self) -> tuple:
        return 1, 1, 160, self.hf_config.index_topk

    def capture_trace(self, caches):
        pass  # Only the socket ops are captured in this probe.

    def run_visit(self, index, lane, inputs, caches, slot, start, end, *, provided_levels):
        assert (slot, provided_levels) == (lane, runner.MTP_LEVELS) and 0 < end - start <= runner.CHUNK_SIZE
        if self.quiet is not None and index in self.quiet:
            return self.quiet[index]
        self.generation = start // runner.CHUNK_SIZE
        if (index, self.generation) == self.fail:
            raise ValueError("injected failure")
        if self.late and self.quiet is None and self.generation % 3 == 1:
            time.sleep(0.3)
        visits = self.plan.visits
        if index and self.quiet is None:
            src = max(j for j in range(index) if not visits[j].transit)
            for j, t in enumerate(inputs):
                devices = ttnn.get_device_tensors(t)
                for shard in self.shards:
                    part = ttnn.to_torch(devices[shard])
                    want = self._pattern(part.shape, src, lane, j, shard)
                    assert (part.to(want.dtype) == want).all(), (index, lane, j, shard)
        if index + 1 == len(visits):
            return []
        v = visits[index + 1]
        segments = [self.make_placeholder_activation(), *(self._mtp_zero_ids() if runner.MTP_LEVELS else ())]
        if v.seed is not None:
            segments.append(self.make_placeholder_indices())
        if v.gate_input:
            segments.append(self.make_placeholder_activation())
        outputs = []
        for j, t in enumerate(segments):
            data = torch.cat(
                [
                    self._pattern(t.shape, index, lane, j, shard).to(
                        torch.float32 if t.dtype == ttnn.bfloat16 else torch.int32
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
        if self.quiet is not None:
            self.quiet[index] = outputs
        return outputs

    def _pattern(self, shape, index, lane, j, shard):
        """Integers below 252, which BF16 holds exactly."""
        shape = list(shape)
        rows, cols = shape[-2:]
        tag = self.generation * 53 + index * 37 + lane * 71 + j * 23 + shard
        grid = torch.arange(rows, dtype=torch.int64)[:, None] * 7 + torch.arange(cols, dtype=torch.int64)
        return (1 + (tag + grid) % 251).expand(*shape)


def _check_stream(io, rt, plan, layout, rank):
    """Epochs of one chunk, a full window with late hosts, and a failure that drains before an ordinary epoch."""

    def epoch(chunks, tail=runner.CHUNK_SIZE):
        stop = max(chunks - 1, 0) * runner.CHUNK_SIZE + tail
        records = [
            dict(
                runner._meta_from_words(
                    [c % plan.depth, c * runner.CHUNK_SIZE, min((c + 1) * runner.CHUNK_SIZE, stop)]
                ),
                provided_levels=runner.MTP_LEVELS,
                status=0,
            )
            for c in range(chunks)
        ]
        records.append(dict(runner._meta_from_words([0, 0, 0]), provided_levels=0, status=runner._STREAM_END))
        source = iter(records)
        io._read_stream = lambda before_read=None: (next(source), [])
        extents = {}
        t0 = time.monotonic()
        assert io._stream_epoch(rt, None, extents)
        print(f"rank {rank} streamed {chunks} chunks in {time.monotonic()-t0:.3f}s", flush=True)
        if any(v.stage == io.stage for v in plan.visits[-1:]):
            assert max(extents.values(), default=0) == (stop if chunks else 0)

    epoch(1)
    epoch(0)
    if io.returns and io.returns.sender and rt.late:
        # Hold one host's half on the network thread. Its peer's later chunks arrive first.
        send = io.returns.sender.post

        def delayed(record, ready=None):
            slow = ready is not None and record.chunk % 4 == 2
            send(record, (lambda: (time.sleep(0.4), ready())) if slow else ready)

        io.returns.sender.post = delayed
        epoch(24, tail=1333)
        io.returns.sender.post = send
    else:
        epoch(24, tail=1333)
    # One host fails a second-pass visit. This probe has no collectives, so a peer of the same stage computes on.
    failing = len(plan.visits) * 2 // 3
    rt.fail = (failing, 5) if rank == layout.ranks_of(plan.visits[failing].stage)[-1] else None
    try:
        epoch(12)
    except RuntimeError as error:
        assert "a visit failed" in str(error), error
    else:
        raise AssertionError("the injected failure did not reach every rank")
    print(f"rank {rank} drained a failed epoch", flush=True)
    rt.fail = None
    epoch(5)
    rt.quiet = {}
    epoch(plan.depth)
    epoch(200)


def main() -> None:
    # The first epoch compiles its programs inside the watched steps.
    os.environ.setdefault(TIMEOUT_ENV, "120")
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    rank = int(ttnn.distributed_context_get_rank())
    n = int(ttnn.distributed_context_get_size())
    layout = StageLayout.from_env(n)
    plan = runner.VISIT_PLAN
    if not runner.REVISITS or runner.MTP_LEVELS > 1:
        raise ValueError("the transport probe requires glm54_pp2 or glm54_pp8 with at most one MTP level")
    if layout.num_stages == 4 and layout.is_single_host:
        plan = owner_visits(plan.schedule, runner.ADAPTER.load_hf_config().indexer_types, (26, 33, 47), plan.depth)
    if layout.num_stages != plan.num_stages:
        raise ValueError(f"expected {plan.num_stages} stages, got {layout}")
    failure = None
    print(f"rank {rank} probes MTP {runner.MTP_LEVELS} trace {int(runner.USE_TRACE)}", flush=True)
    with runner._runner_mesh(rank, n) as mesh:
        rt = _TransportProbe(mesh, plan, layout, rank)
        io = runner._VisitIO(plan, layout, rank, rt, None, runner.CHUNK_SIZE, rt.hf_config.hidden_size)
        try:
            if rank == 0:
                io._reserve(0, [])
            io._capture(rt, None)
            if plan.interval:
                # Every rank of a drained epoch fails together, so all of them can still close the mesh.
                try:
                    _check_stream(io, rt, plan, layout, rank)
                except RuntimeError as error:
                    failure = str(error)
            # A full group at each supported depth has the same rounds as a partial group
            # of that size at maximum depth. Reuse lane zero once more after the full group.
            groups = () if plan.interval else (*range(1, plan.depth + 1), 1)
            for generation, count in enumerate(groups):
                offset = generation * runner.CHUNK_SIZE
                t0 = time.monotonic()
                ready, extents = {}, {}
                if rank == 0:
                    for lane in range(count):
                        ready[0, lane] = dict(
                            runner._meta_from_words([lane, offset, offset + runner.CHUNK_SIZE]),
                            provided_levels=runner.MTP_LEVELS,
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
            gc.collect()
    if failure:
        raise RuntimeError(failure)


if __name__ == "__main__":
    main()
