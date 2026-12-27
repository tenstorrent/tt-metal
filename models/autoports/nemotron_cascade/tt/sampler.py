# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full-vocabulary TP4 nucleus sampling on the device.

One 8x8 worker grid per chip. At B1, each worker scores 512 local IDs and
the ranks exchange only reduction results. At B2 both processors sample
one row in parallel over the same local shards. Optionally B4 reuses
both lanes for its second pair. At larger widths each worker
scores 2,048 contiguous token IDs. Two fabric links replicate active logits
and each rank draws one quarter of the rows with a counter-based RNG and
stable ID ordering, then multicasts the selected IDs. The next decode cannot multicast
new logits into the receiver until its preceding layers have synchronized all
four ranks. Standalone tests synchronize after each launch for the same reason.
"""

import math
import os
import secrets
import statistics
import time
from pathlib import Path

import torch

import ttnn

KERNELS = Path(__file__).parent / "kernels"


def _grid(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _host(mesh, x):
    return ttnn.from_torch(
        x.contiguous(),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _params(temperature, top_p, seeds):
    table = torch.zeros(16, 4, dtype=torch.int64)
    for i, (t, p, seed) in enumerate(zip(temperature, top_p, seeds, strict=True)):
        if seed is None or seed == -1:
            seed = secrets.randbits(64)
        if t < 0 or not 0 < p <= 1:
            raise ValueError("Invalid sampling parameters")
        scale = 0 if t == 0 else min(0xFFFFFFFF, max(1, round(math.log2(math.e) * 65536 / t)))
        table[i] = torch.tensor(
            [
                scale,
                max(1, round(p * (1 << 24))),
                seed & 0xFFFFFFFF,
                (seed >> 32) & 0xFFFFFFFF,
            ]
        )
    return table.to(torch.int32).reshape(1, -1)


class Sampler:
    def __init__(
        self,
        mesh,
        *,
        shard_vocab=True,
        profile=False,
        fast_peak=True,
        owner_only=True,
        bank_lut=True,
        histogram="fused",
        parallel_rows=True,
        row_lut=None,
        logit_center=0,
    ):
        if tuple(mesh.shape) != (1, 4) or ttnn.get_tt_fabric_max_payload_size_bytes() < 4096:
            raise ValueError("Expected TP4 ring with at least 4096-byte packets")
        self.mesh = mesh
        if logit_center not in (0, 20, 24):
            raise ValueError("Invalid logit center for sampling")
        self.logit_center = logit_center
        self.workers = _grid(0, 0, 7, 7)
        self.helpers = [ttnn.CoreCoord(10, i) for i in range(2)]
        self.all_cores = self.workers.merge(_grid(10, 0, 10, 1))
        self.coords = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(i, i)) for i in range(8)]
        self.targets = [mesh.worker_core_from_logical_core(c) for c in self.helpers]
        if histogram not in ("multicast", "scatter", "fused"):
            raise ValueError("Invalid histogram mode")
        self.histogram = histogram
        self.parallel_rows = parallel_rows
        self.row_lut = os.getenv("CASCADE_SAMPLER_ROW_LUT", "1") == "1" if row_lut is None else row_lut
        # One serving profile, still individually overridable for probes.
        # Group maxima only helped on the longer, rank-owned scans.
        fast = os.getenv("CASCADE_FAST_SAMPLER", "1") == "1"
        bounds = os.getenv("CASCADE_SINGLETON_BOUND", "1,2,4,6,8,16" if fast else "")
        self.singleton_bound = {int(b) for b in bounds.split(",") if b}
        if not self.singleton_bound.issubset((1, 2, 4, 6, 8, 16)):
            raise ValueError("CASCADE_SINGLETON_BOUND expects a subset of 1,2,4,6,8,16")
        self.groups = {int(b) for b in os.getenv("CASCADE_SAMPLE_GROUPS", "6,8,16" if fast else "").split(",") if b}
        if not self.groups.issubset((1, 2, 4, 6, 8, 16)):
            raise ValueError("Unsupported grouped sampling batch")
        self.counted = os.getenv("CASCADE_COUNT_KEYS", "1" if fast else "0") == "1"
        self.near_peak = os.getenv("CASCADE_NEAR_PEAK", "0") == "1"
        self.narrow = os.getenv("CASCADE_NARROW_SAMPLER", "1") == "1"
        self.owner_only = owner_only
        self.bank_lut = bank_lut
        width = 256 if owner_only else 1024
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.workers, (32, width), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.recv = ttnn.empty(
            [1, 1, 32, 64 * width],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=mem,
        )
        self.sem = ttnn.create_global_semaphore(mesh, self.workers, 0)
        self.timing = ttnn.to_device(_host(mesh, torch.zeros(64, 32, dtype=torch.int32)), mesh) if profile else None
        self.shard_vocab = shard_vocab
        self.fast_peak = fast_peak
        self.alt_sem = ttnn.create_global_semaphore(mesh, self.workers, 0) if shard_vocab else None
        self.shard_pair = shard_vocab and parallel_rows and os.getenv("CASCADE_SHARD_PAIR", "1") == "1"
        self.sharded_batches = set()
        if shard_vocab and parallel_rows:
            self.sharded_batches = {
                int(b) for b in os.getenv("CASCADE_SHARD_ROWS", "4" if fast else "").split(",") if b
            }
            if not self.sharded_batches.issubset((4, 6, 8)):
                raise ValueError("CASCADE_SHARD_ROWS expects a subset of 4,6,8")
            if self.shard_pair:
                self.sharded_batches.add(2)
        if self.sharded_batches:
            self.partner_gates = [ttnn.create_global_semaphore(mesh, self.workers, 0) for _ in range(2)]
        self.params = ttnn.to_device(_host(mesh, _params([0.0] * 16, [1.0] * 16, [0] * 16)), mesh)
        table = torch.exp2(-torch.arange(4096, dtype=torch.float64) / 4096).mul(1 << 31).round().long().int()
        self.lut = ttnn.to_device(_host(mesh, table.expand(8 if bank_lut else 1, -1)), mesh)
        self.programs = {}
        self.prompt_capture = None

    def set_params(self, temperature, top_p, seeds):
        ttnn.copy_host_to_device_tensor(_host(self.mesh, _params(temperature, top_p, seeds)), self.params)

    def capture_prompt(self, logits, ids, meta):
        """Capture the warmed B1 selector on the same buffers used by decode.

        The caller owns the trace and releases it with the model's other traces.
        """
        key = (1, logits.buffer_address(), ids.buffer_address(), meta.buffer_address())
        if self.prompt_capture is not None or key not in self.programs:
            raise RuntimeError("Capture the prompt sampler once after warming B1")
        ttnn.copy_host_to_device_tensor(_host(self.mesh, torch.full((1, 32), -1, dtype=torch.int32)), meta)
        ttnn.synchronize_device(self.mesh)
        trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            self.run(logits, ids, meta, 1)
        finally:
            ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
        self.prompt_capture = (logits, ids, meta, trace)
        return trace

    def sample_prompt(self, logits, ids, meta, row, position, temperature, top_p, seed):
        """Sample a single requested row using the warmed B1 program.

        The prompt invalidates resident decode metadata but does not replace
        the separate decode parameter table. The first decode after prefill
        reloads metadata and token IDs under the plugin's explicit contract.
        """
        if not self.shard_vocab or not 0 <= row < 32 or not 0 <= position < 1048576:
            raise ValueError("Expected a valid prompt row and the TP4 sharded sampler")
        state = torch.full((1, 32), -1, dtype=torch.int32)
        state[0, 0] = 0x10000 | row
        state[0, 1] = position
        state[0, 2:6] = _params([temperature], [top_p], [seed])[0, :4]
        ttnn.copy_host_to_device_tensor(_host(self.mesh, state), meta)
        if self.prompt_capture is None:
            self.run(logits, ids, meta, 1)
        else:
            x, y, z, trace = self.prompt_capture
            if x is not logits or y is not ids or z is not meta:
                raise ValueError("Cannot replace a captured sampler buffer")
            ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
        return self.read(ids, 1)[0, 0]

    def _sender(self, program, rank, link, batch, ids):
        pair = batch in self.sharded_batches
        sharded = (self.shard_vocab and batch == 1) or pair
        first, second = self.partner_gates if pair and link else (self.sem, self.alt_sem)
        core = self.helpers[link]
        rt = ttnn.RuntimeArgs()
        rt[core.x][core.y] = [
            self.recv.buffer_address() + (8192 * link if pair else 0),
            ttnn.get_global_semaphore_address(first),
            self.coords[0 if sharded else rank * 2 + link].y,
            *[p.x for p in self.coords],
            link,
            rank,
            (ttnn.get_global_semaphore_address(second) if sharded else ids.buffer_address()),
            self.targets[0].x,
            self.targets[0].y,
        ]
        defines = [("BATCH_SIZE", str(batch))]
        if self.fast_peak:
            defines.append(("FAST_PEAK", "1"))
            if batch in self.singleton_bound:
                defines.append(("BOUND_SUM", "1"))
                if self.logit_center:
                    defines.append(("LOGIT_CENTER", str(self.logit_center)))
        if not sharded and self.owner_only and (batch > 4 or (self.narrow and batch == 4)):
            defines.append(("OWNER_ONLY", "1"))
        program.kernels = [
            *program.kernels,
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / ("sample_shard_sender.hpp" if sharded else "sample_sender.hpp")),
                core_ranges=_grid(core.x, core.y, core.x, core.y),
                defines=defines,
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                ),
            ),
        ]
        fabric = []
        for delta in (1, -1):
            fabric.append(1)
            fabric.extend(
                ttnn.setup_fabric_connection(
                    mesh_device=self.mesh,
                    src_fabric_node_id=self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, rank)),
                    dst_fabric_node_id=self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, (rank + delta) % 4)),
                    link_idx=link,
                    program_descriptor=program,
                    worker_core=core,
                )
            )
        program.kernels[len(program.kernels) - 1].runtime_args[core.x][core.y].extend(fabric)

    def _program(self, logits, ids, meta, batch):
        def cb(index, grid, kb):
            fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=2048)
            return ttnn.CBDescriptor(total_size=1024 * kb, core_ranges=grid, format_descriptors=[fmt])

        pair = batch in self.sharded_batches
        cbs = [cb(0, self.all_cores, 128 if pair else 32 * batch), cb(1, self.all_cores, 128)]
        parallel = pair or (self.parallel_rows and (batch == 16 or (self.narrow and batch in (6, 8))))
        sem = [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, self.all_cores, 0) for i in range(6 if parallel else 5)
        ]
        args = [x.buffer_address() for x in [logits, ids, meta, self.params, self.lut, self.recv]]
        args.append(ttnn.get_global_semaphore_address(self.sem))
        args.extend(p.x + (p.y << 8) for p in self.coords + self.targets)
        rt = ttnn.RuntimeArgs()
        for i in range(64):
            rt[i % 8][i // 8] = [i, *args]
        sharded = (self.shard_vocab and batch == 1) or pair
        defines = [("BATCH_SIZE", str(batch))]
        if batch in self.groups:
            defines.append(("SAMPLE_GROUPS", "1"))
        if sharded:
            defines.append(("SHARD_VOCAB", "1"))
        if self.timing is not None:
            defines.append(("SAMPLE_PROFILE", "1"))
        if self.fast_peak:
            defines.append(("FAST_PEAK", "1"))
            if batch in self.singleton_bound:
                defines.append(("BOUND_SUM", "1"))
                if self.logit_center:
                    defines.append(("LOGIT_CENTER", str(self.logit_center)))
        if not sharded and self.owner_only and (batch > 4 or (self.narrow and batch == 4)):
            defines.append(("OWNER_ONLY", "1"))
        if self.bank_lut:
            defines.append(("BANK_LUT", "1"))
        if self.histogram != "multicast":
            defines.append(("SCATTER_BINS", "1"))
        if self.histogram == "fused":
            defines.append(("FUSE_HISTOGRAM", "1"))
        if not sharded and batch in (4, 6, 8, 16):
            if self.counted and self.histogram == "fused":
                defines.append(("COUNT_KEYS", "1"))
            else:
                if self.near_peak and self.histogram == "fused":
                    defines.append(("NEAR_PEAK", "1"))
                if self.row_lut:
                    defines.append(("ROW_LUT", "1"))
        if parallel:
            defines.append(("PARALLEL_ROWS", "1"))
        worker = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "sample_worker.hpp"),
            core_ranges=self.workers,
            defines=defines,
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        kernels = [worker]
        if parallel:
            companion_defines = [d for d in defines if d[0] != "SAMPLE_PROFILE"]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNELS / "sample_worker.hpp"),
                    core_ranges=self.workers,
                    defines=[*companion_defines, ("SAMPLE_COMPANION", "1")],
                    runtime_args=rt,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                    ),
                )
            )
        mesh_program = ttnn.MeshProgramDescriptor()
        for rank in range(4):
            program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sem, cbs=cbs)
            for i in range(64):
                for worker_index in range(len(kernels)):
                    program.kernels[worker_index].runtime_args[i % 8][i // 8].append(rank)
                if sharded:
                    program.kernels[0].runtime_args[i % 8][i // 8].append(
                        ttnn.get_global_semaphore_address(self.alt_sem)
                    )
                if pair:
                    # NCRISC has its own receiver gates. Both workers use
                    # the same physical tensor, split into 8 KiB halves.
                    partner = program.kernels[1].runtime_args[i % 8][i // 8]
                    partner[6] += 8192
                    partner[7] = ttnn.get_global_semaphore_address(self.partner_gates[0])
                    partner.append(ttnn.get_global_semaphore_address(self.partner_gates[1]))
                if self.timing is not None:
                    program.kernels[0].runtime_args[i % 8][i // 8].append(self.timing.buffer_address())
            if pair:
                del partner  # Last borrowed row, before the kernel vector grows.
            for link in range(1 if sharded and not pair else 2):
                self._sender(program, rank, link, batch, ids)
            coord = ttnn.MeshCoordinate(0, rank)
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = program
        return mesh_program

    def run(self, logits, ids, meta, batch):
        if not 1 <= batch <= 16:
            raise ValueError("Sampler accepts 1..16 rows")
        key = (
            batch,
            logits.buffer_address(),
            ids.buffer_address(),
            meta.buffer_address(),
        )
        if key not in self.programs:
            self.programs[key] = self._program(logits, ids, meta, batch)
        ttnn.generic_op([logits, self.params, self.lut, ids, meta], self.programs[key])
        return ids

    @staticmethod
    def read(ids, batch):
        return ttnn.to_torch(ttnn.get_device_tensors(ids)[0]).reshape(-1)[:batch].long().reshape(-1, 1)


def random_u32(seed, pos):
    x, y, k = pos, (seed >> 32) & 0xFFFFFFFF, seed & 0xFFFFFFFF
    for _ in range(10):
        value = x * 0xD256D193
        x, y = (value >> 32) ^ k ^ y, value & 0xFFFFFFFF
        k = (k + 0x9E3779B9) & 0xFFFFFFFF
    return x


def oracle(logits, temp, p, seed, pos):
    if temp == 0:
        return logits.argmax().item()
    prob = (logits.double() / temp).softmax(-1)
    ordered = prob.argsort(descending=True, stable=True)
    crossing = torch.searchsorted(prob[ordered].cumsum(0), torch.tensor(p, dtype=torch.float64)).item()
    prob[ordered[crossing + 1 :]] = 0
    target = prob.sum() * (random_u32(seed, pos) / (1 << 32))
    return torch.searchsorted(prob.cumsum(0), target, right=True).item()


def profile_steps(sampler, batch):
    # Each rank keeps the final sampled row on that rank. Index 2..3 includes
    # the first three rows when all 16 users are active. The final exchange
    # and the ID write execute only on core 0, the local root.
    stamps = torch.stack([ttnn.to_torch(d).long() for d in ttnn.get_device_tensors(sampler.timing)])
    labels = ["load", "ready", "prior", "find_max", "reduce_max", "weights"]
    for i in range(3):
        labels.extend(f"{name}_{i}" for name in ("hist", "multicast", "sum", "merge"))
    labels.extend(["count", "gather", "owner", "select", "token", "write"])
    delta = stamps[:, :, :25].diff(dim=2) % (1 << 32)
    for r in range(4):
        print(f"B{batch} root {r} cycles", dict(zip(labels, delta[r, 0].tolist(), strict=True)))
    print(
        f"B{batch} median worker cycles",
        dict(zip(labels, delta.flatten(0, 1).median(dim=0).values.tolist(), strict=True)),
    )


def probe(
    mesh,
    repeat=False,
    shard_vocab=True,
    profile=False,
    fast_peak=True,
    owner_only=True,
    bank_lut=True,
    histogram="fused",
    parallel_rows=True,
    row_lut=None,
    small_batches=False,
):
    sampler = Sampler(
        mesh,
        shard_vocab=shard_vocab,
        profile=profile,
        fast_peak=fast_peak,
        owner_only=owner_only,
        bank_lut=bank_lut,
        histogram=histogram,
        parallel_rows=parallel_rows,
        row_lut=row_lut,
    )
    reference = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)
    scores = reference["logits"].bfloat16()
    by_peak = scores.float().softmax(-1).amax(-1).argsort()
    rows = scores[by_peak[::8][:16]].clone()
    rows[2] = 0
    rows[3, 65535:65537] = 100
    if repeat:
        rows[:] = rows[0].clone()
    scores = torch.zeros(4, 32, 32768, dtype=torch.bfloat16)
    scores[:, :16] = rows.view(16, 4, 32768).transpose(0, 1)
    scores[:, 16:] = scores[:, :16].flip(1)
    logits = ttnn.from_torch(
        scores,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        device=mesh,
    )
    ids = ttnn.to_device(_host(mesh, torch.zeros(1, 16, dtype=torch.int32)), mesh)
    state = torch.stack((torch.arange(16), torch.arange(16) + 123), dim=1).int().reshape(1, -1)
    if repeat:
        state[0, 1::2] = 37
    meta = ttnn.to_device(_host(mesh, state), mesh)
    cases = [(1, 1), (1, 0), (16, 16), (16, 9), (16, 2), (16, 1), (16, 0)]
    if small_batches:
        cases.extend((b, n) for b in (2, 4, 6, 8) for n in (b, b - 1, 1, 0))
    initial = state.clone()
    for batch, active in cases:
        state.copy_(initial)
        if active < batch:
            state[0, 2 * active :] = -1
        for greedy in (True, False):
            print(f"Testing sampler B{batch} active={active} greedy={greedy}")
            temperatures = [0.0 if greedy else 1.0] * batch
            ps = [0.95] * batch
            seeds = [(1 << 60) + i for i in range(batch)]
            if repeat:
                seeds = [0] * batch
                temperatures = [0.0 if greedy else 0.9] * batch
            sampler.set_params(temperatures, ps, seeds)
            ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
            sampler.run(logits, ids, meta, batch)
            ttnn.synchronize_device(mesh)

            def check(n):
                gold = torch.tensor(
                    [
                        (
                            oracle(
                                rows[i],
                                temperatures[i],
                                ps[i],
                                seeds[i],
                                int(state[0, 2 * i + 1]) + n - 1,
                            )
                            if i < active
                            else 0
                        )
                        for i in range(batch)
                    ]
                )
                print("expected", gold.tolist())
                for r, dev in enumerate(ttnn.get_device_tensors(ids)):
                    page = ttnn.to_torch(dev).reshape(-1).long()
                    result = page[:batch]
                    print(r, result.tolist())
                    torch.testing.assert_close(result, gold, rtol=0, atol=0)
                    assert page.shape == (16,)
                    assert not page[active:].count_nonzero(), (r, batch, active, page)
                target = state.clone()
                target[0, 1 : active * 2 : 2] += n
                for dev in ttnn.get_device_tensors(meta):
                    torch.testing.assert_close(ttnn.to_torch(dev), target, rtol=0, atol=0)

            check(1)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                sampler.run(logits, ids, meta, batch)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            ttnn.synchronize_device(mesh)
            ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
            ttnn.synchronize_device(mesh)
            start = time.perf_counter()
            for _ in range(20):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            print(
                f"B{batch} active={active} greedy={greedy} blocking replay us={(time.perf_counter()-start)*50000:.2f}"
            )
            check(20)
            if profile and not greedy and active == batch:
                profile_steps(sampler, batch)
            ttnn.release_trace(mesh, trace)

    if small_batches and not repeat:
        for mask in (1, 2, 3):
            for temperatures, ps in [
                ([0.0, 1.0], [0.95, 0.95]),
                ([1.0, 0.0], [0.95, 0.95]),
                ([1.0, 1.0], [1.0e-6, 0.95]),
                ([1.0, 1.0], [0.95, 1.0e-6]),
            ]:
                seeds = [(1 << 60) + 5, 137]
                sampler.set_params(temperatures, ps, seeds)
                state.fill_(-1)
                expected = torch.zeros(2, dtype=torch.long)
                for row in range(2):
                    if mask & (1 << row):
                        state[0, 2 * row] = 14 - row
                        state[0, 2 * row + 1] = 117 + row
                        expected[row] = oracle(rows[row], temperatures[row], ps[row], seeds[row], 117 + row)
                ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
                sampler.run(logits, ids, meta, 2)
                ttnn.synchronize_device(mesh)
                updated = state.clone()
                pos = updated[0, 1::2]
                pos[pos >= 0] += 1
                for device, dmeta in zip(ttnn.get_device_tensors(ids), ttnn.get_device_tensors(meta), strict=True):
                    torch.testing.assert_close(ttnn.to_torch(device).flatten()[:2].long(), expected, atol=0, rtol=0)
                    torch.testing.assert_close(ttnn.to_torch(dmeta), updated, atol=0, rtol=0)
        print("B2 mixed greedy, singleton, full nucleus and padding passed")
        for b in (4, 6, 8):
            for rotation in range(8):
                temps = [float((i + rotation) % 3 != 0) for i in range(b)]
                ps = [0.95 if (i + rotation) % 4 < 2 else 1.0e-6 for i in range(b)]
                seeds = [(1 << 59) + i * 7 for i in range(b)]
                state.fill_(-1)
                expected = torch.zeros(b, dtype=torch.long)
                for i in range(b):
                    if (rotation + i) % 5:
                        state[0, i * 2 : i * 2 + 2] = torch.tensor([15 - i, 72 + i + rotation])
                        expected[i] = oracle(rows[i], temps[i], ps[i], seeds[i], 72 + i + rotation)
                sampler.set_params(temps, ps, seeds)
                ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
                sampler.run(logits, ids, meta, b)
                ttnn.synchronize_device(mesh)
                pos = state[0, 1::2]
                pos[pos >= 0] += 1
                for device, dmeta in zip(ttnn.get_device_tensors(ids), ttnn.get_device_tensors(meta), strict=True):
                    torch.testing.assert_close(ttnn.to_torch(device).flatten()[:b].long(), expected, atol=0, rtol=0)
                    torch.testing.assert_close(ttnn.to_torch(dmeta), state, atol=0, rtol=0)
            print(f"B{b} mixed row rotations passed")
    if parallel_rows and not repeat:
        temperatures = [0.0 if i % 3 == 0 else 1.0 for i in range(16)]
        seeds = [(1 << 60) + i for i in range(16)]
        sampler.set_params(temperatures, [0.95] * 16, seeds)
        for mask in (0xF0F0, 0x0F0F, 0xAA55, 0x1991):
            state.fill_(-1)
            expected = torch.zeros(16, dtype=torch.long)
            for row in range(16):
                if mask & (1 << row):
                    state[0, 2 * row] = 15 - row
                    state[0, 2 * row + 1] = 123 + row
                    expected[row] = oracle(rows[row], temperatures[row], 0.95, seeds[row], 123 + row)
            ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
            sampler.run(logits, ids, meta, 16)
            ttnn.synchronize_device(mesh)
            updated = state.clone()
            pos = updated[0, 1::2]
            pos[pos >= 0] += 1
            for device, dmeta in zip(ttnn.get_device_tensors(ids), ttnn.get_device_tensors(meta), strict=True):
                torch.testing.assert_close(ttnn.to_torch(device).flatten().long(), expected, atol=0, rtol=0)
                torch.testing.assert_close(ttnn.to_torch(dmeta), updated, atol=0, rtol=0)
            print(f"Parallel B16 mask={mask:#x} greedy and nucleus passed")
    if shard_vocab and not repeat:
        sampler.set_params([0.0], [1.0], [0])
        for traced in (False, True):
            samples = {0.0: [], 1.0: []}
            if traced:
                trace = sampler.capture_prompt(logits, ids, meta)
            try:
                for row in range(32):
                    prompt = scores[:, row].flatten()
                    seed = (1 << 62) + row
                    for temperature in (0.0, 1.0):
                        start = time.perf_counter_ns()
                        token = sampler.sample_prompt(logits, ids, meta, row, 1024 + row, temperature, 0.95, seed)
                        samples[temperature].append((time.perf_counter_ns() - start) / 1000)
                        ttnn.synchronize_device(mesh)
                        assert token.item() == oracle(prompt, temperature, 0.95, seed, 1024 + row), (
                            row,
                            temperature,
                            token,
                        )
                for temp, trials in samples.items():
                    print(
                        f"Prefill traced={traced} T={temp} submit through ID read median us={statistics.median(trials):.2f}"
                    )
            finally:
                if traced:
                    sampler.prompt_capture = None
                    ttnn.release_trace(mesh, trace)
        ttnn.copy_host_to_device_tensor(_host(mesh, torch.zeros_like(state)), meta)
        sampler.run(logits, ids, meta, 1)
        assert sampler.read(ids, 1).item() == rows[0].argmax().item()
        print("Prefill greedy and nucleus exact on every tile row, resident greedy draw preserved")
        # Equal logits put the top-p boundary inside the tied IDs on rank 3.
        # Check draws from all four ranks across the CDF.
        uniform = torch.zeros_like(scores)
        shared = ttnn.from_torch(
            uniform,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            device=mesh,
        )
        state.fill_(-1)
        state[0, :2] = torch.tensor([0, 1])
        seeds = {}
        for seed in range(128):
            bucket = (random_u32(seed, 1) * 124519) >> 32
            seeds.setdefault(bucket // 32768, seed)
        assert len(seeds) == 4
        for owner, seed in sorted(seeds.items()):
            gold = oracle(uniform[0, 0].repeat(4), 1.0, 0.95, seed, 1)
            assert gold // 32768 == owner
            sampler.set_params([1.0], [0.95], [seed])
            ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
            sampler.run(shared, ids, meta, 1)
            for dev in ttnn.get_device_tensors(ids):
                assert ttnn.to_torch(dev).reshape(-1)[0].item() == gold
            print("B1 uniform boundary owner", owner, "token", gold)
        if fast_peak:
            for p in (1 / 131072, 1 / 131072 + 1 / (1 << 24), 1 / 131072):
                # Exactly one retained tied ID, then two, then one again.
                seed = seeds[3]
                gold = oracle(uniform[0, 0].repeat(4), 1.0, p, seed, 1)
                sampler.set_params([1.0], [p], [seed])
                ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
                sampler.run(shared, ids, meta, 1)
                for dev in ttnn.get_device_tensors(ids):
                    assert ttnn.to_torch(dev).reshape(-1)[0].item() == gold
                print("B1 uniform exact Q40 threshold", p, "token", gold)
            peak_rows = torch.zeros_like(scores)
            peak_rows[3, 0, 31001] = 120
            peak = ttnn.from_torch(
                peak_rows,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                device=mesh,
            )
            sampler.set_params([1.0], [0.95], [47])
            ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
            sampler.run(peak, ids, meta, 1)
            ttnn.synchronize_device(mesh)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                sampler.run(peak, ids, meta, 1)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            ttnn.synchronize_device(mesh)
            ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
            ttnn.synchronize_device(mesh)
            start = time.perf_counter()
            for _ in range(100):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            print(f"B1 single-token nucleus replay us={(time.perf_counter()-start)*10000:.2f}")
            for dev in ttnn.get_device_tensors(ids):
                assert ttnn.to_torch(dev).reshape(-1)[0].item() == 3 * 32768 + 31001
            for dev in ttnn.get_device_tensors(meta):
                assert ttnn.to_torch(dev).reshape(-1)[1].item() == 101
            ttnn.release_trace(mesh, trace)
        state.fill_(-1)
        ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
        sampler.run(shared, ids, meta, 1)
        for dev in ttnn.get_device_tensors(ids):
            assert ttnn.to_torch(dev).reshape(-1)[0].item() == 0
        print("B1 all padding skipped")


def benchmark_rows(mesh, path):
    """Compare real agentic distributions and exact near/far threshold boundaries."""
    sampler = Sampler(mesh)
    pool = torch.load(path, mmap=True, weights_only=True)["logits"].reshape(-1, 131072)
    if pool.shape[0] < 256:
        raise ValueError("Provide at least 256 FP32 logits rows")
    selected = pool[torch.linspace(0, len(pool) - 1, 256).long()].bfloat16().reshape(16, 16, 131072)
    # Adjacent sides of the near-peak boundary, positive and negative.
    # Every worker except the peak owner has 2,048 tied lower keys.
    edge = torch.empty((16, 131072), dtype=torch.bfloat16)
    for i, values in enumerate(edge):
        sign = 1 if i % 4 < 2 else -1
        gap = (62 + i % 2) / 128
        values.fill_(1.75 - gap if sign > 0 else -1.25 - gap)
        values[((i // 4 + i) % 4) * 32768 + i * 89] = 1.75 if sign > 0 else -1.25
    timings = {b: [] for b in (1, 2, 4, 6, 8, 16)}
    ids = ttnn.to_device(_host(mesh, torch.zeros(1, 16, dtype=torch.int32)), mesh)
    state = torch.stack((torch.arange(16), torch.arange(16) + 97), dim=1).int().reshape(1, -1)
    meta = ttnn.to_device(_host(mesh, state), mesh)
    seeds = [(1 << 60) + i * 981 for i in range(16)]
    sampler.set_params([1.0] * 16, [0.95] * 16, seeds)
    repeat = 12
    for index, rows in enumerate([edge, *selected]):
        scores = torch.zeros(4, 32, 32768, dtype=torch.bfloat16)
        scores[:, :16] = rows.view(16, 4, 32768).transpose(0, 1)
        logits = ttnn.from_torch(
            scores,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            device=mesh,
        )
        expected = torch.tensor([oracle(row, 1.0, 0.95, seeds[i], 97 + i + repeat - 1) for i, row in enumerate(rows)])
        for batch in timings:
            ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
            sampler.run(logits, ids, meta, batch)
            ttnn.synchronize_device(mesh)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                sampler.run(logits, ids, meta, batch)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            ttnn.synchronize_device(mesh)
            ttnn.copy_host_to_device_tensor(_host(mesh, state), meta)
            ttnn.synchronize_device(mesh)
            start = time.perf_counter()
            for _ in range(repeat):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            elapsed = 1e6 * (time.perf_counter() - start) / repeat
            ttnn.release_trace(mesh, trace)
            if index:
                timings[batch].append(elapsed)
            target = state.clone()
            target[0, 1 : batch * 2 : 2] += repeat
            for result, positions in zip(ttnn.get_device_tensors(ids), ttnn.get_device_tensors(meta), strict=True):
                torch.testing.assert_close(
                    ttnn.to_torch(result).flatten()[:batch].long(), expected[:batch], atol=0, rtol=0
                )
                torch.testing.assert_close(ttnn.to_torch(positions), target, atol=0, rtol=0)
        if not index:
            print("Exact positive and negative BF16 threshold at 62/63 keys below max, every rank")
        del logits
    for batch, times in timings.items():
        print(
            f"Agentic B{batch} mean us={statistics.mean(times):.2f} median us={statistics.median(times):.2f} times",
            [round(t, 2) for t in times],
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-vocab", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--fast-peak", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--owner-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bank-lut", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--histogram", choices=("multicast", "scatter", "fused"), default="fused")
    parser.add_argument("--parallel-rows", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--row-lut", action=argparse.BooleanOptionalAction)
    parser.add_argument("--small-batches", action="store_true")
    parser.add_argument("--agent-logits", type=Path)
    opts = parser.parse_args()
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        probe(
            mesh,
            shard_vocab=opts.shard_vocab,
            profile=opts.profile,
            fast_peak=opts.fast_peak,
            owner_only=opts.owner_only,
            bank_lut=opts.bank_lut,
            histogram=opts.histogram,
            parallel_rows=opts.parallel_rows,
            row_lut=opts.row_lut,
            small_batches=opts.small_batches,
        )
        print("Identical seed, position, and logits across every active row")
        probe(
            mesh,
            repeat=True,
            shard_vocab=opts.shard_vocab,
            profile=opts.profile,
            fast_peak=opts.fast_peak,
            owner_only=opts.owner_only,
            bank_lut=opts.bank_lut,
            histogram=opts.histogram,
            parallel_rows=opts.parallel_rows,
            row_lut=opts.row_lut,
            small_batches=opts.small_batches,
        )
        if opts.agent_logits is not None:
            benchmark_rows(mesh, opts.agent_logits)
    finally:
        ttnn.close_mesh_device(mesh)
