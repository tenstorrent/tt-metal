# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Attach TP4 multicast and reduction to the last projection of a Cascade block.

Each worker publishes its active faces to one of two x=10 helpers. Each
helper sends its local slot to its three ring peers while receiving their slots
at the same addresses. A separate global semaphore counts arriving packets on
each helper, including packets that beat the destination program's launch.
Alternate site 0 and 1 across the 52 layers. Before a sender can reuse site 0
it must have received a site 1 packet from every peer, which those peers can
only have sent after consuming site 0. Retain the Collective across traces.
"""

import argparse
import os
import statistics
import time
from pathlib import Path

import torch

import ttnn

KERNELS = Path(__file__).parent / "kernels"


def _grid(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _cb(index, count, fp32=False):
    size = 4096 if fp32 else 2048
    fmt = ttnn.CBFormatDescriptor(
        buffer_index=index, data_format=ttnn.float32 if fp32 else ttnn.bfloat16, page_size=size
    )
    return ttnn.CBDescriptor(total_size=size * count, core_ranges=_grid(0, 0, 9, 9), format_descriptors=[fmt])


class CollectivePool:
    """The two alternating receive sites use disjoint x=10 helpers or offsets."""

    def __init__(self, mesh, rows=32, prompt_pairs=False, *, stripe_pairs=None, worker_pairs=None, fp32_partials=None):
        self.mesh = mesh
        self.rows = rows
        self.prompt_pairs = prompt_pairs
        # The first four helpers retain their decode addresses and roles.
        count = 10 if prompt_pairs else 4
        self.helpers = [ttnn.CoreCoord(10, y) for y in range(count)]
        self.targets = [mesh.worker_core_from_logical_core(c) for c in self.helpers]
        if stripe_pairs is None:
            stripe_pairs = os.getenv("CASCADE_TP_PAIR_STRIPE", "0") == "1"
        if worker_pairs is None:
            worker_pairs = os.getenv("CASCADE_TP_WORKER_PAIRS", "0" if stripe_pairs else "1") == "1"
        worker_pairs = prompt_pairs and worker_pairs
        if fp32_partials is None:
            fp32_partials = os.getenv("CASCADE_TP_FP32", "1") == "1"
        if fp32_partials and not worker_pairs:
            raise ValueError("FP32 partials require paired workers")
        self.fp32_partials = fp32_partials
        # A worker inbox aliases no static CBs. Extending the same L1 shard
        # to the worker grid retains the helper-only address and stride.
        grid = _grid(0 if worker_pairs else 10, 0, 10, count - 1)
        pages = (4 * 42 * 64 * rows + 2047) // 2048
        memory = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, (32, 32 * pages), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.buf = ttnn.empty(
            [1, 1, 32, (110 if worker_pairs else count) * pages * 32],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=memory,
        )
        self.sem = ttnn.create_global_semaphore(mesh, grid, 0)
        # An odd sender uses its partner's site. Its arrival counter must
        # survive a packet beating the local launch, just like the first.
        self.partner_sem = ttnn.create_global_semaphore(mesh, grid, 0) if prompt_pairs and stripe_pairs else None
        self.worker_gates = []
        if worker_pairs:
            if rows != 32 or ttnn.get_tt_fabric_max_payload_size_bytes() < 4096:
                raise ValueError("Worker pairs require 4096-byte fabric payloads and 32-row sites")
            if self.partner_sem is not None:
                raise ValueError("Select only one paired receiver layout")
            # Prompt packets target x=0..9 while decode packets target
            # x=10. These counters occupy distinct L1 on each worker.
            self.worker_gates = [self.sem] + [ttnn.create_global_semaphore(mesh, grid, 0) for _ in range(3)]


class Collective:
    def __init__(self, mesh, batch, pool=None, *, transport=None, readback=None, rank_sum=None, split_rx=None):
        if tuple(mesh.shape) != (1, 4) or not (1 <= batch <= 16 or batch == 32):
            raise ValueError("Expected a 1x4 TP mesh with 1..16 or 32 active rows")
        self.pool = pool if pool is not None else CollectivePool(mesh, batch)
        if self.pool.mesh is not mesh or batch > self.pool.rows:
            raise ValueError("Incompatible ring receive pool")
        self.mesh = mesh
        self.batch = batch
        self.payload = 42 * (128 if self.pool.fp32_partials else 64) * batch
        self.chunk = min(self.payload, int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 32 * 32)
        self.workers = _grid(0, 0, 9, 9)

        if transport is None:
            transport = int(os.getenv(f"CASCADE_DECODE_TP_{batch}", "0")) if batch in (1, 16) else 0
        if transport not in (0, 1, 2, 3) or (transport and batch not in (1, 16)):
            raise ValueError("Unknown decode fabric configuration")
        if transport in (1, 2) and self.chunk * 12 < self.payload:
            raise ValueError("Dual decode senders need a packet header for each chunk")
        self.transport = transport
        valid_widths = (2, 4, 6, 8, 16)
        if readback is None:
            fast = os.getenv("CASCADE_TP_READBACK", "1") == "1"
            mode = "1" if batch == 16 else "2"
            readback = (
                int(os.getenv(f"CASCADE_TP_READBACK_{batch}", mode if fast else "0")) if batch in valid_widths else 0
            )
        if readback not in (0, 1, 2, 3) or (readback and batch not in valid_widths) or (batch == 16 and readback > 1):
            raise ValueError("Invalid collective readback mode")
        self.readback = readback
        if rank_sum is None:
            rank_sum = int(os.getenv("CASCADE_TP_SUM", "0")) if batch <= 16 else 0
        if rank_sum not in (0, 1, 2) or (rank_sum and batch > 16):
            raise ValueError("Invalid collective sum mode")
        self.rank_sum = rank_sum
        if split_rx is None:
            requested = {int(b) for b in os.getenv("CASCADE_TP_SPLIT_RX", "").split(",") if b}
            if not requested.issubset(valid_widths):
                raise ValueError("Split TP receive requires a subset of 2,4,6,8,16")
            split_rx = batch in requested
        self.tiny = False
        self.headers = 0
        if self.pool.fp32_partials:
            if transport or rank_sum or batch not in (1, *valid_widths, 32):
                raise ValueError("FP32 partials require normal send and sum on a compiled batch width")
            # The slab per rank and link reaches 172032 bytes at T32.
            # Put each rank on its own helper and only use two sites.
            packets = int(os.getenv("CASCADE_TP_FP32_PACKETS", "1"))
            if packets not in range(6):
                raise ValueError("Use CASCADE_TP_FP32_PACKETS=0..5")
            self.tiny = batch <= 2 and bool(packets & 1)
            self.headers = packets >> 1 if 4 <= batch <= 16 else 0
            split_rx = not self.tiny
            self.readback = 2 if batch <= 8 else 1
        if split_rx:
            if self.pool.rows != 32 or len(self.pool.worker_gates) != 4:
                raise ValueError("Split receive requires full worker-paired prompt storage")
            if not self.pool.fp32_partials and not (
                (batch in (2, 4, 6, 8) and readback >= 2) or (batch == 16 and readback == 1)
            ):
                raise ValueError("Split receive requires packed readback through B8 and local copies at B16")
        self.split_rx = split_rx

    def _receivers(self, program, rank, gate):
        args = ttnn.RuntimeArgs()
        chunks = (self.payload + self.chunk - 1) // self.chunk
        for y in range(8):
            target = self.pool.targets[8 + y % 2]
            args[10][y] = [gate, chunks if y // 2 != rank else 0, target.x, target.y, y % 2]
        rx = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "collective_receiver.hpp"),
            core_ranges=_grid(10, 0, 10, 7),
            runtime_args=args,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        program.kernels = [*program.kernels, rx]

    def _sender(self, program, rank, site, link, slot, sem, corners, direction):
        core = self.pool.helpers[(8 if self.split_rx else 2 * site) + link]
        target = self.pool.targets[2 * (rank if self.split_rx else site) + link]
        args = ttnn.RuntimeArgs()
        args[core.x][core.y] = [slot, sem, target.x, target.y, link, *corners]
        sender = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "collective_sender.hpp"),
            core_ranges=_grid(core.x, core.y, core.x, core.y),
            compile_time_args=[self.chunk],
            defines=([("TP_SPLIT_RX", "1")] if self.split_rx else [])
            + ([("TP_FP32", "1")] if self.pool.fp32_partials else [])
            + ([("TP_TINY", "1")] if self.tiny else [])
            + ([("TP_HEADERS", str(self.headers))] if self.headers else [])
            + [
                ("BATCH_SIZE", str(self.batch)),
                ("TP_DUAL", str(int(direction != 0))),
                ("TP_REVERSE", str(int(direction == -1))),
                ("TP_GROUPED", str(int(self.transport == 3))),
                ("TP_STATEFUL", str(int(self.transport == 2))),
            ],
            runtime_args=args,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1 if direction == -1 else ttnn.DataMovementProcessor.RISCV_0,
                noc=ttnn.NOC.NOC_1 if direction == -1 else ttnn.NOC.NOC_0,
            ),
        )
        program.kernels = [*program.kernels, sender]
        fabric = []
        for delta in (1, -1):
            if direction and direction != delta:
                fabric.append(0)
                continue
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

    def partial_buffer(self, index, count):
        # Worker shards below 64 KiB hold the residual handoff or incoming
        # owner packets. The next two 32 KiB stripes are private to the
        # worker and can each hold eight pipelined FP32 tiles.
        assert self.pool.fp32_partials and index in (6, 34, 62) and 1 <= count <= 8
        view = ttnn.cb_descriptor_from_sharded_tensor(
            index,
            self.pool.buf,
            address_offset=98304 if index == 34 else 65536,
            total_size=4096 * count,
            core_ranges=self.workers,
        )
        view.format_descriptors = [
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=4096)
        ]
        return view

    def bind_residual(self, cbs, defines, site, mode, load, store):
        # The worker shards are in use only on prompt TP. Decode helpers
        # occupy x=10, outside this grid. Reserve 2 x 8 FP32 tiles locally
        # for alternating layer boundaries. No new global allocation.
        assert self.batch <= 16 and self.pool.worker_gates and mode in (1, 2)
        # Generic descriptors hash CB size and format but not offset.
        # Key both sites explicitly for repeated calls of a layer kind.
        defines.append(("HANDOFF_SITE", str(site)))
        if load:
            defines.append(("READ_RESIDUAL_L1", "1"))
        if store:
            defines.append(("WRITE_RESIDUAL_L1", str(mode)))
        for index, cb in enumerate(cbs):
            formats = list(cb.format_descriptors)
            first = formats[0].buffer_index
            if load and first in (0, 49):
                offset = (1 - site) * 32768 + (4096 if first == 0 else 0)
                if first == 49:
                    # Skip and norm consume the same immutable local tile.
                    formats.append(ttnn.CBFormatDescriptor(buffer_index=35, data_format=ttnn.float32, page_size=4096))
            elif store and first == 52:
                offset = site * 32768
            else:
                continue
            assert cb.total_size == (7 if first == 0 else 1) * 4096
            view = ttnn.cb_descriptor_from_sharded_tensor(
                first, self.pool.buf, address_offset=offset, total_size=cb.total_size, core_ranges=self.workers
            )
            view.format_descriptors = formats
            cbs[index] = view

    def program(self, desc, site, *, fp32_input=False, writers=None, reuse_skip=False):
        if site not in (0, 1):
            raise ValueError("Alternate site 0 and site 1")
        buf, sem = self.pool.buf, self.pool.sem
        all_cores = self.workers.merge(_grid(10, 2 * site, 10, 2 * site + 1))
        base, gate = buf.buffer_address(), ttnn.get_global_semaphore_address(sem)
        if self.tiny:
            # Four small rank slots and a single counter per link fit
            # in the same site slab as split receive. Keep the two
            # sites disjoint even when changing widths between steps.
            assert self.pool.fp32_partials and self.batch in (1, 2) and self.payload * 4 <= 172032
            base += site * 172032
            gate = ttnn.get_global_semaphore_address(self.pool.worker_gates[2 + site])
        if self.split_rx:
            # Incoming ranks have separate y coordinates. Avoid the payloads
            # and counters of ordinary decode. Each worker owns 344064 bytes.
            all_cores = self.workers.merge(_grid(10, 0, 10, 9))
            base += site * 172032 if self.pool.fp32_partials else (4 + site) * (42 * 64 * 16)
            gate = ttnn.get_global_semaphore_address(self.pool.worker_gates[2 + site])
        mesh_program = ttnn.MeshProgramDescriptor()
        semaphores = list(desc.semaphores) + [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, all_cores, 0) for i in (6, 7, 8)
        ]
        if self.pool.fp32_partials:
            # CB6 still carries BF16 intermediates in decode and T32.
            cbs = [*desc.cbs, self.partial_buffer(62, 1), self.partial_buffer(34, 4)]
        else:
            cbs = [*desc.cbs, _cb(34, 4)]
        if not reuse_skip:
            cbs.append(_cb(35, 1, fp32_input))
        for rank in range(4):
            program = ttnn.ProgramDescriptor(kernels=list(desc.kernels), cbs=cbs, semaphores=semaphores)
            if self.readback:
                kernels = list(program.kernels)
                for index in set(writers) if writers else (1,):
                    kernel = kernels[index]
                    kernel.defines = [*kernel.defines, ("TP_READBACK", str(self.readback))]
                    if self.split_rx:
                        kernel.defines = [*kernel.defines, ("TP_SPLIT_RX", "1")]
                program.kernels = kernels
                del kernel, kernels
            if self.rank_sum:
                # The last descriptor runs on all compute cores in both
                # split-NoC and ordinary decode launches.
                kernels = list(program.kernels)
                compute = kernels[-1]
                compute.defines = [*compute.defines, ("TP_SUM", str(self.rank_sum))]
                program.kernels = kernels
                del compute, kernels
            writer = program.kernels[1].runtime_args
            for i in range(84):
                owner = program.kernels[writers[i]].runtime_args if writers else writer
                rt = owner[i % 10][i // 10]
                rt[10] = base
                if self.split_rx:
                    # Use the spare link argument for the four target y
                    # coordinates. Logical x is constant across these rows.
                    link = i // 42
                    target = self.pool.targets[8 + link]
                    receivers = self.pool.targets[link:8:2]
                    assert all(r.x == target.x and r.y < 256 for r in receivers)
                    rt[11 + link] = target.x + (target.y << 8)
                    rt[12 - link] = sum(r.y << (8 * j) for j, r in enumerate(receivers))
                else:
                    for link, target in enumerate(self.pool.targets[2 * site : 2 * site + 2]):
                        rt[11 + link] = target.x + (target.y << 8)
                rt[13] = rank
            corners = list(writer[0][0])[6:8]
            # RuntimeArgsView keeps its parent KernelDescriptor alive.
            # Expanding the C++ kernels vector for the helpers invalidates
            # the addresses of its elements. Drop every borrowed view before
            # resizing, including the last row retained by the Python loop.
            del rt, owner, writer
            if self.split_rx:
                self._receivers(program, rank, gate)
            slot = base if self.split_rx else base + rank * self.payload
            for link in range(2):
                directions = (1, -1) if self.transport in (1, 2) else (0,)
                for direction in directions:
                    self._sender(program, rank, site, link, slot, gate, corners, direction)
            coord = ttnn.MeshCoordinate(0, rank)
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = program
        return mesh_program


def probe(mesh, batch, pool, *, readback=None, rank_sum=None, split_rx=None, fp32=False):
    """Inject known producer tiles, check each chip and time alternating sites under trace."""
    if pool.fp32_partials:
        raise ValueError("The BF16 producer fixture is incompatible with FP32 partials. Run tt.test_tp_partials.")
    collective = Collective(mesh, batch, pool, readback=readback, rank_sum=rank_sum, split_rx=split_rx)
    print(
        f"B{batch} payload={collective.payload} chunk={collective.chunk}"
        + (f" split_rx={collective.split_rx}" if split_rx is not None else "")
    )
    torch.manual_seed(721)
    x = torch.randn(32, 2688, dtype=torch.float32 if fp32 else torch.bfloat16)
    partial = torch.randn(4, 32, 2688, dtype=torch.bfloat16)
    expected = partial[0].float()
    for p in partial[1:]:
        expected += p.float()
    expected = (expected + x.float()).to(x.dtype)[:batch]

    def upload(tensor, shard):
        mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(mesh)
        dtype = ttnn.float32 if tensor.dtype == torch.float32 else ttnn.bfloat16
        return ttnn.from_torch(tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper)

    residual = upload(x, False)
    inputs = upload(partial, True)
    output = upload(torch.zeros_like(partial, dtype=x.dtype), True)
    rt = ttnn.RuntimeArgs()

    def xy(pos):
        p = mesh.worker_core_from_logical_core(ttnn.CoreCoord(pos, pos))
        return p.x + (p.y << 8)

    for i in range(100):
        rt[i % 10][i // 10] = [
            i,
            residual.buffer_address(),
            inputs.buffer_address(),
            0,
            0,
            output.buffer_address(),
            xy(0),
            xy(9),
        ] + [0] * 8
    configs = {
        "READER": ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        "WRITER": ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        "COMPUTE": ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
    }
    flags = [("FP32_INPUT", "1"), ("FP32_OUTPUT", "1")] if fp32 else []
    cbs = [_cb(6, 2), _cb(0, 1)]
    if fp32:
        cbs.append(_cb(52, 1, True))
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[35] = ttnn.UnpackToDestMode.UnpackToDestFp32
        configs["COMPUTE"].unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "collective_probe.hpp"),
            core_ranges=collective.workers,
            defines=[(role, "1"), ("BATCH_SIZE", str(batch)), *flags],
            config=config,
            runtime_args=rt,
        )
        for role, config in configs.items()
    ]
    desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    programs = [collective.program(desc, site, fp32_input=fp32) for site in range(2)]

    def step():
        for program in programs:
            ttnn.generic_op([residual, inputs, output], program)

    def check():
        for rank, tensor in enumerate(ttnn.get_device_tensors(output)):
            got = ttnn.to_torch(tensor).reshape(32, 2688)[:batch]
            print(
                f"rank={rank} maxerr={(got.float()-expected).abs().max().item()} matched={(got==expected).sum().item()}/{expected.numel()}"
            )
            torch.testing.assert_close(got, expected, atol=0, rtol=0)

    step()
    check()
    if split_rx is not None:
        # Distinct inputs at each site, with both positive and negative
        # contributions on each chip. Catch stale reads between layers.
        for program in programs * 2:
            partial.normal_()
            host = ttnn.from_torch(
                partial,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            )
            ttnn.copy_host_to_device_tensor(host, inputs)
            expected = partial[0].float()
            for p in partial[1:]:
                expected += p.float()
            expected = (expected + x.float()).to(x.dtype)[:batch]
            ttnn.generic_op([residual, inputs, output], program)
            check()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        step()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.synchronize_device(mesh)
    trials = []
    try:
        for _ in range(1 if readback is None and rank_sum is None and split_rx is None else 5):
            start = time.perf_counter()
            for _ in range(100):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            trials.append((time.perf_counter() - start) * 5000)
            check()
    finally:
        ttnn.release_trace(mesh, trace)
    print(
        f"B{batch} readback={collective.readback} rank_sum={collective.rank_sum} fp32={fp32} "
        f"us per layer including test input/output {statistics.median(trials):.3f}",
        [round(x, 3) for x in trials],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--readback-sweep", action="store_true")
    mode.add_argument("--sum-sweep", action="store_true")
    mode.add_argument("--split-rx-sweep", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        pool = CollectivePool(device, prompt_pairs=args.split_rx_sweep)
        if args.split_rx_sweep:
            for batch_size in (2, 4, 6, 8, 16):
                for variant in (False, True, False):
                    probe(device, batch_size, pool, split_rx=variant, fp32=True)
        elif args.sum_sweep:
            for batch_size in (1, 2, 4, 6, 8, 16):
                for variant in (0, 1, 2):
                    probe(device, batch_size, pool, rank_sum=variant, fp32=True)
                if batch_size in (1, 16):
                    probe(device, batch_size, pool, rank_sum=2)
        elif args.readback_sweep:
            for batch_size in (2, 4, 6, 8, 16):
                for variant in range(2 if batch_size == 16 else 4):
                    probe(device, batch_size, pool, readback=variant)
        else:
            for batch_size in (1, 16, 32):
                probe(device, batch_size, pool)
    finally:
        ttnn.close_mesh_device(device)
