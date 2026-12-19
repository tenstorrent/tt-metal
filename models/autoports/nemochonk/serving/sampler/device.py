# SPDX-License-Identifier: Apache-2.0
"""One TP4 mesh program for full-vocabulary min_p sampling and token feedback."""

import math
import os
from pathlib import Path

import torch

import ttnn

from .penalties import initial_history
from .reference import pack, quantiles

HERE = Path(__file__).resolve().parent
WORKERS = 64


def _kernel(name, cores, compile_args, args, sender=False, defines=()):
    rt = ttnn.RuntimeArgs()
    for core, values in args:
        rt[core.x][core.y] = values
    return ttnn.KernelDescriptor(
        kernel_source=str(HERE / name),
        core_ranges=cores,
        compile_time_args=compile_args,
        runtime_args=rt,
        defines=list(defines),
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1 if sender else ttnn.DataMovementProcessor.RISCV_0,
            noc=ttnn.NOC.NOC_1 if sender else ttnn.NOC.NOC_0,
        ),
    )


class Sampler:
    """Allocate once before capture. Bind once per bucket, configure only on transitions."""

    fast_scan = True
    dual_scan = True
    region = 128
    score_first = False
    rotate = False

    def __init__(self, mesh, *, penalty_capacity=0):
        if tuple(mesh.shape) != (1, 4):
            raise ValueError("Sampler requires a TP4 1D ring")
        self.mesh = mesh
        self.blocks = [ttnn.CoreCoord(i % 8, i // 8) for i in range(WORKERS)]
        self.workers = ttnn.CoreRangeSet([ttnn.CoreRange(self.blocks[0], self.blocks[-1])])
        self.reducer = ttnn.CoreCoord(8, 0)
        self.root = ttnn.CoreRangeSet([ttnn.CoreRange(self.reducer, self.reducer)])
        self.participants = self.workers.merge(self.root)
        phys = mesh.worker_core_from_logical_core(self.reducer)
        self.xy = [phys.x, phys.y]
        peers = [mesh.worker_core_from_logical_core(c) for c in self.blocks]
        self.peers = [(p.x << 16) | p.y for p in peers]
        shape = mesh.compute_with_storage_grid_size()
        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(shape.x - 1, shape.y - 1))])
        self.sems = [ttnn.create_global_semaphore(mesh, all_cores, 0) for _ in range(2)]
        self.host_params = None
        self.params = self._replicate(torch.zeros((1, 64), dtype=torch.int32))
        self.scratch = self._replicate(torch.zeros((1, 4096), dtype=torch.int32), self.root)
        self.table = self._replicate(torch.from_numpy(quantiles()).repeat(WORKERS, 1), self.workers)

        self.penalty_capacity = penalty_capacity
        if penalty_capacity:
            self.controls = self._replicate(torch.zeros((1, 64), dtype=torch.int32))
            self.history = ttnn.to_device(
                self._sharded_history(torch.zeros((4, penalty_capacity, 65536), dtype=torch.int32)), mesh
            )

    def _sharded_history(self, counts):
        return ttnn.from_torch(
            counts.reshape(-1, 64, 1024),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )

    def reload_history(self, params, prompts, outputs, tokens, positions):
        controls, counts = initial_history(self.penalty_capacity, params, prompts, outputs, tokens, positions)
        host = ttnn.from_torch(
            torch.from_numpy(controls.view("int32")).reshape(1, 64),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, self.controls)
        if counts is not None:
            ttnn.copy_host_to_device_tensor(self._sharded_history(torch.from_numpy(counts.view("int32"))), self.history)

    def _replicate(self, data, grid=None):
        memory = ttnn.DRAM_MEMORY_CONFIG
        if grid is not None:
            memory = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(grid, (1, data.shape[-1]), ttnn.ShardOrientation.ROW_MAJOR),
            )
        return ttnn.from_torch(
            data,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=memory,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def configure(self, sampling_params, *, reset):
        policy = pack(sampling_params, self.host_params, reset)
        host = ttnn.from_torch(
            torch.from_numpy(policy.view("int32")).reshape(1, 64),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, self.params)
        self.host_params = policy

    def bind(self, logits, tokens, positions, batch, *, dump=False, policy=None):
        params = self.params if policy is None else policy
        if not 1 <= batch <= 16 or any(x.layout != ttnn.ROW_MAJOR_LAYOUT for x in (logits, tokens, positions)):
            raise ValueError("Expected row-major buffers for 1 to 16 users")
        if (
            logits.dtype != ttnn.float32
            or logits.shape[-1] not in (1024, 65536)
            or math.prod(logits.shape) != batch * 65536
        ):
            raise ValueError("Expected one contiguous FP32 shard of 65536 logits per row")
        if tokens.dtype != ttnn.uint32 or positions.dtype not in (ttnn.int32, ttnn.uint32):
            raise ValueError("Expected UINT32 token slots and 32-bit positions")
        if any(x.shape[-1] != 32 or math.prod(x.shape) != 32 for x in (tokens, positions)):
            raise ValueError("Expected one 128-byte row per token/position buffer")
        mesh_program = ttnn.MeshProgramDescriptor()
        sems = [ttnn.get_global_semaphore_address(s) for s in self.sems]
        enabled = bool(self.penalty_capacity)
        if (enabled and batch > self.penalty_capacity) or (dump and not enabled):
            raise ValueError("Invalid sampler penalty capacity")
        scan_ct = [
            batch,
            logits.shape[-1],
            int(enabled),
            int(dump),
            int(self.fast_scan),
        ]
        if self.region not in (64, 128, 256, 1024) or (self.region != 1024 and not self.fast_scan):
            raise ValueError("Invalid sampler region size or policy")
        dual = self.dual_scan and batch > 1
        access = list(ttnn.TensorAccessorArgs(logits).get_compile_time_args())
        extra_buffers = [self.history, self.controls] if enabled else []
        extra_addrs = []
        if enabled:
            for tensor in [*extra_buffers, tokens]:
                access.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
                extra_addrs.append(tensor.buffer_address())
        merge_ct = [batch]
        for t in (tokens, positions, params):
            merge_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        work = self.scratch.buffer_address()
        size = 4096 * batch + 128 + 320 + (4096 * batch + 384 * (1 + dual) if enabled else 0)
        if self.region < 1024:
            size += ((batch * 4 * (1024 // self.region) + 127) // 128) * 128
        rotate = [("NEMO_SAMPLE_ROTATE", "1")] if self.rotate and batch > 2 else []
        flags = rotate + ([("NEMO_SAMPLE_SCORE_FIRST", "1")] if self.score_first else [])
        for rank in range(4):
            coord = ttnn.MeshCoordinate(0, rank)
            scan_args = [
                (
                    core,
                    [logits.buffer_address(), work, self.table.buffer_address(), rank, block, *self.xy, *extra_addrs],
                )
                for block, core in enumerate(self.blocks)
            ]
            scan = _kernel(
                "scan.cpp", self.workers, [*scan_ct, int(dual), self.region, *access], scan_args, defines=flags
            )
            helper = (
                [
                    _kernel(
                        "scan.cpp",
                        self.workers,
                        [*scan_ct, 2, self.region, *access],
                        scan_args,
                        sender=True,
                        defines=flags,
                    )
                ]
                if dual
                else []
            )
            merge = _kernel(
                "reduce.cpp",
                self.root,
                merge_ct,
                [
                    (
                        self.reducer,
                        [
                            tokens.buffer_address(),
                            positions.buffer_address(),
                            params.buffer_address(),
                            work,
                            *sems,
                            *self.peers,
                        ],
                    )
                ],
                defines=rotate + ([("NEMO_DECODE_CLOCK", "1")] if os.getenv("NEMO_DECODE_CLOCK") else []),
            )
            sender = _kernel("send.cpp", self.root, [], [(self.reducer, [work, rank, *self.xy, *sems])], sender=True)
            program = ttnn.ProgramDescriptor(
                kernels=[scan, merge, sender, *helper],
                semaphores=[ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, self.participants, 0) for i in range(3)],
                cbs=[
                    ttnn.CBDescriptor(
                        total_size=size,
                        core_ranges=self.workers,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=size)
                        ],
                    )
                ],
            )
            fabric_args = []
            for step in (1, -1):
                dst = ttnn.MeshCoordinate(0, (rank + step) % 4)
                fabric_args.append(1)
                fabric_args.extend(
                    ttnn.setup_fabric_connection(
                        mesh_device=self.mesh,
                        src_fabric_node_id=self.mesh.get_fabric_node_id(coord),
                        dst_fabric_node_id=self.mesh.get_fabric_node_id(dst),
                        link_idx=0,
                        program_descriptor=program,
                        worker_core=self.reducer,
                    )
                )
            program.kernels[2].runtime_args[self.reducer.x][self.reducer.y].extend(fabric_args)
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = program

        def run():
            ttnn.generic_op([logits, params, self.table, self.scratch, positions, tokens, *extra_buffers], mesh_program)
            return tokens

        return run
