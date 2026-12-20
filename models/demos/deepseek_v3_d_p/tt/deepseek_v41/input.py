# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Translate the runner's rotated ID groups to complete Flash rows on each Galaxy chip."""

from pathlib import Path

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN

_KERNEL = Path(__file__).with_name("input.cpp")
_MESH = (8, 4)
_CHUNK = 5120
_LOCAL = 160


class FlashInput:
    """Persistent buffers for a serial stream of validated, single-chunk forwards.

    Serving mode stops at the last complete 64-token block. It never modifies
    the original completion record, even for a request with no complete block.
    The runner owns the packed [slot, start, end] record and the 8 groups of
    640 IDs. All replicas of the short ID history are updated independently.
    A resumed slot must already contain its prefix. The three preceding IDs
    returned for each chip are raw IDs, oldest first, with missing IDs set to
    UINT32_MAX. Word 3 holds the local live token count. Output buffers are reused on the next call.
    """

    def __init__(self, mesh: ttnn.MeshDevice, num_users: int, max_seq_len: int, *, serving: bool = False):
        if tuple(mesh.shape) != _MESH:
            raise ValueError("Flash input requires an 8 x 4 Galaxy")
        if num_users < 1 or max_seq_len < _CHUNK or max_seq_len % CHUNK_START_ALIGN:
            raise ValueError("Invalid slot count or history capacity")
        self.mesh = mesh
        self.num_users = num_users
        self.capacity = max_seq_len
        self.serving = serving

        def allocate(*shape):
            return ttnn.from_torch(
                torch.zeros(shape, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.history = allocate(num_users, max_seq_len // CHUNK_START_ALIGN, CHUNK_START_ALIGN)
        self.tokens = allocate(1, _LOCAL)
        self.positions = allocate(1, _LOCAL)
        self.preceding = allocate(1, 16)
        # Raw request bounds remain available for acknowledgements. All
        # projections instead consume this fixed-address compute record.
        self.compute_record = allocate(1, 1, 1, 3)
        self.committed = allocate(num_users, 16)
        self.expert_span = allocate(1, 1, 1, 3)

    def __call__(self, ids: ttnn.Tensor, metadata: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Return local embedding IDs, absolute positions (UINT32_MAX for pads) and preceding IDs."""
        for tensor, width in ((ids, 640), (metadata, 3)):
            if tensor.dtype != ttnn.uint32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT or tensor.shape[-1] != width:
                raise ValueError(f"Expected uint32 row-major input of width {width}")
            if tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
                raise ValueError("Flash input requires interleaved DRAM buffers")
        groups = ttnn.all_gather(ids, dim=0, cluster_axis=0)
        tensors = [
            groups,
            metadata,
            self.history,
            self.tokens,
            self.positions,
            self.preceding,
            self.compute_record,
            self.committed,
            self.expert_span,
        ]
        core = ttnn.CoreCoord(0, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        scratch = ttnn.CBDescriptor(
            total_size=49152,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, 49152)],
        )
        args = [self.num_users, self.capacity, int(self.serving)]
        for tensor in tensors:
            args.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
        program = ttnn.MeshProgramDescriptor()
        for q in range(32):
            coord = ttnn.MeshCoordinate(*divmod(q, 4))
            runtime = ttnn.RuntimeArgs()
            runtime[0][0] = [q] + [t.buffer_address() for t in tensors]
            kernel = ttnn.KernelDescriptor(
                kernel_source=str(_KERNEL),
                core_ranges=cores,
                compile_time_args=args,
                runtime_args=runtime,
                config=ttnn.ReaderConfigDescriptor(),
            )
            program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=[kernel], cbs=[scratch], semaphores=[]
            )
        ttnn.generic_op(tensors, program)
        ttnn.deallocate(groups)
        return self.tokens, self.positions, self.preceding
