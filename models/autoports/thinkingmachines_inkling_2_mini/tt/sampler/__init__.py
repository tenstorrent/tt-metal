# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP4 sampler with separate traceable full and filtered paths."""

import math
import os
import secrets
import struct
from pathlib import Path

import torch

import ttnn

from ..fabric import Fabric, fp32_cb
from ..layer import kernel, workers
from ..tail import LOCAL, VOCAB
from .shapes import BUCKETS, parallel_layout, partial_defines

MAX_DEVICE_TOP_K = VOCAB
EXCHANGE = Path(__file__).with_name("exchange.cpp")
SCREEN = Path(__file__).with_name("screen.cpp")
PARALLEL = Path(__file__).with_name("parallel.cpp")
FINISH = Path(__file__).with_name("finish.cpp")


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _field(params, name, i, default):
    field = getattr(params, name, default)
    return field[i] if isinstance(field, (list, tuple)) else field


def pack(params, rows):
    n = len(params.temperature)
    if not 1 <= n <= rows:
        raise ValueError((n, rows))
    data = torch.zeros((16, 8), dtype=torch.int64)
    mode = "full"
    for i in range(n):
        t = float(params.temperature[i])
        p = float(params.top_p[i])
        k = int(params.top_k[i])
        if (
            _field(params, "presence_penalty", i, 0)
            or _field(params, "frequency_penalty", i, 0)
            or _field(params, "repetition_penalty", i, 1) != 1
            or _field(params, "enable_log_probs", i, False)
        ):
            raise ValueError("Penalties and logprobs require the host sampler")
        if not math.isfinite(t) or t < 0 or not 0 < p <= 1 or k < -1 or k > VOCAB:
            raise ValueError(f"Invalid sampling parameters {t=}, {p=}, {k=}")
        if k <= 0:
            k = VOCAB
        if t and k != 1 and (p < 1 or k < VOCAB):
            mode = "filtered"
        seed = _field(params, "seed", i, None)
        seed = secrets.randbits(64) if seed is None else int(seed) & ((1 << 64) - 1)
        data[i, :6] = torch.tensor([seed & 0xFFFFFFFF, seed >> 32, _bits(t), _bits(1 / t if t else 0), k, _bits(p)])
    return data.int().reshape(1, 128), mode


def _compute():
    cfg = ttnn.ComputeConfigDescriptor(
        math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
    )
    cfg.enable_trisc2_rvv = True
    return cfg


def _check(tensor, dtype, shape):
    if list(tensor.shape) != shape or tensor.dtype != dtype or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError((tensor.shape, tensor.dtype, tensor.layout))


class Sampler:
    def __init__(self, mesh, rows):
        if rows not in BUCKETS:
            raise ValueError(rows)
        self.rows = rows
        self.mesh = mesh
        self.mode = None
        self.parallel = os.environ.get("INKLING_FILTER_PARALLEL") == "1"
        self.votes = ttnn.allocate_tensor_on_device(
            ttnn.Shape([288, rows * 32]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.raw = ttnn.allocate_tensor_on_device(
            ttnn.Shape([rows, 4 * LOCAL]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.params = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 128]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.compact = Fabric(mesh, rows, phases=1)
        self.wide = Fabric(mesh, 32, phases=1)

    def configure(self, sampling_params):
        """Upload per-request parameters, returning the required sampler trace name."""
        values, mode = pack(sampling_params, self.rows)
        host = ttnn.from_torch(
            values, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
        )
        ttnn.copy_host_to_device_tensor(host, self.params)
        self.mode = mode
        return mode

    def _exchange(self, logits, positions, row, *, filtered=False):
        coords, cores = workers(72)
        raw = row is not None
        flags = [("RAW", "1")] if raw else []
        fabric = self.wide if raw else self.compact
        result = self.raw if raw else self.votes
        path = PARALLEL if filtered else EXCHANGE if raw else SCREEN
        group, _ = parallel_layout(self.rows)
        if filtered:
            flags.extend(partial_defines(self.rows))
        packed = [coord.x | (coord.y << 8) for coord in fabric.workers]
        routes = [packed[i // group * group : i // group * group + group] if filtered else [] for i in range(72)]
        shared = [
            row if raw else self.rows,
            logits.buffer_address(),
            self.params.buffer_address(),
            positions.buffer_address(),
            result.buffer_address(),
        ]

        def kernels(rank):
            runtime = [(c, [i, *shared, *fabric.worker_args(rank, i), *routes[i]]) for i, c in enumerate(coords)]
            tensors = [logits, self.params, positions]
            desc = [
                kernel(path, cores, tensors, ttnn.ReaderConfigDescriptor(), runtime, flags),
                kernel(path, cores, [result, logits], ttnn.WriterConfigDescriptor(), runtime, flags),
            ]
            if not raw:
                desc.append(kernel(path, cores, [], _compute(), runtime, flags))
            return desc

        cbs = [fp32_cb(16)]
        if filtered:
            cbs.extend(
                [fp32_cb(0, 11), fp32_cb(1), fp32_cb(6, 22), fp32_cb(18), fp32_cb(19), fp32_cb(20, 36), fp32_cb(21)]
            )
        elif not raw:
            cbs.extend([fp32_cb(0, 12), fp32_cb(1)])
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(3)]
        desc = fabric.program(kernels, cbs, sems)
        ttnn.generic_op([logits, self.params, positions, result], desc)

    def _finish(self, positions, ids, raw, advance):
        source = self.raw if raw else self.votes
        coords, cores = workers(self.rows)
        flags = [("RAW", "1")] if raw else []
        leader = self.mesh.worker_core_from_logical_core(coords[0])
        tensors = [source, positions, ids, self.params]
        shared = [
            self.rows,
            source.buffer_address(),
            positions.buffer_address(),
            ids.buffer_address(),
            leader.x,
            leader.y,
            int(advance),
            self.params.buffer_address(),
        ]
        runtime = [(c, [i, *shared]) for i, c in enumerate(coords)]
        desc = [kernel(FINISH, cores, tensors, ttnn.WriterConfigDescriptor(), runtime, flags)]
        if raw:
            desc.extend(
                [
                    kernel(FINISH, cores, tensors, ttnn.ReaderConfigDescriptor(), runtime, flags),
                    kernel(FINISH, cores, [], _compute(), runtime, flags),
                ]
            )
        program = ttnn.ProgramDescriptor(
            kernels=desc,
            cbs=[fp32_cb(0, 196 if raw else 5, cores), *[fp32_cb(i, cores=cores) for i in (1, 2, 3, 16)]],
            semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0)],
        )
        ttnn.generic_op([source, self.params, positions, ids], program)

    def sample(self, logits, positions, ids, *, mode=None, advance=True):
        """Update active IDs and optionally advance positions. Capture a trace for each mode."""
        _check(logits, ttnn.float32, [self.rows, LOCAL])
        _check(positions, ttnn.int32, [1, 16])
        _check(ids, ttnn.int32, [1, 32])
        mode = mode or self.mode
        if self.mode is None or mode not in ("full", "filtered") or (mode == "full" and self.mode != "full"):
            raise ValueError((mode, self.mode))
        raw = mode == "filtered"
        if raw:
            for i in range(self.rows):
                self._exchange(logits, positions, i)
            if self.parallel:
                self._exchange(self.raw, positions, None, filtered=True)
        else:
            self._exchange(logits, positions, None)
        self._finish(positions, ids, raw and not self.parallel, advance)
        return ids
