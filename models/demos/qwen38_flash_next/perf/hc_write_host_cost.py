# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where the host time of a fused program launch (ttnn.generic_op) goes: the fused hyper-connection write
(tt/fused/hc_write.py) launched --calls times back to back at --tokens rows per chip, host time per call (until it
returns, the device synchronized only at the end), in variants that change one thing each:

- as is: the cached descriptors, buffer addresses as common runtime args;
- custom hash: ProgramDescriptor.custom_program_hash set, so generic_op skips hashing the descriptor;
- N cores: the work on at most N cores (fewer per-core runtime args to apply).

Also times one ttnn.add of the same residual for scale. Host-side only; the outputs are not checked.

    python models/demos/qwen38_flash_next/perf/hc_write_host_cost.py --tokens 1024 4096
"""

import argparse
import statistics
import time
import zlib

import torch

import ttnn
from models.demos.qwen38_flash_next.perf.bench import close_mesh, open_mesh
from models.demos.qwen38_flash_next.tests.galaxy import to_rows
from models.demos.qwen38_flash_next.tt.fused import hc_write
from models.demos.qwen38_flash_next.tt.fused import program as fp

HIDDEN, STREAMS = 2560, 4


def _operands(mesh, tokens):
    rows = mesh.shape[0]
    h = to_rows(mesh, torch.randn(rows, 1, tokens, STREAMS * HIDDEN).to(torch.bfloat16))
    y = to_rows(mesh, torch.randn(rows, 1, tokens, HIDDEN).to(torch.bfloat16))
    gains = to_rows(mesh, torch.rand(rows, 1, tokens, fp.TILE).to(torch.bfloat16))
    return h, y, gains


def _host_ms(mesh, launch, calls):
    launch()  # compile / cache
    ttnn.synchronize_device(mesh)
    times = []
    for _ in range(calls):
        t0 = time.perf_counter()
        out = launch()
        times.append(time.perf_counter() - t0)
        ttnn.deallocate(out)
    ttnn.synchronize_device(mesh)
    return statistics.median(times) * 1e3


def _program_hash(io, kernels, cbs, max_cores):
    """A custom_program_hash that changes with everything the program is built from: the operands' shapes, dtypes and
    memory configs (the token count among them), each kernel's source, cores and compile-time args, the CB sizes and the
    core cap. One run times several token counts on one mesh, and generic_op reuses a cached program by this hash alone,
    so a constant would replay one shape's program on another's operands."""
    parts = [max_cores]
    for t in io:
        parts += [tuple(t.padded_shape), t.dtype, t.layout, t.memory_config()]
    for k in kernels:
        parts += [k.kernel_source, k.core_ranges, k.compile_time_args, k.named_compile_time_args, k.defines]
    for cb in cbs:
        parts += [cb.total_size, cb.core_ranges]
    return zlib.crc32(repr(parts).encode()) | 0x5EED_0000_0000


def _variant(max_cores=None, custom_hash=False):
    """Patch hc_write for one variant; returns an undo."""
    split, run = fp.split_work, fp.run
    hc_write._PROGRAMS.clear()
    if max_cores is not None:
        fp.split_work = lambda units, grid, cores=None: split(units, grid, max_cores)
    if custom_hash:

        def hashed_run(io, kernels, cbs, semaphores=(), common_args=()):
            for kernel, args in common_args:
                kernel.common_runtime_args = args
            descriptor = ttnn.ProgramDescriptor(kernels=list(kernels), semaphores=list(semaphores), cbs=list(cbs))
            descriptor.custom_program_hash = _program_hash(io, kernels, cbs, max_cores)
            return ttnn.generic_op(list(io), descriptor)

        fp.run = hashed_run

    def undo():
        fp.split_work, fp.run = split, run
        hc_write._PROGRAMS.clear()

    return undo


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", type=int, nargs="+", default=[1024, 4096])
    p.add_argument("--calls", type=int, default=50)
    a = p.parse_args()
    mesh = open_mesh()
    try:
        for tokens in a.tokens:
            h, y, gains = _operands(mesh, tokens)
            print(f"\nN={tokens} rows per chip: host ms per call (median of {a.calls})")
            print(f"  {'ttnn.add (scale)':<28}{_host_ms(mesh, lambda: ttnn.add(h, h), a.calls):>8.3f}")
            for label, kwargs in [
                ("hc_write as is", {}),
                ("custom hash", {"custom_hash": True}),
                ("32 cores", {"max_cores": 32}),
                ("8 cores", {"max_cores": 8}),
                ("8 cores + custom hash", {"max_cores": 8, "custom_hash": True}),
            ]:
                undo = _variant(**kwargs)
                try:
                    ms = _host_ms(mesh, lambda: hc_write.hc_write(h, y, gains, STREAMS), a.calls)
                finally:
                    undo()
                print(f"  {label:<28}{ms:>8.3f}")
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
