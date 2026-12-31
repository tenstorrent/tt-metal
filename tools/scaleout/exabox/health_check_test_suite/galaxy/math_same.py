#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""math_same.py: every worker core of every chip multiplies the same matrices; every result has to have the same bits.

LoFi, bfloat16 x bfloat4_b, summed up in 32-bit Dest, over and over: the results are compared in time on the core, and across
all cores and chips here. A weak math unit can give wrong sums with no error raised, and for some data only: one core gave
6 % wrong sums with seed 4 and none with seed 1. So the matrices change from launch to launch."""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import mesh_check

SEEDS = (4, 1, 2, 3, 5, 6, 7, 8)  # of the matrices; the first two have each shown a chip that the other one missed
INNER, COLS, CALLS = 128, 8, 1024  # tiles of the row, columns of the result, block products a result
ROUNDS, HASH, BAD_ROUNDS, BAD_WORDS, ROUND, INDEX, GOT, WANT, INPUTS, LAUNCH = range(10)  # as in math_same.cpp


def matrices(torch, seed):
    """bfloat16 first, as for a sharded tensor: straight to bfloat4_b rounds 0.8 % of the values the other way"""
    torch.manual_seed(seed)
    return [torch.randn(*shape).to(torch.bfloat16) for shape in ((32, 32 * INNER), (32 * INNER, 32 * COLS))]


class Stress:
    """the matrices in the DRAM of one mesh and the buffers in the L1 of its cores; launch() runs all its cores"""

    def __init__(self, ttnn, mesh):
        import torch

        self.ttnn, self.mesh, self.io = ttnn, mesh, []
        self.cores, self.span = mesh_check.worker_cores(ttnn, mesh)
        self.banks = mesh.dram_grid_size().x
        l1 = lambda *a: self.io.append(mesh_check.l1_tensor(ttnn, mesh, self.span, *a))  # noqa: E731
        for values, dtype in zip(zip(*(matrices(torch, s) for s in SEEDS)), (ttnn.bfloat16, ttnn.bfloat4_b)):
            where = dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            where["mesh_mapper"] = ttnn.ReplicateTensorToMesh(mesh)
            all_sets = torch.cat(values)[None, None]
            self.io.append(ttnn.from_torch(all_sets, dtype, layout=ttnn.TILE_LAYOUT, **where))
            l1(*values[0].shape, dtype, ttnn.TILE_LAYOUT)
        l1(1, mesh_check.WORDS, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    def launch(self, n, rounds):
        """rounds results a core with the matrices and pairing of launch n; {(chip, core): words}"""
        ttnn, (from_a, a, from_b, b, out) = self.ttnn, self.io
        args, at = ttnn.RuntimeArgs(), [t.buffer_address() for t in (out, from_a, from_b)]
        for x, y in self.cores:
            args[x][y] = [rounds, n, stride(n), at[0], self.banks, n % len(SEEDS), *at[1:]]
        dm = lambda risc, noc: ttnn.DataMovementConfigDescriptor(
            processor=getattr(ttnn.DataMovementProcessor, risc), noc=getattr(ttnn.NOC, noc)
        )
        lofi = dict(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, dst_full_sync_en=True)
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).resolve().with_name("math_same.cpp")),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.span,
                compile_time_args=[INNER, CALLS],
                runtime_args=args,
                config=config,
            )
            for config in (ttnn.ComputeConfigDescriptor(**lofi), dm("RISCV_0", "NOC_0"), dm("RISCV_1", "NOC_1"))
        ]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(i, t) for i, t in enumerate((a, b))]
        for cb, tiles in ((16, 2 * COLS), (24, COLS), (25, 2)):
            page = ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.float32, page_size=4096)
            cbs.append(ttnn.CBDescriptor(total_size=tiles * 4096, core_ranges=self.span, format_descriptors=[page]))
        ttnn.generic_op(self.io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        chips = mesh_check.words(ttnn, self.mesh, out)
        return {(c, xy): w for c, chip in enumerate(chips) for xy, w in zip(self.cores, chip)}


def stride(n):
    """how launch n pairs the tiles of its two matrices: 1 (the first ones) for the first launch of every seed"""
    return (2 * (n // len(SEEDS)) + 1) % INNER


def faults(res, n, rounds):
    """{(chip, core): (wrong results, what)} of launch n, against the bits that most cores have"""
    whole = {k: r for k, r in res.items() if (r[ROUNDS], r[LAUNCH]) == (rounds, n)}
    out = {k: (0, f"handed over {r[ROUNDS]} of {rounds} results") for k, r in res.items() if k not in whole}
    right = {}
    for w in (HASH, INPUTS):
        right[w], most = Counter(r[w] for r in whole.values()).most_common(1)[0] if whole else (0, 0)
        if 2 * most <= len(res):
            raise RuntimeError(f"only {most} of {len(res)} cores agree: the test's own fault, no chip judged")
    for k, r in whole.items():
        what = f"seed {SEEDS[n % len(SEEDS)]}, stride {stride(n)}: "
        if r[INPUTS] != right[INPUTS]:
            what += "its copy of the matrices in L1 is wrong too, so its DRAM, L1 or network-on-chip, not its math"
        elif r[HASH] != right[HASH]:
            what += "already its first result is not the other cores'"
        elif r[BAD_WORDS]:
            what += f"first in result {r[ROUND]} word {r[INDEX]}: got {r[GOT]:#010x}, expected {r[WANT]:#010x}"
        elif r[BAD_ROUNDS]:
            what += "a result read wrong once and right when read again"
        else:
            continue
        # a wrong first result: those like it are wrong, not those that differ from it
        out[k] = (rounds - r[BAD_ROUNDS] if r[HASH] != right[HASH] else r[BAD_ROUNDS], what)
    return out


def check(ttnn, mesh, bdfs, wall_s, beat):
    """Runs for wall_s seconds after the first launch. Prints a 'NUMERIC FAIL' line per chip with a wrong result and one
    summary line; returns the failed chips' PCI addresses."""
    found, n, results, end, err = {}, 0, 0, 0.0, None
    try:
        s = Stress(ttnn, mesh)
        while not end or time.time() < end:
            beat(f"math same {n}")
            rounds = 1000 if end else 40  # the first launch compiles: a short one
            for (chip, core), (k, what) in faults(s.launch(n, rounds), n, rounds).items():
                found.setdefault(chip, {}).setdefault(core, [0, what])[0] += k
            n, results, end = n + 1, results + rounds, end or time.time() + wall_s
    except Exception as e:  # noqa: BLE001
        err = e  # what the launches before it found counts
    for chip, cores in sorted(found.items()):
        worst = sorted(cores.items(), key=lambda kv: (-kv[1][0], kv[0]))
        what = "; ".join(f"core {x},{y} {k} of {results} results wrong, {w}" for (x, y), (k, w) in worst[:3])
        what += f"; {len(worst) - 3} more cores" if len(worst) > 3 else ""
        print(f"NUMERIC FAIL {mesh_check.name(bdfs[chip])}: same matmul on every core: {what}")
    print(
        f"Same matmul on every core (LoFi, bf16 x bf4, 32-bit Dest): {len(bdfs)} chips, {results} results a core, "
        f"{n} launches, {len(found)} chips with wrong results",
        flush=True,
    )
    bad = {bdfs[chip] for chip in found}
    if err:
        err.failed = bad
        raise err
    return bad


if __name__ == "__main__":
    sys.exit(mesh_check.main("NUMERIC", check, __doc__))
