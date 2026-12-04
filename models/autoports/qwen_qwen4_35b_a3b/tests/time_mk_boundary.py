# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-program launch cost of qmk programs: N back-to-back generic_ops of one program in one trace, replayed; µs per
program = replay time / N. Variants: cores, RISCs, kernel text (PAD nops), runtime args per core (NRT), CBs per core.
Run: python tests/time_mk_boundary.py [variant ...]  (device: via tools/devjob.sh)"""

from __future__ import annotations

import sys
import time

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import Call, MkBuilder, Stage


class Noop(Stage):
    headers = ("stages/noop.hpp",)

    def __init__(self, name, *, all_cores=True, riscs=("br", "nc", "tr"), pad=0, nrt=0, ncb=1, kernels=1, nroles=1,
                 ncores=None, readers=True, contig=False, spin_us=0):  # fmt: skip
        self.name, self.all, self.riscs, self.pad, self.nrt, self.ncb, self.k = (
            name,
            all_cores,
            riscs,
            pad,
            nrt,
            ncb,
            kernels,
        )
        self.nroles, self.ncores, self.use_readers, self.contig = nroles, ncores, readers, contig
        self.spin = int(spin_us * 1350)

    def setup(self, b):
        gx, gy = b.grid
        rest = [(x, y) for x in range(gx) for y in range(gy) if (x, y) not in set(b.rect_cores)]
        self.roles = ["readers"] if self.use_readers else []
        if self.ncores is not None:
            rest = rest[: self.ncores]
        if self.all:
            for r in range(self.nroles):  # distinct kernels per role: interleaved cores, or contiguous chunks
                cs = (
                    rest[r :: self.nroles]
                    if not self.contig
                    else rest[r * len(rest) // self.nroles : (r + 1) * len(rest) // self.nroles]
                )
                b.role(f"wk{r}", cs)
                self.roles.append(f"wk{r}")
        else:
            self.roles = ["wk"]
            b.role("wk", rest[:1])
        cores = [c for r in self.roles for c in b.roles[r]]
        self.cbs = [b.cb(("noop", i), cores, "bf16", 2) for i in range(self.ncb)]
        self.ts = [b.l1_sharded(cores[:1], [1, 32], "u32") for _ in range(2)]  # generic_op wants >= 2 io tensors

    def tensors(self):
        return self.ts

    def calls(self, b):
        out = []
        for r in self.roles:
            for risc in self.riscs:
                for _ in range(self.k):
                    out.append(
                        Call(
                            r,
                            risc,
                            "noop",
                            dict(
                                PAD=self.pad,
                                SPIN=self.spin,
                                NRT=self.nrt if risc != "tr" else 0,
                                HW_A=self.cbs[0],
                                HW_B=self.cbs[0],
                                HW_OUT=self.cbs[0],
                            ),
                            rt=(lambda chip, core: list(range(self.nrt))) if risc != "tr" and self.nrt else None,
                        )
                    )
        return out


VARIANTS = {
    "one_core_nc": dict(all_cores=False, riscs=("nc",)),
    "all_nc": dict(riscs=("nc",)),
    "all_3risc": dict(),
    "all_3risc_rt64": dict(nrt=64),
    "all_3risc_rt256": dict(nrt=256),
    "all_3risc_cb16": dict(ncb=16),
    "all_3risc_cb32": dict(ncb=32),
    "all_3risc_pad2k": dict(pad=2000),
    "all_3risc_pad4k": dict(pad=4000),
    "wk8_3risc": dict(readers=False, ncores=8),
    "wk32_3risc": dict(readers=False, ncores=32),
    "wk64_3risc": dict(readers=False, ncores=64),
    "all_3risc_roles4": dict(nroles=4),
    "all_3risc_roles16": dict(nroles=16),
    "all_3risc_k4": dict(kernels=4),
    "all_3risc_pad1500": dict(pad=1500),
    "all_spin20": dict(spin_us=20),
    "all_pad1500_spin20": dict(pad=1500, spin_us=20),
    "roles4i_spin20": dict(nroles=4, spin_us=20),
    "roles4i_pad1500_spin20": dict(nroles=4, pad=1500, spin_us=20),
    "all_pad2200": dict(pad=2200),
    "all_pad2200_spin20": dict(pad=2200, spin_us=20),
    "all_pad2200_spin40": dict(pad=2200, spin_us=40),
    "all_3risc_rt64_roles16": dict(nrt=64, nroles=16),
    "readers_only": dict(all_cores=False, ncores=0),
    "wk_all_noreaders": dict(readers=False),
    "wk_roles4_contig": dict(readers=False, nroles=4, contig=True),
    "wk_roles4_inter": dict(readers=False, nroles=4),
    "wk_roles16_contig": dict(readers=False, nroles=16, contig=True),
    "wk_roles2_inter": dict(readers=False, nroles=2),
}


def time_variant(mesh, kw, n=20, iters=20):
    b = MkBuilder(mesh)
    b.add(Noop("noop", **kw))
    prog = b.build()
    prog.run()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(n):
        prog.run()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = (time.perf_counter() - t0) / iters / n * 1e6
    ttnn.release_trace(mesh, tid)
    return dt


def main(names):
    import os

    wl1 = int(os.environ.get("QMK_WORKER_L1", "0"))  # 0: default (kernel config window ~69 KB)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64 << 20, worker_l1_size=wl1)
    print(f"BOUNDARY worker_l1_size {wl1}: L1 allocator base {MkBuilder(mesh)._l1_base()}", flush=True)
    try:
        for nm in names or list(VARIANTS):
            try:
                print(f"BOUNDARY {nm}: {time_variant(mesh, VARIANTS[nm]):.1f} us/program", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"BOUNDARY {nm}: failed {str(e).splitlines()[0][:120]}", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main(sys.argv[1:])
