# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host cost of one ttnn.generic_op call on a cached descriptor (short-prompt TTFT is host-bound: ~590 generic_op
calls x ~146 us at 150 tokens). Variants: kernel source length (inline SOURCE_CODE text vs FILE_PATH), cores with
runtime args, runtime args per core, one ProgramDescriptor vs a per-chip MeshProgramDescriptor. A trivial DM kernel
(empty body) on BRISC + NCRISC, so device time is ~0; host time per call = wall / N with no sync inside the loop."""

import os
import tempfile
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

N = 300


def main():
    mesh = open_mesh()
    try:
        g = mesh.compute_with_storage_grid_size()
        cores_all = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        t_in = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        t_out = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        body = '#include <cstdint>\n#include "api/dataflow/dataflow_api.h"\nvoid kernel_main() { (void)get_arg_val<uint32_t>(0); }\n'
        tmpd = tempfile.mkdtemp(prefix="tgo_", dir=os.environ.get("TMPDIR", "/tmp"))

        def prog3(nargs, common, emptyrt, ncb):
            """GR-like: 2 DM + 1 compute kernel on all cores, ncb CBs"""
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
            csrc = '#include <cstdint>\n#include "api/compute/common.h"\nvoid kernel_main() {}\n'
            kds = []
            cfgs = [ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default),
                    ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default),
                    ttnn.ComputeConfigDescriptor()]  # fmt: skip
            for j, cfg in enumerate(cfgs):
                rt = ttnn.RuntimeArgs()
                if not emptyrt:
                    for i, c in enumerate(cores_all):
                        rt[c.x][c.y] = [i + q for q in range(nargs)]
                kd = ttnn.KernelDescriptor(kernel_source=(body if j < 2 else csrc) + f"// v{nargs}{common}{emptyrt}{ncb}\n",
                                           source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs,
                                           compile_time_args=[], runtime_args=rt, defines=[], config=cfg)  # fmt: skip
                if common:
                    kd.common_runtime_args = list(range(common))
                kds.append(kd)
            cbs = [ttnn.CBDescriptor(total_size=8192, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096)]) for i in range(ncb)]  # fmt: skip
            return ttnn.ProgramDescriptor(kernels=kds, semaphores=[], cbs=cbs)

        def prog(ncores, nargs, pad, file_path, tag, rect=False, common=0, chash=False):
            cores = cores_all[:ncores]
            if rect:  # one CoreRange over the whole grid instead of one range per core
                crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
            else:
                crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            src = f"// {tag}\n" + body + ("// " + "x" * 98 + "\n") * (pad // 100)
            if file_path:
                p = os.path.join(tmpd, f"k_{tag}.cpp")
                with open(p, "w") as f:
                    f.write(src)
                ks, st = p, ttnn.KernelDescriptor.SourceType.FILE_PATH
            else:
                ks, st = src, ttnn.KernelDescriptor.SourceType.SOURCE_CODE
            kds = []
            for risc, (pr, noc) in enumerate(((ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default),
                                              (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default))):  # fmt: skip
                rt = ttnn.RuntimeArgs()
                for i, c in enumerate(cores):
                    rt[c.x][c.y] = [i + j for j in range(nargs)]
                kd = ttnn.KernelDescriptor(kernel_source=ks, source_type=st, core_ranges=crs, compile_time_args=[],
                                           runtime_args=rt, defines=[],
                                           config=ttnn.DataMovementConfigDescriptor(processor=pr, noc=noc))  # fmt: skip
                if common:
                    kd.common_runtime_args = list(range(common))
                kds.append(kd)
            pd = ttnn.ProgramDescriptor(kernels=kds, semaphores=[], cbs=[])
            if chash:
                pd.custom_program_hash = ttnn.compute_program_descriptor_hash(pd)
            return pd

        def mesh_of(pd):
            mpd = ttnn.MeshProgramDescriptor()
            for c in range(mesh.get_num_devices()):
                m = ttnn.MeshCoordinate(0, c)
                mpd[ttnn.MeshCoordinateRange(m, m)] = pd
            return mpd

        A = len(cores_all)
        ios = [t_in] + [ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                        device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)) for _ in range(4)] + [t_out]  # fmt: skip
        for name, kw, io in [
            ("GR3_8args_3cb_2io", dict(nargs=8, common=0, emptyrt=False, ncb=3), [t_in, t_out]),
            ("GR3_8args_3cb_6io", dict(nargs=8, common=0, emptyrt=False, ncb=3), ios),
            ("GR3_0args_8common_3cb_6io", dict(nargs=0, common=8, emptyrt=False, ncb=3), ios),
            ("GR3_EMPTYRT_8common_3cb_6io", dict(nargs=0, common=8, emptyrt=True, ncb=3), ios),
            ("GR3_EMPTYRT_8common_0cb_6io", dict(nargs=0, common=8, emptyrt=True, ncb=0), ios),
            ("GR3_8args_0cb_6io", dict(nargs=8, common=0, emptyrt=False, ncb=0), ios),
        ]:
            pd = prog3(**kw)
            for _ in range(5):
                ttnn.generic_op(io, pd)
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(N):
                ttnn.generic_op(io, pd)
            t1 = time.perf_counter()
            ttnn.synchronize_device(mesh)
            print(f"generic_op {name}: host {1e6 * (t1 - t0) / N:.1f} us/call", flush=True)
        variants = [
            ("all_8args_customhash", dict(ncores=A, nargs=8, pad=12000, file_path=False, chash=True), False),
            ("all_0args_8common", dict(ncores=A, nargs=0, pad=12000, file_path=False, common=8), False),
            ("all_0args_8common_rect", dict(ncores=A, nargs=0, pad=12000, file_path=False, common=8, rect=True), False),
            ("all_8args_rect", dict(ncores=A, nargs=8, pad=12000, file_path=False, rect=True), False),
            ("all_1arg", dict(ncores=A, nargs=1, pad=12000, file_path=False), False),
            ("32cores_8args", dict(ncores=32, nargs=8, pad=12000, file_path=False), False),
            ("8cores_8args", dict(ncores=8, nargs=8, pad=12000, file_path=False), False),
            ("all_8args_COMPILED", dict(ncores=A, nargs=8, pad=12000, file_path=False), "compiled"),
            ("base_all_8args_inline12k", dict(ncores=len(cores_all), nargs=8, pad=12000, file_path=False), False),
            ("all_8args_inline_short", dict(ncores=len(cores_all), nargs=8, pad=0, file_path=False), False),
            ("all_8args_inline40k", dict(ncores=len(cores_all), nargs=8, pad=40000, file_path=False), False),
            ("all_8args_file12k", dict(ncores=len(cores_all), nargs=8, pad=12000, file_path=True), False),
            ("1core_8args_inline12k", dict(ncores=1, nargs=8, pad=12000, file_path=False), False),
            ("all_20args_inline12k", dict(ncores=len(cores_all), nargs=20, pad=12000, file_path=False), False),
            ("all_8args_inline12k_MESH", dict(ncores=len(cores_all), nargs=8, pad=12000, file_path=False), True),
            (
                "all_8args_inline12k_MESHbuild",
                dict(ncores=len(cores_all), nargs=8, pad=12000, file_path=False),
                "build",
            ),
        ]
        for name, kw, use_mesh in variants:
            pd = prog(tag=name, **kw)
            if use_mesh is True:
                mp = mesh_of(pd)
                run = lambda: ttnn.generic_op([t_in, t_out], mp)
            elif use_mesh == "build":
                run = lambda: ttnn.generic_op([t_in, t_out], mesh_of(pd))
            elif use_mesh == "compiled":
                cp = ttnn.experimental.compile_generic_op([t_in, t_out], pd)
                run = lambda: ttnn.experimental.run_compiled_program(cp, [t_in, t_out], pd)
            else:
                run = lambda: ttnn.generic_op([t_in, t_out], pd)
            for _ in range(5):  # compile + cache
                run()
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(N):
                run()
            t1 = time.perf_counter()
            ttnn.synchronize_device(mesh)
            t2 = time.perf_counter()
            print(f"generic_op {name}: host {1e6 * (t1 - t0) / N:.1f} us/call, incl sync {1e6 * (t2 - t0) / N:.1f} us/call",
                  flush=True)  # fmt: skip
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
