# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Simulator test (custom_mm audit 2 finding 5): does a DEST left dirty by one program (dest_dirty.cpp: junk in both halves, no
ZEROACC) survive into the next program?  dest_probe_*.cpp packs the DEST as it finds it.  --dirty 0: the control (must read 0).
  bench_dest_probe.py --dirty 1234.5 --out f.jsonl      ->  one jsonl row: the distinct values read from the 8 probed tiles"""

import argparse
import json
import struct

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import KERNEL_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--dirty", type=float, default=1234.5)
ap.add_argument("--out", required=True)
a = ap.parse_args()
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
rc = 1
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)
    core = ttnn.CoreCoord(1, 1)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
    )

    def cb(pages):
        return ttnn.CBDescriptor(
            total_size=pages * 2048,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )

    def up(t):
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )

    probe_out, dummy = up(torch.full((8, 1024), -1.0)), up(torch.zeros(1, 1024))
    bits = struct.unpack("<I", struct.pack("<f", a.dirty))[0]
    dirty = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "dest_dirty.cpp"),
                core_ranges=cores,
                compile_time_args=[0, bits],
                runtime_args=[],
                config=cfg,
            )
        ],
        semaphores=[],
        cbs=[cb(1)],
    )
    rt = ttnn.RuntimeArgs()
    rt[core.x][core.y] = [probe_out.buffer_address()]

    def probe_prog(self_junk_bits):
        return ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "dest_probe_compute.cpp"),
                    core_ranges=cores,
                    compile_time_args=[0, self_junk_bits],
                    runtime_args=[],
                    config=cfg,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "dest_probe_writer.cpp"),
                    core_ranges=cores,
                    compile_time_args=[0] + ttnn.TensorAccessorArgs(probe_out).get_compile_time_args(),
                    runtime_args=rt,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                ),
            ],
            semaphores=[],
            cbs=[cb(8)],
        )

    probe, probe_self = probe_prog(0), probe_prog(bits)
    for label, progs in (
        ("probe_fresh", [probe]),
        ("self_dirty_then_read_same_kernel", [probe_self]),
        ("dirty_program_then_probe", [dirty, probe]),
        ("probe_after_probe", [probe]),
    ):
        if label.startswith(("self_", "dirty_")) and not a.dirty:
            continue
        for p in progs:
            ttnn.generic_op([dummy, probe_out], p)
            ttnn.synchronize_device(mesh)
        got = ttnn.to_torch(probe_out).float().reshape(8, 1024)
        vals = [sorted(set(got[t].tolist()))[:4] for t in range(8)]
        row = dict(ev="probe", step=label, dirty=a.dirty, tiles=vals)
        print(json.dumps(row), flush=True)
        open(a.out, "a").write(json.dumps(row) + "\n")
    rc = 0
finally:
    ttnn.close_mesh_device(mesh)
raise SystemExit(rc)
