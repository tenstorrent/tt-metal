# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""dispatch_path: host floor of the Metal-2.0 generic_op(io, ProgramSpec, ProgramRunArgs, tensor_args) form vs the
ProgramDescriptor form, both with a do-nothing kernel on N cores and no per-core runtime args (the output tensor is
bound by name in the spec form; by a common-arg address in the descriptor form). Lines 'DPS ...'."""

import statistics
import time
from pathlib import Path

import ttnn

EMPTY = str(Path(__file__).parent / "kernels" / "empty_dm.cpp")


def t(dev, name, fn, n=300):
    for _ in range(20):
        fn()
    ttnn.synchronize_device(dev)
    reps = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        ttnn.synchronize_device(dev)
        reps.append((time.perf_counter() - t0) / n * 1e6)
    print(f"DPS {name:64s} {statistics.median(reps):8.2f} us/call", flush=True)


def run(dev):
    grid = dev.compute_with_storage_grid_size()
    out = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG), dev
    )
    for n in (3, 80):
        crs = ttnn.num_cores_to_corerangeset(n, grid, False)
        k = ttnn.KernelDescriptor(
            kernel_source=EMPTY,
            core_ranges=crs,
            compile_time_args=[],
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        )
        d = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
        t(dev, f"cores={n} descriptor form, prebuilt PD", lambda: ttnn.generic_op([out], d))

        def build_pd():
            k.common_runtime_args = [out.buffer_address()]
            return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])

        t(
            dev,
            f"cores={n} descriptor form, PD rebuilt per call (addr patch)",
            lambda: ttnn.generic_op([out], build_pd()),
        )

        ks = ttnn.experimental.KernelSpec(
            unique_id="w",
            source=EMPTY,
            hw_config=ttnn.experimental.create_writer_datamovement_config(),
            tensor_bindings=[ttnn.experimental.TensorBinding(tensor_parameter_name="out", accessor_name="out")],
        )
        spec = ttnn.experimental.ProgramSpec(
            name="dp_spec_floor",
            kernels=[ks],
            tensor_parameters=[ttnn.experimental.TensorParameter(unique_id="out", spec=out.spec)],
            work_units=[ttnn.experimental.WorkUnitSpec(name="main", kernels=["w"], target_nodes=crs)],
        )
        run_args = ttnn.experimental.ProgramRunArgs(kernel_run_args=[])
        idx = {"out": 0}
        try:
            t(
                dev,
                f"cores={n} spec form, prebuilt spec + empty run_args",
                lambda: ttnn.generic_op([out], spec, run_args, idx),
            )
        except Exception as err:  # report, do not fail the probe
            print(f"DPS cores={n} spec form FAILED: {type(err).__name__}: {str(err)[:300]}", flush=True)
