"""rt_noc_one_group: the lean descriptor with noc_mix delivered by ONE kernel group (one binary on all cores).

Each core's read NoC is per-core runtime arg 6 (0 = reads NoC0 / writes NoC1, 1 = the noc_mix swap); the kernel
(g6_slice_lean_rtnoc.cpp, ct 13 = 0xFE) picks its NoCs at run time in DM_DYNAMIC_NOC mode. Every other lean
program (one_noc, L1 owner) goes to the op's own descriptor unchanged.
"""
import importlib
import os
from pathlib import Path

import ttnn

PD = importlib.import_module("ttnn.operations.g6_slice.g6_slice_program_descriptor")
ORIGINAL = PD._create_lean_descriptor
KERNEL = str(Path(__file__).resolve().parent / "g6_slice_lean_rtnoc.cpp")
RT_NOC = 0xFE  # RTNOC=1: runtime NoC values; RTNOC=2: 0xFD, branch to one of two compile-time-NoC instances


def create_lean_descriptor_rtnoc(input_tensor, output_tensor, plan):
    if plan["lean"] != "split_noc" or plan["l1_own"]:
        return ORIGINAL(input_tensor, output_tensor, plan)
    n4, b4, m4 = plan["n4"], plan["b4"], plan["m4"]
    page_bytes = plan["page_bytes"]
    all_cores = plan["all_cores"]
    in_ht, in_wt = plan["tensor_in_ht_tiles"], plan["tensor_in_wt_tiles"]
    out_ht, out_wt = plan["tensor_out_ht_tiles"], plan["tensor_out_wt_tiles"]
    core_pages_max = max(pages for _, _, pages, _ in plan["assignment"])
    cbs = [PD._cb(PD.CB_SLICE_PAGES, core_pages_max, page_bytes, input_tensor.dtype, all_cores)]
    ct = [
        PD.CB_SLICE_PAGES,
        page_bytes,
        in_ht,
        in_wt,
        n4[1],
        out_ht,
        out_wt,
        m4[1],
        int(plan["sticks"]),
        plan["x_page_bytes"],
        output_tensor.buffer_aligned_page_size(),
        plan["stick_bytes"],
        0,
        *([0xFD, 0xFD] if os.environ.get("RTNOC") == "2" else [RT_NOC, RT_NOC]),  # ct 13, 14: NoCs from rt arg 6
    ]
    ct += list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    ct += list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    common = [input_tensor.buffer_address(), output_tensor.buffer_address(), plan["stick_byte_offset"]]
    pages_per_image = out_ht * out_wt
    if os.environ.get("RTNOC_MIX_ALL") == "1" and plan["noc_mix_period"] == 0:
        # lift the < NOC_MIX_MIN_CORES carve-out for the lean split_noc program only
        g6 = importlib.import_module("ttnn.operations.g6_slice.g6_slice")
        plan = dict(plan, noc_mix_period=g6.NOC_MIX_PERIOD)
    groups = PD._noc_groups(plan)
    rt = ttnn.RuntimeArgs()
    for (core, start, pages, _), swapped in zip(plan["assignment"], groups):
        image = start // pages_per_image
        o0, o1 = image // m4[1], image % m4[1]
        th, tw = (start // out_wt) % out_ht, start % out_wt
        in_page = (
            (((b4[0] + o0) * n4[1] + b4[1] + o1) * in_ht + plan["first_input_tile_row"] + th) * in_wt
            + plan["first_input_tile_col"]
            + tw
        )
        rt[core.x][core.y] = [pages, start, in_page, o1, th, tw, int(swapped)]
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=all_cores,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=common,
        defines=plan["defines"],
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1,
            noc=ttnn.NOC.NOC_0,
            noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC,
        ),
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs), PD._lean_patch_address


def install():
    PD._create_lean_descriptor = create_lean_descriptor_rtnoc
