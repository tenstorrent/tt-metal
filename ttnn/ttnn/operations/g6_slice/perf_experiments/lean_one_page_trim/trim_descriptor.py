# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""lean_one_page_trim: a ONE-PAGE lean descriptor (kernels/g6_slice_lean_one.cpp) for lean programs whose every core
moves exactly one page (not the L1-owner path). Everything else falls through to the op's own descriptor.

install(variant) monkeypatches ttnn.operations.g6_slice.g6_slice.create_program_descriptor (the name the op calls).
variant: acc_plain | host_plain | host_state | host_raw | acc_raw (see the kernel head).
"""
import json
import os
from pathlib import Path

import ttnn

KERNEL = Path(__file__).resolve().parent / "kernels" / "g6_slice_lean_one.cpp"
VARIANTS = {"acc_plain": 0, "host_plain": 1, "host_state": 2, "host_raw": 3, "acc_raw": 4}


def _num_banks(tensor):
    bt = tensor.memory_config().buffer_type
    return ttnn.get_memory_view(tensor.device(), bt).num_banks


def _is_dram(tensor):
    return tensor.memory_config().buffer_type == ttnn.BufferType.DRAM


def create_one_page_descriptor(pd, input_tensor, output_tensor, plan, variant):
    n4, b4, m4 = plan["n4"], plan["b4"], plan["m4"]
    page_bytes = plan["page_bytes"]
    in_ht, in_wt = plan["tensor_in_ht_tiles"], plan["tensor_in_wt_tiles"]
    out_ht, out_wt = plan["tensor_out_ht_tiles"], plan["tensor_out_wt_tiles"]
    split_noc = plan["lean"] == "split_noc"
    sticks = bool(plan["sticks"])
    xfer = plan["stick_bytes"] if sticks else page_bytes
    x_pb = plan["x_page_bytes"]
    out_pb = output_tensor.buffer_aligned_page_size()
    nb_in, nb_out = _num_banks(input_tensor), _num_banks(output_tensor)
    cbs = [pd._cb(pd.CB_SLICE_PAGES, 1, page_bytes, input_tensor.dtype, plan["all_cores"])]
    ct = [pd.CB_SLICE_PAGES, xfer, int(sticks)]
    ct_tail = [int(_is_dram(input_tensor)), int(_is_dram(output_tensor)), VARIANTS[variant], x_pb, out_pb]
    accessor_ct = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    accessor_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    common = [input_tensor.buffer_address(), output_tensor.buffer_address(), plan["stick_byte_offset"]]
    pages_per_image = out_ht * out_wt
    rt = {}
    for core, start, pages, _ in plan["assignment"]:
        assert pages == 1
        image = start // pages_per_image
        o0, o1 = image // m4[1], image % m4[1]
        th, tw = (start // out_wt) % out_ht, start % out_wt
        in_page = (
            (((b4[0] + o0) * n4[1] + b4[1] + o1) * in_ht + plan["first_input_tile_row"] + th) * in_wt
            + plan["first_input_tile_col"]
            + tw
        )
        rt[(core.x, core.y)] = [
            in_page % nb_in,
            (in_page // nb_in) * x_pb,
            start % nb_out,
            (start // nb_out) * out_pb,
            in_page,
            start,
        ]
    groups = pd._noc_groups(plan)
    if os.environ.get("LEAN_TRIM_DUMP"):
        dev = input_tensor.device()
        dump = []
        for (core, start, _, _), g in zip(plan["assignment"], groups):
            v = dev.worker_core_from_logical_core(core)
            a = rt[(core.x, core.y)]
            dump.append(
                {
                    "logical": [core.x, core.y],
                    "virtual": [v.x, v.y],
                    "in_bank": a[0],
                    "out_bank": a[2],
                    "in_page": a[4],
                    "out_page": a[5],
                    "swapped": bool(g),
                }
            )
        json.dump(dump, open(os.environ["LEAN_TRIM_DUMP"], "w"), indent=0)
    kernels = []
    for swapped in (False, True):
        if swapped not in groups:
            continue
        cores = plan["all_cores"] if all(g == swapped for g in groups) else pd._group_cores(plan, groups, swapped)
        nocs = ([0, 1] if swapped else [1, 0]) if split_noc else [0xFF, 0xFF]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL),
                core_ranges=cores,
                compile_time_args=ct + nocs + ct_tail + accessor_ct,
                runtime_args=pd._group_rt(plan, groups, swapped, rt),
                common_runtime_args=list(common),
                defines=plan["defines"],
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1,
                    noc=ttnn.NOC.NOC_0,
                    noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC if split_noc else ttnn.NOC_MODE.DM_DEDICATED_NOC,
                ),
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), pd._lean_patch_address


def install(variant):
    import importlib

    if variant not in VARIANTS:
        raise ValueError(f"LEAN_TRIM={variant!r}: one of {sorted(VARIANTS)}")
    pd = importlib.import_module("ttnn.operations.g6_slice.g6_slice_program_descriptor")
    op = importlib.import_module("ttnn.operations.g6_slice.g6_slice")
    real = op.create_program_descriptor

    def patched(input_tensor, output_tensor, plan, starts=None):
        one = plan["lean"] and not plan["l1_own"] and max(p for _, _, p, _ in plan["assignment"]) == 1
        if one:
            print(f"LEAN_TRIM variant={variant} cores={len(plan['assignment'])} lean={plan['lean']}", flush=True)
            return create_one_page_descriptor(pd, input_tensor, output_tensor, plan, variant)
        print(f"LEAN_TRIM fallthrough (not a 1-page lean plan) lean={plan['lean']}", flush=True)
        return real(input_tensor, output_tensor, plan, starts)

    op.create_program_descriptor = patched
