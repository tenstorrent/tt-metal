# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""tail_balance experiment: program-descriptor builders installed over the op by monkeypatch.

install(module, variant) replaces g6_embedding.create_program_descriptor (and clears the
descriptor cache) in the current process only. Nothing under the op tree is edited.

Variants (env TB_VARIANT):
  base      the op unchanged
  nocswap   the op's kernels, reader on NOC_1 and writer on NOC_0 (diagnostic for the gradient)
  dyn       dynamic claims (kernels/reader_dyn.cpp etc.), claim size G
  static    same kernels, the op's static contiguous split, processed in blocks of G (ablation)
Env TB_CLAIMS (default 4): target claims per core, G = max(1, num_units // (cores * TB_CLAIMS)).
Env TB_G: force G.
"""

import os
from pathlib import Path

import ttnn

HERE = Path(__file__).resolve().parent
KDIR = HERE / "kernels"

CB_INDEX_SLOTS, CB_GATHERED_ROWS, CB_OUTPUT_TILES, CB_CTRL_COMPUTE, CB_CTRL_WRITER = 0, 1, 2, 3, 4
CTRL_PAGE = 16
CTRL_DEPTH = 4
COUNTER_SEM_ID = 0


def _zone_defines():
    return [("G6_EMBEDDING_ZONES", "1")] if os.environ.get("G6_EMBEDDING_ZONES", "0") not in ("", "0") else []


def _cb(index, fmt, page, pages, cores):
    return ttnn.CBDescriptor(
        total_size=page * pages,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
    )


def claim_size(module, plan, num_cores):
    if os.environ.get("TB_G"):
        g = int(os.environ["TB_G"])
    else:
        claims = int(os.environ.get("TB_CLAIMS", "4"))
        g = max(1, plan["num_units"] // (num_cores * claims))
    return max(1, min(g, module.l1_cap_block_tile_rows(plan["block_width_tiles"], plan["row_cb_depth"])))


def make_dyn_builder(module, dynamic=True):
    def create_program_descriptor(input_tensor, weight, output_tensor, plan):
        device = input_tensor.device()
        all_cores = plan["all_cores"]
        core_group_1, core_group_2 = plan["core_roles"]
        units_g1, units_g2 = plan["units_per_core"]
        w = plan["block_width_tiles"]
        num_units = plan["num_units"]
        # core order identical to the op's descriptor (static split ranges)
        cores = []
        static = []
        begin = 0
        for group, units in ((core_group_1, units_g1), (core_group_2, units_g2)):
            if units == 0:
                continue
            for cr in group.ranges():
                for y in range(cr.start.y, cr.end.y + 1):
                    for x in range(cr.start.x, cr.end.x + 1):
                        cores.append((x, y))
                        static.append((begin, units))
                        begin += units
        num_cores = len(cores)
        G = claim_size(module, plan, num_cores)
        print(
            f"TB_PLAN variant={'dyn' if dynamic else 'static'} units={num_units} cores={num_cores} w={w} G={G}",
            flush=True,
        )

        cbs = [
            _cb(CB_INDEX_SLOTS, ttnn.uint32, plan["index_slot_bytes"], plan["index_slot_depth"] * G, all_cores),
            _cb(CB_GATHERED_ROWS, ttnn.uint16, plan["tile_bytes"], plan["row_cb_depth"] * G * w, all_cores),
            _cb(CB_OUTPUT_TILES, ttnn.uint16, plan["tile_bytes"], plan["out_cb_depth"] * w, all_cores),
            _cb(CB_CTRL_COMPUTE, ttnn.uint32, CTRL_PAGE, CTRL_DEPTH, all_cores),
            _cb(CB_CTRL_WRITER, ttnn.uint32, CTRL_PAGE, CTRL_DEPTH, all_cores),
        ]
        counter = device.worker_core_from_logical_core(ttnn.CoreCoord(*cores[0]))
        reader_ct = [
            CB_INDEX_SLOTS,
            CB_GATHERED_ROWS,
            w,
            plan["width_chunks"],
            G,
            plan["index_slot_depth"],
            plan["tensor_rows_per_image"],
            plan["S"],
            input_tensor.buffer_aligned_page_size(),
            weight.buffer_aligned_page_size(),
            1 if input_tensor.layout == ttnn.TILE_LAYOUT else 0,
            CB_CTRL_COMPUTE,
            CB_CTRL_WRITER,
            num_units,
            num_cores,
            counter.x,
            counter.y,
            COUNTER_SEM_ID,
            1 if dynamic else 0,
        ]
        reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
        reader_ct.extend(ttnn.TensorAccessorArgs(weight).get_compile_time_args())
        writer_ct = [
            CB_OUTPUT_TILES,
            w,
            plan["width_chunks"],
            plan["tensor_width_tiles"],
            output_tensor.buffer_aligned_page_size(),
            CB_CTRL_WRITER,
        ]
        writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
        compute_ct = [CB_GATHERED_ROWS, CB_OUTPUT_TILES, w, CB_CTRL_COMPUTE]

        idx_addr, w_addr, out_addr = (
            input_tensor.buffer_address(),
            weight.buffer_address(),
            output_tensor.buffer_address(),
        )
        reader_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, ((x, y), (b, n)) in enumerate(zip(cores, static)):
            reader_rt[x][y] = [idx_addr, w_addr, i, b, n]
            writer_rt[x][y] = [out_addr]
        defines = _zone_defines()
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "reader_dyn.cpp"),
                core_ranges=all_cores,
                compile_time_args=reader_ct,
                runtime_args=reader_rt,
                defines=defines,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "writer_dyn.cpp"),
                core_ranges=all_cores,
                compile_time_args=writer_ct,
                runtime_args=writer_rt,
                defines=defines,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "compute_dyn.cpp"),
                core_ranges=all_cores,
                compile_time_args=compute_ct,
                runtime_args=ttnn.RuntimeArgs(),
                defines=defines,
                config=ttnn.ComputeConfigDescriptor(),
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=COUNTER_SEM_ID, core_ranges=all_cores, initial_value=0)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs), tuple(cores)

    return create_program_descriptor


def patch_dyn_addresses(entry, input_tensor, weight, output_tensor):
    descriptor, cores = entry
    rr = descriptor.kernels[0].runtime_args
    wr = descriptor.kernels[1].runtime_args
    for x, y in cores:
        a = rr[x][y]
        a[0] = input_tensor.buffer_address()
        a[1] = weight.buffer_address()
        wr[x][y][0] = output_tensor.buffer_address()


def make_nocswap_builder(module, orig):
    def create_program_descriptor(input_tensor, weight, output_tensor, plan):
        descriptor, cores = orig(input_tensor, weight, output_tensor, plan)
        descriptor.kernels[0].config = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
        )
        descriptor.kernels[1].config = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
        )
        print("TB_PLAN variant=nocswap reader NOC_1 writer NOC_0", flush=True)
        return descriptor, cores

    return create_program_descriptor


def install(module, variant, monkeypatch):
    if variant in ("", "base"):
        return
    if variant == "nocswap":
        monkeypatch.setattr(
            module, "create_program_descriptor", make_nocswap_builder(module, module.create_program_descriptor)
        )
    elif variant in ("dyn", "static"):
        monkeypatch.setattr(module, "create_program_descriptor", make_dyn_builder(module, dynamic=(variant == "dyn")))
        monkeypatch.setattr(module, "patch_buffer_addresses", patch_dyn_addresses)
    else:
        raise ValueError(f"TB_VARIANT={variant!r}")
    module._descriptor_cache.clear()
