# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""tail_static experiment: static, host-decided byte-balanced split, installed over the op by monkeypatch.

install(module, monkeypatch) replaces g6_embedding.create_program_descriptor in this process only and
clears the descriptor cache. Nothing under the op tree is edited. The op's _plan is used as is
(block_width_tiles, token_split, dual_noc ...); only the per-core work assignment changes.

Env:
  TS_VARIANT  base  : the op unchanged
              ts0   : this dir's two-phase kernels, the op's split (control: kernel copy == op)
              place : this dir's kernels, the op's unit counts, heavier cores placed on the fast rows
              tail  : whole units q = U // C on every core; the R = U % C remainder tile-rows are cut into
                      pieces (TS_TAIL_W tiles wide x TS_TAIL_SPLIT token bands) spread over all cores
  TS_ORDER    rowwise (op order: logical y ascending, x ascending) | fastfirst (logical y descending:
              NoC0 y-gradient puts physical y=11 = logical y 9 at 16-31 % of median span, y=2 at 165-172 %)
  TS_TAIL_W, TS_TAIL_SPLIT   piece shape (default 20, 2 -> 4 pieces per 2560 B unit)
"""

import os
from pathlib import Path

import ttnn

HERE = Path(__file__).resolve().parent
KDIR = HERE / "kernels"
CB_INDEX_SLOTS, CB_GATHERED_ROWS, CB_OUTPUT_TILES = 0, 1, 2


def _cb(index, fmt, page, pages, cores):
    return ttnn.CBDescriptor(
        total_size=page * pages,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
    )


def assignment(plan, grid_x, grid_y, variant, order, tail_w, tail_split):
    """Per-core (x, y, main_begin, main_n, tail_begin, tail_n) plus the tail shape. Pure host arithmetic."""
    num_units = plan["num_units"]
    cores_rowwise = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    C = len(cores_rowwise)
    if order == "fastfirst":
        cores = sorted(cores_rowwise, key=lambda c: (-c[1], c[0]))
    else:
        cores = cores_rowwise
    rows = []
    tail = None
    use_tail = (
        variant == "tail"
        and plan["token_split"] == 1
        and plan["width_chunks"] == 1
        and num_units >= C
        and num_units % C != 0
        and plan["block_width_tiles"] % tail_w == 0
    )
    if use_tail:
        q, R = divmod(num_units, C)
        wc_t = plan["block_width_tiles"] // tail_w
        g = wc_t * tail_split
        P = R * g
        base, extra = divmod(P, C)
        pb = 0
        for i, (x, y) in enumerate(cores):
            n_t = base + (1 if i < extra else 0)
            rows.append((x, y, i * q, q, pb, n_t))
            pb += n_t
        assert pb == P
        tail = dict(w=tail_w, wc=wc_t, ts=tail_split, row0=q * C, block=plan["block_width_tiles"] // tail_w, g=g)
    else:
        q, R = divmod(num_units, C)
        n_cores = min(C, num_units)
        begin = 0
        for i in range(n_cores):
            x, y = cores[i]
            n = q + (1 if i < R else 0)
            rows.append((x, y, begin, n, 0, 0))
            begin += n
        assert begin == num_units
    return rows, tail


def make_builder(module, variant, order, tail_w, tail_split):
    def create_program_descriptor(input_tensor, weight, output_tensor, plan):
        grid = input_tensor.device().compute_with_storage_grid_size()
        rows, tail = assignment(plan, grid.x, grid.y, variant, order, tail_w, tail_split)
        main_w = plan["block_width_tiles"]
        main_n_max = max(r[3] for r in rows)
        main_block = max(1, min(main_n_max, module.l1_cap_block_tile_rows(main_w, plan["row_cb_depth"])))
        if tail is None:
            tail = dict(w=main_w, wc=plan["width_chunks"], ts=1, row0=0, block=1, g=1)
        stride = max(main_block, tail["block"])
        depth_rows = plan["row_cb_depth"]
        loads = [r[3] + r[5] / tail["g"] for r in rows]
        print(
            f"TS_PLAN variant={variant} order={order} units={plan['num_units']} cores={len(rows)} w={main_w} "
            f"main_block={main_block} tail={tail} max_load={max(loads):.4f} mean_load={sum(loads) / len(loads):.4f}",
            flush=True,
        )
        tile_bytes = plan["tile_bytes"]
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y, *_ in rows])
        cbs = [
            _cb(CB_INDEX_SLOTS, ttnn.uint32, plan["index_slot_bytes"], plan["index_slot_depth"] * stride, core_set),
            _cb(CB_GATHERED_ROWS, ttnn.uint16, tile_bytes, depth_rows * main_block * main_w, core_set),
            _cb(CB_OUTPUT_TILES, ttnn.uint16, tile_bytes, plan["out_cb_depth"] * main_w, core_set),
        ]
        dual = 1 if plan["dual_noc"] else 0
        reader_ct = [
            CB_INDEX_SLOTS,
            CB_GATHERED_ROWS,
            main_w,
            plan["width_chunks"],
            main_block,
            plan["index_slot_depth"],
            plan["tensor_rows_per_image"],
            plan["S"],
            input_tensor.buffer_aligned_page_size(),
            weight.buffer_aligned_page_size(),
            1 if input_tensor.layout == ttnn.TILE_LAYOUT else 0,
            plan["token_split"],
            dual,
            tail["w"],
            tail["wc"],
            tail["block"],
            tail["ts"],
            tail["row0"],
            stride,
        ]
        reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
        reader_ct.extend(ttnn.TensorAccessorArgs(weight).get_compile_time_args())
        writer_ct = [
            CB_OUTPUT_TILES,
            main_w,
            plan["width_chunks"],
            plan["tensor_width_tiles"],
            output_tensor.buffer_aligned_page_size(),
            plan["token_split"],
            dual,
            tail["w"],
            tail["wc"],
            tail["ts"],
            tail["row0"],
        ]
        writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
        compute_ct = [CB_GATHERED_ROWS, CB_OUTPUT_TILES, main_w, tail["w"]]

        idx_addr, w_addr, out_addr = (
            input_tensor.buffer_address(),
            weight.buffer_address(),
            output_tensor.buffer_address(),
        )
        reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        cores = []
        for x, y, mb, mn, tb, tn in rows:
            reader_rt[x][y] = [idx_addr, w_addr, mb, mn, tb, tn, 0]
            writer_rt[x][y] = [out_addr, mb, mn, tb, tn, 0]
            compute_rt[x][y] = [mn, tn, 0]
            cores.append((x, y))
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "reader_ts.cpp"),
                core_ranges=core_set,
                compile_time_args=reader_ct,
                runtime_args=reader_rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "writer_ts.cpp"),
                core_ranges=core_set,
                compile_time_args=writer_ct,
                runtime_args=writer_rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "compute_ts.cpp"),
                core_ranges=core_set,
                compile_time_args=compute_ct,
                runtime_args=compute_rt,
                config=ttnn.ComputeConfigDescriptor(),
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), tuple(cores)

    return create_program_descriptor


def install(module, monkeypatch):
    variant = os.environ.get("TS_VARIANT", "base")
    order = os.environ.get("TS_ORDER", "rowwise")
    tail_w = int(os.environ.get("TS_TAIL_W", "20"))
    tail_split = int(os.environ.get("TS_TAIL_SPLIT", "2"))
    print(f"BENCH_TS variant={variant} order={order} tail_w={tail_w} tail_split={tail_split}", flush=True)
    module._descriptor_cache.clear()
    if variant == "base":
        return
    assert variant in ("ts0", "place", "tail"), variant
    if variant == "place":
        order = "fastfirst"
    monkeypatch.setattr(module, "create_program_descriptor", make_builder(module, variant, order, tail_w, tail_split))
