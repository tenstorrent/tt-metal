# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""moe_ksum: the decode MoE's weighted sum over k after the combine, as one program.

out[t, :] = sum_j weights[t, j] * combined[j, 0, t, :] for the combine output combined [k, 1, N, H] (ROW_MAJOR) and
the routing weights [1, 1, N, k] (TILE) -> [1, 1, N, H] TILE.

tt/moe.py weighted_sum_over_k computes the same sum as four programs: a tilize of the flattened combine output
[k * N, H] (padded to whole tiles), weights x expand, x mask (the selector S [N, k * N], S[t, j * N + t] = w[t, j]),
and the matmul S @ F. Here one core per 32-column slice of H reads its slice of the k * N rows, the reader writes the
selector tiles straight from the weights tile, and the compute kernel tilizes the slice and accumulates S_b @ F_b in
DST (fp32, HiFi4), as the matmul does.
"""

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "moe_ksum"
KERNELS = {name: fp.kernel_source(NAME, f"{name}.cpp") for name in ("reader", "compute", "writer")}
CB = {"cb_rm": 0, "cb_flat": 1, "cb_sel": 2, "cb_w": 3, "cb_out": 4}


def row_tiles(top_k, tokens):
    """Tiles of 32 rows that hold the k * N rows of the flattened combine output."""
    return -(-(top_k * tokens) // fp.TILE)


def supports(combined, weights):
    """Whether the fused k-sum takes these operands: bf16 ROW_MAJOR combine output [k, 1, N, H] with N <= 32 and H a
    multiple of 32, and bf16 TILE weights [1, 1, N, k] with k <= 32."""
    k, one, n, hidden = (int(v) for v in combined.shape)
    w_shape = tuple(int(v) for v in weights.shape)
    return (
        one == 1
        and 1 <= n <= fp.TILE
        and 1 <= k <= fp.TILE
        and hidden % fp.TILE == 0
        and combined.layout == ttnn.ROW_MAJOR_LAYOUT
        and combined.dtype == ttnn.bfloat16
        and w_shape == (1, 1, n, k)
        and weights.layout == ttnn.TILE_LAYOUT
        and weights.dtype == ttnn.bfloat16
    )


def weighted_k_sum(combined, weights, memory_config):
    """[1, 1, N, H] TILE: the routing-weighted sum over k of the combine output (see the module docstring)."""
    if not supports(combined, weights):
        raise ValueError(
            f"moe_ksum: unsupported operands {list(combined.shape)} {combined.dtype} {combined.layout}, "
            f"{list(weights.shape)} {weights.dtype} {weights.layout}"
        )
    k, _, n, hidden = (int(v) for v in combined.shape)
    tiles = row_tiles(k, n)
    mesh = combined.device()
    grid = mesh.compute_with_storage_grid_size()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n, hidden]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, memory_config
    )
    work = fp.split_work(hidden // fp.TILE, grid)
    cores = fp.core_ranges(work, grid)
    named = {**CB, "tokens": n, "top_k": k, "row_tiles": tiles}
    reader = fp.reader_kernel(
        KERNELS["reader"],
        cores,
        fp.accessor_args(combined) + fp.accessor_args(weights),
        [(w.core, [combined.buffer_address(), weights.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        KERNELS["writer"],
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["compute"], cores, [(w.core, [w.count]) for w in work], named=named, fp32_dest=True
    )
    cbs = [
        fp.cb_descriptor(CB["cb_rm"], ttnn.bfloat16, 2 * tiles, cores),
        fp.cb_descriptor(CB["cb_flat"], ttnn.bfloat16, 2 * tiles, cores),
        fp.cb_descriptor(CB["cb_sel"], ttnn.bfloat16, tiles, cores),
        fp.cb_descriptor(CB["cb_w"], ttnn.bfloat16, 1, cores),
        fp.cb_descriptor(CB["cb_out"], ttnn.bfloat16, 2, cores),
    ]
    return fp.run([combined, weights, out], [reader, writer, compute], cbs)


def selector_reference(weights):
    """The selector tiles the reader writes, on the host: weights [N, k] -> S [N, row_tiles * 32] with
    S[t, j * N + t] = weights[t, j] (zero elsewhere). S @ F, F the combine output flattened to [k * N, H] and padded
    with zero rows, is the weighted sum over k."""
    import torch

    n, k = weights.shape
    s = torch.zeros(n, row_tiles(k, n) * fp.TILE, dtype=weights.dtype)
    for j in range(k):
        for t in range(n):
            s[t, j * n + t] = weights[t, j]
    return s
