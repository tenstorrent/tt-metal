# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""moe_ksum: the decode MoE's weighted sum over k after the combine, as one program.

out[t, :] = sum_j weights[t, j] * combined[j, 0, t, :] for the combine output combined [k, 1, N, H] (ROW_MAJOR) and
the routing weights [1, 1, N, k] (TILE, or ROW_MAJOR as the fused router tail returns them: the reader then takes each
token's row as it is, so no tilize of the weights runs before the program) -> [1, 1, N, H] TILE.

tt/moe.py weighted_sum_over_k computes the same sum as four programs (a tilize of the flattened combine output,
weights x expand, x mask, and the selector matmul). Here the slots are laid out one tile row each: F [k * 32, H] with
row j * 32 + t = combined[j, 0, t] for t < N and zero below, and S [N, k * 32] with S[t, j * 32 + t] = w[t, j]
(diagonal tiles). A token's k terms are one per K tile at its own row for any N, so a row rounds the same at every N
(plain decode and the verify step). Each core owns COLS_PER_CORE consecutive 32-column slices of H and reads them
with one contiguous read per (slot, token) row; the reader writes the selector tiles straight from the weights tile,
and the compute kernel tilizes the slices and accumulates S_j @ F_j per column in DST (fp32, HiFi4).
"""

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "moe_ksum"
KERNELS = {name: fp.kernel_source(NAME, f"{name}.cpp") for name in ("reader", "compute", "writer")}
CB = {"cb_rm": 0, "cb_flat": 1, "cb_sel": 2, "cb_w": 3, "cb_out": 4}
# Output columns (32-column slices of H) per core: wider contiguous row reads on fewer cores.
COLS_PER_CORE = 1
# ROW_MAJOR weights: bytes between two tokens' rows in cb_w (reader.cpp W_RM_STRIDE); 32 rows fill the one-tile cb_w.
W_RM_STRIDE = 64
BF16_BYTES = 2


def row_tiles(top_k, tokens):
    """Tile rows of F: one per slot, whatever the token count (N <= 32)."""
    return top_k


def columns_per_core(columns, wanted, cores):
    """The columns each core takes: the largest divisor of columns not above wanted (every core the same whole
    columns), raised to the smallest divisor that fits the cores if that is not enough."""
    divisors = [c for c in range(1, columns + 1) if columns % c == 0]
    fits = [c for c in divisors if columns // c <= cores]
    below = [c for c in fits if c <= max(wanted, 1)]
    return max(below) if below else min(fits)


def supports(combined, weights):
    """Whether the fused k-sum takes these operands: bf16 ROW_MAJOR combine output [k, 1, N, H] with N <= 32 and H a
    multiple of 32, and bf16 weights [1, 1, N, k] with k <= 32, TILE or ROW_MAJOR."""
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
        and weights.layout in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)
        and weights.dtype == ttnn.bfloat16
    )


def weighted_k_sum(combined, weights, memory_config, cols_per_core=None):
    """[1, 1, N, H] TILE: the routing-weighted sum over k of the combine output (see the module docstring).
    cols_per_core: output columns per core (COLS_PER_CORE when None; see columns_per_core)."""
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
    columns = hidden // fp.TILE
    block = columns_per_core(columns, COLS_PER_CORE if cols_per_core is None else cols_per_core, grid.x * grid.y)
    work = fp.split_work(columns, grid, cores=columns // block)
    cores = fp.core_ranges(work, grid)
    named = {**CB, **weights_args(weights.layout, k), "tokens": n, "top_k": k, "row_tiles": tiles, "block": block}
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
        fp.cb_descriptor(CB["cb_rm"], ttnn.bfloat16, tiles * block, cores),  # one column block
        fp.cb_descriptor(CB["cb_flat"], ttnn.bfloat16, tiles * block, cores),
        fp.cb_descriptor(CB["cb_sel"], ttnn.bfloat16, tiles, cores),
        fp.cb_descriptor(CB["cb_w"], ttnn.bfloat16, 1, cores),
        fp.cb_descriptor(CB["cb_out"], ttnn.bfloat16, 2, cores),
    ]
    return fp.run([combined, weights, out], [reader, writer, compute], cbs)


def weights_args(layout, top_k):
    """The reader's named args for the weights' layout: weights_rm, and w_row_bytes (one ROW_MAJOR page: k bf16)."""
    return {"weights_rm": int(layout == ttnn.ROW_MAJOR_LAYOUT), "w_row_bytes": top_k * BF16_BYTES}


def tile_word(r, c):
    """reader.cpp tile_word: the 16-bit word of element (r, c) in a bf16 32 x 32 tile (four 16 x 16 faces)."""
    return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15)


def selector_from_cb_w(cb_w, tokens, top_k, weights_rm):
    """The reader's selector diagonals from its cb_w words (a host emulation of reader.cpp): [N, k] with entry (t, j)
    the word it copies to S_j[t, t]: tile_word(t, j) for a TILE weights tile, t * W_RM_STRIDE / 2 + j for ROW_MAJOR
    rows."""
    import torch

    row_words = W_RM_STRIDE // BF16_BYTES
    words = [[t * row_words + j if weights_rm else tile_word(t, j) for j in range(top_k)] for t in range(tokens)]
    return cb_w[torch.tensor(words)]


def selector_reference(weights):
    """The selector tiles the reader writes, on the host: weights [N, k] -> S [N, k * 32] with S[t, j * 32 + t] =
    weights[t, j] (zero elsewhere). S @ F, F the combine output with slot j at rows j * 32 .. j * 32 + N - 1 and zero
    rows below, is the weighted sum over k."""
    import torch

    n, k = weights.shape
    s = torch.zeros(n, k * fp.TILE, dtype=weights.dtype)
    for j in range(k):
        for t in range(n):
            s[t, j * fp.TILE + t] = weights[t, j]
    return s
