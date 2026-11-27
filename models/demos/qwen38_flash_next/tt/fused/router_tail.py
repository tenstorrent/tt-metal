# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""router_tail: the MoE router tail at decode as one program.

fp32 router logits [1, 1, rows, 512] (TILE, rows 1..32) -> ROW_MAJOR bf16 routing weights and uint16 expert ids
[1, 1, rows, top_k], the chain softmax(numeric stable) -> topk(k, largest, sorted) -> sum -> div -> typecast(bf16) ->
to_layout(ROW_MAJOR) x2 -> typecast(uint16). softmax over all experts, then the top-k renormalized, equals the softmax
over the top-k logits that Qwen38MoE.route computes (norm_topk_prob), and the top-k here sorts the fp32
probabilities instead of the bf16 logits.

It replaces the decode router's typecast, untilize, multicore top-16, tilize, slices, single-core gather of the fp32
logits (~37 us per layer), softmax and typecasts (24 Nov profile: ~80 us per layer after the router matmul); the ids
come out ROW_MAJOR uint16, the form all_to_all_dispatch takes.

Ported from upstream models/demos/blackhole/qwen38_flash_next/ttnn/fused/router_tail (Apache-2.0). Changes for this
tree: the top-k local sort copy (kernels/router_tail/topk_lanes.h) is regenerated from this tree's LLK
(topk_lanes_gen.py); exp_live.h runs the precise exp on the core's live token rows only, as upstream (its
_sfpu_check_ call takes this tree's two template arguments); bcast inits use the *_init_short names; the placement avoids the decode linears' storage cores and the DRAM bank
reader cores, without the moe_compute drain core (moe_compute is not used here).

The top-k LLK sorts a tile's 32 token columns in four independent passes of eight tokens; there is one core per pass
that holds a live token, and each core runs only its pass of every sort and writes only its tokens.
"""

import dataclasses

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "router_tail"
EXPERTS = 512
WIDTH_TILES = EXPERTS // fp.TILE
TOP_K = 10
STAGE_PAGES = 4  # 8 KB of bf16 tile pages for the writer's two 2 KB row stages plus alignment
KERNELS = {name: fp.kernel_source(NAME, f"{name}_router_tail.cpp") for name in ("reader", "compute", "writer")}
PASSES = 4
# The eight token rows each sort pass covers: pass (face, col) = rows of face `face` with row parity `col` (upstream's
# device measurement). The four sets partition the tile.
PASS_TOKENS = tuple(frozenset(range(16 * face + col, 16 * face + 16, 2)) for face in range(2) for col in range(2))
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.uint16: 2048, ttnn.float32: 4096, ttnn.uint32: 4096}

# Circular buffers: (name, index, dtype, pages); the names are the kernels' named compile-time args.
CBS = (
    ("cb_in0", 0, ttnn.float32, WIDTH_TILES),
    ("cb_max_scaler", 1, ttnn.float32, 1),
    ("cb_sum_scaler", 2, ttnn.float32, 1),
    ("cb_norm_scaler", 3, ttnn.float32, 1),
    ("cb_max", 4, ttnn.float32, 1),
    ("cb_exps", 5, ttnn.float32, WIDTH_TILES),
    ("cb_recip", 6, ttnn.float32, 1),
    ("cb_probs", 7, ttnn.float32, WIDTH_TILES),
    ("cb_index", 8, ttnn.uint32, WIDTH_TILES),
    ("cb_vals_t", 9, ttnn.float32, 1),
    ("cb_idx_t", 10, ttnn.uint32, 1),
    ("cb_vals", 11, ttnn.float32, 1),  # [token, k] values; the reader zeroes the padding in place -> the sum's input
    ("cb_vals_ready", 12, ttnn.uint16, 1),  # token: the reader finished the zero fill
    ("cb_pad_div", 13, ttnn.float32, 1),  # [token, k] values for the division
    ("cb_sums", 14, ttnn.float32, 1),  # row sums; the reader broadcasts column 0 in place -> the division's rhs
    ("cb_sums_ready", 15, ttnn.uint16, 1),  # token: the reader finished the broadcast
    ("cb_scores", 16, ttnn.bfloat16, 1),
    ("cb_stage", 17, ttnn.bfloat16, STAGE_PAGES),  # writer staging: 2 x 32 rows x 64 B, 64-B aligned inside
)
TOKEN_CBS = ("cb_vals_ready", "cb_sums_ready")
TOKEN_PAGE_BYTES = 32
UNPACK_TO_DEST_FP32 = ("cb_probs", "cb_vals_t", "cb_vals", "cb_pad_div", "cb_sums")
CB_INDEX = {name: index for name, index, _dtype, _pages in CBS}

# Placement: never the decode linears' activation storage cores, nor any chip's DRAM bank reader cores (the
# DRAM-sharded matmuls' L1 buffers live there). The scan takes the last free row-run of as many cores as the rows'
# live sort passes (x from the right, y from the bottom), so the program lands on the same cores on every chip.
STORAGE_CORES = tuple((x, 0) for x in range(5))


def supports(logits, *, n_experts, top_k, norm_topk_prob):
    """Whether route() can take the fused tail: one tile row of fp32 / bf16 TILE logits over 512 experts, top-k <= 16,
    renormalized top-k weights."""
    shape = tuple(int(v) for v in logits.shape)
    return (
        norm_topk_prob
        and n_experts == EXPERTS
        and 1 <= top_k <= 16
        and len(shape) == 4
        and shape[:2] == (1, 1)
        and shape[3] == EXPERTS
        and 1 <= shape[2] <= fp.TILE
        and logits.dtype in (ttnn.float32, ttnn.bfloat16)
        and logits.layout == ttnn.TILE_LAYOUT
    )


def lanes_plan(rows, pass_tokens=PASS_TOKENS):
    """(pass_mask, token_mask) per core for `rows` live tokens: one core per sort pass that holds a live token."""
    if not 1 <= rows <= fp.TILE:
        raise ValueError(f"router tail lanes: rows must be 1..{fp.TILE}, got {rows}")
    plan = []
    for p, tokens in enumerate(pass_tokens):
        owned = [t for t in range(rows) if t in tokens]
        if owned:
            plan.append((1 << p, sum(1 << t for t in owned)))
    return plan


def free_run(grid_x, grid_y, reserved, width):
    """(x0, y) of the first run of `width` free cores in one grid row: x0 from grid_x - width down, y from the last row
    up. Raises when nothing fits."""
    taken = frozenset(reserved)
    for x0 in range(grid_x - width, -1, -1):
        for y in range(grid_y - 1, -1, -1):
            if not any((x, y) in taken for x in range(x0, x0 + width)):
                return x0, y
    raise RuntimeError(f"no {width} free cores in one row of the {grid_x}x{grid_y} grid outside {len(taken)} reserved")


def reserved_cores(mesh):
    """The storage cores and every chip's DRAM bank reader cores (NoC 0)."""
    cores = set(STORAGE_CORES)
    rows, cols = (int(v) for v in mesh.shape)
    for r in range(rows):
        for c in range(cols):
            assignment = mesh.get_optimal_dram_bank_to_logical_worker_assignment(
                ttnn.NOC.RISCV_0_default, ttnn.MeshCoordinate(r, c)
            )
            cores.update((int(core.x), int(core.y)) for core in assignment.values())
    return frozenset(cores)


@dataclasses.dataclass(frozen=True)
class Prepared:
    """What the router tail needs on one mesh, from prepare(): the index tiles on the device, the compute grid and the
    reserved cores. The owner (Qwen38MoE) keeps it for its own lifetime, so nothing outlives the mesh it was made on."""

    index_template: object
    grid: tuple
    reserved: frozenset

    def lane_cores(self, count):
        """`count` free cores in one row (host only, so a capture can place a new row count too)."""
        x0, y = free_run(*self.grid, self.reserved, count)
        return [ttnn.CoreCoord(x0 + i, y) for i in range(count)]


def prepare(mesh):
    """The pre-transposed index tiles the top-k sorts alongside the values (tile w holds w * 32 + k in row k), one
    uint32 TILE tensor [1, 1, 32, 512] in DRAM, and the placement's device reads. Call before a capture."""
    grid = mesh.compute_with_storage_grid_size()
    k = torch.arange(fp.TILE, dtype=torch.int32).reshape(fp.TILE, 1)
    tile_base = (torch.arange(EXPERTS, dtype=torch.int32) // fp.TILE * fp.TILE).reshape(1, EXPERTS)
    template = (tile_base + k).reshape(1, 1, fp.TILE, EXPERTS)
    index_template = ttnn.from_torch(
        template,
        dtype=ttnn.uint32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    return Prepared(index_template, (int(grid.x), int(grid.y)), reserved_cores(mesh))


def _cb(name, index, dtype, pages, cores, logits_dtype):
    dtype = logits_dtype if name == "cb_in0" else dtype
    page = TOKEN_PAGE_BYTES if name in TOKEN_CBS else TILE_BYTES[dtype]
    return ttnn.CBDescriptor(
        total_size=pages * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def program_parts(logits, prepared, scores, indices, *, rows, top_k):
    """(kernels, cbs) of the router tail on its lane cores, one per sort pass that holds a live token."""
    plan = lanes_plan(rows)
    cores = prepared.lane_cores(len(plan))
    index_template = prepared.index_template
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    named = [(name, index) for name, index, _dtype, _pages in CBS] + [
        ("Wt", WIDTH_TILES),
        ("top_k", top_k),
        ("stage_pages", STAGE_PAGES),
    ]
    cbs = [_cb(name, index, dtype, pages, grid, logits.dtype) for name, index, dtype, pages in CBS]

    def per_core(args_of):
        # one tile row: tile_row 0, rows_in_tile = rows
        return [(core, args_of(rows, p, m)) for core, (p, m) in zip(cores, plan)]

    reader = fp.reader_kernel(
        KERNELS["reader"],
        grid,
        fp.accessor_args(logits) + fp.accessor_args(index_template),
        per_core(lambda r, _p, m: [logits.buffer_address(), index_template.buffer_address(), 0, r, m]),
        named=named,
    )
    writer = fp.writer_kernel(
        KERNELS["writer"],
        grid,
        fp.accessor_args(scores) + fp.accessor_args(indices),
        per_core(lambda r, _p, m: [scores.buffer_address(), indices.buffer_address(), 0, r, m]),
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["compute"],
        grid,
        per_core(lambda _r, p, m: [p, m]),
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=[CB_INDEX[name] for name in UNPACK_TO_DEST_FP32],
    )
    return [reader, writer, compute], cbs


def router_tail(logits, prepared, *, top_k=TOP_K, memory_config=ttnn.L1_MEMORY_CONFIG):
    """(weights, ids): ROW_MAJOR bf16 / uint16 [1, 1, rows, top_k] from fp32 (or bf16) TILE logits [1, 1, rows, 512].
    prepared: prepare() on the logits' mesh."""
    rows = int(logits.shape[-2])
    if not supports(logits, n_experts=EXPERTS, top_k=top_k, norm_topk_prob=True):
        raise ValueError(f"router tail: unsupported logits {list(logits.shape)} {logits.dtype} {logits.layout}")
    mesh = logits.device()
    shape = ttnn.Shape([1, 1, rows, top_k])
    scores = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    indices = ttnn.allocate_tensor_on_device(shape, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    kernels, cbs = program_parts(logits, prepared, scores, indices, rows=rows, top_k=top_k)
    fp.run([logits, prepared.index_template, scores, indices], kernels, cbs)
    return scores, indices
