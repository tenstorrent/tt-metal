# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``moe_front``: the router + shared-expert front of the Qwen4-35B-A3B MoE sub-block of ONE chip as one ``generic_op`` program
(JIT kernels, no C++ build; B2-MOEBLOCK task 2).  x ``[1,1,32,2048]`` bf16 TILE ->

* ``idx`` / ``scores`` (top-8 of the bf16 router logits, softmax over the 8) in the four forms ``moe_compute`` and the fast
  reduce read (the drain-core L1 shards and the row-major DRAM tensors),
* ``x_rows`` (the row-major activation of ``moe_compute``, optional ``do_xrm``),
* ``shared`` = the shared-expert partial ``sigmoid(x . wsg) * (silu(x Wg) * (x Wu)) Wd`` ``[1,1,32,2048]`` bf16 TILE.

Replaces the stock chain (router matmul, topk, softmax, 2 untilizes, 3 shared matmuls, silu*mul, scale, x untilize: 17 programs,
91.7 us in B2-MOEBLOCK); the combine add stays a stock ``ttnn.add`` (``F2`` is that add: the shared down product and its
scale moved into this program because they overlap the router chain).  Design and the deadlock review: ``F1F2_DESIGN.md`` next
to RESULT.md; kernels in ``kernels/`` (``mf_*``).

Core roles on the 11 x 10 grid (``Layout``; NoC columns break after logical x = 6):

* 64 **workers** (the 7 x 10 block minus 6 spare cores; worker c = K tile c of x).  NoC 1 kernel (``worker_weights``): streams
  the worker's weights (8 router tiles, 4 gate + 4 up + scalar gate, 4 down; ``prepare_*``: DRAM-sharded so a worker's tiles are
  contiguous), later (workers 0..31 = tokens) runs the top-8 + softmax of token c.  NoC 0 kernel (``worker_dm``): x tile,
  x_rows, the 17 partial tiles to the reducers, the block tile.  Compute: the 17 partials, then the down product * gate.
* 17 **reducers** at x = 7 / 8: sum the 64 partial tiles of one output tile (router logits 0..7, gate 8..11, up 12..15, scalar
  gate 16); router tiles are scattered row by row to the token workers, the shared tiles go to the gather core.
* the **gather core** (8, 7): silu(gate) * up and sigmoid(scalar gate), multicast to the worker rectangle.

Synchronisation is **flag in payload** only (no semaphores): see ``kernels/mf_common.h``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

import ttnn

from .. import program as fp

NAME = "moe_front"
KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
TILE = fp.TILE
TOKENS = 32
HIDDEN = 2048
K_TILES = HIDDEN // TILE  # 64 = workers
WORKERS = K_TILES
NR, NG, NU, NSG, NDN = 8, 4, 4, 1, 4  # router / gate / up / scalar-gate / down tiles per worker
NS = NG + NU + NSG  # 9 shared tiles of the first matmul
NT = NR + NS  # 17 partial tiles = reducers
WS_PER_WORKER = NS + NDN  # 13 shared weight tiles per worker
MID_PAGES = NG + 1  # mid 0..3 + the sigmoid gate
SLOTS = NR  # logit slots per token worker
BF16, FP32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
FLAG_TAIL = 16
LG_PAGE = 64 + FLAG_TAIL  # 32 logits (bf16) + tail
GATHER_CANDIDATES = [(8, 7), (9, 7), (8, 6), (9, 6)]
REDUCER_CELLS = [(x, y) for y in range(9, 4, -1) for x in range(7, 11)]  # 4 columns x 5 rows right of the worker block
STATUS_TOKEN, STATUS_RED, STATUS_PAGES = 128, 256, 288  # status tensor pages: see kernels/mf_common.h
WALL_TICKS_PER_US = 1350  # the device wall clock (get_timestamp_32b) runs at <= 1.35 GHz: this many ticks is >= 1 us


def kernel(name: str) -> str:
    path = KERNEL_DIR / f"mf_{name}.cpp"
    if not path.is_file():
        raise FileNotFoundError(f"moe_front kernel source {path} is absent")
    return str(path)


KERNELS = {
    n: kernel(n)
    for n in (
        "worker_dm",
        "worker_weights",
        "worker_compute",
        "red_reader",
        "red_compute",
        "red_writer",
        "g_compute",
        "g_writer",
    )
}
NOC_PROBE = str(KERNEL_DIR / "mf_noc_probe.cpp")

# CB indices (one namespace for every core role; a landing CB is declared on its receivers AND its senders)
CB = dict(
    x=0,
    xs=1,
    q=2,
    wr=3,
    ws=4,
    wdn=5,
    mid=6,
    out=7,
    dn=8,
    part=9,
    lg=10,
    ob=11,
    zero=12,
    rs=13,
    rows=14,
    gin=15,
    gout=16,
    sb=17,
)


@dataclass(frozen=True)
class FrontOpts:
    do_xrm: bool = (
        True  # write moe_compute's RM activation from the workers (False: the stock untilize stays in the chain)
    )
    do_shared: bool = True  # shared expert (gate / up / scalar gate partials, gather, down)
    do_topk: bool = True  # router top-8 + softmax on the token workers (False: only the reduced logits tiles, debug)
    do_dbg: bool = False  # the reducers also write their summed tile to the debug tensor (stage-1 check)
    router_dtype: str = "bf16"  # router weights in DRAM
    shared_dtype: str = "bf8"  # shared gate / up / scalar gate / down
    partial_dtype: str = "bf16"  # the 17 partial tiles each worker sends (fp32: 2x the reducers' ingress)
    part_chunk: int = 8  # partials a reducer hands to its sum at a time
    routing_format: str = (
        "stock"  # stock | ids (host-built from idx / scores: the b2-experts s10.4 streaming-expert format)
    )
    shared_fidelity: str = "HiFi4"  # bf8 weights: HiFi2 / LoFi truncate them (~ -1 % gain, invisible to PCC)
    spin_limit: int = 2_000_000  # TOTAL polls one wait call may spend (a lost flag ends the kernel in ~ms, not seconds)
    part_delay_us: float = 4.0  # every worker waits this long (from its kernel start) before its first partial send

    def __post_init__(self):
        if (
            self.router_dtype not in DTYPES
            or self.shared_dtype not in DTYPES
            or self.partial_dtype not in ("bf16", "fp32")
        ):
            raise ValueError(f"unsupported dtype in {self}")
        if self.routing_format not in ("stock", "ids"):
            raise ValueError(f"routing_format {self.routing_format!r}")
        if self.spin_limit <= 0 or self.part_delay_us < 0:
            raise ValueError(f"spin_limit / part_delay_us must be positive in {self}")
        if WORKERS % self.part_chunk or self.part_chunk <= 0:
            raise ValueError(f"part_chunk {self.part_chunk} must divide {WORKERS}")


DTYPES = {"bf16": BF16, "bf8": BF8, "fp32": FP32}


def tile_bytes(dtype) -> int:
    return fp.TILE_BYTES[dtype]


# ------------------------------------------------------------------ weights (host layouts)


def prepare_router_weights(router: torch.Tensor) -> torch.Tensor:
    """Router ``[E = 256, H = 2048]`` (HF layout) -> ``[64 * 8 * 32, 32]``: worker c's 8 tiles contiguous; tile n = rows 32 c ..
    32 c + 31 (K tile c) of the columns 32 n .. 32 n + 31 of ``router.T`` ([H, E])."""
    if tuple(router.shape) != (NR * TILE, HIDDEN):
        raise ValueError(f"router must be [{NR * TILE}, {HIDDEN}], got {tuple(router.shape)}")
    w = router.T.float()  # [H, E]
    t = w.reshape(K_TILES, TILE, NR, TILE).permute(0, 2, 1, 3)  # c, n, 32, 32
    return t.reshape(K_TILES * NR * TILE, TILE).contiguous()


def prepare_shared_weights(
    sh_gate: torch.Tensor, sh_up: torch.Tensor, sh_sg: torch.Tensor, sh_down: torch.Tensor
) -> torch.Tensor:
    """This chip's slice of the shared expert -> ``[64 * 13 * 32, 32]``: worker c's 13 tiles contiguous: gate n = 0..3
    (K tile c, output columns 32 n ..), up n = 0..3, the scalar gate (``sh_sg`` [1, H] as one tile, column 0), then down k = 0..3
    (K tile k of mid, output column tile c).  sh_gate / sh_up ``[128, H]``, sh_down ``[H, 128]``."""
    inter = NG * TILE
    if tuple(sh_gate.shape) != (inter, HIDDEN) or tuple(sh_up.shape) != (inter, HIDDEN):
        raise ValueError("sh_gate / sh_up must be [128, 2048]")
    if tuple(sh_down.shape) != (HIDDEN, inter) or tuple(sh_sg.shape) != (1, HIDDEN):
        raise ValueError("sh_down must be [2048, 128] and sh_sg [1, 2048]")

    def col_tiles(w_hk: torch.Tensor, n: int) -> torch.Tensor:  # [H, n * 32] -> [c, n, 32, 32]
        return w_hk.reshape(K_TILES, TILE, n, TILE).permute(0, 2, 1, 3)

    gate = col_tiles(sh_gate.T.float(), NG)
    up = col_tiles(sh_up.T.float(), NU)
    sg = torch.zeros(HIDDEN, TILE)
    sg[:, 0] = sh_sg.float()[0]
    sg = col_tiles(sg, 1)
    down = sh_down.T.float().reshape(NDN, TILE, K_TILES, TILE).permute(2, 0, 1, 3)  # [128, H] -> c, k, 32, 32
    tiles = torch.cat([gate, up, sg, down], dim=1)  # c, 13, 32, 32
    return tiles.reshape(K_TILES * WS_PER_WORKER * TILE, TILE).contiguous()


def weight_memory_config(mesh, tiles_per_worker: int) -> "ttnn.MemoryConfig":
    """HEIGHT_SHARDED over the DRAM banks: bank s holds workers 8 s .. 8 s + 7 (their tiles stay contiguous)."""
    banks = mesh.dram_grid_size().x
    rows = WORKERS * tiles_per_worker * TILE // banks
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, (rows, TILE), ttnn.ShardOrientation.ROW_MAJOR),
    )


def upload_weights(mesh, router, sh_gate, sh_up, sh_sg, sh_down, opts: FrontOpts = FrontOpts()) -> dict:
    wr = ttnn.from_torch(
        prepare_router_weights(router), dtype=DTYPES[opts.router_dtype], layout=ttnn.TILE_LAYOUT, device=mesh,
        memory_config=weight_memory_config(mesh, NR),
    )  # fmt: skip
    ws = None
    if opts.do_shared:
        ws = ttnn.from_torch(
            prepare_shared_weights(sh_gate, sh_up, sh_sg, sh_down), dtype=DTYPES[opts.shared_dtype], layout=ttnn.TILE_LAYOUT,
            device=mesh, memory_config=weight_memory_config(mesh, WS_PER_WORKER),
        )  # fmt: skip
    return dict(wr=wr, ws=ws)


# ------------------------------------------------------------------ layout


_NOC_MAPS: dict[int, dict[tuple[int, int], tuple[int, int]]] = {}


def api_noc_map(mesh) -> dict[tuple[int, int], tuple[int, int]]:
    """Logical compute core -> NoC-0 (translated) coordinates from the host API ``worker_core_from_logical_core``: no device
    program.  On a mock device this is the answer for the cluster descriptor in ``TT_METAL_MOCK_CLUSTER_DESC_PATH``."""
    grid = mesh.compute_with_storage_grid_size()
    out = {}
    for x in range(grid.x):
        for y in range(grid.y):
            c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            out[(x, y)] = (int(c.x), int(c.y))
    return out


def probe_noc_map(mesh) -> dict[tuple[int, int], tuple[int, int]]:
    """The same map as the cores themselves report it (``my_x[0]``, ``my_y[0]``) via a one-kernel probe program: the independent
    cross-check of ``api_noc_map`` (first rung of the smoke ladder: ``bench_front.py --stage probe``)."""
    grid = mesh.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for x in range(grid.x) for y in range(grid.y)]
    out = fp.allocate((1, 1, TILE, TILE * len(cores)), ttnn.uint32, ttnn.TILE_LAYOUT, mesh)
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    probe = fp.writer_kernel(
        NOC_PROBE, core_set, fp.accessor_args(out), [(c, [out.buffer_address(), i]) for i, c in enumerate(cores)]
    )
    fp.run_program(
        [out, out],
        fp.program_descriptor([probe], cbs=[fp.cb_descriptor(0, ttnn.uint32, fp.TILE_BYTES[ttnn.uint32], 1, core_set)]),
    )
    words = ttnn.to_torch(out).reshape(TILE, len(cores), TILE)[0]
    ttnn.deallocate(out)
    return {(c.x, c.y): (int(words[i, 0]), int(words[i, 1])) for i, c in enumerate(cores)}


def noc_map(mesh) -> dict[tuple[int, int], tuple[int, int]]:
    """The logical -> NoC map every destination coordinate of the program is taken from (host API, cached per mesh)."""
    key = id(mesh)
    if key not in _NOC_MAPS:
        _NOC_MAPS[key] = api_noc_map(mesh)
    return _NOC_MAPS[key]


def check_layout_against(layout: "Layout", expected: dict, grid: tuple[int, int]) -> int:
    """Host-side assertion, run before ANY launch: every coordinate a kernel will address (workers, reducers, gather core,
    drain core, the multicast rectangle) must be the NoC coordinate ``expected`` (the device's own worker grid) gives for that
    logical core, and a worker core of the grid.  A write to a non-existent NoC node never acks and wedges the chip.  Returns
    the number of coordinates checked; raises ``RuntimeError`` listing every mismatch."""
    bad, n = [], 0
    valid_noc = set(expected.values())
    roles = {
        **{("worker", i): c for i, c in enumerate(layout.workers)},
        **{("reducer", i): c for i, c in enumerate(layout.reducers)},
        ("gather", 0): layout.gather,
        ("drain", 0): layout.drain,
    }
    for (role, i), c in roles.items():
        n += 1
        if not (0 <= c[0] < grid[0] and 0 <= c[1] < grid[1]):
            bad.append(f"{role} {i} {c}: not a core of the {grid[0]} x {grid[1]} worker grid")
        elif layout.noc.get(c) != expected.get(c):
            bad.append(f"{role} {i} {c}: layout NoC {layout.noc.get(c)} != device {expected.get(c)}")
        elif expected[c] not in valid_noc:  # pragma: no cover  (an expected map is its own valid set)
            bad.append(f"{role} {i} {c}: {expected[c]} is not a worker NoC node")
    for corner, c in (("rect low", (0, 0)), ("rect high", (6, 9))):
        n += 1
        got = tuple(layout.rect[:2] if corner == "rect low" else layout.rect[2:])
        if got != expected[c]:
            bad.append(f"{corner}: {got} vs device {expected[c]}")
    xs = sorted({expected[c][0] for c in ((x, y) for x in range(7) for y in range(10))})
    ys = sorted({expected[c][1] for c in ((x, y) for x in range(7) for y in range(10))})
    if xs != list(range(layout.rect[0], layout.rect[2] + 1)) or ys != list(range(layout.rect[1], layout.rect[3] + 1)):
        bad.append(f"multicast rectangle {layout.rect} is not dense in the device's NoC columns {xs} / rows {ys}")
    if bad:
        raise RuntimeError("NoC coordinate check failed:\n  " + "\n  ".join(bad))
    return n


def _cores(*ranges) -> "ttnn.CoreRangeSet":
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(a[0], a[1]), ttnn.CoreCoord(b[0], b[1])) for a, b in ranges]
    )


class Layout:
    """Core roles (x 0..6: the worker rectangle, one NoC rectangle; x 7 / 8: the 17 reducers and the gather core).  ``noc`` maps
    logical -> NoC coordinates (None: probed on the device; tests inject a map).  ``drain`` = the logical core holding the
    routing L1 shards."""

    def __init__(
        self,
        noc: dict,
        drain: tuple[int, int],
        grid: tuple[int, int] = (11, 10),
        bank_noc: int | None = None,
        optimal=None,
    ):
        if grid[0] < 11 or grid[1] < 10:
            raise RuntimeError(f"moe_front needs at least an 11 x 10 compute grid, got {grid[0]} x {grid[1]}")
        self.noc = noc
        block = [(x, y) for x in range(7) for y in range(10)]
        spare = [(3, y) for y in range(4, 10)]  # inside the rectangle, no work
        cells = [c for c in block if c not in spare]
        if bank_noc is None or optimal is None:
            self.workers = cells
        else:  # workers of DRAM bank s (workers 8 s ..) on the cores nearest to that bank's reader core
            per = WORKERS // len(optimal)
            self.workers = [None] * WORKERS
            pairs = sorted(
                ((abs(c[0] - o[0]) + abs(c[1] - o[1]), bank, c) for bank, o in enumerate(optimal) for c in cells),
                key=lambda t: (t[0], t[1], t[2]),
            )
            taken, fill = set(), [0] * len(optimal)
            for _d, bank, c in pairs:
                if c in taken or fill[bank] == per:
                    continue
                self.workers[bank * per + fill[bank]] = c
                taken.add(c)
                fill[bank] += 1
        if drain[0] < 7:
            # The mid multicast writes the whole worker rectangle (spare cores included), and a CB of this program lives there:
            # the drain core's L1 shard must be outside it (and the allocator refuses a shard on a core the program reserves).
            raise RuntimeError(f"the drain core {drain} is inside the worker rectangle (x < 7) / on a spare core")
        self.drain = drain
        free = [c for c in REDUCER_CELLS if c != drain]
        self.gather = next(c for c in GATHER_CANDIDATES if c != drain)
        self.reducers = [c for c in free if c != self.gather][:NT]
        if len(self.reducers) != NT:
            raise RuntimeError(f"only {len(self.reducers)} cores for {NT} reducers")
        roles = self.workers + self.reducers + [self.gather]
        if len(set(roles)) != len(roles):
            raise RuntimeError("core roles overlap")
        if drain in roles:
            raise RuntimeError(f"the drain core {drain} is used by a role")
        (x0, y0), (x1, y1) = noc[(0, 0)], noc[(6, 9)]
        xs = sorted({noc[c][0] for c in block})
        ys = sorted({noc[c][1] for c in block})
        if xs != list(range(x0, x1 + 1)) or ys != list(range(y0, y1 + 1)):
            raise RuntimeError(f"worker block is not one NoC rectangle: x {xs} y {ys}")
        self.rect = (x0, y0, x1, y1)
        self.worker_set = _cores(((0, 0), (2, 9)), ((3, 0), (3, 3)), ((4, 0), (6, 9)))
        self.rect_set = _cores(((0, 0), (6, 9)))
        self.red_set = _cores(*[(c, c) for c in self.reducers])
        self.gather_set = _cores((self.gather, self.gather))
        self.token_workers = self.workers[:TOKENS]


# ------------------------------------------------------------------ program


def _fidelity(name: str):
    return getattr(ttnn.MathFidelity, name)


@dataclass
class Plan:
    """Everything ``build_program`` derives from (opts, layout, tensors): inspectable by the host tests."""

    cbs: list = field(default_factory=list)
    kernels: list = field(default_factory=list)
    named: dict = field(default_factory=dict)


def sizes(opts: FrontOpts) -> dict:
    part_tile = tile_bytes(FP32 if opts.partial_dtype == "fp32" else BF16)
    return dict(
        part_page=part_tile + FLAG_TAIL,
        mid_page=tile_bytes(BF16) + FLAG_TAIL,
        rs_page=tile_bytes(BF16) + FLAG_TAIL,
        lg_page=LG_PAGE,
    )


def build_program(opts: FrontOpts, layout: Layout, t: dict) -> tuple[ttnn.ProgramDescriptor, Plan]:
    """``t``: tensors (and their addresses): x, wr, ws, x_rows, idx, scores, idx_l1, scores_l1, out (shared), dbg, status."""
    noc = layout.noc
    s = sizes(opts)
    part_dtype = FP32 if opts.partial_dtype == "fp32" else BF16
    wr_dtype, ws_dtype = DTYPES[opts.router_dtype], DTYPES[opts.shared_dtype]
    W, D, G, R = layout.worker_set, layout.red_set, layout.gather_set, layout.rect_set
    union = lambda *sets: ttnn.CoreRangeSet([r for cs in sets for r in cs.ranges()])  # noqa: E731
    cb = lambda name, dtype, page, pages, cores: fp.cb_descriptor(CB[name], dtype, page, pages, cores)  # noqa: E731
    nt = NT if opts.do_shared else NR  # partial tiles a worker sends (and reducers that exist)
    cbs = [
        cb("x", BF16, tile_bytes(BF16), 1, W),
        cb("xs", BF16, tile_bytes(BF16) + 64, 1, W),  # x-row staging: 32 x 64 B at a 64 B aligned base (+ slack)
        cb("q", part_dtype, s["part_page"], nt, W),
        cb("wr", wr_dtype, tile_bytes(wr_dtype), NR, W),
        cb("ws", ws_dtype, tile_bytes(ws_dtype), NS, W),
        cb("wdn", ws_dtype, tile_bytes(ws_dtype), NDN, W),
        cb("mid", BF16, s["mid_page"], MID_PAGES, union(R, G)),
        cb("out", BF16, tile_bytes(BF16), 1, W),
        cb("dn", BF16, tile_bytes(BF16), 1, W),
        cb("part", part_dtype, s["part_page"], WORKERS, union(W, D)),
        cb("lg", BF16, LG_PAGE, SLOTS, union(W, D)),
        cb("ob", BF16, 192, 1, W),  # idx / scores staging: 64 B aligned inside (+ 64 B alignment slack)
        cb("zero", part_dtype, tile_bytes(part_dtype), 1, union(D, G)),
        cb("rs", BF16, s["rs_page"], 1, D),
        cb("rows", BF16, LG_PAGE, TOKENS, D),
        cb("gin", BF16, s["rs_page"], NS, union(D, G)),
        cb("gout", BF16, s["mid_page"], MID_PAGES, G),
        cb("sb", BF16, 128, 1, union(W, D, G)),  # status record staging (64 B aligned inside)
    ]  # every CB on every variant: the kernels' static lookups never see an undeclared index
    named = dict(
        cb_x=CB["x"], cb_xs=CB["xs"], cb_q=CB["q"], cb_wr=CB["wr"], cb_ws=CB["ws"], cb_wdn=CB["wdn"], cb_mid=CB["mid"],
        cb_out=CB["out"], cb_dn=CB["dn"], cb_part=CB["part"], cb_lg=CB["lg"], cb_ob=CB["ob"], cb_zero=CB["zero"],
        cb_rs=CB["rs"], cb_rows=CB["rows"], cb_gin=CB["gin"], cb_gout=CB["gout"], cb_sb=CB["sb"],
        nt=nt, wr_tiles=NR, ws_tiles=NS, wdn_tiles=NDN, part_page=s["part_page"], mid_page=s["mid_page"], mid_pages=MID_PAGES,
        rs_page=s["rs_page"], lg_page=LG_PAGE, do_xrm=int(opts.do_xrm), do_shared=int(opts.do_shared), do_topk=int(opts.do_topk),
        do_dbg=int(opts.do_dbg), workers=WORKERS, part_chunk=opts.part_chunk, spin_limit=opts.spin_limit,
        part_delay_cycles=int(opts.part_delay_us * WALL_TICKS_PER_US),
    )  # fmt: skip
    red_xy = [v for c in layout.reducers[:nt] for v in noc[c]]
    drain_xy = noc[layout.drain]
    st_addr = t["status"].buffer_address()
    st_args = fp.accessor_args(t["status"])
    token_xy = [v for c in layout.token_workers for v in noc[c]]
    dm = fp.writer_kernel(
        KERNELS["worker_dm"],
        W,
        fp.accessor_args(t["x"]) + fp.accessor_args(t["x_rows"]) + fp.accessor_args(t["out"]) + st_args,
        [
            (
                ttnn.CoreCoord(*c),
                [t["x"].buffer_address(), t["x_rows"].buffer_address(), t["out"].buffer_address(), i, *red_xy, st_addr],
            )
            for i, c in enumerate(layout.workers)
        ],
        named=named,
    )
    ws_accessor = fp.accessor_args(t["ws"] if t.get("ws") is not None else t["wr"])
    weights = fp.reader_kernel(
        KERNELS["worker_weights"],
        W,
        fp.accessor_args(t["wr"]) + ws_accessor + fp.accessor_args(t["idx"]) + fp.accessor_args(t["scores"]) + st_args,
        [
            (
                ttnn.CoreCoord(*c),
                [
                    t["wr"].buffer_address(),
                    (t["ws"] if t.get("ws") is not None else t["wr"]).buffer_address(),
                    i,
                    t["idx"].buffer_address(),
                    t["scores"].buffer_address(),
                    *drain_xy,
                    t["idx_l1"].buffer_address(),
                    t["scores_l1"].buffer_address(),
                    st_addr,
                ],
            )
            for i, c in enumerate(layout.workers)
        ],
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["worker_compute"],
        W,
        [],
        [],
        named=named,
        fp32_dest=True,
        dst_full_sync=True,
        fidelity=_fidelity(opts.shared_fidelity),
    )
    red_cores = [ttnn.CoreCoord(*c) for c in layout.reducers]
    red_active = union(*[_cores((c, c)) for c in layout.reducers[:nt]])
    red_reader = fp.reader_kernel(
        KERNELS["red_reader"],
        red_active,
        st_args,
        [(c, [n, st_addr]) for n, c in enumerate(red_cores[:nt])],
        named=named,
    )
    red_compute = fp.compute_kernel(KERNELS["red_compute"], red_active, [], [], named=named, fp32_dest=True)
    red_writer = fp.writer_kernel(
        KERNELS["red_writer"],
        red_active,
        fp.accessor_args(t["dbg"]),
        [(c, [n, t["dbg"].buffer_address(), *noc[layout.gather], *token_xy]) for n, c in enumerate(red_cores[:nt])],
        named=named,
    )
    kernels = [dm, weights, compute, red_reader, red_compute, red_writer]
    if opts.do_shared:
        g_named = dict(named, cb_part=CB["gin"], part_page=s["rs_page"], part_chunk=NS, workers=NS)
        gc = ttnn.CoreCoord(*layout.gather)
        kernels += [
            fp.reader_kernel(KERNELS["red_reader"], G, st_args, [(gc, [NT, st_addr])], named=g_named),
            fp.compute_kernel(KERNELS["g_compute"], G, [], [], named=named, fp32_dest=True, dst_full_sync=True),
            fp.writer_kernel(KERNELS["g_writer"], G, [], [(gc, list(layout.rect))], named=named),
        ]
    prog = fp.program_descriptor(kernels, cbs=cbs)
    return prog, Plan(cbs=cbs, kernels=kernels, named=named)


# ------------------------------------------------------------------ module


def routing_l1_config(
    mesh, ohsd: int = 8, tokens: int = TOKENS, top_k: int = 8, hidden: int = HIDDEN
) -> "ttnn.MemoryConfig":
    """The drain-core L1 shard ``moe_compute`` reads idx / scores from (same construction as ``StockExperts.routing_l1``)."""
    from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

    drain = ttnn.experimental.get_moe_tilize_drain_core(mesh, ohsd, auto_output_width_shard_dim(hidden), hidden)
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)}), [tokens, top_k], ttnn.ShardOrientation.ROW_MAJOR
        ),
    )


STATUS_MAGIC = 0x57A70001


def status_pages(opts: FrontOpts) -> dict[str, list[int]]:
    """The status-tensor pages each kernel kind writes on a launch of ``opts``."""
    nt = NT if opts.do_shared else NR
    return {
        "worker": list(range(WORKERS)),
        "token": [STATUS_TOKEN + c for c in range(TOKENS)] if opts.do_topk else [],
        "reducer": [STATUS_RED + n for n in range(nt)],
        "gather": [STATUS_RED + NT] if opts.do_shared else [],
    }


def summarize_status(status: torch.Tensor, opts: FrontOpts) -> dict:
    """``status``: the ``[STATUS_PAGES, 16]`` uint32 tensor of one launch (zeroed before it).  Returns per kernel kind: the pages
    that never reported (``missing``: the kernel did not finish), the total wait timeouts, the largest poll count; ``ok`` iff
    every expected kernel reported and no wait ran out of budget."""
    words = status.reshape(STATUS_PAGES, 16).to(torch.int64) & 0xFFFFFFFF
    out, ok = {}, True
    for kind, pages in status_pages(opts).items():
        rows = words[pages] if pages else words[:0]
        missing = [p for p, r in zip(pages, rows) if int(r[0]) != STATUS_MAGIC]
        timeouts = int(rows[:, 1].sum()) if pages else 0
        out[kind] = dict(
            n=len(pages), missing=missing, timeouts=timeouts, max_spins=int(rows[:, 2].max()) if pages else 0
        )
        ok &= not missing and timeouts == 0
    out["ok"] = ok
    return out


class MoeFront:
    """Resident state + the launch.  ``routing_l1`` = the ``MemoryConfig`` of the drain-core shards (``StockExperts.routing_l1``)."""

    def __init__(
        self, mesh, weights: dict, routing_l1, opts: FrontOpts = FrontOpts(), layout: Layout | None = None, drain=None
    ):
        self.mesh, self.opts, self.w = mesh, opts, weights
        shard_core = routing_l1.shard_spec.grid.ranges()[0].start
        drain = drain or (shard_core.x, shard_core.y)
        grid = mesh.compute_with_storage_grid_size()
        self.layout = layout or Layout(noc_map(mesh), drain, (grid.x, grid.y))
        check_layout_against(self.layout, api_noc_map(mesh), (grid.x, grid.y))  # before any program is launched
        a = lambda shape, dt, lay=ttnn.ROW_MAJOR_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG: fp.allocate(
            shape, dt, lay, mesh, mc
        )  # noqa: E731
        self.idx = a((1, 1, TOKENS, 8), ttnn.uint16)
        self.scores = a((TOKENS, 1, 1, 8), BF16)
        self.idx_l1 = a((1, TOKENS, 8), ttnn.uint16, mc=routing_l1)
        self.scores_l1 = a((1, TOKENS, 8), BF16, mc=routing_l1)
        self.x_rows = a((1, TOKENS, HIDDEN), BF16)
        self.shared = a((1, 1, TOKENS, HIDDEN), BF16, ttnn.TILE_LAYOUT)
        self.dbg = a((1, 1, TOKENS, NT * TILE), BF16, ttnn.TILE_LAYOUT)
        self.status = a((STATUS_PAGES, 16), ttnn.uint32)
        self._rep = ttnn.ReplicateTensorToMesh(mesh)
        self.reset_status()

    def reset_status(self):
        """Zero the status tensor (host write, not trace-safe: do it before a launch / before capture, not inside a replay)."""
        zeros = torch.zeros(STATUS_PAGES, 16, dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(zeros, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), self.status
        )

    def read_status(self) -> dict:
        """Summary of the status records of the launches since ``reset_status`` (the last launch's, for one launch)."""
        ttnn.synchronize_device(self.mesh)
        raw = ttnn.to_torch(self.status, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))[:STATUS_PAGES]
        return summarize_status(raw, self.opts)

    def __call__(self, x):
        """x [1,1,32,2048] bf16 TILE (DRAM or L1 interleaved) -> dict(idx, scores, idx_l1, scores_l1, x_rows, shared, dbg)."""
        if tuple(int(v) for v in x.shape) != (1, 1, TOKENS, HIDDEN) or x.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"moe_front x must be TILE [1,1,32,2048], got {tuple(x.shape)}")
        t = dict(
            x=x, wr=self.w["wr"], ws=self.w["ws"], x_rows=self.x_rows, idx=self.idx, scores=self.scores, idx_l1=self.idx_l1,
            scores_l1=self.scores_l1, out=self.shared, dbg=self.dbg, status=self.status,
        )  # fmt: skip
        prog, _ = build_program(self.opts, self.layout, t)
        ios = [x, self.w["wr"]] + ([self.w["ws"]] if self.w["ws"] is not None else [])
        ios += [self.x_rows, self.idx, self.scores, self.idx_l1, self.scores_l1, self.dbg, self.status, self.shared]
        fp.run_program(ios, prog)
        return dict(
            idx=self.idx, scores=self.scores, idx_l1=self.idx_l1, scores_l1=self.scores_l1, x_rows=self.x_rows, shared=self.shared,
            dbg=self.dbg, status=self.status,
        )  # fmt: skip
