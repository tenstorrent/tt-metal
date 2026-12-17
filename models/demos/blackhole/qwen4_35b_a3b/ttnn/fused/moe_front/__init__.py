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

* 64 **workers** (the 7 x 10 block minus 6 spare cores), a 16 x 4 grid: worker (kg, ng) = K group kg (x tiles 4 kg .. 4 kg + 3) x
  N group ng (output tiles ``NSET[ng]``: router 0..3, router 4..7, gate 8..11, up 12..15 + the scalar gate 16).  NoC 1 kernel
  (``worker_weights``): streams the worker's weight tiles per output tile (``prepare_*``: DRAM-sharded so a worker's tiles are
  contiguous), later (the 32 router workers = tokens) runs the top-8 + softmax of token c.  NoC 0 kernel (``worker_dm``): x tile
  reads, x_rows (untilized by the compute kernel), the 4 or 5 partial tiles to the reducers (rotated order, sent as they are
  packed), the block tile.  Compute: one partial per output tile (4 matmuls over the K group), then the down product * gate.
* 17 **reducers**: sum the 16 K-group partials of one output tile in fp32 and apply the activation (silu on gate tiles, sigmoid on
  the scalar gate); router tiles go to the **router-gather core** (one multicast of the 8 logit tiles to every token worker's ``lg``
  landing buffer), the shared tiles go to the **gather core**: mid = silu(gate) * up on the FPU, one multicast to the rectangle.
* every role set is a union of a few rectangles (``rects``): the dispatcher pays per core range, so the layout search minimises the
  number of ranges (dispatch floor 20 -> 10 us), see ``F1F2_DESIGN.md``.

Synchronisation is **flag in payload** only (no semaphores): see ``kernels/mf_common.h``.
"""

from __future__ import annotations

import dataclasses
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
NR, NG, NU, NSG, NDN = 8, 4, 4, 1, 4  # router / gate / up / scalar-gate output tiles; down tiles per worker
NS = NG + NU + NSG  # 9 shared tiles of the first matmul
NT = NR + NS  # 17 output tiles of the first matmul = reducers
KG, KT = 16, 4  # the 64 workers are a 16 x 4 grid: K group kg = x tiles 4 kg .. 4 kg + 3 ...
NGRP = 4  # ... x N group ng, the output tiles NSET[ng]
NSET = {0: list(range(0, 4)), 1: list(range(4, 8)), 2: list(range(8, 12)), 3: list(range(12, 17))}
WR_TILES = KT * 4  # router tiles of a router worker (K group x 4 router output tiles)
WS_PER_KG = (NG + NU + NSG) * KT  # shared first-matmul weight tiles of one K group (gate 16, up 16, scalar gate 4)
MID_PAGES = NG + 1  # mid 0..3 + the sigmoid gate
SLOTS = NR  # logit slots per token worker
BF16, FP32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
FLAG_TAIL = 16
LG_PAGE = 2 * TILE * TILE + FLAG_TAIL  # one whole bf16 logit tile (+ tail) per slot: reducer n multicasts its tile
REDUCER_CELLS = [(x, y) for y in range(9, 4, -1) for x in range(7, 11)]  # 4 columns x 5 rows right of the worker block
STATUS_TOKEN, STATUS_RED, STATUS_PAGES = 128, 256, 288  # status tensor pages: see kernels/mf_common.h
WALL_TICKS_PER_US = 1350  # the device wall clock (get_timestamp_32b) runs at <= 1.35 GHz: this many ticks is >= 1 us


def worker_role(w: int) -> tuple[int, int]:
    """Worker index -> (K group, N group).  Workers 0..31 are the router workers (N groups 0 / 1 = router tiles 0..3 / 4..7;
    they are also the 32 token workers), 32..63 the shared workers (N group 2 = gate, 3 = up + scalar gate)."""
    return (w % 32) // 2, (w % 2) + (0 if w < 32 else 2)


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
        "rg_writer",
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
    gin=15,
    gout=16,
    sb=17,
    xr=18,
    rgin=19,
    xu=20,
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
    part_delay_us: float = 2.5  # every worker waits this long (from its kernel start) before its first partial send
    shared_delay_us: float = (
        3.0  # the shared / down weight reads start this long after the kernel start (router tiles first)
    )
    act_approx: bool = False  # silu / sigmoid of the reducers in the SFPU's approximate mode (cheaper)
    empty: bool = False  # debug (with noop): kernel sources replaced by an empty kernel
    nocb: bool = False  # debug (with noop): no CBs
    noargs: bool = False  # debug (with noop): no per-core runtime args at all
    noop: bool = False  # debug: every kernel returns at once (the dispatch floor of this program shape)
    end_delay_us: float = (
        0.0  # debug: every worker's dm kernel spins this long before it ends (kernel-bound vs dispatch-bound)
    )
    live_tokens: int = (
        TOKENS  # dead-row fold: tokens >= live_tokens route by the logits of token 0 (32 = every token its own row)
    )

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
        if not 1 <= self.live_tokens <= TOKENS:
            raise ValueError(f"live_tokens must be in 1..{TOKENS}, got {self.live_tokens}")
        if KG % self.part_chunk or self.part_chunk <= 0:
            raise ValueError(f"part_chunk {self.part_chunk} must divide {KG}")


DTYPES = {"bf16": BF16, "bf8": BF8, "fp32": FP32}


def tile_bytes(dtype) -> int:
    return fp.TILE_BYTES[dtype]


# ------------------------------------------------------------------ weights (host layouts)


def prepare_router_weights(router: torch.Tensor) -> torch.Tensor:
    """Router ``[E = 256, H = 2048]`` (HF layout) -> ``[32 * 16 * 32, 32]``: router worker rw = 2 kg + ng (kg 0..15, ng 0 / 1) owns the
    16 contiguous tiles [j][k] = rows of K tile 4 kg + k, columns of router output tile 4 ng + j of ``router.T`` ([H, E]).
    Page of worker rw = 16 rw, tile (j, k) at 4 j + k."""
    if tuple(router.shape) != (NR * TILE, HIDDEN):
        raise ValueError(f"router must be [{NR * TILE}, {HIDDEN}], got {tuple(router.shape)}")
    w = router.T.float().reshape(KG, KT, TILE, 2, 4, TILE)  # kg, k, r, ng, j, c
    return w.permute(0, 3, 4, 1, 2, 5).reshape(KG * 2 * 4 * KT * TILE, TILE).contiguous()


def prepare_shared_weights(
    sh_gate: torch.Tensor, sh_up: torch.Tensor, sh_sg: torch.Tensor, sh_down: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """This chip's slice of the shared expert -> (``ws`` ``[16 * 36 * 32, 32]``, ``wd`` ``[64 * 4 * 32, 32]``).
    ``ws``: K group kg owns 36 contiguous tiles at page 36 kg: gate output tiles 0..3, up 0..3, the scalar gate (``sh_sg``
    [1, H] as one tile, column 0), each as 4 tiles [k] (K tile 4 kg + k); N group 2 reads the first 16, N group 3 the last 20.
    ``wd``: worker c owns 4 tiles at page 4 c: down k = 0..3 (K tile k of mid, output column tile c).
    sh_gate / sh_up ``[128, H]``, sh_down ``[H, 128]``."""
    inter = NG * TILE
    if tuple(sh_gate.shape) != (inter, HIDDEN) or tuple(sh_up.shape) != (inter, HIDDEN):
        raise ValueError("sh_gate / sh_up must be [128, 2048]")
    if tuple(sh_down.shape) != (HIDDEN, inter) or tuple(sh_sg.shape) != (1, HIDDEN):
        raise ValueError("sh_down must be [2048, 128] and sh_sg [1, 2048]")

    def col_tiles(w_hk: torch.Tensor, n: int) -> torch.Tensor:  # [H, n * 32] -> [kg, n, k, 32, 32]
        return w_hk.reshape(KG, KT, TILE, n, TILE).permute(0, 3, 1, 2, 4)

    gate = col_tiles(sh_gate.T.float(), NG)
    up = col_tiles(sh_up.T.float(), NU)
    sg = torch.zeros(HIDDEN, TILE)
    sg[:, 0] = sh_sg.float()[0]
    sg = col_tiles(sg, 1)
    ws = torch.cat([gate, up, sg], dim=1)  # kg, 9, k, 32, 32: 9 output tiles x 4 K tiles = 36 tiles per K group
    down = sh_down.T.float().reshape(NDN, TILE, WORKERS, TILE).permute(2, 0, 1, 3)  # [128, H] -> c, k, 32, 32
    return ws.reshape(KG * WS_PER_KG * TILE, TILE).contiguous(), down.reshape(WORKERS * NDN * TILE, TILE).contiguous()


def weight_memory_config(mesh, tiles: int) -> "ttnn.MemoryConfig":
    """HEIGHT_SHARDED over the DRAM banks: ``tiles`` in total, in bank-major order (bank s holds the next tiles / banks)."""
    banks = mesh.dram_grid_size().x
    if tiles % banks:
        raise ValueError(f"{tiles} tiles do not split over {banks} DRAM banks")
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, (tiles * TILE // banks, TILE), ttnn.ShardOrientation.ROW_MAJOR),
    )


def upload_weights(mesh, router, sh_gate, sh_up, sh_sg, sh_down, opts: FrontOpts = FrontOpts()) -> dict:
    wr = ttnn.from_torch(
        prepare_router_weights(router), dtype=DTYPES[opts.router_dtype], layout=ttnn.TILE_LAYOUT, device=mesh,
        memory_config=weight_memory_config(mesh, 2 * KG * WR_TILES),
    )  # fmt: skip
    ws = wd = None
    if opts.do_shared:
        ws_h, wd_h = prepare_shared_weights(sh_gate, sh_up, sh_sg, sh_down)
        ws = ttnn.from_torch(
            ws_h, dtype=DTYPES[opts.shared_dtype], layout=ttnn.TILE_LAYOUT, device=mesh,
            memory_config=weight_memory_config(mesh, KG * WS_PER_KG),
        )  # fmt: skip
        wd = ttnn.from_torch(
            wd_h, dtype=DTYPES[opts.shared_dtype], layout=ttnn.TILE_LAYOUT, device=mesh,
            memory_config=weight_memory_config(mesh, WORKERS * NDN),
        )  # fmt: skip
    return dict(wr=wr, ws=ws, wd=wd)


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
        ("rgather", 0): layout.rgather,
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


def rects(cells) -> list:
    """Cells -> the fewest rectangles this greedy row-run merge finds (the dispatcher pays per core range: every CB / kernel on a
    set of 17 single cells costs 17 range commands, on 2 rectangles 2)."""
    rows = {}
    for x, y in sorted(set(cells), key=lambda c: (c[1], c[0])):
        rows.setdefault(y, []).append(x)
    runs = []
    for y, xs in rows.items():
        start = prev = xs[0]
        for x in xs[1:]:
            if x != prev + 1:
                runs.append((y, start, prev))
                start = x
            prev = x
        runs.append((y, start, prev))
    out = []  # [x0, y0, x1, y1]
    for y, x0, x1 in runs:
        for r in out:
            if r[0] == x0 and r[2] == x1 and r[3] == y - 1:
                r[3] = y
                break
        else:
            out.append([x0, y, x1, y])
    return [((r[0], r[1]), (r[2], r[3])) for r in out]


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
        if len(free) < NT + 2:
            raise RuntimeError(f"only {len(free)} cores for {NT} reducers + the gather and router-gather cores")
        # The gather core (silu * up -> the mid multicast) and the router-gather core (the 8 logit tiles -> one multicast) are the
        # two cells that leave the 17 reducers the fewest rectangles (the dispatcher pays per core range).
        best = None
        for gi, g in enumerate(free):
            for ri, rg in enumerate(free):
                if g == rg:
                    continue
                red = [c for c in free if c not in (g, rg)][:NT]
                key = (len(rects(red)), len(rects(red + [g, rg])), gi, ri)
                if best is None or key < best[0]:
                    best = (key, g, rg, red)
        _key, self.gather, self.rgather, self.reducers = best  # rgather collects the 8 router logit tiles
        roles = self.workers + self.reducers + [self.gather, self.rgather]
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
        self.red_set = _cores(*rects(self.reducers))
        self.gather_set = _cores((self.gather, self.gather))
        self.rgather_set = _cores((self.rgather, self.rgather))
        self.aux_set = _cores(
            *rects(self.reducers + [self.gather, self.rgather])
        )  # every non-worker core of the program
        self.token_workers = self.workers[:TOKENS]  # = the 32 router workers (worker_role)
        wg = {"r": range(0, 32), "g": range(32, 64, 2), "u": range(33, 64, 2)}  # worker indices of the 3 role groups
        self.groups = {k: [self.workers[w] for w in ws] for k, ws in wg.items()}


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
    W, D, G, RG = layout.worker_set, layout.red_set, layout.gather_set, layout.rgather_set
    # CBs sit on the one worker rectangle R (spare cores included) and on the non-worker cores AUX (2 rectangles): the
    # dispatcher writes every CB config once per core range, so a CB on 17 single cells costs 17 commands, on R + AUX 3
    R, AUX = layout.rect_set, layout.aux_set
    union = lambda *sets: ttnn.CoreRangeSet([r for cs in sets for r in cs.ranges()])  # noqa: E731
    RA = union(R, AUX)
    cb = lambda name, dtype, page, pages, cores: fp.cb_descriptor(CB[name], dtype, page, pages, cores)  # noqa: E731
    nt = NT if opts.do_shared else NR  # partial tiles a worker sends (and reducers that exist)
    cbs = [
        cb("x", BF16, tile_bytes(BF16), KT, R),
        cb(
            "xu", BF16, tile_bytes(BF16), KT, R
        ),  # the K group's 4 x tiles untilized by the compute kernel: 32 rows x 256 B
        cb("q", part_dtype, s["part_page"], 5, R),  # a worker's partial tiles (nw = 4 or 5)
        cb("wr", wr_dtype, tile_bytes(wr_dtype), WR_TILES, R),
        cb("ws", ws_dtype, tile_bytes(ws_dtype), 5 * KT, R),
        cb("wdn", ws_dtype, tile_bytes(ws_dtype), NDN, R),
        cb("mid", BF16, s["mid_page"], MID_PAGES, RA),  # multicast by the gather core into the whole worker rectangle
        cb("out", BF16, tile_bytes(BF16), 1, R),
        cb("dn", BF16, tile_bytes(BF16), 1, R),
        cb("part", part_dtype, s["part_page"], KG, RA),  # the 16 partials of a reducer (workers send to its address)
        cb("lg", BF16, LG_PAGE, SLOTS, RA),  # landing CB of the router tiles: the whole worker rectangle
        cb("ob", BF16, 192, 1, R),  # idx / scores staging: 64 B aligned inside (+ 64 B alignment slack)
        cb("zero", part_dtype, tile_bytes(part_dtype), 1, AUX),
        cb("rs", BF16, s["rs_page"], 1, AUX),
        cb("gin", BF16, s["rs_page"], NS, AUX),
        cb("rgin", BF16, s["rs_page"], NR, AUX),  # the 8 router tiles, one slot per reducer n < 8
        cb("gout", BF16, s["mid_page"], MID_PAGES, AUX),
        cb("sb", BF16, 128, 1, RA),  # status record staging (64 B aligned inside)
    ]  # every CB on every variant: the kernels' static lookups never see an undeclared index
    named = dict(
        cb_x=CB["x"], cb_xu=CB["xu"], cb_q=CB["q"], cb_wr=CB["wr"], cb_ws=CB["ws"], cb_wdn=CB["wdn"], cb_mid=CB["mid"],
        cb_out=CB["out"], cb_dn=CB["dn"], cb_part=CB["part"], cb_lg=CB["lg"], cb_ob=CB["ob"], cb_zero=CB["zero"],
        cb_rs=CB["rs"], cb_gin=CB["gin"], cb_gout=CB["gout"], cb_sb=CB["sb"],
        cb_rgin=CB["rgin"], end_clear=1, nt=nt, wdn_tiles=NDN if opts.do_shared else 0, part_page=s["part_page"], mid_page=s["mid_page"], mid_pages=MID_PAGES,
        rs_page=s["rs_page"], lg_page=LG_PAGE, do_xrm=int(opts.do_xrm), do_shared=int(opts.do_shared), do_topk=int(opts.do_topk),
        do_dbg=int(opts.do_dbg), workers=KG, part_chunk=opts.part_chunk, spin_limit=opts.spin_limit,
        part_delay_cycles=int(opts.part_delay_us * WALL_TICKS_PER_US),
        shared_delay_cycles=int(opts.shared_delay_us * WALL_TICKS_PER_US),
        end_delay_cycles=int(opts.end_delay_us * WALL_TICKS_PER_US),
        noop=int(opts.noop), live_tokens=opts.live_tokens,
    )  # fmt: skip
    drain_xy = noc[layout.drain]
    st_addr = t["status"].buffer_address()
    st_args = fp.accessor_args(t["status"])
    ws_t = t["ws"] if t.get("ws") is not None else t["wr"]  # accessor stand-ins when the shared path is off
    wd_t = t["wd"] if t.get("wd") is not None else t["wr"]
    # roles are RUNTIME args (one kernel binary per RISC for all 64 workers: the fewest core ranges / kernel groups for the
    # dispatcher to launch): router workers (N group 0 / 1: 4 router tiles from wr), gate workers (N group 2: 4 tiles from ws),
    # up + scalar-gate workers (N group 3: 5 tiles from ws); without the shared path the shared workers have no partial (nw = 0)
    dm_args, w_args, c_args = [], [], []
    for w, c in enumerate(layout.workers):
        kg, ng = worker_role(w)
        shared_worker = w >= 32
        nw = len(NSET[ng]) if (opts.do_shared or not shared_worker) else 0
        tiles = NSET[ng][:nw]
        cc = ttnn.CoreCoord(*c)
        dm_args.append(
            (
                cc,
                [
                    t["x"].buffer_address(),
                    t["out"].buffer_address(),
                    w,
                    kg,
                    nw,
                    st_addr,
                    t["x_rows"].buffer_address(),
                    8 * ng,
                ]
                + [v for n in tiles for v in noc[layout.reducers[n]]],
            )
        )
        w_args.append(
            (
                cc,
                [
                    t["wr"].buffer_address(),
                    ws_t.buffer_address(),
                    wd_t.buffer_address(),
                    w,
                    t["idx"].buffer_address(),
                    t["scores"].buffer_address(),
                    *drain_xy,
                    t["idx_l1"].buffer_address(),
                    t["scores_l1"].buffer_address(),
                    st_addr,
                    (2 * kg + ng) * WR_TILES
                    if not shared_worker
                    else 0,  # router tiles of router worker rw = 2 kg + ng
                    kg * WS_PER_KG + (0 if ng == 2 else 4 * KT)
                    if shared_worker
                    else 0,  # N group 2: tiles 0.., group 3: 16..
                    WR_TILES if not shared_worker else 0,
                    nw * KT if shared_worker else 0,
                    kg % nw if nw else 0,
                ],
            )
        )
        c_args.append((cc, [nw, int(shared_worker), kg % nw if nw else 0]))
    dm = fp.writer_kernel(
        KERNELS["worker_dm"],
        W,
        fp.accessor_args(t["x"]) + fp.accessor_args(t["out"]) + st_args + fp.accessor_args(t["x_rows"]),
        dm_args,
        named=named,
    )
    weights = fp.reader_kernel(
        KERNELS["worker_weights"],
        W,
        fp.accessor_args(t["wr"])
        + fp.accessor_args(ws_t)
        + fp.accessor_args(wd_t)
        + fp.accessor_args(t["idx"])
        + fp.accessor_args(t["scores"])
        + st_args,
        w_args,
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["worker_compute"],
        W,
        [],
        c_args,
        named=named,
        fp32_dest=True,
        dst_full_sync=True,
        fidelity=_fidelity(opts.shared_fidelity),
    )
    red_cores = [ttnn.CoreCoord(*c) for c in layout.reducers]
    red_active = _cores(*rects(layout.reducers[:nt]))
    red_reader = fp.reader_kernel(
        KERNELS["red_reader"],
        red_active,
        st_args,
        [(c, [n, st_addr]) for n, c in enumerate(red_cores[:nt])],
        named=named,
    )
    act = (
        lambda n: 1 if NR <= n < NR + NG else (2 if n == NT - 1 else 0)
    )  # noqa: E731  (silu: gate tiles, sigmoid: scalar gate)
    red_compute = fp.compute_kernel(
        KERNELS["red_compute"],
        red_active,
        [],
        [(c, [act(n)]) for n, c in enumerate(red_cores[:nt])],
        named=named,
        fp32_dest=True,
        approx=opts.act_approx,
    )
    red_writer = fp.writer_kernel(
        KERNELS["red_writer"],
        red_active,
        fp.accessor_args(t["dbg"]),
        [
            (c, [n, t["dbg"].buffer_address(), *noc[layout.gather], *noc[layout.rgather]])
            for n, c in enumerate(red_cores[:nt])
        ],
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
    if opts.do_topk:  # router-gather core: the 8 router tiles in, one multicast to the worker rectangle out
        rg_named = dict(
            named, cb_part=CB["rgin"], cb_gin=CB["rgin"], part_page=s["rs_page"], part_chunk=NR, workers=NR, end_clear=0
        )
        rc = ttnn.CoreCoord(*layout.rgather)
        kernels += [
            fp.reader_kernel(KERNELS["red_reader"], RG, st_args, [(rc, [NT + 1, st_addr])], named=rg_named),
            fp.writer_kernel(KERNELS["rg_writer"], RG, [], [(rc, list(layout.rect))], named=rg_named),
        ]
    if opts.noargs:
        for k in kernels:
            k.runtime_args = []
    if opts.empty:
        for k in kernels:
            k.kernel_source = str(KERNEL_DIR.parents[3] / "tests" / "perf" / "moefront" / "noop.cpp")
    if opts.nocb:
        cbs = []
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
        "rgather": [STATUS_RED + NT + 1] if opts.do_topk else [],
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

    def set_live_tokens(self, n: int) -> None:
        """Dead-row fold: tokens >= ``n`` route like token 0 from the next launch on (32 = off).  Not trace-safe: set it before the capture."""
        self.opts = dataclasses.replace(self.opts, live_tokens=n)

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
            x=x, wr=self.w["wr"], ws=self.w["ws"], wd=self.w["wd"], x_rows=self.x_rows, idx=self.idx, scores=self.scores, idx_l1=self.idx_l1,
            scores_l1=self.scores_l1, out=self.shared, dbg=self.dbg, status=self.status,
        )  # fmt: skip
        prog, _ = build_program(self.opts, self.layout, t)
        ios = [x, self.w["wr"]] + ([self.w["ws"], self.w["wd"]] if self.w["ws"] is not None else [])
        ios += [self.x_rows, self.idx, self.scores, self.idx_l1, self.scores_l1, self.dbg, self.status, self.shared]
        fp.run_program(ios, prog)
        return dict(
            idx=self.idx, scores=self.scores, idx_l1=self.idx_l1, scores_l1=self.scores_l1, x_rows=self.x_rows, shared=self.shared,
            dbg=self.dbg, status=self.status,
        )  # fmt: skip


class MoeFrontTiles:
    """K-V (D-796, ``QWEN4_K7_ROWS``, default OFF): the front over ``tiles`` 32-row tiles of a 64 / 128-row round.  ``tiles`` ``MoeFront`` programs that SHARE the one weight upload (``weights``)
    and the NoC layout, each with its own persistent outputs (``idx_l1`` / ``scores_l1`` / ``shared`` ... of tile t are what ``StreamExpertsTiles`` part t reads).  Every router row is independent, so
    tile t's outputs are bit-identical to the 32-row front run on that tile.  ``__call__(xs)`` takes / returns per-tile lists.
    """

    def __init__(
        self, mesh, weights: dict, routing_l1, tiles: int, opts: FrontOpts = FrontOpts(), layout=None, drain=None
    ):
        if not 2 <= tiles <= 4:
            raise ValueError(f"MoeFrontTiles: tiles must be 2..4, got {tiles}")
        first = MoeFront(mesh, weights, routing_l1, opts, layout, drain)
        self.fronts = [first] + [
            MoeFront(mesh, weights, routing_l1, opts, first.layout, drain) for _ in range(tiles - 1)
        ]
        self.tiles = tiles

    def set_live_rows(self, rows: int) -> None:
        """The dead-row fold per tile (``wide.tile_live_tokens``): the padded rows of the last tile route by that tile's row 0.  Not trace-safe: before the capture."""
        from .wide import tile_count, tile_live_tokens

        if tile_count(rows) != self.tiles:
            raise ValueError(f"{rows} rows need {tile_count(rows)} tiles, built for {self.tiles}")
        for t, f in enumerate(self.fronts):
            f.set_live_tokens(tile_live_tokens(rows, t))

    def __call__(self, xs):
        if len(xs) != self.tiles:
            raise ValueError(f"MoeFrontTiles: {len(xs)} input tiles, built for {self.tiles}")
        return [f(x) for f, x in zip(self.fronts, xs)]
