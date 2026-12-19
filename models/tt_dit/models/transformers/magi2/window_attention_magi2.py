# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The MAGI-2 refiner's 3D block-window attention on `ttnn.transformer.sparse_ring_sdpa`.

`RefinerWindowLayout` places the refiner's tokens on device rows: one 128-token block per 8x4x4 window, the text
(tail) tokens in their own blocks, every shard padded with empty blocks. It builds the static block mask (a window
block keeps the windows within the radius and the text blocks) and the per-block token counts for ragged windows.

The text queries attend every key. They run as the op's side queries: every device computes them over its own
shard's keys, and the partials are merged with their stored (max, sum) (`rf_kernels.side_merge`), instead of one
device computing them over all keys.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import ttnn

from .layers_magi2 import all_gather
from .ops_magi2 import ccl_pool, gather_buffers, replicated
from .reference_magi2 import RefinerWindowGeometry
from .rf_kernels import side_merge

TILE = 32
BLOCK = 128  # tokens per sparse block (the op's block_size and Q chunk): one 8x4x4 window
BAND = 2  # window rows per band of the window order


MAX_K_PIECES = 512  # sparse_ring_sdpa: K chunks per shard (Blackhole)


def window_k_chunk(rows_per_shard: int, k_chunk: int) -> int:
    """The K chunk for a shard of `rows_per_shard` rows: `k_chunk`, doubled while the shard would take more than
    MAX_K_PIECES chunks. At full size (1088x1920, 63 latent frames) the 4,080 window blocks take 510 blocks per shard
    (520 with a long prompt's text blocks): 256-row chunks at any prompt length."""
    while -(-rows_per_shard // k_chunk) > MAX_K_PIECES:
        k_chunk *= 2
    return k_chunk


@dataclass
class WindowRouting:
    """A layout's device tensors: the block mask and counts, and the text blocks' page table."""

    block_mask: ttnn.Tensor
    block_counts: ttnn.Tensor
    logical_n: int
    side_local: list[int]  # local block of each text block, in text order, on shard `side_shard`
    side_shard: int
    side_fill: tuple | None = None  # (page table, mesh coordinates) of _write_side_rows, made on first use


class RefinerWindowLayout:
    """Device rows and block mask of one refiner sequence.

    Global blocks: one per window, then the text blocks; shard s holds blocks s * bps ... (s + 1) * bps - 1 as rows
    s * rows_per_shard + b * BLOCK + i (real tokens first in each block, then padding). The order of the blocks is a
    reordering of rows (the attention is the same):
    - windows in bands of BAND window rows, column-major inside a band: the op deals each core consecutive Q blocks
      and streams the union of the K/V pieces they keep, which is smaller for a compact patch than for a raster run;
    - window rows swapped between shards so each shard has about the same attention work (the shards at the ends of
      the T axis have fewer neighbours);
    - the text blocks spread over their shard at the same local block in each of its `parts` (the row-split layout's
      TP quarters), so every device holds its text rows at the same local rows (`tail_local`).
    `text_blocks` (default: the text's) text blocks are kept, the ones past the text empty: every text length up to
    `text_blocks` blocks gives the same rows, mask shape and side queries."""

    def __init__(self, geometry: RefinerWindowGeometry, sp: int, parts: int, text_blocks: int | None = None,
                 cores: int | None = None, q_heads: int = 1, gqa_group: int = 1, run: int = 2):  # fmt: skip
        self.geometry, self.sp = geometry, sp
        g = geometry
        B = BLOCK
        assert int(g.block_len.max()) <= B, "one block per window"
        n_tail_blocks = text_blocks or math.ceil(g.n_tail / B)
        assert 0 < g.n_tail <= n_tail_blocks * B, "the refiner sequence has text tokens, in the text blocks"
        n_blocks = g.n_windows + n_tail_blocks
        # a multiple of 8 blocks per shard: whole blocks per TP part
        self.bps = 8 * math.ceil(math.ceil(n_blocks / sp) / 8)
        assert self.bps % parts == 0, (self.bps, parts)
        self.rows_per_shard = self.bps * B
        self.nb_pad = TILE * math.ceil(self.bps / TILE)
        self.padded_len = sp * self.rows_per_shard

        nt, nh, nw = g.grid
        worder = torch.arange(g.n_windows)
        t, h, w = worder // (nh * nw), (worder // nw) % nh, worder % nw
        nbands = math.ceil(nh / BAND)
        worder = worder[torch.argsort(((t * nbands + h // BAND) * nw + w) * BAND + h % BAND)]
        start = torch.zeros(sp * self.bps, dtype=torch.int64)
        count = torch.zeros(sp * self.bps, dtype=torch.int64)
        window_of_block = torch.full((sp * self.bps,), -1, dtype=torch.int64)
        start[: g.n_windows] = g.block_start[worder]
        count[: g.n_windows] = g.block_len[worder]
        window_of_block[: g.n_windows] = worder
        tail0 = g.n_windows
        for j in range(n_tail_blocks):
            start[tail0 + j] = g.n_video + j * B
            count[tail0 + j] = max(0, min(B, g.n_tail - j * B))
        is_text = torch.zeros(sp * self.bps, dtype=torch.bool)
        is_text[tail0 : tail0 + n_tail_blocks] = True

        # text block i to part i % parts, at the same local offset in every part
        s_last = tail0 // self.bps
        lo, hi = s_last * self.bps, (s_last + 1) * self.bps
        k, m = n_tail_blocks, self.bps // parts
        slots = math.ceil(k / parts)
        assert tail0 + k <= hi and slots <= m, "the text blocks fit in one shard"
        local = [(2 * j + 1) * m // (2 * slots) for j in range(slots)]
        target = dict(zip((lo + (i % parts) * m + local[i // parts] for i in range(k)), range(tail0, tail0 + k)))
        others = iter(b for b in range(lo, hi) if b < tail0 or b >= tail0 + k)
        perm = torch.arange(sp * self.bps)
        perm[lo:hi] = torch.tensor([target[p] if p in target else next(others) for p in range(lo, hi)])
        start, count, window_of_block, is_text = start[perm], count[perm], window_of_block[perm], is_text[perm]
        self.tail_local = sorted({local[i // parts] for i in range(k)})
        if sp > 1:
            self._balance_shards(g, sp, start, count, window_of_block)
        if cores:
            self._balance_cores(g, sp, start, count, window_of_block, k, cores, q_heads, gqa_group, run)

        offs = torch.arange(B)
        token = start[:, None] + offs[None, :]
        token[offs[None, :] >= count[:, None]] = -1
        self.token_of_row = token.reshape(-1)  # global row -> refiner token, -1 at padding

        # Window blocks keep the windows within the radius and the text blocks; text blocks are side queries.
        adj_w = torch.zeros(g.n_windows, g.n_windows, dtype=torch.bool)
        for wi in range(g.n_windows):
            adj_w[wi, g.neighbours(wi)] = True
        real = count > 0
        is_tail = is_text  # the side queries: every text block, empty ones included (fixed side shapes)
        is_video = window_of_block >= 0
        vid = torch.nonzero(is_video).squeeze(1)
        wv = window_of_block[is_video]
        adj = torch.zeros(sp * self.bps, sp * self.bps, dtype=torch.bool)
        adj[vid[:, None], vid[None, :]] = adj_w[wv[:, None], wv[None, :]]
        adj[:, is_tail] = True
        adj &= real[:, None] & real[None, :]
        tail_blocks = torch.nonzero(is_tail).squeeze(1)
        tail_blocks = tail_blocks[torch.argsort(start[tail_blocks])]  # text order
        self.side_shard = int(tail_blocks[0]) // self.bps
        self.side_local = [int(b) % self.bps for b in tail_blocks]
        n_side = len(self.side_local)

        # Mask columns s * nb_pad + b; per shard the bps local rows (padded to nb_pad), then one row per side block
        # holding that shard's real blocks.
        col_of_block = (torch.arange(sp * self.bps) // self.bps) * self.nb_pad + torch.arange(sp * self.bps) % self.bps
        mask = torch.zeros(sp * self.bps, sp * self.nb_pad, dtype=torch.int32)
        mask[:, col_of_block] = adj.to(torch.int32)
        rows = max(self.nb_pad, TILE * math.ceil((self.bps + n_side) / TILE))
        self.mask = torch.zeros(sp, 1, rows, sp * self.nb_pad, dtype=torch.int32)
        self.mask[:, 0, : self.bps] = mask.view(sp, self.bps, sp * self.nb_pad)
        for s in range(sp):
            own = torch.zeros(sp * self.nb_pad, dtype=torch.int32)
            blocks = torch.arange(s * self.bps, (s + 1) * self.bps)
            own[col_of_block[blocks]] = real[blocks].to(torch.int32)
            self.mask[s, 0, self.bps : self.bps + n_side] = own
        self.counts = torch.zeros(1, 1, 1, sp * self.nb_pad, dtype=torch.int32)
        self.counts[0, 0, 0, col_of_block] = count.to(torch.int32)

    def _balance_shards(self, g, sp: int, start, count, window_of_block) -> None:
        """Swap runs of one band of windows (consecutive video blocks) between the busiest and the lightest shard
        while that lowers the larger of the two (a window's work: its neighbour count). In place."""
        bps = self.bps
        wwork = torch.tensor([float(len(g.neighbours(w))) for w in range(g.n_windows)])
        bw = torch.where(window_of_block >= 0, wwork[window_of_block.clamp(min=0)], torch.zeros(1))
        run = int(g.grid[2]) * BAND
        n_runs = bps // run
        moved = torch.zeros(sp, n_runs, dtype=torch.bool)

        def runs_of(s):  # (local run index, work) of the shard's all-video, unmoved runs
            out = []
            for r in range(n_runs):
                a = s * bps + r * run
                if not moved[s, r] and bool((window_of_block[a : a + run] >= 0).all()):
                    out.append((r, float(bw[a : a + run].sum())))
            return out

        for _ in range(sp * n_runs):
            W = bw.view(sp, bps).sum(1)
            hi, lo = int(W.argmax()), int(W.argmin())
            gap = float(W[hi] - W[lo])
            rh, rl = runs_of(hi), runs_of(lo)
            if not rh or not rl or gap <= 0:
                break
            ah = max(rh, key=lambda t: t[1])
            al = min(rl, key=lambda t: t[1])
            delta = ah[1] - al[1]
            if delta <= 0 or delta >= gap:
                break
            a, b = hi * bps + ah[0] * run, lo * bps + al[0] * run
            for t in (start, count, window_of_block, bw):
                tmp = t[a : a + run].clone()
                t[a : a + run] = t[b : b + run]
                t[b : b + run] = tmp
            moved[hi, ah[0]] = moved[lo, al[0]] = True

    def _balance_cores(self, g, sp: int, start, count, window_of_block, n_side: int, cores: int, q_heads: int,
                       group: int, run: int) -> None:  # fmt: skip
        """Permute each shard's window blocks (in place) so the attention's cores get about the same work. The op deals
        its `cores` cores equal runs of units (K/V head, Q block, q head; text side queries spread among them), so a
        core holding windows with many neighbours, or a side query (the shard's every block), would otherwise take
        the longest. A unit's work: the score tiles of its kept blocks. Swaps of aligned runs of `run` window blocks
        (neighbours stay neighbours: a pass's K/V union stays small), the text blocks in place. Memoized: the same
        shapes give the same permutation."""
        bps = self.bps
        key = (tuple(g.grid), tuple(g.radius), sp, bps, n_side, cores, q_heads, group, run,
               tuple(window_of_block.tolist()), tuple(count.tolist()))  # fmt: skip
        perms = _CORE_PERMS.get(key)
        if perms is None:
            units = sparse_core_units(bps, n_side, q_heads, group, cores).double()  # [cores, bps]
            side = sparse_core_side_units(bps, n_side, q_heads, group, cores).double()  # [cores]
            tiles = (count + TILE - 1) // TILE
            text_tiles = float(tiles[(window_of_block < 0) & (count > 0)].sum())
            wtiles = (g.block_len + TILE - 1) // TILE
            wcost = torch.tensor([float(wtiles[torch.tensor(g.neighbours(w))].sum()) for w in range(g.n_windows)])
            perms = []
            for s in range(sp):
                sl = slice(s * bps, (s + 1) * bps)
                wob, cnt = window_of_block[sl], count[sl]
                movable = wob >= 0
                cost = torch.where(movable, wcost[wob.clamp(min=0)] + text_tiles, (cnt > 0).double() * text_tiles)
                side_cost = float(tiles[sl][cnt > 0].sum())
                perms.append(_balance_slots(units, side * side_cost, cost.double(), movable, run))
            _CORE_PERMS[key] = perms
        for s, perm in enumerate(perms):
            sl = slice(s * bps, (s + 1) * bps)
            for t in (start, count, window_of_block):
                t[sl] = t[sl][perm]

    def to_rows(self, x: torch.Tensor) -> torch.Tensor:
        """[H, S, D] in refiner token order -> [sp, H, rows_per_shard, D] device rows (zeros at pad rows)."""
        out = torch.zeros(x.shape[0], self.padded_len, x.shape[-1], dtype=x.dtype)
        real = self.token_of_row >= 0
        out[:, real] = x[:, self.token_of_row[real]]
        return out.view(x.shape[0], self.sp, self.rows_per_shard, -1).permute(1, 0, 2, 3).contiguous()

    def from_rows(self, y: torch.Tensor) -> torch.Tensor:
        """[sp, H, rows_per_shard, D] -> [H, S, D] in refiner token order."""
        flat = y.permute(1, 0, 2, 3).reshape(y.shape[1], self.padded_len, -1)
        out = torch.zeros(flat.shape[0], self.geometry.n_tokens, flat.shape[-1], dtype=flat.dtype)
        real = self.token_of_row >= 0
        out[:, self.token_of_row[real]] = flat[:, real]
        return out

    def upload(self, mesh_device, num_heads: int, sp_axis: int) -> WindowRouting:
        """The mask for `num_heads` local q heads, sharded over the sequence axis; counts replicated."""
        dims = [None, None]
        dims[sp_axis] = 0
        mask = ttnn.from_torch(self.mask.expand(-1, num_heads, -1, -1).contiguous(), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape),
                                                                  dims=dims))  # fmt: skip
        counts = replicated(self.counts, mesh_device, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        return WindowRouting(mask, counts, self.padded_len, list(self.side_local), self.side_shard)


_CORE_PERMS: dict = {}  # RefinerWindowLayout._balance_cores' permutations by shape


def _side_spread(idx: int, nqc: int, nqh: int, side_first: int, group: int) -> tuple[int, int]:
    """sparse_ring_sdpa's GQA unit order with side queries (sparse_balance::gqa_side_spread): unit -> (q head, Q block);
    Q blocks from side_first are the side queries, spread evenly over each K/V head's units."""
    r = idx % (nqh * nqc)
    n = group * nqc
    rg = r % n
    head0 = (r // n) * group
    ns = group * (nqc - side_first)
    before = 0
    for j in range(ns):
        p = ((2 * j + 1) * n) // (2 * ns)
        if p == rg:
            return head0 + j % group, side_first + j // group
        before += 1 if p < rg else 0
    t = rg - before
    return head0 + t % group, t // group


def _core_runs(units: int, cores: int) -> list[int]:
    """The op's flat split: core c holds units [b[c], b[c + 1]) (the first units % cores cores one more)."""
    base, rem = divmod(units, cores)
    b = [0]
    for c in range(cores):
        b.append(b[-1] + base + (1 if c < rem else 0))
    return b


def sparse_core_units(bps: int, n_side: int, q_heads: int, group: int, cores: int) -> torch.Tensor:
    """[cores, bps]: how many of local Q block b's units (one per q head) sparse_ring_sdpa deals to core c."""
    nqc = bps + n_side
    b = _core_runs(q_heads * nqc, cores)
    out = torch.zeros(cores, bps, dtype=torch.int64)
    for c in range(cores):
        for u in range(b[c], b[c + 1]):
            _, qc = _side_spread(u, nqc, q_heads, bps, group)
            if qc < bps:
                out[c, qc] += 1
    return out


def sparse_core_side_units(bps: int, n_side: int, q_heads: int, group: int, cores: int) -> torch.Tensor:
    """[cores]: side-query units per core."""
    nqc = bps + n_side
    b = _core_runs(q_heads * nqc, cores)
    return torch.tensor([sum(1 for u in range(b[c], b[c + 1]) if _side_spread(u, nqc, q_heads, bps, group)[1] >= bps)
                         for c in range(cores)])  # fmt: skip


def _balance_slots(units: torch.Tensor, fixed: torch.Tensor, cost: torch.Tensor, movable: torch.Tensor, run: int,
                   max_swaps: int = 4000) -> torch.Tensor:  # fmt: skip
    """A permutation of the slots (perm[new slot] = old slot) lowering sum_c work_c^2, work = fixed + units @ cost:
    swaps of aligned runs of `run` slots (the run's order kept, so neighbouring windows stay neighbours), repeatedly
    the best swap of a run of one of the busiest cores with any run."""
    n = cost.numel()
    nr = n // run
    perm = torch.arange(n)
    cost = cost.clone()
    ok = movable[: nr * run].view(nr, run).all(1)
    runs = torch.nonzero(ok).flatten()
    ur = units[:, : nr * run].view(units.shape[0], nr, run)  # [cores, runs, run]
    work = fixed + units @ cost
    sq = work.pow(2).sum()
    for _ in range(max_swaps):
        cr = cost[: nr * run].view(nr, run)
        busy = torch.argsort(work, descending=True)[:4]
        cand = torch.nonzero((ur[busy].sum(2) > 0).any(0) & ok).flatten()  # runs of the busiest cores
        if cand.numel() == 0 or runs.numel() == 0:
            break
        d = cr[runs][None, :, :] - cr[cand][:, None, :]  # [A, m, run]: run a's slot j takes run b's slot j's cost
        du = ur[:, cand, None, :] - ur[:, None, runs, :]  # [cores, A, m, run]
        new = work[:, None, None] + (du * d[None]).sum(-1)  # [cores, A, m]
        gain = sq - new.pow(2).sum(0)
        i = int(torch.argmax(gain))
        if float(gain.flatten()[i]) <= 1e-6:
            break
        a, b = int(cand[i // runs.numel()]), int(runs[i % runs.numel()])
        sa, sb = slice(a * run, (a + 1) * run), slice(b * run, (b + 1) * run)
        work = work + ((units[:, sa] - units[:, sb]) * (cost[sb] - cost[sa])[None]).sum(1)
        cost[sa], cost[sb] = cost[sb].clone(), cost[sa].clone()
        perm[sa], perm[sb] = perm[sb].clone(), perm[sa].clone()
        sq = work.pow(2).sum()
    return perm


def _side_out(ccl_manager, heads: int, rows: int, dim: int) -> ttnn.Tensor:
    """[1, H, rows, D + 64] bf16: the side partial outputs with their (max, sum) tiles inline."""
    pool = ccl_pool(ccl_manager)
    key = ("side", heads, rows, dim)
    if key not in pool:
        pool[key] = ttnn.allocate_tensor_on_device(ttnn.Shape([1, heads, rows, dim + 2 * TILE]), ttnn.bfloat16,
                                                   ttnn.TILE_LAYOUT, ccl_manager.mesh_device, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    return pool[key]


def _side_q(q: ttnn.Tensor, routing: WindowRouting, ccl_manager, sp_axis: int) -> ttnn.Tensor:
    """The text shard's text Q blocks [1, H, n * B, D] on every device (sliced at their local blocks, gathered over
    the sequence axis, the text shard's part kept)."""
    H, D = q.shape[1], q.shape[3]
    ts = len(routing.side_local) * BLOCK
    parts = [ttnn.slice(q, [0, 0, b * BLOCK, 0], [1, H, (b + 1) * BLOCK, D]) for b in routing.side_local]
    sq = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
    if len(parts) > 1:
        for t in parts:
            ttnn.deallocate(t)
    g = all_gather(ccl_manager, sq, dim=1, mesh_axis=sp_axis)  # [1, sp * H, Ts, D], shard-major
    ttnn.deallocate(sq)
    s = routing.side_shard
    out = ttnn.slice(g, [0, s * H, 0, 0], [1, (s + 1) * H, ts, D])
    ttnn.deallocate(g)
    return out


def _write_side_rows(out: ttnn.Tensor, merged: ttnn.Tensor, routing: WindowRouting, sp_axis: int) -> None:
    """The merged text rows (merged [1, H, Ts, D]) into the attention output out [1, H, R, D] at the text blocks, in
    place, on the text shard's devices: one paged_fill_cache into the [H * R / B, 1, B, D] view of out (block
    h * R / B + b is block b of head h), source block h * n + j."""
    H, r, d = out.shape[1], out.shape[2], out.shape[3]
    n = len(routing.side_local)
    dev = out.device()
    if routing.side_fill is None:
        pt = torch.tensor([[h * (r // BLOCK) + b for h in range(H) for b in routing.side_local]], dtype=torch.int32)
        shape = tuple(dev.shape)
        coords = {ttnn.MeshCoordinate(i, c) for i in range(shape[0]) for c in range(shape[1])
                  if (i, c)[sp_axis] == routing.side_shard}  # fmt: skip
        routing.side_fill = (replicated(pt, dev, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), coords)
    pt, coords = routing.side_fill
    cache = ttnn.view(out, ttnn.Shape([H * (r // BLOCK), 1, BLOCK, d]))
    src = ttnn.view(merged, ttnn.Shape([1, 1, H * n * BLOCK, d]))
    ttnn.experimental.paged_fill_cache(cache, src, pt, batch_idx=0, mesh_coords=coords)


def refiner_window_attention(
    q: ttnn.Tensor,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    routing: WindowRouting,
    *,
    ccl_manager,
    sp_axis: int,
    program_config: ttnn.SDPAProgramConfig,
    compute_kernel_config: ttnn.DeviceComputeKernelConfig,
    ccl_core_grid_offset: tuple[int, int],
    union_walk: bool = False,
) -> ttnn.Tensor:
    """q [1, Hq, rows, D], k / v [1, Hkv, rows, D] (GQA, Hq a multiple of Hkv) in `RefinerWindowLayout` rows ->
    [1, Hq, rows, D] bf16, the text rows included. union_walk: the op's union_walk (same output)."""
    buf_k, buf_v = gather_buffers(ccl_manager, k, sp_axis)
    side_q = _side_q(q, routing, ccl_manager, sp_axis)
    side_out = _side_out(ccl_manager, q.shape[1], side_q.shape[2], q.shape[3])
    out = ttnn.transformer.sparse_ring_sdpa(
        q,
        k,
        v,
        routing.block_mask,
        persistent_output_buffer_k=buf_k,
        persistent_output_buffer_v=buf_v,
        logical_n=routing.logical_n,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        dim=2,
        multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
        num_links=ccl_manager.num_links,
        cluster_axis=sp_axis,
        mesh_device=q.device(),
        topology=ccl_manager.topology,
        subdevice_id=ccl_manager.ccl_sub_device_id,
        ccl_core_grid_offset=ccl_core_grid_offset,
        use_column_major_ccl=True,
        block_size=BLOCK,
        block_counts=routing.block_counts,
        kv_chains=False,
        side_q=side_q,
        side_out=side_out,
        union_walk=union_walk,
    )
    ttnn.deallocate(side_q)
    g = all_gather(ccl_manager, side_out, dim=1, mesh_axis=sp_axis)  # [1, sp * H, Ts, D + 64]
    merged = side_merge(g, q.shape[1], q.shape[3] ** -0.5)
    ttnn.deallocate(g)
    _write_side_rows(out, merged, routing, sp_axis)
    ttnn.deallocate(merged)
    return out
