# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 operations built from ttnn ops. CPU references: `reference_magi2.py`.

- `MHCSinkhorn`: MAGI's mHC Sinkhorn-Knopp (exp(h - max), column then row normalisation, eps 1e-12), 4x4 per token
  kept flat as [T, 16] (padded to one tile wide); each normalisation is a matmul with a 0/1 matrix that sums a column
  (or row) and broadcasts it back. DeepSeek's `mhc_split_sinkhorn` starts from a row softmax and normalises
  row-then-column with eps 1e-6, so it is not used. The preview layer runs the same steps in its pre-mix op
  (mhc_mix.mhc_mix_sk) with this object's constants.
- `ring_attention_with_sink`: non-causal ring attention with per-head attention sinks.
"""

from __future__ import annotations

import torch

import ttnn

TILE = 32


def _hifi4(device) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )


def _replicated(x: torch.Tensor, device, dtype, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )


# ---------------------------------------------------------------- mHC Sinkhorn


class MHCSinkhorn:
    """h_res = Sinkhorn(alpha * matmul_scale * x + bias) for x [..., T, n*n] fp32 (the res slice of the mHC
    projection, flattened row-major), output [..., T, n*n] fp32."""

    def __init__(self, device, alpha: float, bias: torch.Tensor, matmul_scale: float, n: int = 4, num_iters: int = 20,
                 eps: float = 1e-12):  # fmt: skip
        assert n * n <= TILE
        self.device, self.n, self.num_iters, self.eps = device, n, num_iters, eps
        self.scale = float(alpha) * matmul_scale
        nn_ = n * n
        self.bias_host = bias.float().reshape(-1)[:nn_].clone()
        bias_row = torch.zeros(1, 1, 1, TILE)
        bias_row[..., :nn_] = self.bias_host
        self.bias = _replicated(bias_row, device, ttnn.float32)
        idx = torch.arange(nn_)
        # Pad entries map to themselves, so their (meaningless) values stay finite through the divisions.
        col, row = torch.eye(TILE), torch.eye(TILE)
        col[:nn_, :nn_] = (idx[:, None] % n == idx[None, :] % n).float()  # sum over rows i of column j
        row[:nn_, :nn_] = (idx[:, None] // n == idx[None, :] // n).float()  # sum over columns j of row i
        self.col_sum = _replicated(col.view(1, 1, TILE, TILE), device, ttnn.float32)
        self.row_sum = _replicated(row.view(1, 1, TILE, TILE), device, ttnn.float32)
        self.compute = _hifi4(device)

    def _normalize(self, m: ttnn.Tensor, sums: ttnn.Tensor) -> ttnn.Tensor:
        s = ttnn.matmul(m, sums, dtype=ttnn.float32, compute_kernel_config=self.compute)
        return ttnn.divide(m, ttnn.add(s, self.eps))

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        nn_ = self.n * self.n
        shape = list(x.shape)
        if shape[-1] != TILE:
            x = ttnn.pad(x, [(0, 0)] * (len(shape) - 1) + [(0, TILE - shape[-1])], 0.0)
        h = ttnn.add(ttnn.multiply(x, self.scale), self.bias)
        m = ttnn.exp(ttnn.subtract(h, ttnn.max(h, dim=-1, keepdim=True)))
        for _ in range(self.num_iters):
            m = self._normalize(m, self.col_sum)
            m = self._normalize(m, self.row_sum)
        return ttnn.slice(m, [0] * len(shape), shape[:-1] + [nn_])


# ---------------------------------------------------------------- attention sink


def sink_tensor(sink: torch.Tensor, scale: float, mesh_device, tp_axis: int | None) -> ttnn.Tensor:
    """Per-head sink logits [H] -> the op's sink [1, H, 1, 1] bf16, heads sharded on `tp_axis`. The kernel multiplies
    the sink by the softmax scale with the QK logits, so it takes sink / scale (as gpt-oss)."""
    dims = [None, None]
    if tp_axis is not None:
        dims[tp_axis] = 1
    return ttnn.from_torch(
        (sink.float() / scale).view(1, -1, 1, 1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
    )


def ring_attention_with_sink(
    q: ttnn.Tensor,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    sink: ttnn.Tensor | None,
    *,
    ccl_manager,
    sp_axis: int,
    logical_n: int,
    scale: float,
    program_config: ttnn.SDPAProgramConfig,
    compute_kernel_config: ttnn.DeviceComputeKernelConfig,
    ccl_core_grid_offset: tuple[int, int],
) -> ttnn.Tensor:
    """Non-causal ring attention over the sequence-parallel axis, no joint tokens, with a per-head sink from
    `sink_tensor` (None: no sink). q [B, H, N/sp, D] bf16, k / v bf16 or bf8. Needs fp32_dest_acc_en=False
    (streaming compute)."""
    mesh_device = q.device()
    out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
        q,
        k,
        v,
        None,
        None,
        None,
        persistent_output_buffer_k=ccl_manager.get_ag_ping_pong_buffer(k.shape, 2, sp_axis, dtype=k.dtype),
        persistent_output_buffer_v=ccl_manager.get_ag_ping_pong_buffer(v.shape, 2, sp_axis, dtype=v.dtype),
        joint_strategy="rear",
        logical_n=logical_n,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        dim=2,
        multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
        num_links=ccl_manager.num_links,
        cluster_axis=sp_axis,
        mesh_device=mesh_device,
        topology=ccl_manager.topology,
        subdevice_id=ccl_manager.ccl_sub_device_id,
        ccl_core_grid_offset=ccl_core_grid_offset,
        scale=scale,
        attention_sink=sink,
    )
    return out


# ---------------------------------------------------------------- refiner block-window attention


def core_unit_split(costs: list[int], cores: int, cap: int, kmin: int = 1) -> list[int] | None:
    """a73: unit counts per core (contiguous runs, each kmin ... cap units) with the least largest summed cost: binary
    search on the bound, greedy fill; None if it cannot give every core a unit. kmin: sparse_ring_sdpa splits every
    core's units into the same number of passes (largest count / slots per pass), so no core may hold fewer."""
    if len(costs) < cores * kmin:
        return None

    def parts(t):
        out, cur, k = [], 0, 0
        for c in costs:
            if k >= kmin and (cur + c > t or k >= cap):
                out.append(k)
                cur, k = 0, 0
            cur += c
            k += 1
        out.append(k)
        return out

    lo, hi = max(costs) - 1, sum(costs)
    if len(parts(hi)) > cores:  # the cap alone needs more cores
        return None
    while hi - lo > 1:
        m = (lo + hi) // 2
        if len(parts(m)) <= cores:
            hi = m
        else:
            lo = m
    p = parts(hi)
    if len(p) > 1 and p[-1] < kmin:  # a short tail joins the run before it
        p[-2] += p.pop()
    while len(p) < cores:  # split the largest run until every core has one
        i = max(range(len(p)), key=lambda j: p[j])
        if p[i] < 2 * kmin:
            return None
        p[i : i + 1] = [p[i] // 2, p[i] - p[i] // 2]
    return p


# a73 "wsplit": sparse_ring_sdpa cores get equal work instead of equal unit counts (TT_SPARSE_RING_CORE_UNITS from
# RefinerWindowLayout.core_units; GQA share only). "cap": at most this many units per core (the op's pass count is
# the largest count / its slots per pass, 5 at full size: 38 units = 8 passes; bench 256904: cap 48 42.5-45.7 ms vs
# 44.8-49.4 even). Set by transformer_magi2_refiner (MAGI2_RF_WSPLIT, MAGI2_RF_WSPLIT_CAP).
WSPLIT = {"on": False, "cap": 48}


def _set_core_units(routing: dict, q, k, gqa: bool, program_config) -> None:
    val = ""
    lay = routing.get("_layout")
    if WSPLIT["on"] and lay is not None and gqa and os.environ.get("TT_SPARSE_RING_GQA_SHARE", "0") == "1":
        g = program_config.compute_with_storage_grid_size
        key = ("_wsplit", q.shape[1], q.shape[1] // k.shape[1], g.x * g.y, WSPLIT["cap"])
        if key not in routing:
            routing[key] = lay.core_units(key[1], key[2], key[3], key[4]) or ""
        val = routing[key]
    os.environ["TT_SPARSE_RING_CORE_UNITS"] = val
    need = ""
    if NEED["on"] and lay is not None:
        if "_need" not in routing:
            routing["_need"] = lay.shard_need()
        need = routing["_need"]
    os.environ["TT_SPARSE_RING_SHARD_NEED"] = need


# a73 "need": sparse_ring_sdpa's first pass waits only for the K/V shards a device reads (RefinerWindowLayout.shard_need,
# TT_SPARSE_RING_SHARD_NEED): with 8 passes per call, the first pass otherwise waits for the whole fused all-gather
# (~13 ms of a ~45 ms call) though the refiner reads at most 5 of 8 shards (radius 2 in T; not with sbal's swaps).
# Same arithmetic. MAGI2_RF_NEED=1, opt-in until measured.
NEED = {"on": False}


class RefinerWindowLayout:
    """Device row layout and block mask for the refiner's window attention on `sparse_ring_sdpa`.

    Global blocks: each window's tokens (refiner order, real tokens first) in `blocks_per_window` 64-token blocks,
    then the tail in 64-token blocks. Shard s holds blocks s*bps ... s*bps + bps - 1 (bps = blocks per shard), as
    rows s*rows_per_shard + b*64 + i.

    `blocks_per_shard` pads every shard to that many blocks (empty ones at its end). sparse_ring_sdpa needs every
    worker core to hold the same number of Q blocks when only one fits in L1 per pass (the full refiner: 1024-token K
    pieces), so heads x blocks_per_shard must divide evenly over the worker cores."""

    def __init__(self, geometry: RefinerWindowGeometry, sp: int, blocks_per_shard: int | None = None,
                 block: int = SPARSE_BLOCK, spread_tail: bool = False, spread_parts: int = 1,
                 side: bool = False, balance_shards: bool = False, band: int = 0):  # fmt: skip
        """`block`: tokens per sparse block (the op's block_size and Q chunk; a45: 128 = one block per window).
        `spread_parts` (a51): with spread_tail, the shard is seen as that many equal parts (the row-split layout's TP
        quarters) and text block i goes to part i % parts at the same offset in every part (`tail_local`: the text
        blocks' block offsets within a part), so every device holds its text rows at the same local rows."""
        self.geometry, self.sp, self.block = geometry, sp, block
        g = geometry
        B = block
        bpw = math.ceil(int(g.block_len.max()) / B)
        n_tail_blocks = math.ceil(g.n_tail / B)
        n_blocks = g.n_windows * bpw + n_tail_blocks
        self.bps = math.ceil(n_blocks / sp)
        if blocks_per_shard is not None:
            assert blocks_per_shard >= self.bps, f"{blocks_per_shard} blocks per shard < the {self.bps} needed"
            self.bps = blocks_per_shard
        self.rows_per_shard = self.bps * B
        self.nb_pad = TILE * math.ceil(self.bps / TILE)
        self.padded_len = sp * self.rows_per_shard

        start = torch.zeros(sp * self.bps, dtype=torch.int64)
        count = torch.zeros(sp * self.bps, dtype=torch.int64)
        window_of_block = torch.full((sp * self.bps,), -1, dtype=torch.int64)
        # a73 "band": windows in bands of `band` window rows, column by column inside a band (t, h // band, w,
        # h % band) instead of raster (t, h, w). sparse_ring_sdpa deals each core consecutive Q blocks and streams,
        # per pass, the union of the K/V pieces its resident blocks keep: a raster run of ~14 windows keeps 5 x 18
        # windows per neighbour slice, a band patch of the same count ~8 x 8. With an even band, a K piece of two
        # blocks is two vertically adjacent windows. A reordering of rows: the same attention.
        self.band = int(band) if band and int(band) > 1 else 0
        worder = torch.arange(g.n_windows)
        if self.band:
            nt, nh, nw = g.grid
            t, h, w = worder // (nh * nw), (worder // nw) % nh, worder % nw
            nbands = math.ceil(nh / self.band)
            key = ((t * nbands + h // self.band) * nw + w) * self.band + h % self.band
            worder = worder[torch.argsort(key)]
        for j in range(bpw):
            blk = torch.arange(g.n_windows) * bpw + j
            start[blk] = g.block_start[worder] + j * B
            count[blk] = (g.block_len[worder] - j * B).clamp(0, B)
            window_of_block[blk] = worder
        tail0 = g.n_windows * bpw
        for j in range(n_tail_blocks):
            start[tail0 + j] = g.n_video + j * B
            count[tail0 + j] = min(B, g.n_tail - j * B)
        self.spread_tail = spread_tail
        self.spread_parts = spread_parts if spread_tail else 1
        self.tail_local = None  # a51: text block offsets within a part (spread_parts > 1), else None
        if spread_tail and n_tail_blocks > 0 and spread_parts > 1 and self.bps % spread_parts == 0:
            s_last = tail0 // self.bps
            lo, hi = s_last * self.bps, (s_last + 1) * self.bps
            k, m = n_tail_blocks, self.bps // spread_parts
            slots = math.ceil(k / spread_parts)
            local = [(2 * j + 1) * m // (2 * slots) for j in range(slots)]
            target_of = [lo + (i % spread_parts) * m + local[i // spread_parts] for i in range(k)]
            if tail0 + k <= hi and slots <= m:
                tails = list(range(tail0, tail0 + k))
                tgt = dict(zip(target_of, tails))
                others = iter(b for b in range(lo, hi) if b < tail0 or b >= tail0 + k)
                perm = torch.arange(sp * self.bps)
                perm[lo:hi] = torch.tensor([tgt[p] if p in tgt else next(others) for p in range(lo, hi)])
                start, count, window_of_block = start[perm], count[perm], window_of_block[perm]
                self.tail_local = sorted({local[i // spread_parts] for i in range(k)})
        if spread_tail and n_tail_blocks > 0 and self.tail_local is None:
            # a45 (e4d4ddf3): a tail (text) Q block attends every key, ~40x a window block's work, and sparse_ring_sdpa
            # deals a core consecutive Q blocks: the tail blocks, consecutive at the end of the last shard, land on one
            # core per head (the uncond pass's 7 text blocks made its attention ~2x the cond pass's). Spread them
            # evenly over their shard's slots (a reordering of rows: the same attention).
            s_last = tail0 // self.bps
            lo, hi = s_last * self.bps, (s_last + 1) * self.bps
            tails = list(range(tail0, tail0 + n_tail_blocks))
            if tails[-1] < hi:
                n, k = hi - lo, len(tails)
                targets = {lo + (i * n) // k + n // (2 * k) for i in range(k)}
                others = iter(b for b in range(lo, hi) if b < tail0 or b >= tail0 + k)
                ti = iter(tails)
                perm = torch.arange(sp * self.bps)
                perm[lo:hi] = torch.tensor([next(ti) if p in targets else next(others) for p in range(lo, hi)])
                start, count, window_of_block = start[perm], count[perm], window_of_block[perm]
        self.balance_shards = bool(balance_shards) and sp > 1
        if self.balance_shards:
            start, count, window_of_block = self._balance_shards(g, sp, start, count, window_of_block)
        self.block_count = count

        # Row r (global, shard-major) -> refiner token index, -1 for pad rows.
        offs = torch.arange(B)
        token = start[:, None] + offs[None, :]
        token[offs[None, :] >= count[:, None]] = -1
        self.token_of_row = token.reshape(-1)

        # Block adjacency in global block ids: windows within the radius, every block <-> the tail.
        adj_w = torch.zeros(g.n_windows, g.n_windows, dtype=torch.bool)
        for w in range(g.n_windows):
            adj_w[w, g.neighbours(w)] = True
        real = count > 0
        is_tail = (window_of_block < 0) & real  # the text blocks, wherever they sit
        is_video = window_of_block >= 0
        adj = torch.zeros(sp * self.bps, sp * self.bps, dtype=torch.bool)
        wv = window_of_block[is_video]
        adj[torch.nonzero(is_video).squeeze(1)[:, None], torch.nonzero(is_video).squeeze(1)[None, :]] = adj_w[
            wv[:, None], wv[None, :]
        ]
        adj[:, is_tail] = True
        adj[is_tail, :] = True
        adj &= real[:, None] & real[None, :]
        # a63 "side": the tail (text) Q blocks attend every key; instead of one unit per (head, text block) on the text
        # shard's device (~40x a window block, all on that device), every device computes them over its own shard's
        # keys as sparse_ring_sdpa side blocks (one per text block, mask row bps + j of each shard: that shard's real
        # blocks) and the partials are merged (refiner_window_attention). Their own mask rows are emptied here.
        tail_blocks = torch.nonzero(is_tail).squeeze(1)
        tail_blocks = tail_blocks[torch.argsort(start[tail_blocks])]  # text order
        self.side = bool(side) and len(tail_blocks) > 0
        self.side_local, self.side_shard = [], -1
        if self.side:
            shards = {int(b) // self.bps for b in tail_blocks}
            assert len(shards) == 1, f"text blocks on several shards {shards}"
            self.side_shard = shards.pop()
            self.side_local = [int(b) % self.bps for b in tail_blocks]
            adj[is_tail, :] = False
        n_side = len(self.side_local)

        # Columns s*nb_pad + b; rows per shard padded to nb_pad (a63: then the side rows).
        col_of_block = (torch.arange(sp * self.bps) // self.bps) * self.nb_pad + torch.arange(sp * self.bps) % self.bps
        mask = torch.zeros(sp * self.bps, sp * self.nb_pad, dtype=torch.int32)
        mask[:, col_of_block] = adj.to(torch.int32)
        mask = mask.view(sp, self.bps, sp * self.nb_pad)
        rows = max(self.nb_pad, TILE * math.ceil((self.bps + n_side) / TILE)) if n_side else self.nb_pad
        self.mask = torch.zeros(sp, 1, rows, sp * self.nb_pad, dtype=torch.int32)
        self.mask[:, 0, : self.bps] = mask
        for s in range(sp):
            own = torch.zeros(sp * self.nb_pad, dtype=torch.int32)
            blocks = torch.arange(s * self.bps, (s + 1) * self.bps)
            own[col_of_block[blocks]] = real[blocks].to(torch.int32)
            for j in range(n_side):
                self.mask[s, 0, self.bps + j] = own
        self.counts = torch.zeros(1, 1, 1, sp * self.nb_pad, dtype=torch.int32)
        self.counts[0, 0, 0, col_of_block] = count.to(torch.int32)

    def _balance_shards(self, g, sp: int, start, count, window_of_block):
        """a66 "sbal": the sequence shards hold the windows of one T slice each, and a window's attention work is its
        neighbour count (radius 2 over 8 T slices: 3 slices at the ends, 5 inside), so the end shards do ~60 % of an
        inner shard's work and every layer waits for the busiest one. Swap runs of one window row (consecutive video
        blocks, the same count both ways: rows per shard unchanged) from the busiest shard with the lightest one's
        lightest rows while that lowers the larger of the two; text and pad blocks stay. A reordering of rows: the
        same attention."""
        bps = self.bps
        nwin = g.n_windows
        wwork = torch.tensor([float(len(g.neighbours(w))) for w in range(nwin)])
        bw = torch.where(window_of_block >= 0, wwork[window_of_block.clamp(min=0)], torch.zeros(1))
        # one row of windows (blocks; one block per window at block 128); a73: one band of rows with the band order
        run = int(g.grid[2]) * max(1, getattr(self, "band", 0))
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
        W = bw.view(sp, bps).sum(1)
        self.shard_work = [round(float(w) / float(W.mean()), 3) for w in W]
        return start, count, window_of_block

    def shard_need(self) -> str:
        """a73 "need": TT_SPARSE_RING_SHARD_NEED, per shard the bitmask of source shards any of its mask rows keeps
        (its own always)."""
        out = []
        for s in range(self.sp):
            cols = self.mask[s, 0].sum(0).view(self.sp, self.nb_pad).sum(1)
            out.append(str(sum(1 << j for j in range(self.sp) if int(cols[j]) > 0 or j == s)))
        return ",".join(out)

    def core_units(self, heads: int, share: int, cores: int, cap: int) -> str | None:
        """a73 "wsplit": sparse_ring_sdpa's per-core unit counts for TT_SPARSE_RING_CORE_UNITS, one list per shard:
        the op's flat units (GQA-share order, each side unit at its share_side_unit position) cut into `cores`
        contiguous runs of at most `cap` units with the least largest work, a unit's work being its kept K blocks
        (its mask row) plus the op's fixed unit cost (sparse_balance::kUnitCost = 24). None without GQA sharing."""
        if share <= 1:
            return None
        n_side = len(self.side_local) if self.side else 0
        nqc = self.bps + n_side
        n = share * nqc
        ns = share * n_side
        pos = [((2 * j + 1) * n) // (2 * ns) for j in range(ns)]
        side_at = {p: j for j, p in enumerate(pos)}
        chunk_of = []  # q chunk of each position rg of a kv group (share_side_unit)
        before = 0
        for rg in range(n):
            if rg in side_at:
                chunk_of.append(self.bps + side_at[rg] // share)
                before += 1
            else:
                chunk_of.append((rg - before) // share)
        lists = []
        for s in range(self.sp):
            kept = self.mask[s, 0].sum(-1).tolist()  # per mask row (q chunk; side rows at bps + j)
            costs = [int(kept[c]) + 24 for c in chunk_of] * (heads // share)
            p = core_unit_split(costs, cores, cap, kmin=max(1, -(-cap // 4)))  # >= the passes at >= 4 slots
            if p is None:
                return None
            lists.append(",".join(str(k) for k in p))
        return ";".join(lists)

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

    def upload(self, mesh_device, num_heads: int, sp_axis: int) -> dict:
        mapper_dims = [None, None]
        mapper_dims[sp_axis] = 0
        mask = ttnn.from_torch(
            self.mask.expand(-1, num_heads, -1, -1).contiguous(),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mapper_dims),
        )
        counts = _replicated(self.counts, mesh_device, ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        out = {"block_mask": mask, "block_counts": counts, "_block": self.block, "_layout": self}
        if self.side:
            # a63: page table of the text blocks' local block offsets (paged_fill_cache of the merged text rows)
            pt = torch.tensor([self.side_local], dtype=torch.int32)
            out["side"] = {"local": list(self.side_local), "shard": self.side_shard, "block": self.block,
                           "page_table": _replicated(pt, mesh_device, ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)}  # fmt: skip
        return out


# a45: the fused all-gather's K / V output buffers. The CCL manager's ping-pong pair is keyed by shape, so K and V
# (same shape) take buffer 0 and 1 on every call, and a call's all-gather writes K into the buffer a lagging device
# may still be reading as the previous call's K (the ring only bounds the lag to one call). Own buffers: K and V each
# alternate between two per call. MAGI2_GATHER_OWN=0 for the manager's pair.
GATHER_BUFFERS = {"own": os.environ.get("MAGI2_GATHER_OWN", "1") == "1"}
_GATHER_POOL: dict = {}


def _gather_buffers(ccl_manager, k: ttnn.Tensor, sp_axis: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    shape = list(k.shape)
    shape[2] *= tuple(ccl_manager.mesh_device.shape)[sp_axis]
    key = (id(ccl_manager.mesh_device), tuple(shape), k.dtype)
    hit = _GATHER_POOL.get(key)
    if hit is None:
        ttnn.synchronize_device(ccl_manager.mesh_device)
        bufs = [ttnn.allocate_tensor_on_device(ttnn.Shape(shape), k.dtype, ttnn.TILE_LAYOUT, ccl_manager.mesh_device,
                                               ttnn.DRAM_MEMORY_CONFIG) for _ in range(4)]  # fmt: skip
        hit = _GATHER_POOL[key] = [bufs, 0]
        ttnn.synchronize_device(ccl_manager.mesh_device)
    bufs, i = hit
    hit[1] = 1 - i
    return bufs[2 * i], bufs[2 * i + 1]


def refiner_window_attention(
    q: ttnn.Tensor,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    routing: dict,
    *,
    ccl_manager,
    sp_axis: int,
    logical_n: int,
    program_config: ttnn.SDPAProgramConfig,
    compute_kernel_config: ttnn.DeviceComputeKernelConfig,
    ccl_core_grid_offset: tuple[int, int],
    gqa: bool = False,
) -> ttnn.Tensor:
    """q [1, Hq, rows, D], k / v [1, Hkv, rows, D] in `RefinerWindowLayout` rows. KV heads are repeated to Hq, or
    with `gqa` (a51) passed as they are (sparse_ring_sdpa GQA, needs TT_SPARSE_RING_KV_CHAINS=0)."""
    group = q.shape[1] // k.shape[1]
    if group > 1 and not gqa:
        k = ttnn.repeat_interleave(k, group, dim=1)
        v = ttnn.repeat_interleave(v, group, dim=1)
    mesh_device = q.device()
    if GATHER_BUFFERS["own"]:
        buf_k, buf_v = _gather_buffers(ccl_manager, k, sp_axis)
    else:
        buf_k = ccl_manager.get_ag_ping_pong_buffer(k.shape, 2, sp_axis, dtype=k.dtype)
        buf_v = ccl_manager.get_ag_ping_pong_buffer(v.shape, 2, sp_axis, dtype=v.dtype)
    side = routing.get("side")
    side_kw = {}
    if side is not None:
        side_kw = side_inputs(q, side, ccl_manager, sp_axis)
    _set_core_units(routing, q, k, gqa, program_config)
    out = ttnn.transformer.sparse_ring_sdpa(
        q,
        k,
        v,
        routing["block_mask"],
        persistent_output_buffer_k=buf_k,
        persistent_output_buffer_v=buf_v,
        logical_n=logical_n,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        dim=2,
        multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
        num_links=ccl_manager.num_links,
        cluster_axis=sp_axis,
        mesh_device=mesh_device,
        topology=ccl_manager.topology,
        subdevice_id=ccl_manager.ccl_sub_device_id,
        ccl_core_grid_offset=ccl_core_grid_offset,
        use_column_major_ccl=True,
        block_size=routing.get("_block", SPARSE_BLOCK),
        block_counts=routing["block_counts"],
        **side_kw,
    )
    os.environ["TT_SPARSE_RING_CORE_UNITS"] = ""  # a73: wsplit / need for this call only
    os.environ["TT_SPARSE_RING_SHARD_NEED"] = ""
    if side is None:
        return out
    ttnn.deallocate(side_kw["side_q"])
    scale = program_config_scale(q)
    merged = side_merge(side_kw["side_out"], side_kw["side_stats"], ccl_manager, sp_axis, scale)
    if SIDE_CFG["heads"]:
        side_write_heads(out, merged, side, sp_axis)
        ttnn.deallocate(merged)
        return out
    return out, merged


def side_write_heads(out: ttnn.Tensor, merged: ttnn.Tensor, side: dict, sp_axis: int) -> None:
    """a63: the merged text rows (merged [1, H, Ts, D]) into the attention output out [1, H, R, D] at the text blocks,
    in place, on the text shard's devices only: one paged_fill_cache into the [H * R / B, 1, B, D] view of out (block
    h * R / B + b is block b of head h), input = merged as [1, 1, H * Ts, D] (block h * n + j), page table entry
    h * R / B + local block of text block j."""
    B = side["block"]
    H, r, d = out.shape[1], out.shape[2], out.shape[3]
    n = len(side["local"])
    dev = out.device()
    key = ("heads", H, r)
    if key not in side:
        shape = tuple(dev.shape)
        coords = {ttnn.MeshCoordinate(i, c) for i in range(shape[0]) for c in range(shape[1])
                  if (i, c)[sp_axis] == side["shard"]}  # fmt: skip
        pt = torch.tensor([[h * (r // B) + b for h in range(H) for b in side["local"]]], dtype=torch.int32)
        side[key] = (_replicated(pt, dev, ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), coords)
    pt, coords = side[key]
    cache = ttnn.view(out, ttnn.Shape([H * (r // B), 1, B, d]))
    src = ttnn.view(merged, ttnn.Shape([1, 1, H * n * B, d]))
    ttnn.experimental.paged_fill_cache(cache, src, pt, batch_idx=0, mesh_coords=coords)


def program_config_scale(q: ttnn.Tensor) -> float:
    """The op's default scale, D ** -0.5."""
    return q.shape[3] ** -0.5


# a63: side-query buffers per (device, shape): side_out / side_stats are written by the op, then gathered.
_SIDE_POOL: dict = {}
_SIDE_INLINE: set = set()  # a66: ids of side_out buffers holding the stats inline (kept alive by _SIDE_POOL)
# a63: the side gathers by ttnn.all_gather (own semaphores and output) or the CCL manager's async op
# "heads": the merged rows written into the head-split attention output by refiner_window_attention itself (one
# paged_fill_cache, no TP gather), else returned for side_write after the heads are concatenated
SIDE_CFG = {"ag": os.environ.get("MAGI2_RF_SIDE_AG", "0") == "1",
            "heads": os.environ.get("MAGI2_RF_SIDE_HEADS", "1") == "1"}  # fmt: skip
# a66 "fuse" (MAGI2_RF_SIDE_FUSE): the op writes the side stats inline after the partial outputs ([.., D + 64]), one
# gather instead of two, and the merge as one kernel (rf_kernels.side_merge, checked against the ttnn merge on first
# use: max diff <= 1 bf16 ulp of the largest value, PCC >= 0.99999)
SIDE_CFG["fuse"] = os.environ.get("MAGI2_RF_SIDE_FUSE", "1") == "1"


def _side_gather(ccl_manager, x: ttnn.Tensor, dim: int, axis: int) -> ttnn.Tensor:
    from .layers_magi2 import all_gather

    if SIDE_CFG["ag"]:
        return ttnn.all_gather(x, dim, cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               num_links=ccl_manager.num_links, topology=ccl_manager.topology)  # fmt: skip
    return all_gather(ccl_manager, x, dim=dim, mesh_axis=axis)


def side_inputs(q: ttnn.Tensor, side: dict, ccl_manager, sp_axis: int) -> dict:
    """a63: sparse_ring_sdpa side arguments for the text blocks (RefinerWindowLayout side): side_q = the text shard's
    text Q blocks [1, H, n * B, D] on every device (sliced at their local blocks, gathered over the sequence axis,
    the text shard's part kept), and the side_out / side_stats buffers."""
    H, D = q.shape[1], q.shape[3]
    B, loc = side["block"], side["local"]
    parts = [ttnn.slice(q, [0, 0, b * B, 0], [1, H, (b + 1) * B, D]) for b in loc]
    sq = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
    if len(parts) > 1:
        for t in parts:
            ttnn.deallocate(t)
    g = _side_gather(ccl_manager, sq, 1, sp_axis)  # [1, sp * H, Ts, D], shard-major
    ttnn.deallocate(sq)
    s = side["shard"]
    ts = len(loc) * B
    side_q = ttnn.slice(g, [0, s * H, 0, 0], [1, (s + 1) * H, ts, D])
    ttnn.deallocate(g)
    dev = q.device()
    fuse = bool(SIDE_CFG.get("fuse"))
    key = (id(dev), H, ts, D, fuse)
    bufs = _SIDE_POOL.get(key)
    if bufs is None:
        mk = lambda w: ttnn.allocate_tensor_on_device(ttnn.Shape([1, H, ts, w]), ttnn.bfloat16, ttnn.TILE_LAYOUT,  # noqa: E731
                                                      dev, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        if fuse:  # a66: the stats in the last 64 columns of one buffer (the op's "side_inline"); side_stats is a
            # distinct unwritten placeholder (the same buffer twice breaks the mesh adapter's address patching)
            b = mk(D + 2 * TILE)
            _SIDE_INLINE.add(id(b))
            bufs = _SIDE_POOL[key] = (b, mk(2 * TILE))
        else:
            bufs = _SIDE_POOL[key] = (mk(D), mk(2 * TILE))
    return {"side_q": side_q, "side_out": bufs[0], "side_stats": bufs[1]}


def side_merge(side_out: ttnn.Tensor, side_stats: ttnn.Tensor, ccl_manager, sp_axis: int, scale: float) -> ttnn.Tensor:
    """a63: merge the per-device side partials (each device's text-query attention over its own shard's keys) into
    the text queries' attention, [1, H, Ts, D] bf16 on every device: O = sum_s w_s O_s / sum_s w_s with
    w_s = l_s exp(scale (m_s - max_s m_s)) (m: column 0 of side_stats, l: column 32), in fp32."""
    H, ts, D = side_out.shape[1], side_out.shape[2], side_out.shape[3]
    if id(side_out) in _SIDE_INLINE:  # a66 "fuse": the stats inline after the output columns, one gather, one merge op
        from . import a36_kernels as a36k
        from . import rf_kernels as rk

        D -= 2 * TILE
        g = _side_gather(ccl_manager, side_out, 1, sp_axis)  # [1, sp * H, Ts, D + 64]

        def ref():
            sph, w = g.shape[1], g.shape[3]
            go = ttnn.slice(g, [0, 0, 0, 0], [1, sph, ts, D])
            gs = ttnn.slice(g, [0, 0, 0, D], [1, sph, ts, w])
            return _merge_gathered(go, gs, H, ts, D, scale)

        got = None
        if SIDE_CFG.get("fuse_kernel", True):
            got = a36k.checked("rf_side_merge", (H, ts, D), lambda: rk.side_merge(g, H, scale), ref, close=True)
            if got is None or not a36k.CHECKED.get(("rf_side_merge", (H, ts, D)), True):
                SIDE_CFG["fuse_kernel"] = False
        if got is None:
            got = ref()
        ttnn.deallocate(g)
        return got
    go = _side_gather(ccl_manager, side_out, 1, sp_axis)  # [1, sp * H, Ts, D]
    gs = _side_gather(ccl_manager, side_stats, 1, sp_axis)  # [1, sp * H, Ts, 64]
    return _merge_gathered(go, gs, H, ts, D, scale)


def _merge_gathered(go: ttnn.Tensor, gs: ttnn.Tensor, H: int, ts: int, D: int, scale: float) -> ttnn.Tensor:
    sp = go.shape[1] // H
    go = ttnn.reshape(go, [sp, H, ts, D])
    gs = ttnn.typecast(ttnn.reshape(gs, [sp, H, ts, 2 * TILE]), ttnn.float32)
    m = ttnn.slice(gs, [0, 0, 0, 0], [sp, H, ts, 1])
    l = ttnn.slice(gs, [0, 0, 0, TILE], [sp, H, ts, TILE + 1])
    ttnn.deallocate(gs)
    # a partial with no kept key (l = 0) takes no part in the max
    m = ttnn.where(ttnn.gtz(l), m, -1.0e30)
    mx = ttnn.max(m, dim=0, keepdim=True)  # [1, H, Ts, 1]
    w = ttnn.multiply(l, ttnn.exp(ttnn.multiply(ttnn.subtract(m, mx), scale)))  # [sp, H, Ts, 1]
    num = ttnn.sum(ttnn.multiply(ttnn.typecast(go, ttnn.float32), w), dim=0, keepdim=True)  # [1, H, Ts, D]
    den = ttnn.sum(w, dim=0, keepdim=True)
    for t in (go, m, l, mx, w):
        ttnn.deallocate(t)
    res = ttnn.typecast(ttnn.multiply(num, ttnn.reciprocal(den)), ttnn.bfloat16)
    ttnn.deallocate(num)
    ttnn.deallocate(den)
    return res


def side_write(out_concat: ttnn.Tensor, merged: ttnn.Tensor, side: dict, layout, rows: bool = False) -> None:
    """a63: write the merged text rows (merged [1, H, Ts, D] bf16, this device's heads) into the heads-concatenated
    attention output out_concat at the text blocks, on the text shard's devices only, in place (paged_fill_cache into
    the [rows / B, 1, B, width] view of out_concat; page table = local block offsets).
    TP layout (rows=False): out_concat [1, 1, rows of the shard, H * D] on every device of the shard.
    Row-split layout (rows=True): out_concat [1, 1, shard rows / tp, tp * H * D] after the all-to-all: text block j
    (local block b_j) is on TP rank b_j // (bps / tp) at block b_j % (bps / tp); the merged heads are gathered over
    TP first."""
    B = side["block"]
    r, w = out_concat.shape[2], out_concat.shape[3]
    dev = out_concat.device()
    shape = tuple(dev.shape)
    sp_axis, tp_axis = layout.sp_axis, 1 - layout.sp_axis
    if rows:
        g = _side_gather(layout.ccl_manager, merged, 1, tp_axis)  # [1, tp * H, Ts, D]
        m2 = ttnn.experimental.nlp_concat_heads(g)  # [1, 1, Ts, tp * H * D]
        ttnn.deallocate(g)
    else:
        m2 = ttnn.experimental.nlp_concat_heads(merged)  # [1, 1, Ts, H * D]
    assert m2.shape[3] == w, (m2.shape, out_concat.shape)
    cache = ttnn.view(out_concat, ttnn.Shape([r // B, 1, B, w]))
    tp = shape[tp_axis] if rows else 1
    part = r // B  # blocks per device part of the shard
    key = ("pt", rows, part)
    if key not in side:
        tables = []
        groups: dict = {}
        for j, b in enumerate(side["local"]):
            t, off = divmod(b, part) if rows else (None, b)
            groups.setdefault(t, []).append((j, off))
        for t, items in groups.items():
            coords = set()
            for i in range(shape[0]):
                for c in range(shape[1]):
                    ij = (i, c)
                    if ij[sp_axis] == side["shard"] and (t is None or ij[tp_axis] == t):
                        coords.add(ttnn.MeshCoordinate(i, c))
            pt = _replicated(torch.tensor([[off for _, off in items]], dtype=torch.int32), dev, ttnn.int32,
                             layout=ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
            tables.append(([j for j, _ in items], pt, coords))
        side[key] = tables
    for js, pt, coords in side[key]:
        if js == list(range(js[0], js[0] + len(js))):
            src = m2 if len(js) * B == m2.shape[2] else ttnn.slice(m2, [0, 0, js[0] * B, 0], [1, 1, (js[-1] + 1) * B, w])
        else:
            parts = [ttnn.slice(m2, [0, 0, j * B, 0], [1, 1, (j + 1) * B, w]) for j in js]
            src = ttnn.concat(parts, dim=2)
        ttnn.experimental.paged_fill_cache(cache, src, pt, batch_idx=0, mesh_coords=coords)
        if src is not m2:
            ttnn.deallocate(src)
    ttnn.deallocate(m2)