# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash decode-time lightning indexer of ONE index-source layer (4x8 Blackhole mesh, users on the mesh rows).

Reference (checkpoint ``model.py`` ``Indexer.forward``, one query token per user)::

    q   = fp4_sim(rope(wq_b(qr)))                        [32 heads, 128]   rope on the last 64 dims, per-32 fp4 (e2m1, e8m0 scale) simulation
    w   = weights_proj(x) * (128**-0.5 * 32**-0.5)        [32]
    s_t = sum_h relu(q_h . k_t) * w_h                     t over the N = (pos + 1) // ratio compressed entries (keys k_t: RoPE'd, fp4-simulated)
    out = the 512 best t (sorted by position)             [-1 where fewer than 512 entries exist]

Device mapping (``backend="fused"``):
    w   = linear(x, weights_proj / 64)                              [1,1,U,32]
    q   = linear(qr, wq_b)  -> heads -> RoPE (x*C + (x@P)*S)        [U,32,1,128]  (heads = Hi, one query row)
    s   = ttnn.experimental.indexer_score_dsa(q, K, w)              [U,1,1,T] bf16 row-major, K = key cache [U,1,T,128] (bf16 / bfp8_b tiles)
    ids = ttnn.experimental.topk_large_indices(s, k=512, valid_length_tensor=N)   [U,1,1,512] uint32, sorted by descending score

``valid_length_tensor`` is read on the device, so one captured trace serves every step while the cache fills; the score op always covers the
allocated length ``T`` (scalar runtime args are frozen in a trace), so capture one trace per ``T`` bucket of the context range.

Shared position: all users of a call share the valid length (the single ``valid_length_tensor``); users at different lengths need a per-user
additive mask on the scores first (``mask`` argument of ``select``).
"""

import os

import torch

import ttnn

HEADS = 32
DIM = 128
ROPE = 64
TOPK = 512


def _pair_swap_matrix(n: int = DIM, rope: int = ROPE) -> torch.Tensor:
    """P with (x @ P)[2i] = -x[2i+1], (x @ P)[2i+1] = x[2i] on the last ``rope`` dims, 0 elsewhere (adjacent-pair rotation)."""
    P = torch.zeros(n, n)
    for i in range((n - rope) // 2, n // 2):
        P[2 * i + 1, 2 * i] = -1.0
        P[2 * i, 2 * i + 1] = 1.0
    return P


def rope_rows(freqs_cis: torch.Tensor, positions: torch.Tensor):
    """complex freqs [S, 32], positions [B] -> C, S [B, 128]: full-width tables (C = 1, S = 0 outside the rotated dims)."""
    f = freqs_cis[positions]
    cos, sin = f.real.repeat_interleave(2, dim=-1), f.imag.repeat_interleave(2, dim=-1)
    B = positions.shape[0]
    C, S = torch.ones(B, DIM), torch.zeros(B, DIM)
    C[:, DIM - ROPE :], S[:, DIM - ROPE :] = cos, sin
    return C, S


BUCKETED_MATMUL_MAX_ENTRIES = (
    1 << 20
) + 64  # a 1,048,576-token build of the ratio-1 layers (one entry per position, the 20 last layers) + its 64 spare positions


def default_backend(n_entries: int) -> str:
    """Length-dependent backend: the batched matmul composite wins for short key caches (139 us at 2k, 205 us at 8k vs 466-509 us fused), the fused
    ``indexer_score_dsa`` above ~64k entries (measured: matmul 440-770 us vs fused 629-872 us per index layer at 2k-32k entries, equal at 64k; env DSV41_IDX_BACKEND forces one, DSV41_IDX_SWITCH sets the length).

    The fused backend scores the WHOLE key slab at every step, so a step costs by the built context, not by the positions (a 1M build decoded a 64k prompt at 64.8 ms/token against 47.0 ms on a 65k
    build: 524,288 entries scored per index layer instead of ~33k). The matmul backend follows the position buckets (``pos_buckets``, ``DSV41DecodeIndexer.set_pos_bucket``), so up to
    ``BUCKETED_MATMUL_MAX_ENTRIES`` it is chosen whatever the switch says (DSV41_IDX_BUCKETED=0 restores the old switch-only rule).
    """
    import os

    forced = os.environ.get("DSV41_IDX_BACKEND")
    if forced:
        return forced
    if n_entries <= int(os.environ.get("DSV41_IDX_SWITCH", "65536")):
        return "matmul"
    if os.environ.get("DSV41_IDX_BUCKETED", "1") == "1" and n_entries <= BUCKETED_MATMUL_MAX_ENTRIES:
        return "matmul"
    return "fused"


POS_BUCKETS_BASE = (512, 2048, 8192, 32768)


def pos_buckets(max_pos, factor=2):
    """Position buckets of the decode / verify traces (ascending, all below ``max_pos``; the full-slab traces are always captured too). DSV41_POS_BUCKETS='512,2048,8192,32768,65536,...' sets the list
    (a bucket <= topk * ratio, e.g. 512, runs dense, without the indexer; '0' = none). Default: ``POS_BUCKETS_BASE`` and every ``factor``-th power above it below ``max_pos``, so the scored key length of a
    step stays within ``factor`` x of the positions up to the built context and a long build costs like a short one. Every bucket is a set of captured traces (the speculative runner's three traces per
    bucket do not fit the 650 MB production trace region at factor 2 on a 1M build: it uses factor 4).
    """
    raw = os.environ.get("DSV41_POS_BUCKETS")
    if raw is None:
        vals, b = list(POS_BUCKETS_BASE), POS_BUCKETS_BASE[-1] * int(factor)
        while b + 64 < int(max_pos):  # (a bucket within 64 of the built context is the full slab)
            vals.append(b)
            b *= int(factor)
        return sorted(v for v in vals if 0 < v < int(max_pos))
    if raw.strip() in ("", "0"):
        return []
    return sorted({int(x) for x in raw.split(",") if x.strip() and 0 < int(x) < int(max_pos)})


def ids_sort(ids, max_id=None):
    """ids uint32 ROW_MAJOR [R,1,1,k] -> the same ids ascending per row (sentinels 0xFFFFFFFF last): ONE JIT program, one core per row, 3-pass radix sort (tt/mhc_kernels/ids_sort.cpp);
    DSV41_OL_IDS_BM=1 with ``max_id`` (every real id < max_id): the bitmap sort of tt/ol_kernels/ids_sort_bm.cpp (distinct ids; 75 -> ~10 us at k = 512).
    """
    import struct  # noqa: F401

    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash, _kernel

    bm_nw = 0
    # DSV41_L4_IDSF=1: the bitmap sort touching only the words of the ids (define IDS_FAST), on merged core ranges; its
    # cost no longer grows with max_id, so it also covers the largest buckets (up to 2**20 entries, 132 KiB of L1)
    ids_fast = os.environ.get("DSV41_L4_IDSF", "0") == "1"
    if (
        max_id is not None
        and os.environ.get("DSV41_OL_IDS_BM", "0") == "1"
        and int(max_id) <= (1 << (20 if ids_fast else 18))
    ):
        bm_nw = (int(max_id) + 31) // 32
    ids_fast = ids_fast and bool(bm_nw)

    shape = [int(v) for v in ids.shape]
    k = shape[-1]
    R = 1  # pages: one row of k ids per page (the ids are [R,1,1,k] or [1,1,R,k])
    for v in shape[:-1]:
        R *= v
    assert ids.dtype == ttnn.uint32 and ids.layout == ttnn.ROW_MAJOR_LAYOUT and k % 2 == 0
    mesh = ids.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape),
        ttnn.uint32,
        ttnn.ROW_MAJOR_LAYOUT,
        mesh,
        ttnn.L1_MEMORY_CONFIG if (bm_nw and os.environ.get("DSV41_OL_IDS_L1", "0") == "1") else ttnn.DRAM_MEMORY_CONFIG,
    )
    grid = mesh.compute_with_storage_grid_size()
    cores = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)][: min(R, grid.x * grid.y)]
    nc = len(cores)
    if ids_fast:
        from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

        core_set = _merged_set(cores)
    else:
        core_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy in cores]
        )
    rt = ttnn.RuntimeArgs()
    for t, (cx, cy) in enumerate(cores):
        rt[cx][cy] = [t, nc, len(range(t, R, nc))]
    u32 = ttnn.uint32
    if bm_nw:
        sw = (bm_nw + 31) // 32
        cbs = [
            _cb(core_set, 0, 1, k * 4, u32),
            _cb(core_set, 1, 1, k * 4, u32),
            _cb(core_set, 2, 1, (bm_nw + sw) * 4, u32),
        ]
        ct = [0, 1, 2, k, bm_nw] + _acc(ids) + _acc(out)
        kern = ttnn.KernelDescriptor(
            kernel_source=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ol_kernels", "ids_sort_bm.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct,
            runtime_args=ttnn.RuntimeArgs(),  # no per-core runtime arguments (ol_core_idx)
            common_runtime_args=[ids.buffer_address(), out.buffer_address(), int(grid.x)],
            config=ttnn.ReaderConfigDescriptor(),
            defines=([("OL_ZONES", "1")] if os.environ.get("DSV41_OL_ZONES", "0") == "1" else [])
            + ([("IDS_FAST", "1")] if ids_fast else []),
        )
        prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
        prog.custom_program_hash = _hash(
            0x1D6,
            os.environ.get("DSV41_OL_ZONES", "0"),
            R,
            k,
            bm_nw,
            tuple(_acc(ids)),
            tuple(_acc(out)),
            *(("idsf",) if ids_fast else ()),
        )
        ttnn.generic_op([ids, out], prog)
        return out
    cbs = [_cb(core_set, 0, 1, k * 4, u32), _cb(core_set, 1, 1, k * 4, u32), _cb(core_set, 2, 1, 256 * 4, u32)]
    ct = [0, 1, 2, k] + _acc(ids) + _acc(out)
    kern = _kernel(
        "ids_sort.cpp",
        core_set,
        ct,
        rt,
        None,
        ttnn.ReaderConfigDescriptor(),
        common=[ids.buffer_address(), out.buffer_address()],
    )
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0x1D5, R, k, tuple(_acc(ids)), tuple(_acc(out)))
    ttnn.generic_op([ids, out], prog)
    return out


def canonical_ids(ids, max_id=None):
    """Selected entry ids [R,1,1,topk] uint32 row-major -> the same ids in ASCENDING order (sentinels last).

    ``topk_large_indices`` returns the set of the top-k entries in score order, and entries with EQUAL (bf16) scores come out in an order that depends on how the scanned width is cut into
    chunks and merge segments (a valid length of more than 32 chunks = 32768 entries takes a different merge tree than a shorter one): the plain step (valid length = its own batch maximum)
    and a verify block (valid length = the block's maximum, up to k entries more) then hand ``sparse_sdpa`` the same keys in a different order, whose fp32 accumulation differs in the last
    bits (seen at the 64k boundary: position 65536 = 32768 entries; same id SET, order differs). ``paged_kv_step`` consumes the ids in order and skips any id >= N, so sorting them makes the
    key list a function of the set only. DSV41_IDX_SORT=0 restores the unsorted ids, =ttnn sorts with ``ttnn.sort`` (~290 us instead of the JIT kernel).
    """
    mode = os.environ.get("DSV41_IDX_SORT", "1")
    if mode == "0":
        return ids
    if mode != "ttnn":
        return ids_sort(ids, max_id)
    shape = [int(v) for v in ids.shape]
    k = shape[-1]
    R = ids.volume() // k
    f = ttnn.minimum(ttnn.typecast(ids, ttnn.float32), 8388608.0)
    f = ttnn.to_layout(ttnn.reshape(f, (1, 1, R, k)), ttnn.TILE_LAYOUT)
    srt, _ = ttnn.sort(f, dim=-1, descending=False)
    u = ttnn.typecast(ttnn.to_layout(srt, ttnn.ROW_MAJOR_LAYOUT), ttnn.uint32)
    return ttnn.reshape(u, shape)


def mask_scores(scores, nvalid, ar):
    """Rank-masking of a ragged batch: scores [U,1,1,n] row-major, nvalid float32 [U,1,1,1] tile, ar [1,1,1,n] float32 (entries >= the user's valid count -> -1e30), -> bf16 row-major
    [1,1,U,n]. The users are laid out as ROWS of one tile tensor: a [U,1,1,n] tile tensor pads every user's single row to 32 (32 x the bytes: 768 MiB at 24 verify rows x 262144 entries,
    the 1M-context spec verify ran out of DRAM on it); [1,1,U,n] pads U to a tile once. Same values."""
    U, n = int(scores.shape[0]), int(scores.shape[-1])
    sc = ttnn.reshape(scores, [1, 1, U, n])
    nv = ttnn.reshape(ttnn.to_layout(nvalid, ttnn.ROW_MAJOR_LAYOUT), [1, 1, U, 1])
    if (
        os.environ.get("DSV41_MASK_LEAN", "1") == "1"
    ):  # default ON (bit-identical to the float32 path, 78 vs 140 us at 32,832 entries; DSV41_MASK_LEAN=0 restores the old chain)
        # same values with ~1/3 of the DRAM temporaries (no float32 copies; a bf16 select of bf16 scores is the typecast round trip of the float32 one): the eager decode step of a 1M build
        # needs ~17 MiB/bank blocks for them (measured bit-identical to the float32 path, test in the commit message)
        keep = ttnn.lt(ar, ttnn.to_layout(nv, ttnn.TILE_LAYOUT), dtype=ttnn.bfloat16)
        sct = ttnn.to_layout(sc, ttnn.TILE_LAYOUT)
        masked = ttnn.where(keep, sct, -1e30)
        ttnn.deallocate(keep)
        if sct is not sc:
            ttnn.deallocate(sct)
        out = ttnn.to_layout(masked, ttnn.ROW_MAJOR_LAYOUT)
        if out is not masked:
            ttnn.deallocate(masked)
        return out
    keep = ttnn.lt(ar, ttnn.to_layout(nv, ttnn.TILE_LAYOUT))  # [1,1,U,n]
    masked = ttnn.where(keep, ttnn.typecast(ttnn.to_layout(sc, ttnn.TILE_LAYOUT), ttnn.float32), -1e30)
    return ttnn.to_layout(ttnn.typecast(masked, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)


_ARANGES = {}  # id(mesh device) -> {n: [1,1,1,n] float32 tile 0..n-1}
_CS_CONSTS = {}  # id(mesh device) -> {n_local: column-shard constants (see ``_cs_consts``)}


def colshard_wanted(n_entries, cols, backend="matmul"):
    """Column-shard the decode key slab (tt/indexer_colshard.py: entry interleave over the mesh columns, local top-k, all_gather of the candidates, global top-k)? ``DSV41_IDX_KEY_SHARD``
    (default OFF): ``1`` = for slabs of at least ``DSV41_IDX_CS_MIN_ENTRIES`` entries (default 65536, i.e. a context of 131072 at ratio 2), ``all`` = every slab, ``0`` / unset = never. The slab then holds
    1/cols of the entries per chip, scored with the matmul backend; position buckets up to ``DSV41_IDX_CS_HEAD`` positions use a small replicated head slab.
    """
    v = os.environ.get("DSV41_IDX_KEY_SHARD", "0").strip().lower()
    if v in ("", "0", "off", "false"):
        return False
    if backend != "matmul" and v != "all":
        return False
    if v == "all":
        return True
    return int(n_entries) >= int(os.environ.get("DSV41_IDX_CS_MIN_ENTRIES", "65536"))


def _cs_vl_full(md, n_alloc, n):
    """uint32 [1,1,1,1] per device = n (every local slot of a scored length ``n`` is ranked; the entries beyond the valid ones are masked on their global ids). Created by ``set_pos_bucket``, before any trace."""
    d = _cs_consts(md, n_alloc).setdefault("vl", {})
    if n not in d:
        rows, cols = tuple(md.shape)
        d[n] = ttnn.from_torch(
            torch.full((cols, 1, 1, 1), n, dtype=torch.int32),
            device=md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(None, 0), mesh_shape=(rows, cols)),
        )
    return d[n]


def _cs_consts(md, n_local):
    """Per-device constants of the column-sharded selection, shared by every indexer of the device: global id of every local slot (cols * slot + column), the column id, the full valid length."""
    d = _CS_CONSTS.setdefault(id(md), {})
    if n_local not in d:
        rows, cols = tuple(md.shape)
        c = torch.arange(cols, dtype=torch.float32)
        j = torch.arange(n_local, dtype=torch.float32)
        csh = ttnn.ShardTensor2dMesh(md, dims=(None, 0), mesh_shape=(rows, cols))
        up = lambda t, dt, lay: ttnn.from_torch(
            t.contiguous(), device=md, dtype=dt, layout=lay, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=csh
        )
        d[n_local] = dict(
            gid=up((j[None, :] * cols + c[:, None]).reshape(cols, 1, 1, n_local), ttnn.float32, ttnn.TILE_LAYOUT),
            col_id=up(c.reshape(cols, 1, 1, 1), ttnn.float32, ttnn.TILE_LAYOUT),
            # the column index as a 64-byte row-major page per device (tt/idx_cs_kernels/cs_cand.cpp)
            col_u32=up(
                c.to(torch.int32).reshape(cols, 1, 1, 1).repeat(1, 1, 1, 16), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
            ),
        )
    return d[n_local]


_FP4_FUSED = (
    os.environ.get("DSV41_IDX_FP4", "fused") == "fused"
)  # fused fp4 simulation of the indexer q / key (bit-identical); DSV41_IDX_FP4=chain: the ttnn op chain

SELECT_CONCAT_BYTES = (
    1 << 20
)  # score rows of the users concatenated into one tensor must stay below this (the circular buffer of the concat holds a few of them in L1)


class DSV41DecodeIndexer:
    cs = False  # column-sharded key slab (see ``__init__``)
    head_mode = False  # (column-sharded slab) the traces being captured score the replicated head slab ``k_head`` (small position buckets) instead of the sharded slab
    k_head = None

    def __init__(
        self,
        mesh_device,
        w: dict,
        freqs_cis,
        users_per_row=4,
        n_alloc=2080,
        ratio=2,
        topk=TOPK,
        key_dtype=ttnn.bfloat16,
        q_dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        backend="fused",
        k_chunk=128,
        head_group=0,
        fp4_q=False,
        colshard=False,
        mesh_config=None,
        ccl=None,
    ):
        """``w``: ``wq_b`` [4096, 1280] and ``weights_proj`` [32, 5120] (dequantised bf16 [out, in]); ``freqs_cis``: complex RoPE table of the layer.
        ``n_alloc``: allocated key length per user (multiple of 32, >= max entries + 32: row 0 of the query tile may only see keys <= n_alloc - 32).
        ``colshard``: the key slab is sharded over the mesh columns by an entry interleave (entry e on column e % cols, slot e // cols; ``n_alloc`` is then rounded up to a multiple of 32 * cols and
        ``self.n_alloc`` is the LOCAL length, ``self.n_global`` the full one); needs the matmul backend and ``mesh_config`` / ``ccl`` (the candidate all_gather). Layout and selection: tt/indexer_colshard.py.
        """
        assert n_alloc % 32 == 0 and topk % 16 == 0
        self.md, self.T, self.ratio, self.topk = mesh_device, users_per_row, ratio, topk
        self.rows, self.cols = tuple(mesh_device.shape)
        self.B = self.rows * self.T
        self.cs = bool(colshard)
        self.n_global = n_alloc
        if self.cs:
            assert backend == "matmul", "the column-sharded key slab is scored with the matmul backend"
            assert mesh_config is not None and ccl is not None
            n_alloc = -(-n_alloc // (32 * self.cols)) * (32 * self.cols)
            self.n_global = n_alloc
            n_alloc //= self.cols
        self.mc, self.ccl = mesh_config, ccl
        self.head_pos = int(
            os.environ.get("DSV41_IDX_CS_HEAD", "32768")
        )  # position buckets up to this score the replicated head slab (the sharded select has a fixed ~0.5 ms cost per layer)
        self.n_head = min(self.n_global, -(-(self.head_pos // ratio + 32) // 32) * 32) if self.cs else 0
        self.n_alloc, self.key_dtype, self.q_dtype, self.backend, self.fp4_q = (
            n_alloc,
            key_dtype,
            q_dtype,
            backend,
            fp4_q,
        )
        self.freqs_cis = freqs_cis
        md = mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        up = lambda t, dtype=ttnn.bfloat16: ttnn.from_torch(
            t.contiguous(),
            device=md,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self._up = up
        scale = DIM**-0.5 * HEADS**-0.5
        self.wq_b = up(w["wq_b"].T.reshape(1, 1, -1, HEADS * DIM).float(), weight_dtype)
        self.wproj = up((w["weights_proj"].T.float() * scale).reshape(1, 1, -1, HEADS))
        self.P = up(_pair_swap_matrix().reshape(1, 1, DIM, DIM))
        self.ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.cfg = ttnn.IndexerScoreProgramConfig(
            q_chunk_size=32, k_chunk_size=min(k_chunk, n_alloc), head_group_size=head_group
        )
        self.k_cache = None
        self.dense = False  # positions so small that every valid entry is selected: the attention reads all entries and the indexer only keeps appending keys (``set_pos_bucket``)
        self.nb = None  # scored key length of the traces being captured (position bucket, see ``set_pos_bucket``); None = the whole slab

    def set_pos_bucket(self, pos_bucket):
        """Score / rank only the first ``nb`` entries of the key slab (matmul backend): ``nb`` covers every entry that a position < ``pos_bucket`` can hold (+ the 32 of the block / group in
        progress). A trace captured with a bucket is replayed only while every user's position (+ the verify block) stays below it, so the per-step cost follows the positions, not the
        allocated maximum (the score matmuls, the validity mask and the top-k all scale with ``nb``). ``None`` / a bucket >= the slab: the whole slab.
        Column-sharded slab: buckets up to ``head_pos`` positions score the replicated head slab (``head_mode``, exactly the replicated code path), the larger ones and the whole slab the sharded slab.
        """
        # dense: every position of the bucket has <= topk valid entries (pos + 1 <= topk * ratio), so the top-k keeps ALL of them: the attention op builds the same indices itself (no ids, the path of a
        # context <= 512 build) and the indexer's project / score / select are skipped. The keys keep being appended (later buckets rank them).
        self.dense = pos_bucket is not None and int(pos_bucket) <= self.topk * self.ratio
        self.head_mode = False
        if pos_bucket is None or self.backend != "matmul":
            self.nb = None
            self.dense = False
            self._arange_for(self.n_alloc)
            if self.cs:
                _cs_vl_full(self.md, self.n_alloc, self.n_alloc)
            return self.n_alloc
        if self.dense:
            self.nb = None
            return self.n_alloc
        nb = -(-(int(pos_bucket) // self.ratio + 32) // 32) * 32
        if self.cs:
            if int(pos_bucket) <= self.head_pos:
                self.head_mode = True
                self.nb = nb
                self._arange_for(nb)
                return nb
            nb = (
                -(-nb // (32 * self.cols)) * 32
            )  # the first nb entries are the first nb / cols local slots of every column (entry interleave)
        nb = max(nb, -(-(self.topk + 32) // 32) * 32)
        self.nb = None if nb >= self.n_alloc else nb
        self._arange_for(self.n_score)
        if self.cs:
            _cs_vl_full(self.md, self.n_alloc, self.n_score)
        return self.n_score

    def _scoring_slab(self, U):
        """the key slab the score of the current traces reads, users u < U: the sharded slab, or the replicated head slab (``head_mode``); a decode bucket (U < the slab's users) reads the prefix view
        that the owner's key append sliced once per step."""
        slab = self.k_head if self.head_mode else self.k_cache
        Us = getattr(self, "U_slab", None)
        if Us is not None and Us != U:
            own = getattr(self, "_slab_owner", None) or self
            kc = own.__dict__.get("_kh_view" if self.head_mode else "_kc_view")
            if kc is None:
                kc = ttnn.slice(slab, [0, 0, 0, 0], [U, 1, slab.shape[2], slab.shape[3]])
            return kc
        return slab

    def _slab_view(self):
        """(owner, bucket) the users u < T of the slab being scored, sliced ONCE per step after the key append and shared by every index layer scoring against this slab."""
        slab, attr = (self.k_head, "_kh_view") if self.head_mode else (self.k_cache, "_kc_view")
        setattr(self, attr, ttnn.slice(slab, [0, 0, 0, 0], [self.T, 1, slab.shape[2], slab.shape[3]]))

    @property
    def n_score(self):
        return self.nb or self.n_alloc

    def _arange_for(self, n):
        """[1,1,1,n] float32 tile 0..n-1 (the per-user validity mask of ``select``), one per scored length and device; created before any trace exists (``set_pos_bucket`` of every bucket runs in the compile pass)."""
        ar = _ARANGES.setdefault(
            id(self.md), {}
        )  # shared by every indexer layer of the device: the tile layout pads the single row to 32 (128 MiB at 1M entries), 8 layers x 8 lengths held ~0.8 GiB per chip
        if n not in ar:
            ar[n] = ttnn.from_torch(
                torch.arange(n, dtype=torch.float32).reshape(1, 1, 1, -1),
                device=self.md,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
            )
        return ar[n]

    # ---- state ---------------------------------------------------------------------------------------------------------------
    def load_keys(self, index_k: torch.Tensor):
        """index_k [B, N, 128] (RoPE'd, fp4-simulated keys of every user, row-major user order) -> device cache [U, 1, n_alloc, 128] per mesh row."""
        B, N, _ = index_k.shape
        if (
            self.cs
        ):  # entry e -> column e % cols, local slot e // cols: [B, cols, n_local, 128] sharded over (mesh rows, columns)
            assert B == self.B and N + 32 <= self.n_global
            cols, nl = self.cols, self.n_alloc
            full = torch.zeros(B, nl * cols, DIM, dtype=torch.bfloat16)
            full[:, :N] = index_k.to(torch.bfloat16)
            self.k_cache = ttnn.from_torch(
                full.reshape(B, nl, cols, DIM).permute(0, 2, 1, 3).contiguous(),
                device=self.md,
                dtype=self.key_dtype,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=(0, 1), mesh_shape=(self.rows, cols)),
            )
            head = torch.zeros(B, 1, self.n_head, DIM)  # the replicated head slab (entries [0, n_head))
            m = min(N, self.n_head)
            head[:, 0, :m] = index_k[:, :m].float()
            self.k_head = ttnn.from_torch(
                head,
                device=self.md,
                dtype=self.key_dtype,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, cols)),
            )
            return
        assert B == self.B and N + 32 <= self.n_alloc
        full = torch.zeros(B, 1, self.n_alloc, DIM)
        full[:, 0, :N] = index_k.float()
        self.k_cache = ttnn.from_torch(
            full,
            device=self.md,
            dtype=self.key_dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
        )

    def write_keys(self, user, keys, entry0=0):
        """Write index keys of LOCAL user ``user`` (0..U-1 of every mesh row) into the key slab, in place (prefill / chunked prefill).
        ``keys``: TILE tensor [1,1,N,128] per device (global [rows,1,N,128] sharded over the mesh rows with dims=(0, None), i.e. mesh row r carries the keys of
        its own user ``user``), SAME dtype as the slab, N a multiple of 32; row n of ``keys`` becomes compressed entry ``entry0 + n`` (entry j = the key of
        compressed group j, RoPE'd at position j * ratio, fp4-simulated; layout notes in paged_api.md). ``entry0`` must be a multiple of 32.
        """
        assert (
            not self.cs
        ), "the column-sharded key slab is written by the model's key export (dsv41_model._export_user_keys_cs)"
        N = int(keys.shape[-2])
        assert N % 32 == 0 and entry0 % 32 == 0 and entry0 + N <= self.n_alloc
        if entry0 == 0:
            ttnn.fill_cache(self.k_cache, keys, user)
        else:
            ttnn.experimental.slice_write(
                keys, self.k_cache, [user, 0, entry0, 0], [user + 1, 1, entry0 + N, DIM], [1, 1, 1, 1]
            )

    def step_inputs(self, positions: torch.Tensor, st=None):
        """positions [B] (decode position of every user, row-major). The valid length is shared: all users must have the same position."""
        p = int(positions[0])
        assert bool((positions == p).all()), "one valid_length_tensor per call: all users share the position"
        C, S = rope_rows(self.freqs_cis, positions)
        rs = ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols))
        host = lambda t, dtype, layout: ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, mesh_mapper=rs)
        vals = {
            "C": host(C.reshape(self.B, 1, 1, DIM).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            "S": host(S.reshape(self.B, 1, 1, DIM).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        }
        st = {} if st is None else st
        for k, v in vals.items():
            if k in st:
                ttnn.copy_host_to_device_tensor(v, st[k])
            else:
                st[k] = ttnn.to_device(v, self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        n_valid = max(
            (p + 1) // self.ratio, self.topk
        )  # topk_large_indices needs valid_length >= k (entries < topk: see docs)
        vl = ttnn.from_torch(
            torch.full((1, 1, 1, 1), n_valid, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
        )
        if "valid" in st:
            ttnn.copy_host_to_device_tensor(vl, st["valid"])
        else:
            st["valid"] = ttnn.to_device(vl, self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return st

    # ---- stages --------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _fp4_fused_q(q):
        """fp4 simulation of a bf16 tile tensor q [R,1,32,128] with ONE fused generic_op (tt/pf_fp4.py, bit-identical to the 27-op chain of ``_fp4_blocks``: 75-80 us -> 12.7 us).
        DSV41_IDX_FP4=chain restores the op chain."""
        from models.demos.blackhole.deepseek_v41_flash.tt import pf_fp4

        return pf_fp4.fp4_fused(q, out_l1=os.environ.get("DSV41_OL_QL1", "0") == "1")

    @staticmethod
    def _fp4_fused_rows(k):
        """fp4 simulation of a bf16 tile tensor k [1,1,R,128] (R key rows, R < 32 is tile padded): pad to whole tiles, fused op, slice back."""
        from models.demos.blackhole.deepseek_v41_flash.tt import pf_fp4

        R = int(k.shape[-2])
        Rp = -(-R // 32) * 32
        if Rp != R:
            k = ttnn.pad(k, [(0, 0), (0, 0), (0, Rp - R), (0, 0)], 0.0)
        out = pf_fp4.fp4_fused(k)
        return out if Rp == R else ttnn.slice(out, [0, 0, 0, 0], [1, 1, R, int(k.shape[-1])])

    @staticmethod
    def _fp4_blocks(x):
        """fp4 (e2m1, per-32 e8m0 scale) quantise-dequantise of float32 ``x`` [..., 32] (each last-dim row is one block), exactly like the reference
        ``fp4_act_quant``: scale = 2**ceil(log2(amax / 6)), value = round-to-grid(x / scale) * scale. The e2m1 grid {0,.5,1,1.5,2,3,4,6} is a
        round-half-even rounding of |y| / step with step 0.5 (|y| < 2), 1 (< 4), 2 (>= 4)."""
        amax = ttnn.max(ttnn.abs(x), dim=-1, keepdim=True)
        scale = ttnn.exp2(ttnn.ceil(ttnn.log2(ttnn.multiply(ttnn.clamp(amax, min=6 * 2.0**-126), 1.0 / 6.0))))
        y = ttnn.clamp(ttnn.divide(x, scale), min=-6.0, max=6.0)
        mag = ttnn.abs(y)
        step = ttnn.add(ttnn.multiply(ttnn.ge(mag, 2.0), 0.5), ttnn.add(ttnn.multiply(ttnn.ge(mag, 4.0), 1.0), 0.5))
        r = ttnn.floor(ttnn.add(ttnn.divide(mag, step), 0.5))
        return ttnn.multiply(ttnn.multiply(ttnn.multiply(r, step), ttnn.sign(y)), scale)

    def _fp4_sim(self, q):
        """fp4 simulation of q [U,1,32,128] (see ``_fp4_blocks``)."""
        U = self.T
        if _FP4_FUSED and q.dtype == ttnn.bfloat16 and q.layout == ttnn.TILE_LAYOUT:
            return self._fp4_fused_q(q)
        x = ttnn.reshape(ttnn.typecast(q, ttnn.float32), (U, 1, HEADS * 4, 32))  # row = head * 4 + block
        return ttnn.typecast(ttnn.reshape(self._fp4_blocks(x), (U, 1, HEADS, DIM)), ttnn.bfloat16)

    # ---- key append (owner layers: kv sources) -----------------------------------------------------------------------------------
    def set_key_weights(self, wk, k_norm, eps=1e-20):
        """wk [128, 512] (indexer.wk.weight), k_norm [128]: index key = k_norm(wk(latent_pre_rope)), RoPE'd on the last 64 dims, fp4-simulated."""
        self.wk = self._up(wk.T.reshape(1, 1, -1, DIM).float())
        self.k_norm_w = self._up(k_norm.reshape(1, 1, 1, DIM).float())
        self.k_eps = eps
        T = self.T
        self._kcfg = ttnn.create_sharded_memory_config(
            shape=(32, DIM),
            core_grid=ttnn.num_cores_to_corerangeset(T, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    def append_key(self, lat_pre, st):
        """lat_pre [1,1,T,512] bf16 tile (this step's pooled latent BEFORE RoPE/quantisation) -> the key of entry ``st["ent"]`` ([T] int32 = pos // ratio)
        is written into the key slab in place. The entry of an incomplete group is hidden by the valid length until the group completes.
        """
        T = self.T
        k = ttnn.linear(lat_pre, self.wk, compute_kernel_config=self.ckc)  # [1,1,T,128]
        k = ttnn.rms_norm(ttnn.typecast(k, ttnn.bfloat16), weight=self.k_norm_w, epsilon=self.k_eps)
        k = ttnn.addcmul(
            ttnn.multiply(k, st["iCg"]), ttnn.matmul(k, self.P, compute_kernel_config=self.ckc), st["iSg"]
        )  # RoPE of position pos + 1 - ratio
        if _FP4_FUSED and k.dtype == ttnn.bfloat16:
            k = self._fp4_fused_rows(k)
        else:
            k = ttnn.typecast(
                self._fp4_blocks(ttnn.reshape(ttnn.typecast(k, ttnn.float32), (1, 1, T * 4, 32))), ttnn.bfloat16
            )
        k = ttnn.reshape(k, (1, 1, T, DIM))
        if (
            self.cs
        ):  # derived update indices, computed once per step and ratio (``st`` is the step state of the ratio): shared by every owner layer of the ratio
            if "_ent_cs" not in st:
                st["_ent_cs"], st["_ent_head"] = self._cs_ent(st["ent"]), self._head_ent(st["ent"])
            ent, ent_h = st["_ent_cs"], st["_ent_head"]
        else:
            ent, ent_h = st["ent"], None
        Us = getattr(self, "U_slab", None)
        if Us is not None and Us != T:
            # decode bucket (tt/decode_buckets.py): the key slab keeps its [U,..] shape and the op takes one row per slab user: the users outside the bucket get a zero key at entry 0
            # (they hold no live state; their slab rows are rewritten by the prefill hand-off)
            k = ttnn.pad(k, [(0, 0), (0, 0), (0, Us - T), (0, 0)], 0.0)
            ent = ttnn.concat([ent, self._pad_idx], dim=0)
            if ent_h is not None:
                ent_h = ttnn.concat([ent_h, self._pad_idx], dim=0)
            T = Us
        k = ttnn.to_layout(
            ttnn.reshape(ttnn.to_layout(k, ttnn.ROW_MAJOR_LAYOUT), (1, T, 1, DIM)), ttnn.TILE_LAYOUT
        )  # one tile per user, key in row 0
        k = ttnn.to_memory_config(k, self._kcfg)
        ttnn.experimental.paged_update_cache(self.k_cache, k, update_idxs_tensor=ent, page_table=None)
        if ent_h is not None:  # the replicated head slab holds entries < n_head too
            ttnn.experimental.paged_update_cache(self.k_head, k, update_idxs_tensor=ent_h, page_table=None)
        if Us is not None and Us != self.T:
            # decode bucket: the users u < T of the slab, sliced ONCE per step here (after this layer's append) and shared by every index layer that scores against this slab
            # (``_slab_owner``): ~20 slices of a few MB per step otherwise
            self._slab_view()
        ttnn.deallocate(k)

    def project(self, x, qr, st):
        """x [1,1,U,5120], qr [1,1,U,1280] (bf16 tiles, replicated over the columns) -> (q [U,32,1,128], w [U,1,1,32])."""
        U = self.T
        w = ttnn.linear(x, self.wproj, compute_kernel_config=self.ckc, core_grid=ttnn.CoreGrid(y=2, x=8))  # [1,1,U,32]
        q = ttnn.linear(
            qr, self.wq_b, compute_kernel_config=self.ckc, core_grid=ttnn.CoreGrid(y=2, x=8)
        )  # [1,1,U,4096]
        q = ttnn.reshape(q, (U, 1, HEADS, DIM))  # heads on the tile rows
        q = ttnn.addcmul(
            ttnn.multiply(q, st["C"]), ttnn.matmul(q, self.P, compute_kernel_config=self.ckc), st["S"]
        )  # RoPE on the last 64 dims
        if self.fp4_q:
            q = self._fp4_sim(q)
        if self.backend == "fused":
            q = ttnn.permute(q, (0, 2, 1, 3))  # [U,32,1,128]: heads = Hi
            q = ttnn.pad(
                q, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0
            )  # the score op needs Sq % 32 == 0: row 0 is the query, 31 padding rows
            if self.q_dtype != ttnn.bfloat16:
                q = ttnn.typecast(q, self.q_dtype)
        w = ttnn.reshape(w, (U, 1, 1, HEADS))
        if self.backend == "fused":
            w = ttnn.pad(w, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0)
        return q, w

    def score(self, q, w):
        """fused: list (one per user) of scores [1,1,32,n_alloc] bf16 row-major (row 0 is the query; slots >= the valid length are garbage and never
        ranked). ``indexer_score_dsa`` takes ONE user per call (k batch must be 1), so user u is a call with ``cache_batch_idx=u`` on the
        [U,1,T,128] key cache. matmul backend: one batched result [U,1,1,T]."""
        if self.backend == "fused":
            out = []
            for u in range(self.T):
                qu = ttnn.slice(q, [u, 0, 0, 0], [u + 1, HEADS, 32, DIM])
                wu = ttnn.slice(w, [u, 0, 0, 0], [u + 1, 1, 32, HEADS])
                out.append(
                    ttnn.experimental.indexer_score_dsa(
                        qu,
                        self.k_cache,
                        wu,
                        chunk_start_idx=self.n_alloc - 32,
                        kv_len=self.n_alloc,
                        program_config=self.cfg,
                        cache_batch_idx=u,
                    )
                )
            return out
        kc = self._scoring_slab(
            self.T
        )  # (a decode bucket: the users u < T of the shared slab, sliced once per step by the owner's key append)
        if self.nb is not None:  # position bucket: the first nb entries of every user's slab
            kc = ttnn.slice(kc, [0, 0, 0, 0], [self.T, 1, self.nb, DIM])
        s = ttnn.matmul(q, kc, transpose_b=True, activation="relu", compute_kernel_config=self.ckc)  # [U,1,32,T]
        s = ttnn.matmul(w, s, compute_kernel_config=self.ckc)  # [U,1,1(32),T]
        return ttnn.to_layout(ttnn.slice(s, [0, 0, 0, 0], [self.T, 1, 1, self.n_score]), ttnn.ROW_MAJOR_LAYOUT)

    def select(self, scores, st):
        """top-``topk`` entry ids: uint32 [U,1,1,topk] (descending score, 0xFFFFFFFF where fewer valid entries), ONE ``topk_large_indices`` call
        for all users (rows are ranked in parallel, so the cost is that of one user): fused backend concatenates row 0 (the query row) of every
        user's score tile. ``st["valid"]``: valid length (device tensor, the batch maximum); ``st["nvalid"]`` (optional, float32 [U,1,1,1] tile): per-user valid entry counts -> per-user masking (ragged batches).
        """
        if self.cs and not self.head_mode:
            from models.demos.blackhole.deepseek_v41_flash.tt.indexer_colshard import _cs_fast

            ids = self._cs_select(scores, st)
            return ids if _cs_fast() else canonical_ids(ids)  # (the fast merge returns the ids ascending already)
        if self.backend == "fused":
            rows = [ttnn.slice(s, [0, 0, 0, 0], [1, 1, 1, self.n_alloc]) for s in scores]
            if len(rows) > 1 and len(rows) * self.n_alloc * 2 >= SELECT_CONCAT_BYTES:
                # long context, U > 1 users per mesh row: concatenating the users' score rows needs a circular buffer larger than the L1 of a core (2 MiB at 2 x 262144 slots,
                # 1 M context at B = 8): rank every user's row on its own and concatenate the (tiny) ids. Same ids, one topk call per user.
                ids = []
                for u, row in enumerate(rows):
                    if "nvalid" in st:
                        ar = self._arange_for(self.n_score)
                        keep = ttnn.lt(ar, ttnn.slice(st["nvalid"], [u, 0, 0, 0], [u + 1, 1, 1, 1]))
                        masked = ttnn.where(
                            keep, ttnn.typecast(ttnn.to_layout(row, ttnn.TILE_LAYOUT), ttnn.float32), -1e30
                        )
                        row = ttnn.to_layout(ttnn.typecast(masked, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
                    ids.append(ttnn.experimental.topk_large_indices(row, k=self.topk, valid_length_tensor=st["valid"]))
                return canonical_ids(ttnn.concat(ids, dim=0), max_id=self.n_score)
            scores = rows[0] if len(rows) == 1 else ttnn.concat(rows, dim=0)  # [U,1,1,T] row-major
        if (
            "nvalid" in st
        ):  # ragged batch: entries >= the user's own valid count must never be ranked (the shared valid length is the batch maximum)
            scores = mask_scores(scores, st["nvalid"], self._arange_for(self.n_score))
        ids = ttnn.experimental.topk_large_indices(scores, k=self.topk, valid_length_tensor=st["valid"])
        ids = ids if ids.shape[0] == scores.shape[0] else ttnn.reshape(ids, [scores.shape[0], 1, 1, self.topk])
        return canonical_ids(ids, max_id=int(scores.shape[-1]))

    # ---- column-sharded key slab -----------------------------------------------------------------------------------------------
    def _cs_ent(self, ent):
        """global entry index int32 [T] row-major (-1 = skip) -> local slot of THIS column's slab (e // cols on the owner column e % cols, -1 elsewhere), int32 [T] row-major, as the update
        indices of ``paged_update_cache`` (computed on the device in float32: exact below 2**24)."""
        T = int(ent.shape[0])
        cc = _cs_consts(self.md, self.n_alloc)["col_id"]
        e = ttnn.to_layout(ttnn.typecast(ttnn.reshape(ent, [1, 1, 1, T]), ttnn.float32), ttnn.TILE_LAYOUT)
        loc = ttnn.floor(ttnn.multiply(e, 1.0 / self.cols))
        own = ttnn.eq(ttnn.subtract(e, ttnn.multiply(loc, float(self.cols))), cc)
        v = ttnn.where(own, loc, -1.0)
        return ttnn.reshape(ttnn.to_layout(ttnn.typecast(v, ttnn.int32), ttnn.ROW_MAJOR_LAYOUT), [T])

    def _head_ent(self, ent):
        """global entry index int32 [T] row-major (-1 = skip) -> the same for the replicated head slab: entries >= n_head are skipped (-1)."""
        T = int(ent.shape[0])
        e = ttnn.to_layout(ttnn.typecast(ttnn.reshape(ent, [1, 1, 1, T]), ttnn.float32), ttnn.TILE_LAYOUT)
        v = ttnn.where(ttnn.lt(e, float(self.n_head)), e, -1.0)
        return ttnn.reshape(ttnn.to_layout(ttnn.typecast(v, ttnn.int32), ttnn.ROW_MAJOR_LAYOUT), [T])

    def _cs_vl(self, st):
        """uint32 [1,1,1,1] row-major per device: the valid local slots of this column for the batch maximum ``st["valid"]``, ceil((N - c) / cols) (>= topk); cached in ``st``."""
        vl = st.get("_vl_col")
        if vl is None:
            consts = _cs_consts(self.md, self.n_alloc)
            v = ttnn.to_layout(ttnn.typecast(st["valid"], ttnn.float32), ttnn.TILE_LAYOUT)
            vc = ttnn.floor(
                ttnn.multiply(ttnn.subtract(ttnn.add(v, float(self.cols - 1)), consts["col_id"]), 1.0 / self.cols)
            )
            vl = ttnn.to_layout(ttnn.typecast(ttnn.clamp(vc, min=float(self.topk)), ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
            st["_vl_col"] = vl
        return vl

    def _cs_select(self, scores, st):
        """top-``topk`` GLOBAL entry ids uint32 [R,1,1,topk] of the column-sharded slab: ``scores`` [R,1,1,n] (the local scores of this column, ``score``) -> local top-k, all_gather of the candidates
        over the mesh columns, global top-k (same set as the replicated ``select`` up to bf16 ties). ``st["nvalid"]`` (per-row valid entry counts) masks on the global ids, else ``st["valid"]``
        (the batch maximum) bounds the local top-k (valid entries of column c: ceil((N - c) / cols))."""
        from models.demos.blackhole.deepseek_v41_flash.tt.indexer_colshard import cs_select

        consts = _cs_consts(self.md, self.n_alloc)
        R, n = int(scores.shape[0]), int(scores.shape[-1])
        nv = vl = None
        if "nvalid" in st:
            nv = ttnn.to_layout(
                ttnn.reshape(ttnn.to_layout(st["nvalid"], ttnn.ROW_MAJOR_LAYOUT), [1, 1, R, 1]), ttnn.TILE_LAYOUT
            )
        else:
            vl = self._cs_vl(st)
        return cs_select(self, consts, scores, R, n, nv, vl)[0]

    def forward(self, x, qr, st, return_scores=False):
        q, w = self.project(x, qr, st)
        s = self.score(q, w)
        ids = self.select(s, st)
        return (ids, s) if return_scores else ids
