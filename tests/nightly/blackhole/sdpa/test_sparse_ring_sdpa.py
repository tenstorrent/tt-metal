# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Functional correctness of the block-sparse ring SDPA (`ttnn.transformer.sparse_ring_sdpa`) on Blackhole.

Masks, block counts and pooled K / V are built in torch. The output is checked against an fp64 block-sparse reference
with the same mask (kept blocks exact, other blocks one pooled entry, or none in kept-only mode), against the dense
ring op where a keep-all mask makes the two equal, and at production lengths against the dense op's own accuracy.
The runtime logical length (logical_n_tensor) is checked bit for bit against the per-length programs: one program, and
one trace, for every length of a padded shape.
"""

import math
import os
from dataclasses import dataclass, replace

import pytest
import torch
from loguru import logger

import ttnn
from tests.nightly.blackhole.sdpa.test_ring_joint_sdpa import (
    MESH_CONFIG,
    call_sdpa,
    close_ring_joint_sdpa_runtime,
    open_ring_joint_sdpa_runtime,
)

BLOCK = 64  # the op's compute block and q chunk; mask block sizes (block_size) are multiples of it
HEADS_PER_DEVICE = 14  # MiniMax-H3 at TP=4
D = 128
KEEP_ALL = 1.0
TRACE_REGION_SIZE = 50_000_000  # for test_balance_trace_masks
SLOW = pytest.mark.skipif(os.environ.get("CI") == "true", reason="production-size shapes - skip on CI")
# One captured sparse op (test_runtime_len_trace_replay) with ample headroom.
TRACE_REGION_SIZE = 8 * 1024 * 1024
# On CI (a shared job with a tight time budget) only these cases run, about 2 minutes on a Galaxy: one per feature
# (dense equivalence, one local head, a short last shard, ragged shards, partial blocks, LoFi block float, block
# counts, several passes, no block 0, frame masks, per-head masks, load balancing, a derived K chunk, fp32 DEST,
# argument checks). The rest run locally.
CI_SUBSET = {
    "test_keep_all_matches_dense[r1024k256]",
    "test_keep_all_matches_dense[r1024k256-one_head]",
    "test_random_density[r1024k128short-0.2]",
    "test_ragged_shards[r1184k256-0.2]",
    "test_kept_partial_blocks[r1184ln_off-kept_only]",
    "test_lofi[r1024k256-bf8-pooled]",
    "test_block_counts[r1024k256-vsa-kept_only]",
    "test_empty_q_blocks[pooled-2]",
    "test_without_block0[r1024k256-band-kept_only]",
    "test_frame_mask[256-window]",
    "test_heads_differ",
    "test_balance[r1024k256-prefix-kept_only]",
    "test_balance_masks_per_call",
    "test_dynamic_local_n_one_program[block_counts-one_pass-kept_only-r1184k256]",
    "test_block_size[r1184k256-block_counts-prefix-2]",
    "test_dynamic_local_n_block_size[block_counts-2]",
    "test_dynamic_local_n_one_slot_capacity[block_counts]",
    "test_derived_k_chunk_one_program[dynamic_capacity]",
    "test_fp32_dest[ragged]",
    "test_long_keys[fp32_dest]",
}


@pytest.fixture(autouse=True)
def _ci_subset(request):
    name = request.node.name
    if os.environ.get("CI") == "true" and name not in CI_SUBSET and not name.startswith("test_invalid_args"):
        pytest.skip("not in the CI subset (CI_SUBSET)")


def _pad32(n):
    return -(-n // 32) * 32


@dataclass(frozen=True)
class Geometry:
    rows: int  # padded rows per device (ring shard)
    logical_n: int  # real tokens in the whole sequence
    k_chunk: int  # the sparse op's K / V piece size
    dense_chunks: tuple = (256, 512)  # the dense op's (q_chunk, k_chunk)

    def nb(self):
        return -(-self.rows // BLOCK)

    def nb_pad(self):
        return _pad32(self.nb())


def _pcc(a, b):
    """PCC over the entries where both are defined (a sliced reference leaves the rest NaN)."""
    a, b = a.flatten().double(), b.flatten().double()
    keep = ~(torch.isnan(a) | torch.isnan(b))
    a, b = a[keep], b[keep]
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def _block_lengths(geo, S, counts=None):
    """[S, nb_pad] real tokens per block: the geometric length (64, a partial last block, the logical_n tail, or 0
    for padding), or the block_counts input `counts` ([S * nb_pad]) capped by it, as the op counts them."""
    lens = torch.zeros(S, geo.nb_pad(), dtype=torch.int64)
    for s in range(S):
        for b in range(geo.nb()):
            start = s * geo.rows + b * BLOCK
            end = min(start + BLOCK, (s + 1) * geo.rows, geo.logical_n)
            lens[s, b] = max(0, end - start)
    if counts is not None:
        lens = torch.minimum(lens, counts.reshape(S, geo.nb_pad()).to(torch.int64))
    return lens


def random_counts(geo, S, seed=0):
    """[S * nb_pad] block_counts with padding anywhere in the sequence: each block full (70 %), ragged 1-63 tokens
    (20 %), exactly 32 (5 %: trimmed to one tile, no key bias) or empty (5 %)."""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(S, geo.nb_pad(), generator=g)
    ragged = torch.randint(1, BLOCK, (S, geo.nb_pad()), generator=g)
    c = torch.where(u < 0.7, BLOCK, torch.where(u < 0.9, ragged, torch.where(u < 0.95, 32, 0)))
    return torch.minimum(c, _block_lengths(geo, S)).reshape(-1)


def vsa_counts(geo, S, grid, prefix):
    """[S * nb_pad] block_counts of VSA's layout: the prefix segments in 64-token blocks (a ragged tail each), then
    the video grid (t, h, w) in 4 x 4 x 4 tiles, cube-major, one tile per block, then padding blocks. None if the
    layout does not fit the sequence."""
    blocks = []
    for n in prefix:
        blocks += [BLOCK] * (n // BLOCK) + ([n % BLOCK] if n % BLOCK else [])
    T, Hg, W = grid
    for t0 in range(0, T, 4):
        for h0 in range(0, Hg, 4):
            for w0 in range(0, W, 4):
                blocks.append(min(4, T - t0) * min(4, Hg - h0) * min(4, W - w0))
    nb, nb_pad = geo.nb(), geo.nb_pad()
    if len(blocks) > S * nb:
        return None
    counts = torch.zeros(S * nb_pad, dtype=torch.int64)
    for n, c in enumerate(blocks):
        counts[(n // nb) * nb_pad + n % nb] = c
    return counts


def make_mask(geo, S, H, *, density, band=1, seed=0, keep_block0=True, counts=None):
    """[S, H, nb_pad, S * nb_pad] 0/1 block mask: shard s's local Q block qb keeps global block (s', b).

    Kept: block 0 of every shard (unless keep_block0=False), the band |i - j| <= band in global block order (none for
    band < 0), and other blocks with probability `density`. Only full blocks are kept; with `counts` (block_counts,
    or the geometric lengths) any block with a real token may be.
    """
    g = torch.Generator().manual_seed(seed)
    nb, nb_pad = geo.nb(), geo.nb_pad()
    lens = _block_lengths(geo, S, counts)  # [S, nb_pad]
    full = ((lens == BLOCK) if counts is None else (lens > 0)).reshape(-1)  # [S * nb_pad]
    mask = (torch.rand(S, H, nb_pad, S * nb_pad, generator=g) < density).to(torch.int64)
    k_global = torch.arange(S * nb_pad)
    k_index = (k_global // nb_pad) * nb + (k_global % nb_pad)  # global block number in sequence order
    for s in range(S):
        q_index = s * nb + torch.arange(nb_pad)
        mask[s, :, (q_index[:, None] - k_index[None, :]).abs() <= band] = 1
    if keep_block0:
        mask[..., torch.arange(S) * nb_pad] = 1
    mask = mask * full.to(torch.int64)  # keepable blocks only
    mask[:, :, nb:] = 0  # padding Q rows
    return mask


MASK_STRUCTURES = ["random", "band", "clustered", "uneven"]
CLUSTER = 8  # blocks per side of a clustered tile: two 256-token pieces


def make_structured_mask(geo, S, H, *, structure, density, seed=0, keep_block0=True):
    """make_mask with kept blocks laid out by `structure`, at about `density` before the always-kept blocks:

      random     each block independently with probability `density`
      band       the diagonal band of global half-width density * N / 2 (N blocks in the sequence), every head
      clustered  CLUSTER x CLUSTER tiles of (Q, K) blocks kept whole, each with probability `density`, per head
      uneven     each Q block its own probability, exponential with mean `density` (some near empty, some dense)

    The diagonal and (keep_block0) block 0 of every shard are always kept; only full blocks may be kept.
    """
    g = torch.Generator().manual_seed(seed)
    nb, nb_pad = geo.nb(), geo.nb_pad()
    full = (_block_lengths(geo, S) == BLOCK).reshape(-1)  # [S * nb_pad]
    k_global = torch.arange(S * nb_pad)
    k_index = (k_global // nb_pad) * nb + (k_global % nb_pad)  # [S * nb_pad] global block number in sequence order
    q_index = torch.arange(S)[:, None] * nb + torch.arange(nb_pad)[None, :]  # [S, nb_pad]
    dist = q_index[:, :, None] - k_index[None, None, :]  # [S, nb_pad, S * nb_pad]
    if structure == "random":
        keep = torch.rand(S, H, nb_pad, S * nb_pad, generator=g) < density
    elif structure == "band":
        half = round(density * S * nb / 2)
        keep = (dist.abs() <= half)[:, None].expand(S, H, nb_pad, S * nb_pad).clone()
    elif structure == "clustered":
        n_tiles = -(-S * nb_pad // CLUSTER)
        tiles = torch.rand(H, n_tiles, n_tiles, generator=g) < density
        qt = (q_index // CLUSTER).clamp(max=n_tiles - 1)  # [S, nb_pad]
        kt = (k_index // CLUSTER).clamp(max=n_tiles - 1)  # [S * nb_pad]
        keep = tiles[:, qt][..., kt].permute(1, 0, 2, 3).contiguous()  # [H, S, nb_pad, K] -> [S, H, nb_pad, K]
    elif structure == "uneven":
        p = -density * torch.rand(S, H, nb_pad, 1, generator=g).clamp(min=1e-6).log()
        keep = torch.rand(S, H, nb_pad, S * nb_pad, generator=g) < p.clamp(max=1.0)
    else:
        raise ValueError(f"unknown mask structure {structure}")
    keep |= (dist == 0)[:, None]  # the diagonal
    if keep_block0:
        keep[..., torch.arange(S) * nb_pad] = True
    mask = keep.to(torch.int64) * full.to(torch.int64)  # full blocks only
    mask[:, :, nb:] = 0  # padding Q rows
    return mask


def window_allow(num_frames, num_frames_padded, window, add_last_frame):
    """[num_frames_padded, num_frames_padded] frame allow table: query frame i attends frames
    [i - window // 2, i + window - window // 2) and, with add_last_frame, the last real frame. Padding frames attend
    and are attended by nothing."""
    hl, hr = window // 2, window - window // 2
    allow = torch.zeros(num_frames_padded, num_frames_padded, dtype=torch.int64)
    for i in range(num_frames):
        allow[i, max(0, i - hl) : min(num_frames, i + hr)] = 1
        if add_last_frame:
            allow[i, num_frames - 1] = 1
    return allow


def frame_block_mask(allow, tokens_per_frame, geo, S, H):
    """Block mask (every head) for a frame allow table: a Q block keeps a K block iff allow[its frame, their frame].
    Frames are tokens_per_frame consecutive tokens and may straddle shards; a block must lie in one frame."""
    assert tokens_per_frame % BLOCK == 0 and geo.rows % BLOCK == 0, "a block must lie inside one frame"
    nb, nb_pad = geo.nb(), geo.nb_pad()
    nf = allow.shape[0]
    first_tok = torch.arange(S)[:, None] * geo.rows + torch.arange(nb_pad)[None, :] * BLOCK  # [S, nb_pad]
    frame = (first_tok // tokens_per_frame).clamp(max=nf - 1)
    live = (torch.arange(nb_pad) < nb).expand(S, nb_pad)  # padding blocks past each shard's nb
    mask = allow[frame][:, :, frame.reshape(-1)]  # [S, nb_pad, S * nb_pad]
    mask = mask * live[:, :, None] * live.reshape(-1)[None, None, :]
    return (mask != 0).to(torch.int64)[:, None].expand(S, H, nb_pad, S * nb_pad).contiguous()


def frame_reference(q, k, v, allow, tokens_per_frame, logical_n, scale, heads):
    """fp64 frame-sparse attention straight from the allow table (independent of frame_block_mask): every real
    query token attends the real tokens of its frame's allowed frames; nothing allowed gives zero. NaN for the
    heads not computed and for rows past logical_n."""
    out = torch.full(q.shape, float("nan"))
    tok_frame = torch.arange(q.shape[2]) // tokens_per_frame
    real = torch.arange(q.shape[2]) < logical_n
    for qf in range(allow.shape[0]):
        rows = torch.nonzero((tok_frame == qf) & real).flatten()
        if rows.numel() == 0:
            continue
        keys = torch.nonzero(allow[qf][tok_frame.clamp(max=allow.shape[0] - 1)].bool() & real).flatten()
        for h in heads:
            if keys.numel() == 0:
                out[0, h, rows] = 0.0
                continue
            w = torch.softmax((q[0, h, rows].double() @ k[0, h, keys].double().T) * scale, dim=1)
            out[0, h, rows] = (w @ v[0, h, keys].double()).float()
    return out


def pool(x, geo, S, counts=None):
    """[1, H, S * rows, D] -> [1, H, S * nb_pad, D] per-block mean over the real tokens (zero for padding)."""
    lens = _block_lengths(geo, S, counts)
    _, H, _, Dh = x.shape
    out = torch.zeros(1, H, S * geo.nb_pad(), Dh)
    for s in range(S):
        for b in range(geo.nb()):
            n = int(lens[s, b])
            if n:
                start = s * geo.rows + b * BLOCK
                out[0, :, s * geo.nb_pad() + b] = x[0, :, start : start + n].float().mean(1)
    return out


def sparse_reference(
    q, k, v, mask, pooled_k, pooled_v, geo, S, scale, *, pooled=True, heads=None, shards=None, counts=None
):
    """fp64 block-sparse attention: kept blocks exact over their real tokens, every other block with a real token
    one pooled entry of weight len (its real tokens: the geometric length, or `counts`, the block_counts input).

    pooled=False: kept blocks only (no pooled entries); the softmax normalizes over the kept blocks, and a row with
    nothing to attend is zero (the op's contract).
    heads / shards: compute only these (the rest of the output stays NaN), in 512-row chunks, so a slice of a
    production-size call is checked exactly in seconds; _pcc compares the computed entries only.
    """
    _, H, _, _ = q.shape
    nb, nb_pad = geo.nb(), geo.nb_pad()
    lens = _block_lengths(geo, S, counts).reshape(-1)  # [S * nb_pad]
    valid = lens > 0
    log_len = torch.where(valid, lens.clamp(min=1).double().log(), torch.zeros_like(lens, dtype=torch.float64))
    # token -> padded global block id, and which tokens are real (the first lens of each block)
    tok = torch.arange(S * geo.rows)
    tok_block = (tok // geo.rows) * nb_pad + (tok % geo.rows) // BLOCK
    tok_valid = (tok % geo.rows) % BLOCK < lens[tok_block]
    out = torch.full((1, H, S * geo.rows, q.shape[3]), float("nan"))
    for h in range(H) if heads is None else heads:
        kh, vh = k[0, h].double(), v[0, h].double()
        pk, pv = pooled_k[0, h].double(), pooled_v[0, h].double()
        for s, r0 in ((s, r0) for s in (range(S) if shards is None else shards) for r0 in range(0, geo.rows, 512)):
            r1 = min(r0 + 512, geo.rows)
            rows = slice(s * geo.rows + r0, s * geo.rows + r1)
            qh = q[0, h, rows].double()  # [rows, D]
            keep = mask[s, h, (torch.arange(r0, r1) // BLOCK)].bool()  # [rows, S * nb_pad]
            exact = keep[:, tok_block] & tok_valid[None, :]  # [rows, S * rows]
            le = (qh @ kh.T) * scale
            le = le.masked_fill(~exact, float("-inf"))
            lp = (qh @ pk.T) * scale + log_len[None, :]
            lp = lp.masked_fill(keep | ~valid[None, :] | (not pooled), float("-inf"))
            w = torch.softmax(torch.cat([le, lp], dim=1), dim=1).nan_to_num(0.0)  # an empty row: NaN -> 0
            out[0, h, rows] = (w[:, : le.shape[1]] @ vh + w[:, le.shape[1] :] @ pv).float()
    return out


def dense_reference(q, k, v, logical_n, scale, heads, shards, rows):
    """fp64 exact attention over the logical_n real tokens for the given heads / shards (NaN elsewhere), in 512-row
    chunks: the dense op's own accuracy floor on the same inputs."""
    out = torch.full(q.shape, float("nan"))
    for h in heads:
        kh, vh = k[0, h, :logical_n].double(), v[0, h, :logical_n].double()
        for s, r0 in ((s, r0) for s in shards for r0 in range(0, rows, 512)):
            sl = slice(s * rows + r0, s * rows + min(r0 + 512, rows))
            w = torch.softmax((q[0, h, sl].double() @ kh.T) * scale, dim=1)
            out[0, h, sl] = (w @ vh).float()
    return out


@pytest.fixture(scope="module")
def runtime():
    rt = open_ring_joint_sdpa_runtime(MESH_CONFIG, trace_region_size=TRACE_REGION_SIZE)
    yield rt
    close_ring_joint_sdpa_runtime(rt)


def round_significand(x, bits):
    """x rounded to `bits` significant bits, to nearest even."""
    shift = 24 - bits
    raw = x.float().contiguous().view(torch.int32)
    raw = (raw + ((1 << (shift - 1)) - 1) + ((raw >> shift) & 1)) & ~((1 << shift) - 1)
    return raw.view(torch.float32)


class Case:
    """Inputs, device buffers and both ops for one geometry on the module's mesh. dtype: of K, V and the pooled K / V
    (bf16, or block float), and of Q unless lofi. lofi: LoFi matmuls, on Q rounded to 7 significant bits (bf16) and
    K / V to 5. compute_kernel_config: the sparse op's (default the runtime's)."""

    def __init__(
        self, rt, geo, dtype=ttnn.bfloat16, lofi=False, heads_per_device=HEADS_PER_DEVICE, compute_kernel_config=None
    ):
        self.rt, self.geo, self.dtype, self.lofi = rt, geo, dtype, lofi
        self.heads_per_device = heads_per_device
        self.compute_kernel_config = compute_kernel_config or rt.compute_kernel_config
        self.q_dtype = ttnn.bfloat16 if lofi else dtype
        self.S, self.TP = MESH_CONFIG.sp_size, MESH_CONFIG.tp_size
        self.H = heads_per_device * self.TP  # heads in total
        self.scale = 1.0 / math.sqrt(D)
        dev = rt.mesh_device
        shape = tuple(dev.shape)

        def dims(sp, tp):
            d = [None, None]
            d[rt.sp_axis], d[rt.tp_axis] = sp, (tp if self.TP > 1 else None)
            return d

        self.seq_dims = dims(2, 1)  # q / k / v / output: sequence on SP, heads on TP
        self.mapper = lambda d: ttnn.ShardTensor2dMesh(dev, mesh_shape=shape, dims=d)
        self.composer = ttnn.ConcatMesh2dToTensor(
            dev, mesh_shape=shape, dims=[x if x is not None else 0 for x in self.seq_dims]
        )
        n = self.S * geo.rows
        self.buf_k, self.buf_v = (
            ttnn.from_torch(
                torch.zeros(1, self.H, n, D),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                mesh_mapper=self.mapper(dims(None, 1)),
            )
            for _ in range(2)
        )
        grid = rt.sdpa_compute_grid
        self.sparse_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid,
            q_chunk_size=BLOCK,
            k_chunk_size=geo.k_chunk,
            exp_approx_mode=False,
            matmul_math_fidelity=ttnn.MathFidelity.LoFi if lofi else None,
        )
        self.dense_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid,
            q_chunk_size=geo.dense_chunks[0],
            k_chunk_size=geo.dense_chunks[1],
            exp_approx_mode=False,
        )
        self.dims = dims

    def _upload(self, x, d, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, on_device=True):
        device = self.rt.mesh_device if on_device else None
        return ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, mesh_mapper=self.mapper(d))

    def length_tensor(self, n, on_device=True):
        """The logical_n_tensor input: [1, 1, 1, 1] uint32, replicated (on_device=False: the host twin that
        ttnn.copy_host_to_device_tensor rewrites it with)."""
        x = torch.tensor([n], dtype=torch.int64).reshape(1, 1, 1, 1)
        return self._upload(
            x, self.dims(None, None), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, on_device=on_device
        )

    def quantize(self, x, dtype=None, bits=None):
        """x as the device reads it: rounded to `bits` significant bits (LoFi inputs), then stored in `dtype` (default
        the K / V dtype), so the reference sees exactly the device's values."""
        x = x if bits is None else round_significand(x, bits)
        dtype = self.dtype if dtype is None else dtype
        if dtype == ttnn.bfloat16:
            return x.bfloat16().float()
        return ttnn.to_torch(ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()

    def kv_bits(self):
        return 5 if self.lofi else None

    def prepare(self, q, k, v):
        """Q, K, V as the op's inputs (see quantize)."""
        q = self.quantize(q, self.q_dtype, 7 if self.lofi else None)
        return (q, *(self.quantize(x, bits=self.kv_bits()) for x in (k, v)))

    def raw_inputs(self, seed):
        g = torch.Generator().manual_seed(seed)
        shape = (1, self.H, self.S * self.geo.rows, D)
        return tuple(torch.randn(shape, generator=g) for _ in range(3))

    def inputs(self, seed):
        return self.prepare(*self.raw_inputs(seed))

    def blocks_per_core(self):
        """(most, fewest) Q blocks a working core holds: the op splits the flat (head, Q block) units evenly."""
        cols, rows = self.rt.sdpa_compute_grid
        cores = cols * rows
        total = self.heads_per_device * self.geo.nb()
        return -(-total // cores), max(1, total // cores)

    def q_blocks_per_pass_for(self, passes):
        """q_blocks_per_pass that splits every core's Q blocks into `passes` passes (None for one); skips if none."""
        if passes == 1:
            return None
        most, fewest = self.blocks_per_core()
        q_blocks_per_pass = -(-most // passes)
        if -(-most // q_blocks_per_pass) != passes or passes > fewest:
            pytest.skip(f"{most} / {fewest} blocks per core cannot be split into {passes} passes")
        return q_blocks_per_pass

    def call(self, q, k, v, mask, pooled_k=None, pooled_v=None, **overrides):
        """The sparse op on device tensors with this case's arguments; `overrides` replace or add op kwargs."""
        rt = self.rt
        kwargs = dict(
            persistent_output_buffer_k=self.buf_k,
            persistent_output_buffer_v=self.buf_v,
            logical_n=self.geo.logical_n,
            program_config=self.sparse_config,
            compute_kernel_config=self.compute_kernel_config,
            dim=2,
            multi_device_global_semaphore=rt.ccl_semaphore_handles,
            num_links=rt.num_links,
            cluster_axis=rt.sp_axis,
            mesh_device=rt.mesh_device,
            topology=rt.topology,
            subdevice_id=rt.worker_sub_device_id,
            ccl_core_grid_offset=(rt.ccl_column, 0),
            use_column_major_ccl=True,
            block_size=BLOCK,
        )
        return ttnn.transformer.sparse_ring_sdpa(q, k, v, mask, pooled_k, pooled_v, **{**kwargs, **overrides})

    def run(
        self,
        q,
        k,
        v,
        mask,
        *,
        want_dense=True,
        want_ref=True,
        q_blocks_per_pass=None,
        pooled=True,
        dense_floor=False,
        counts=None,
        logical_n_tensor=None,
        host_logical_n=None,
    ):
        """pooled=False omits pooled K / V (kept blocks only). dense_floor=True (with want_ref="slice") also computes
        the exact dense reference on the slice. counts: the block_counts input ([S * nb_pad]), also used by the
        pooling and the reference. logical_n_tensor: the op's runtime length input (holding geo.logical_n);
        host_logical_n: the logical_n argument instead of geo.logical_n (a placeholder with the tensor)."""
        rt, geo = self.rt, self.geo
        tq = self._upload(q, self.seq_dims, dtype=self.q_dtype)
        tk, tv = (self._upload(x, self.seq_dims, dtype=self.dtype) for x in (k, v))
        pooled_k, pooled_v = (self.quantize(pool(x, geo, self.S, counts), bits=self.kv_bits()) for x in (k, v))
        t_mask = self._upload(mask, self.dims(0, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        t_pk, t_pv = (
            (self._upload(x, self.dims(None, 1), dtype=self.dtype) for x in (pooled_k, pooled_v))
            if pooled
            else (None, None)
        )
        t_counts = (
            None
            if counts is None
            else self._upload(
                counts.reshape(1, 1, 1, -1), self.dims(None, None), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
        )
        out = self.call(
            tq,
            tk,
            tv,
            t_mask,
            t_pk,
            t_pv,
            q_blocks_per_pass=q_blocks_per_pass,
            block_counts=t_counts,
            logical_n=geo.logical_n if host_logical_n is None else host_logical_n,
            logical_n_tensor=logical_n_tensor,
        )
        sparse = ttnn.to_torch(out, mesh_composer=self.composer).float()
        dense = None
        if want_dense:
            tt_dense = call_sdpa(
                tq,
                tk,
                tv,
                geo.logical_n,
                False,
                False,
                self.buf_k,
                self.buf_v,
                self.dense_config,
                rt.compute_kernel_config,
                rt.ccl_semaphore_handles,
                rt.num_links,
                rt.sp_axis,
                rt.mesh_device,
                rt.topology,
                rt.worker_sub_device_id,
                rt.ccl_column,
            )
            dense = ttnn.to_torch(tt_dense, mesh_composer=self.composer).float()
        # Reference coverage: True: heads first, second, middle, last on every shard; "slice": first and last head of
        # the first and last shard (production sizes); "full": everything.
        dense_ref = None
        if want_ref == "full":
            sl = {}
        elif want_ref == "slice":
            sl = dict(heads=[0, self.H - 1], shards=[0, self.S - 1])
            if dense_floor:
                dense_ref = dense_reference(q, k, v, geo.logical_n, self.scale, rows=geo.rows, **sl)
        else:
            sl = dict(heads=sorted({0, min(1, self.H - 1), self.H // 2, self.H - 1}))
        ref = (
            sparse_reference(
                q, k, v, mask, pooled_k, pooled_v, geo, self.S, self.scale, pooled=pooled, counts=counts, **sl
            )
            if want_ref
            else None
        )
        n = geo.logical_n  # rows past logical_n are padding the ops leave undefined
        return {
            "sparse": sparse[:, :, :n],
            "dense": None if dense is None else dense[:, :, :n],
            "ref": None if ref is None else ref[:, :, :n],
            "dense_ref": None if dense_ref is None else dense_ref[:, :, :n],
        }


def _density(mask, geo, S, counts=None):
    """Kept fraction of the keepable blocks (full ones; with counts, every block with a real token)."""
    lens = _block_lengths(geo, S, counts).reshape(-1)
    keepable = (lens == BLOCK) if counts is None else (lens > 0)
    return float(mask[:, :, : geo.nb()][..., keepable].float().mean())


def _mode(pooled):
    return "pooled" if pooled else "kept-only"


# PCC ignores a scale error: the output is also fitted as scale x reference, and the scale must be this close to 1.
SCALE_TOL = 0.01


def _fit_scale(ref, out):
    keep = ~torch.isnan(ref)
    r, o = ref[keep].double(), out[keep].double()
    return (o @ r / (r @ r)).item()


def _check_scale(tag, r):
    scale = _fit_scale(r["ref"], r["sparse"])
    logger.info(f"[{tag}] fitted scale vs reference {scale:.5f}")
    assert abs(scale - 1) < SCALE_TOL, f"{tag}: output is {scale:.5f} x the reference"


def _check(tag, r, density, *, dense_min, ref_min):
    p_dense = _pcc(r["dense"], r["sparse"]) if r["dense"] is not None else float("nan")
    p_ref = _pcc(r["ref"], r["sparse"]) if r["ref"] is not None else float("nan")
    logger.info(f"[{tag}] block density {density:.3f}: pcc vs dense {p_dense:.5f}, vs reference {p_ref:.5f}")
    assert torch.isfinite(r["sparse"]).all(), f"{tag}: non-finite output"
    if r["ref"] is not None:
        _check_scale(tag, r)
    if dense_min is not None:
        assert p_dense > dense_min, f"{tag}: pcc vs dense {p_dense:.5f}"
    if ref_min is not None:
        assert p_ref > ref_min, f"{tag}: pcc vs reference {p_ref:.5f}"


# Production lengths: the sparse op may lose at most DENSE_FLOOR_MARGIN more PCC to its fp64 reference than the dense
# op loses to exact attention on the same inputs (bf16 bounds both, more so with more keys).
DENSE_FLOOR_MARGIN = 5e-4


def _block_pccs(ref, out):
    """(PCC, head, Q block) of every Q block the reference computed, worst first."""
    res = []
    for h in range(ref.shape[1]):
        for b0 in range(0, ref.shape[2], BLOCK):
            rb = ref[0, h, b0 : b0 + BLOCK]
            if torch.isnan(rb).all():
                continue
            res.append((_pcc(rb, out[0, h, b0 : b0 + BLOCK]), h, b0 // BLOCK))
    return sorted(res)


def _check_vs_dense_floor(tag, r, density):
    p_ref = _pcc(r["ref"], r["sparse"])
    p_floor = _pcc(r["dense_ref"], r["dense"])
    logger.info(f"[{tag}] block density {density:.3f}: pcc vs reference {p_ref:.5f}, dense vs exact {p_floor:.5f}")
    _check_scale(tag, r)
    blocks, dense_blocks = _block_pccs(r["ref"], r["sparse"]), _block_pccs(r["dense_ref"], r["dense"])
    if blocks:
        med = blocks[len(blocks) // 2][0]
        worst = ", ".join(f"h{h} qb{qb} {p:.5f}" for p, h, qb in blocks[:3])
        logger.info(
            f"[{tag}] per Q block (global block index): median {med:.5f}, worst {worst}; dense median "
            f"{dense_blocks[len(dense_blocks) // 2][0]:.5f}, worst {dense_blocks[0][0]:.5f}"
        )
    assert torch.isfinite(r["sparse"]).all(), f"{tag}: non-finite output"
    assert p_ref > p_floor - DENSE_FLOOR_MARGIN, f"{tag}: pcc vs reference {p_ref:.5f}, dense floor {p_floor:.5f}"


# rows 512: few pieces per head; 1024: about two Q blocks per core, cores straddling heads; k 128 / 256 / 512: 2 / 4 /
# 8 blocks per piece; a logical_n below S * rows: a short last shard. k 128 splits the pooled entries into several
# chunks, each small enough for the reader's per-chunk bias table.
ALIGNED = {
    "r512k512": Geometry(512, 512 * MESH_CONFIG.sp_size, 512),
    "r1024k256": Geometry(1024, 1024 * MESH_CONFIG.sp_size, 256),
    "r1024k512": Geometry(1024, 1024 * MESH_CONFIG.sp_size, 512),
    "r1024k128short": Geometry(1024, 1024 * MESH_CONFIG.sp_size - 512, 128),
}
# Shards ending in a partial block (32 tokens), and a logical_n off a block boundary: those blocks are pooled by
# design even with every full block kept, so these are judged against the reference.
RAGGED = {
    "r1184k256": Geometry(1184, 1184 * MESH_CONFIG.sp_size, 256),
    "r1184k512": Geometry(1184, 1184 * MESH_CONFIG.sp_size, 512),
    "r1184ln_off": Geometry(1184, 1184 * MESH_CONFIG.sp_size - 472, 256),
}
GEOMETRIES = {**ALIGNED, **RAGGED}


# one_head: a single local head, so every core shares one K head (the reader's shared-K chain).
@pytest.mark.parametrize(
    "geom, heads_per_device",
    [*((g, HEADS_PER_DEVICE) for g in ALIGNED), ("r1024k256", 1)],
    ids=[*ALIGNED, "r1024k256-one_head"],
)
def test_keep_all_matches_dense(runtime, geom, heads_per_device):
    """Every full block kept and no partial blocks: the sparse op is dense attention."""
    case = Case(runtime, ALIGNED[geom], heads_per_device=heads_per_device)
    mask = make_mask(case.geo, case.S, case.H, density=KEEP_ALL)
    r = case.run(*case.inputs(0), mask, want_ref="full" if geom == "r512k512" else True)
    _check(f"keepall {geom}", r, _density(mask, case.geo, case.S), dense_min=0.9995, ref_min=0.9995)


@pytest.mark.parametrize("density", [0.5, 0.2, 0.05])
@pytest.mark.parametrize("geom", list(ALIGNED))
def test_random_density(runtime, geom, density):
    """Random kept blocks over the band, against the reference. Dense is logged only (that gap depends on the data)."""
    case = Case(runtime, ALIGNED[geom])
    mask = make_mask(case.geo, case.S, case.H, density=density, seed=1)
    r = case.run(*case.inputs(1), mask)
    _check(f"d{density} {geom}", r, _density(mask, case.geo, case.S), dense_min=None, ref_min=0.999)


@pytest.mark.parametrize("density", [KEEP_ALL, 0.2])
@pytest.mark.parametrize("geom", list(RAGGED))
def test_ragged_shards(runtime, geom, density):
    """Partial last blocks of each shard and a logical_n tail are pooled, never exact."""
    case = Case(runtime, RAGGED[geom])
    mask = make_mask(case.geo, case.S, case.H, density=density, seed=2)
    r = case.run(*case.inputs(2), mask)
    # With every full block kept, only the partial blocks are pooled: close to dense.
    dense_min = 0.98 if density == KEEP_ALL else None
    _check(f"ragged d{density} {geom}", r, _density(mask, case.geo, case.S), dense_min=dense_min, ref_min=0.999)


@pytest.mark.parametrize("pooled", [False, True], ids=["kept_only", "pooled"])
def test_sub_block_shard_tail(runtime, pooled):
    """The last shard holds 32 live tokens (no full block): its ring iteration streams no piece."""
    geo = Geometry(1024, 1024 * (MESH_CONFIG.sp_size - 1) + 32, 256)
    case = Case(runtime, geo)
    mask = make_mask(geo, case.S, case.H, density=0.2, seed=20)
    r = case.run(*case.inputs(20), mask, want_dense=False, pooled=pooled)
    _check(f"sub-block tail {_mode(pooled)}", r, _density(mask, geo, case.S), dense_min=None, ref_min=0.999)


@pytest.mark.parametrize("pooled", [False, True], ids=["kept_only", "pooled"])
@pytest.mark.parametrize("geom", list(RAGGED))
def test_kept_partial_blocks(runtime, geom, pooled):
    """Kept partial last blocks and logical_n tail blocks: computed exactly over their real tokens. The length comes
    from logical_n_tensor, with the full padded length as the host logical_n."""
    geo = RAGGED[geom]
    case = Case(runtime, geo)
    live = _block_lengths(geo, case.S).reshape(-1)
    mask = make_mask(geo, case.S, case.H, density=0.3, seed=22, counts=live)
    r = case.run(
        *case.inputs(22),
        mask,
        want_dense=False,
        pooled=pooled,
        logical_n_tensor=case.length_tensor(geo.logical_n),
        host_logical_n=case.S * geo.rows,
    )
    _check(f"kept partial {_mode(pooled)} {geom}", r, _density(mask, geo, case.S, live), dense_min=None, ref_min=0.999)


# Padding inside the sequence (block_counts): a small VSA layout, or ragged / empty blocks at random.
VSA_SMALL = dict(grid=(17, 12, 22), prefix=(100, 70))


def _counts_for(structure, geo, S, seed):
    if structure == "random":
        return random_counts(geo, S, seed=seed)
    counts = vsa_counts(geo, S, **VSA_SMALL)
    if counts is None:
        pytest.skip(f"the VSA layout does not fit {S} shards of {geo.rows} rows")
    return counts


@pytest.mark.parametrize("pooled", [False, True], ids=["kept_only", "pooled"])
@pytest.mark.parametrize("structure", ["random", "vsa"])
@pytest.mark.parametrize("geom", ["r1024k256", "r1024k512"])
def test_block_counts(runtime, geom, structure, pooled):
    """Ragged and empty blocks anywhere: only real tokens are attended or pooled. Without the counts the output must
    differ (the counts reach the kernels)."""
    geo = ALIGNED[geom]
    case = Case(runtime, geo)
    counts = _counts_for(structure, geo, case.S, seed=21)
    mask = make_mask(geo, case.S, case.H, density=0.2, seed=21, keep_block0=False, counts=counts)
    q, k, v = case.inputs(21)
    r = case.run(q, k, v, mask, want_dense=False, pooled=pooled, counts=counts)
    tag = f"counts {structure} {_mode(pooled)} {geom}"
    _check(tag, r, _density(mask, geo, case.S, counts), dense_min=None, ref_min=0.999)
    without = case.run(q, k, v, mask, want_dense=False, want_ref=False, pooled=pooled)["sparse"]
    p_without = _pcc(r["ref"], without)
    logger.info(f"[{tag}] without the counts: pcc vs reference {p_without:.5f}")
    assert p_without < 0.999, f"{tag}: the counts made no difference (pcc without them {p_without:.5f})"


def test_block_counts_passes(runtime):
    """block_counts with two Q passes: the counts table and the key bias outlive a pass."""
    geo = ALIGNED["r1024k256"]
    case = Case(runtime, geo)
    q_blocks_per_pass = case.q_blocks_per_pass_for(2)
    counts = random_counts(geo, case.S, seed=23)
    mask = make_mask(geo, case.S, case.H, density=0.2, seed=23, keep_block0=False, counts=counts)
    r = case.run(
        *case.inputs(23), mask, want_dense=False, pooled=False, counts=counts, q_blocks_per_pass=q_blocks_per_pass
    )
    _check("counts passes 2", r, _density(mask, geo, case.S, counts), dense_min=None, ref_min=0.999)


@pytest.mark.parametrize("density", [0.1, 0.35])
@pytest.mark.parametrize("structure", MASK_STRUCTURES)
def test_mask_structures(runtime, structure, density):
    """Kept blocks as independent blocks, a band, whole tiles, or rows of very different density."""
    case = Case(runtime, ALIGNED["r1024k256"])
    mask = make_structured_mask(case.geo, case.S, case.H, structure=structure, density=density, seed=15)
    r = case.run(*case.inputs(15), mask, want_dense=False)
    _check(f"{structure} d{density}", r, _density(mask, case.geo, case.S), dense_min=None, ref_min=0.999)


def test_minimal_mask(runtime):
    """Only block 0 of every shard and the diagonal: the pooled entries carry almost all of the softmax mass."""
    case = Case(runtime, ALIGNED["r1024k256"])
    mask = make_mask(case.geo, case.S, case.H, density=0.0, band=0, seed=3)
    r = case.run(*case.inputs(3), mask)
    _check("minimal", r, _density(mask, case.geo, case.S), dense_min=None, ref_min=0.999)


def test_heads_differ(runtime):
    """Each head has its own mask: a dense first head and a minimal last head in the same call."""
    case = Case(runtime, ALIGNED["r1024k256"])
    mask = make_mask(case.geo, case.S, case.H, density=0.2, seed=4)
    mask[:, 0] = make_mask(case.geo, case.S, 1, density=KEEP_ALL)[:, 0]
    mask[:, -1] = make_mask(case.geo, case.S, 1, density=0.0, band=0)[:, 0]
    r = case.run(*case.inputs(4), mask)
    _check("heads differ", r, _density(mask, case.geo, case.S), dense_min=None, ref_min=0.999)


def _empty_rows(mask, geo, S):
    """[H, S * rows] True on the query rows whose Q block keeps no block in any shard."""
    empty = mask.sum(-1) == 0  # [S, H, nb_pad]
    return empty[:, :, torch.arange(geo.rows) // BLOCK].permute(1, 0, 2).reshape(mask.shape[1], S * geo.rows)


@pytest.mark.parametrize("pooled", [False, True], ids=["kept_only", "pooled"])
@pytest.mark.parametrize("structure", ["random", "band"])
@pytest.mark.parametrize("geom", ["r1024k256", "r1024k512", "r1184k256"])
def test_without_block0(runtime, geom, structure, pooled):
    """Block 0 left to chance: a Q block's softmax state starts at whichever piece its first kept block is in."""
    geo = GEOMETRIES[geom]
    case = Case(runtime, geo)
    if structure == "random":
        mask = make_mask(geo, case.S, case.H, density=0.05, band=-1, seed=18, keep_block0=False)
    else:
        mask = make_structured_mask(geo, case.S, case.H, structure="band", density=0.1, seed=18, keep_block0=False)
    assert not mask[:, :, : geo.nb(), torch.arange(case.S) * geo.nb_pad()].all(), "every row keeps block 0"
    r = case.run(*case.inputs(18), mask, want_dense=False, pooled=pooled)
    tag = f"no block 0 {structure} {_mode(pooled)} {geom}"
    _check(tag, r, _density(mask, case.geo, case.S), dense_min=None, ref_min=0.999)


@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize("pooled", [False, True], ids=["kept_only", "pooled"])
def test_empty_q_blocks(runtime, pooled, passes):
    """Q blocks that keep nothing: zeros kept-only, the pooled entries only with the pooled route."""
    geo = ALIGNED["r1024k256"]
    case = Case(runtime, geo)
    q_blocks_per_pass = case.q_blocks_per_pass_for(passes)
    mask = make_mask(geo, case.S, case.H, density=0.2, seed=19, keep_block0=False)
    mask[:, 1] = 0
    mask[0, :, ::3] = 0
    mask[case.S - 1, case.H - 1] = 0
    r = case.run(*case.inputs(19), mask, want_dense=False, pooled=pooled, q_blocks_per_pass=q_blocks_per_pass)
    tag = f"empty q blocks {_mode(pooled)} passes {passes}"
    _check(tag, r, _density(mask, geo, case.S), dense_min=None, ref_min=0.999)
    if not pooled:
        empty = _empty_rows(mask, geo, case.S)[:, : geo.logical_n]
        out = r["sparse"][0]
        assert (out[empty] == 0).all(), f"empty Q blocks: max |out| {out[empty].abs().max().item():.3e}"


@pytest.mark.parametrize("pooled", [False, True], ids=["kept_only", "pooled"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bf8", "bf4"])
def test_block_float_inputs(runtime, dtype, pooled):
    """Block-float Q, K, V and pooled K / V; the reference sees the same rounded values."""
    geo = ALIGNED["r1024k256"]
    case = Case(runtime, geo, dtype=dtype)
    mask = make_mask(geo, case.S, case.H, density=0.2, seed=25)
    r = case.run(*case.inputs(25), mask, want_dense=False, pooled=pooled)
    _check(f"{dtype} {_mode(pooled)}", r, _density(mask, geo, case.S), dense_min=None, ref_min=0.999)


LOFI_REL_L2_MAX = {ttnn.bfloat16: 0.042, ttnn.bfloat8_b: 0.044}


def _rel_l2(ref, out):
    keep = ~torch.isnan(ref)
    return ((out[keep].double() - ref[keep].double()).norm() / ref[keep].double().norm()).item()


def _check_lofi(tag, case, raw, mask, r, pooled, **ref_slice):
    """The recipe's bound against fp64 attention on the unrounded inputs `raw` (same reference slice as r)."""
    geo = case.geo
    pk, pv = (pool(x, geo, case.S) for x in raw[1:])
    exact = sparse_reference(*raw, mask, pk, pv, geo, case.S, case.scale, pooled=pooled, **ref_slice)
    err = _rel_l2(exact[:, :, : geo.logical_n], r["sparse"])
    logger.info(f"[{tag}] relative L2 vs the unrounded inputs {err:.4f}")
    assert err < LOFI_REL_L2_MAX[case.dtype], f"{tag}: relative L2 {err:.4f}"


@pytest.mark.parametrize("pooled", [False, True], ids=["kept_only", "pooled"])
@pytest.mark.parametrize("dtype", list(LOFI_REL_L2_MAX), ids=["bf16", "bf8"])
@pytest.mark.parametrize("geom", ["r1024k256", "r1184k512"])
def test_lofi(runtime, geom, dtype, pooled):
    """LoFi with K / V in `dtype` and bf16 Q."""
    geo = GEOMETRIES[geom]
    case = Case(runtime, geo, dtype=dtype, lofi=True)
    mask = make_mask(geo, case.S, case.H, density=0.2, seed=28)
    raw = case.raw_inputs(28)
    r = case.run(*case.prepare(*raw), mask, want_dense=False, pooled=pooled)
    tag = f"lofi {dtype} {_mode(pooled)} {geom}"
    _check(tag, r, _density(mask, geo, case.S), dense_min=None, ref_min=0.999)
    _check_lofi(tag, case, raw, mask, r, pooled, heads=sorted({0, 1, case.H // 2, case.H - 1}))


# Frame-sparse attention as a block mask (frame_block_mask), kept blocks only, one padding frame. 2048-token frames
# straddle shards.
@pytest.mark.parametrize("allow_all", [False, True], ids=["window", "allow_all"])
@pytest.mark.parametrize("tokens_per_frame", [256, 512, 2048])
def test_frame_mask(runtime, tokens_per_frame, allow_all):
    """Window 5 plus the last frame, or every real frame, against a frame-level fp64 reference from the allow table."""
    S = MESH_CONFIG.sp_size
    rows = 1024
    if (S * rows) % tokens_per_frame:
        pytest.skip(f"{S} shards of {rows} rows are not whole {tokens_per_frame}-token frames")
    nf_pad = S * rows // tokens_per_frame
    nf = nf_pad - 1
    geo = Geometry(rows, nf * tokens_per_frame, 256)
    case = Case(runtime, geo)
    if allow_all:
        allow = torch.zeros(nf_pad, nf_pad, dtype=torch.int64)
        allow[:nf, :nf] = 1
    else:
        allow = window_allow(nf, nf_pad, window=5, add_last_frame=True)
    mask = frame_block_mask(allow, tokens_per_frame, geo, case.S, case.H)
    q, k, v = case.inputs(26)
    r = case.run(q, k, v, mask, want_dense=allow_all, pooled=False)
    heads = sorted({0, 1, case.H // 2, case.H - 1})
    ref = frame_reference(q, k, v, allow, tokens_per_frame, geo.logical_n, case.scale, heads)[:, :, : geo.logical_n]
    tag = f"frames {tokens_per_frame} {'allow-all' if allow_all else 'window'}"
    p_frames = _pcc(ref, r["sparse"])
    logger.info(f"[{tag}] {nf} of {nf_pad} frames real: pcc vs frame reference {p_frames:.5f}")
    assert _pcc(ref, r["ref"]) > 0.99999, f"{tag}: the block mask does not express the frame table"
    _check(tag, r, _density(mask, geo, case.S), dense_min=0.9995 if allow_all else None, ref_min=0.999)
    assert p_frames > 0.999, f"{tag}: pcc vs frame reference {p_frames:.5f}"


@SLOW
@pytest.mark.parametrize("tokens_per_frame", [3840, 1920], ids=["720p", "480p"])
def test_frame_mask_video(runtime, tokens_per_frame):
    """Video frame shapes: 21 frames padded to 24, window 5 and the last frame; gated on the dense accuracy floor."""
    S = MESH_CONFIG.sp_size
    nf, nf_pad = 21, -(-21 // S) * S
    if (nf_pad * tokens_per_frame) % (S * BLOCK):
        pytest.skip(f"{nf_pad} frames of {tokens_per_frame} tokens do not split into {S} shards of whole blocks")
    rows = nf_pad * tokens_per_frame // S
    geo = Geometry(rows, nf * tokens_per_frame, 256, dense_chunks=(256, 512))
    case = Case(runtime, geo)
    allow = window_allow(nf, nf_pad, window=5, add_last_frame=True)
    mask = frame_block_mask(allow, tokens_per_frame, geo, case.S, case.H)
    r = case.run(*case.inputs(27), mask, want_ref="slice", dense_floor=True, pooled=False)
    _check_vs_dense_floor(f"frames video {tokens_per_frame}", r, _density(mask, geo, case.S))


def test_determinism(runtime):
    """Same inputs twice give the same bits."""
    case = Case(runtime, ALIGNED["r1024k256"])
    mask = make_mask(case.geo, case.S, case.H, density=0.2, seed=5)
    q, k, v = case.inputs(5)
    a = case.run(q, k, v, mask, want_dense=False, want_ref=False)["sparse"]
    b = case.run(q, k, v, mask, want_dense=False, want_ref=False)["sparse"]
    assert torch.equal(a, b), f"max |diff| {(a - b).abs().max().item():.3e}"


BALANCE_MASKS = ["heavy_rows", "prefix", "causal"]


def balance_mask(geo, S, H, *, kind, density=0.1, seed=0, heavy_rows=16, heavy=0.9, heads=None, dense_blocks=4):
    """A mask with very uneven row costs, for load balancing.

    heavy_rows  make_mask, then `heavy_rows` random rows (heads from `heads`) keep `heavy` of the blocks
    prefix      make_mask, then the first `dense_blocks` Q blocks of shard 0 are dense and every row keeps them
    suffix      the same with the last `dense_blocks` Q blocks of shard S - 1
    causal      Q block i keeps the K blocks j <= i in sequence order
    """
    g = torch.Generator().manual_seed(seed)
    nb, nb_pad = geo.nb(), geo.nb_pad()
    full = (_block_lengths(geo, S) == BLOCK).reshape(-1).to(torch.int64)  # [S * nb_pad]
    if kind == "causal":
        k_global = torch.arange(S * nb_pad)
        k_index = (k_global // nb_pad) * nb + k_global % nb_pad  # global block number in sequence order
        q_index = torch.arange(S)[:, None] * nb + torch.arange(nb_pad)[None, :]  # [S, nb_pad]
        keep = k_index[None, None, :] <= q_index[:, :, None]  # [S, nb_pad, S * nb_pad]
        mask = keep[:, None].expand(S, H, nb_pad, S * nb_pad).to(torch.int64).clone()
    else:
        mask = make_mask(geo, S, H, density=density, seed=seed)
    if kind == "heavy_rows":
        heads = list(range(H)) if heads is None else heads
        for _ in range(heavy_rows):
            s = int(torch.randint(S, (1,), generator=g))
            h = heads[int(torch.randint(len(heads), (1,), generator=g))]
            qb = int(torch.randint(nb, (1,), generator=g))
            mask[s, h, qb] = (torch.rand(S * nb_pad, generator=g) < heavy).to(torch.int64)
    elif kind in ("prefix", "suffix"):
        assert 0 < dense_blocks <= nb, f"{dense_blocks} dense blocks do not fit one shard's {nb}"
        s = 0 if kind == "prefix" else S - 1
        blocks = torch.arange(dense_blocks) if kind == "prefix" else torch.arange(nb - dense_blocks, nb)
        mask[s, :, blocks] = 1
        mask[:, :, :nb, s * nb_pad + blocks] = 1
    elif kind != "causal":
        raise ValueError(f"unknown balance mask {kind}")
    mask = mask * full
    mask[:, :, nb:] = 0  # padding Q rows
    return mask


@pytest.mark.parametrize(
    "geom, kind, pooled",
    [
        pytest.param(geom, kind, pooled, id=f"{geom}-{kind}-{'pooled' if pooled else 'kept_only'}")
        for geom, kinds in (("r1024k256", BALANCE_MASKS), ("r1184k256", ["prefix"]))
        for kind in kinds
        for pooled in (False, True)
    ],
)
def test_balance(runtime, geom, kind, pooled):
    """Load balancing on uneven masks; r1184 adds a partial last block, which never moves between devices."""
    case = Case(runtime, GEOMETRIES[geom])
    checked = sorted({0, 1, case.H // 2, case.H - 1})
    mask = balance_mask(case.geo, case.S, case.H, kind=kind, seed=40, heads=checked)
    r = case.run(*case.inputs(40), mask, want_dense=False, pooled=pooled)
    tag = f"balance {kind} {_mode(pooled)} {geom}"
    _check(tag, r, _density(mask, case.geo, case.S), dense_min=None, ref_min=0.999)


@pytest.mark.parametrize("pooled", [False, True], ids=["kept_only", "pooled"])
@pytest.mark.parametrize("kind", ["prefix", "causal"])
def test_balance_passes(runtime, kind, pooled):
    """Load balancing with two Q passes: swapped-in units can sit in either pass."""
    geo = ALIGNED["r1024k256"]
    case = Case(runtime, geo)
    q_blocks_per_pass = case.q_blocks_per_pass_for(2)
    mask = balance_mask(geo, case.S, case.H, kind=kind, seed=41)
    r = case.run(*case.inputs(41), mask, want_dense=False, pooled=pooled, q_blocks_per_pass=q_blocks_per_pass)
    _check(f"balance passes 2 {kind} {_mode(pooled)}", r, _density(mask, geo, case.S), dense_min=None, ref_min=0.999)


def test_balance_masks_per_call(runtime):
    """Cached program, new mask every call: the plan is per call and the fabric counters must return to zero."""
    case = Case(runtime, ALIGNED["r1024k256"])
    checked = sorted({0, 1, case.H // 2, case.H - 1})
    for call, kind in enumerate(["prefix", "random", "causal", "heavy_rows", "prefix"]):
        seed = 50 + call
        if kind == "random":
            mask = make_mask(case.geo, case.S, case.H, density=0.2, seed=seed)
        else:
            mask = balance_mask(case.geo, case.S, case.H, kind=kind, seed=seed, heads=checked)
        r = case.run(*case.inputs(seed), mask, want_dense=False, pooled=False)
        _check(f"call {call} {kind}", r, _density(mask, case.geo, case.S), dense_min=None, ref_min=0.999)


def test_balance_trace_masks(runtime):
    """Trace replay with new mask contents each replay: the plan is recomputed on device."""
    geo = ALIGNED["r1024k256"]
    case = Case(runtime, geo)
    mesh = runtime.mesh_device
    checked = sorted({0, 1, case.H // 2, case.H - 1})
    q, k, v = case.inputs(60)
    pk, pv = (pool(x, geo, case.S) for x in (k, v))
    tq = case._upload(q, case.seq_dims, dtype=case.q_dtype)
    tk, tv = (case._upload(x, case.seq_dims, dtype=case.dtype) for x in (k, v))
    masks = [
        balance_mask(geo, case.S, case.H, kind="prefix", seed=60),
        balance_mask(geo, case.S, case.H, kind="causal", seed=61),
        make_mask(geo, case.S, case.H, density=0.2, seed=62),
    ]
    t_mask = case._upload(masks[0], case.dims(0, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(case.call(tq, tk, tv, t_mask))  # compile
    ttnn.synchronize_device(mesh)
    trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
    out = case.call(tq, tk, tv, t_mask)
    ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
    try:
        for i, mask in enumerate(masks):
            host_mask = ttnn.from_torch(
                mask, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=case.mapper(case.dims(0, 1))
            )
            ttnn.copy_host_to_device_tensor(host_mask, t_mask)
            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
            sparse = ttnn.to_torch(out, mesh_composer=case.composer).float()
            ref = sparse_reference(q, k, v, mask, pk, pv, geo, case.S, case.scale, pooled=False, heads=checked)
            r = {"sparse": sparse[:, :, : geo.logical_n], "dense": None, "ref": ref[:, :, : geo.logical_n]}
            _check(f"trace replay {i}", r, _density(mask, geo, case.S), dense_min=None, ref_min=0.999)
    finally:
        ttnn.release_trace(mesh, trace_id)
        ttnn.deallocate(out)
        ttnn.deallocate(t_mask)


@pytest.mark.parametrize("geom", ["r1024k256", "r1024k512"])
def test_fresh_inputs_per_call(runtime, geom):
    """Four calls on the cached program, new inputs and masks each: catches stale K / V from a previous call."""
    case = Case(runtime, ALIGNED[geom])
    for seed in (11, 12, 13, 14):
        mask = make_mask(case.geo, case.S, case.H, density=0.2, seed=seed)
        r = case.run(*case.inputs(seed), mask, want_dense=False)
        _check(f"call {seed} {geom}", r, _density(mask, case.geo, case.S), dense_min=None, ref_min=0.999)


@pytest.mark.parametrize(
    "k_chunk, density",
    [
        (256, KEEP_ALL),
        pytest.param(256, 0.15, marks=SLOW),
        pytest.param(384, KEEP_ALL, marks=SLOW),
        pytest.param(384, 0.15, marks=SLOW),
    ],
)
def test_production_5s(runtime, k_chunk, density):
    """MiniMax-H3 at 5 s (4736 rows per device), gated on the dense accuracy floor."""
    geo = Geometry(4736, 4736 * MESH_CONFIG.sp_size, k_chunk, dense_chunks=(320, 384))
    case = Case(runtime, geo)
    mask = make_mask(geo, case.S, case.H, density=density, seed=6)
    r = case.run(*case.inputs(6), mask, want_ref="slice", dense_floor=True)
    _check_vs_dense_floor(f"5s k{k_chunk} d{density}", r, _density(mask, geo, case.S))


@pytest.mark.parametrize("passes", [2, 3])
@pytest.mark.parametrize("geom", ["r1024k256", "r1184k256"])
def test_forced_passes(runtime, geom, passes):
    """Several Q passes match one pass (not bit-identical: lazy rescaling depends on which blocks step together)."""
    geo = GEOMETRIES[geom]
    case = Case(runtime, geo)
    q_blocks_per_pass = case.q_blocks_per_pass_for(passes)
    most, _ = case.blocks_per_core()
    mask = make_mask(geo, case.S, case.H, density=0.2, seed=7)
    q, k, v = case.inputs(7)
    one = case.run(q, k, v, mask, want_dense=False, want_ref=False)
    r = case.run(q, k, v, mask, want_dense=False, q_blocks_per_pass=q_blocks_per_pass)
    p_one = _pcc(one["sparse"], r["sparse"])
    max_diff = (one["sparse"] - r["sparse"]).abs().max().item()
    logger.info(
        f"[passes {geom}] {passes} passes of <= {q_blocks_per_pass} blocks ({most} per core): pcc vs one pass "
        f"{p_one:.6f}, max |diff| {max_diff:.3e}"
    )
    _check(f"passes {passes} {geom}", r, _density(mask, geo, case.S), dense_min=None, ref_min=0.999)
    assert p_one > 0.9999, f"{passes} passes vs one pass: pcc {p_one:.6f}"


@SLOW
@pytest.mark.parametrize("density", [KEEP_ALL, 0.15])
def test_production_10s(runtime, density):
    """MiniMax-H3 at 10 s (9184 rows per device, two passes), gated on the dense accuracy floor."""
    geo = Geometry(9184, 9184 * MESH_CONFIG.sp_size, 256, dense_chunks=(256, 512))
    case = Case(runtime, geo)
    most, _ = case.blocks_per_core()
    logger.info(f"[10s] {most} Q blocks per core at most")
    mask = make_mask(geo, case.S, case.H, density=density, seed=8)
    r = case.run(*case.inputs(8), mask, want_ref="slice", dense_floor=True)
    _check_vs_dense_floor(f"10s d{density}", r, _density(mask, geo, case.S))


@SLOW
@pytest.mark.parametrize("density", [0.17])
def test_production_15s(runtime, density):
    """MiniMax-H3 at 15 s (13664 rows per device, the most resident blocks per core), gated on the dense floor."""
    geo = Geometry(13664, 13664 * MESH_CONFIG.sp_size, 256, dense_chunks=(256, 512))
    case = Case(runtime, geo)
    mask = make_mask(geo, case.S, case.H, density=density, seed=16)
    r = case.run(*case.inputs(16), mask, want_ref="slice", dense_floor=True)
    _check_vs_dense_floor(f"15s d{density}", r, _density(mask, geo, case.S))


@SLOW
@pytest.mark.parametrize("pooled", [True, False], ids=["pooled", "kept_only"])
@pytest.mark.parametrize(
    "rows, logical_n, density",
    [(4736, None, 0.15), (9184, None, 0.15), (13664, None, 0.17), (9184, 73425, 0.15), (13664, 109101, 0.17)],
    ids=["5s", "10s", "15s", "10s_h3", "15s_h3"],
)
def test_production_lofi(runtime, rows, logical_n, density, pooled):
    """LoFi with bf8 K / V and bf16 Q at the MiniMax-H3 lengths, on the sliced references. The _h3 cases use the
    packed t2va length (logical_n off a tile: the key-bias path is built too), the largest kernel build."""
    if logical_n is not None and logical_n > rows * MESH_CONFIG.sp_size:
        pytest.skip(f"the H3 length {logical_n} needs SP=8 ({MESH_CONFIG.sp_size} shards of {rows} rows)")
    geo = Geometry(rows, logical_n or rows * MESH_CONFIG.sp_size, 256)
    case = Case(runtime, geo, dtype=ttnn.bfloat8_b, lofi=True)
    mask = make_mask(geo, case.S, case.H, density=density, seed=29)
    raw = case.raw_inputs(29)
    r = case.run(*case.prepare(*raw), mask, want_dense=False, want_ref="slice", pooled=pooled)
    tag = f"lofi bf8 {_mode(pooled)} {rows} rows d{density}"
    _check(tag, r, _density(mask, geo, case.S), dense_min=None, ref_min=0.999)
    _check_lofi(tag, case, raw, mask, r, pooled, heads=[0, case.H - 1], shards=[0, case.S - 1])


# Kept blocks only (no pooled K / V): only keep-all matches dense.


@pytest.mark.parametrize("geom", list(ALIGNED))
def test_kept_only_keep_all_matches_dense(runtime, geom):
    """No pooled route and every full block kept: dense attention."""
    case = Case(runtime, ALIGNED[geom])
    mask = make_mask(case.geo, case.S, case.H, density=KEEP_ALL)
    r = case.run(*case.inputs(9), mask, pooled=False, want_ref="full" if geom == "r512k512" else True)
    _check(f"kept-only keepall {geom}", r, _density(mask, case.geo, case.S), dense_min=0.9995, ref_min=0.9995)


# More than 64 K pieces per shard: 88 pieces of 256 rows. Production size, so 7 heads per device and a sliced reference.
PIECES_88 = {"r22528k256": Geometry(22528, 22528 * MESH_CONFIG.sp_size - 100, 256)}
PIECES_88_HEADS_PER_DEVICE = 7


@pytest.mark.parametrize("density", [0.2, 0.05])
@pytest.mark.parametrize("geom", [*ALIGNED, *(pytest.param(g, marks=SLOW) for g in PIECES_88)])
def test_kept_only(runtime, geom, density):
    """No pooled route: exactly the softmax over the kept blocks (dense is logged, not gated)."""
    if geom in PIECES_88:
        case = Case(runtime, PIECES_88[geom], heads_per_device=PIECES_88_HEADS_PER_DEVICE)
    else:
        case = Case(runtime, ALIGNED[geom])
    mask = make_mask(case.geo, case.S, case.H, density=density, seed=10)
    r = case.run(*case.inputs(10), mask, pooled=False, want_ref="slice" if geom in PIECES_88 else True)
    _check(f"kept-only d{density} {geom}", r, _density(mask, case.geo, case.S), dense_min=None, ref_min=0.999)


@pytest.mark.parametrize("geom", ["r1024k256", "r1184k256"])
def test_kept_only_forced_passes(runtime, geom):
    """No pooled route, two passes: the same output as one pass and the kept-only reference."""
    geo = GEOMETRIES[geom]
    case = Case(runtime, geo)
    q_blocks_per_pass = case.q_blocks_per_pass_for(2)
    mask = make_mask(geo, case.S, case.H, density=0.2, seed=11)
    q, k, v = case.inputs(11)
    one = case.run(q, k, v, mask, want_dense=False, want_ref=False, pooled=False)
    r = case.run(q, k, v, mask, want_dense=False, q_blocks_per_pass=q_blocks_per_pass, pooled=False)
    p_one = _pcc(one["sparse"], r["sparse"])
    _check(f"kept-only passes {geom}", r, _density(mask, geo, case.S), dense_min=None, ref_min=0.999)
    assert p_one > 0.9999, f"2 passes vs one pass: pcc {p_one:.6f}"


@SLOW
@pytest.mark.parametrize("density", [0.1])
def test_production_kept_only_10s(runtime, density):
    """Kept blocks only at MiniMax-H3 10 s, gated on the dense accuracy floor."""
    geo = Geometry(9184, 9184 * MESH_CONFIG.sp_size, 256, dense_chunks=(256, 512))
    case = Case(runtime, geo)
    mask = make_mask(geo, case.S, case.H, density=density, seed=17)
    r = case.run(*case.inputs(17), mask, want_ref="slice", dense_floor=True, pooled=False)
    _check_vs_dense_floor(f"kept-only 10s d{density}", r, _density(mask, geo, case.S))


@SLOW
@pytest.mark.parametrize("pooled", [False, True], ids=["kept_only", "pooled"])
def test_production_vsa_15s(runtime, pooled):
    """VSA's 15 s 768p layout (grid 107 x 24 x 42, prefixes 512 / 1008 / 1200, 14656 rows per device), density 0.1,
    gated on the dense accuracy floor."""
    geo = Geometry(14656, 14656 * MESH_CONFIG.sp_size, 256, dense_chunks=(256, 512))
    case = Case(runtime, geo)
    counts = vsa_counts(geo, case.S, grid=(107, 24, 42), prefix=(512, 1008, 1200))
    if counts is None:
        pytest.skip(f"the VSA layout does not fit {case.S} shards of {geo.rows} rows")
    mask = make_mask(geo, case.S, case.H, density=0.1, seed=24, keep_block0=False, counts=counts)
    r = case.run(*case.inputs(24), mask, want_ref="slice", dense_floor=True, pooled=pooled, counts=counts)
    _check_vs_dense_floor(f"vsa 15s {_mode(pooled)}", r, _density(mask, geo, case.S, counts))


# fp32 DEST bars against the fp64 reference: PCC, and RMS error relative to the reference's std.
FP32_PCC_MIN = 0.99997
FP32_REL_RMSE_MAX = 0.008


def compute_config(rt, fp32):
    return ttnn.init_device_compute_kernel_config(
        rt.mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=fp32
    )


def _rel_rmse(ref, out):
    keep = ~torch.isnan(ref)
    r, o = ref[keep].double(), out[keep].double()
    return ((o - r).pow(2).mean().sqrt() / r.std()).item()


def _accuracy(tag, ref, out):
    """(PCC, relative RMS error) of out against ref, logged."""
    assert torch.isfinite(out).all(), f"{tag}: non-finite output"
    pcc, rmse = _pcc(ref, out), _rel_rmse(ref, out)
    logger.info(f"[{tag}] pcc vs reference {pcc:.7f}, rms error {100 * rmse:.3f} % of the reference's std")
    return pcc, rmse


def _check_fp32(tag, ref, out):
    pcc, rmse = _accuracy(tag, ref, out)
    assert pcc >= FP32_PCC_MIN, f"{tag}: pcc {pcc:.7f} < {FP32_PCC_MIN}"
    assert rmse <= FP32_REL_RMSE_MAX, f"{tag}: rms error {100 * rmse:.3f} % > {100 * FP32_REL_RMSE_MAX} %"


FP32_CASES = {  # id: (geometry, mask density, pooled route, passes, block_counts, heads per device)
    "keepall": ("r1024k256", KEEP_ALL, True, 1, False, HEADS_PER_DEVICE),
    "d0.2_short": ("r1024k128short", 0.2, True, 1, False, HEADS_PER_DEVICE),
    "ragged": ("r1184k256", 0.2, True, 1, False, HEADS_PER_DEVICE),
    "kept_only_k512": ("r1024k512", 0.2, False, 1, False, HEADS_PER_DEVICE),
    "counts": ("r1024k256", 0.2, False, 1, True, HEADS_PER_DEVICE),
    "passes_2": ("r1024k256", 0.2, True, 2, False, HEADS_PER_DEVICE),
    "one_head": ("r1024k256", 0.2, True, 1, False, 1),
}


@pytest.mark.parametrize("name", list(FP32_CASES))
def test_fp32_dest(runtime, name):
    """fp32 DEST across the op's features."""
    geom, density, pooled, passes, with_counts, heads_per_device = FP32_CASES[name]
    geo = GEOMETRIES[geom]
    case = Case(
        runtime, geo, heads_per_device=heads_per_device, compute_kernel_config=compute_config(runtime, fp32=True)
    )
    counts = random_counts(geo, case.S, seed=31) if with_counts else None
    mask = make_mask(geo, case.S, case.H, density=density, seed=31, keep_block0=not with_counts, counts=counts)
    r = case.run(
        *case.inputs(31),
        mask,
        want_dense=False,
        pooled=pooled,
        counts=counts,
        q_blocks_per_pass=case.q_blocks_per_pass_for(passes),
    )
    _check_fp32(f"fp32 {name}", r["ref"], r["sparse"])


def global_rows_mask(geo, S, H, global_blocks):
    """Kept-only [S, H, nb_pad, S * nb_pad] mask of full blocks: the first `global_blocks` Q blocks of every shard keep
    every block of the sequence, every other Q block only itself."""
    nb, nb_pad = geo.nb(), geo.nb_pad()
    assert geo.rows % BLOCK == 0 and geo.logical_n == S * geo.rows, "every block full"
    mask = torch.zeros(S, H, nb_pad, S * nb_pad, dtype=torch.int64)
    mask[:, :, :global_blocks] = (torch.arange(nb_pad) < nb).repeat(S).to(torch.int64)
    own = torch.arange(global_blocks, nb)
    for s in range(S):
        mask[s, :, own, s * nb_pad + own] = 1
    return mask


LONG_KEYS = 38400  # keys every global row attends to
LONG_GLOBAL_ROWS = 512  # global query rows, spread over the shards


@pytest.mark.parametrize("fp32", [False, True], ids=["bf16_dest", "fp32_dest"])
def test_long_keys(runtime, fp32):
    """Global rows over ~38k keys at HiFi4: the 16-bit DEST loses about 3 % RMS, fp32 DEST meets the fp32 bars."""
    S = MESH_CONFIG.sp_size
    rows = -(-LONG_KEYS // (S * BLOCK)) * BLOCK
    geo = Geometry(rows, S * rows, 256)
    case = Case(runtime, geo, compute_kernel_config=compute_config(runtime, fp32))
    global_blocks = max(1, LONG_GLOBAL_ROWS // (S * BLOCK))
    mask = global_rows_mask(geo, S, case.H, global_blocks)
    q, k, v = case.inputs(30)
    out = case.run(q, k, v, mask, want_dense=False, want_ref=False, pooled=False)["sparse"]
    heads = [0, case.H - 1]
    idx = torch.cat([s * rows + torch.arange(global_blocks * BLOCK) for s in range(S)])
    ref = torch.stack(
        [
            torch.softmax((q[0, h, idx].double() @ k[0, h].double().T) * case.scale, dim=1) @ v[0, h].double()
            for h in heads
        ]
    )
    tag = f"long keys {'fp32' if fp32 else 'bf16'} DEST: {idx.numel()} rows x {geo.logical_n} keys"
    if fp32:
        _check_fp32(tag, ref, out[0, heads][:, idx])
    else:
        pcc, _ = _accuracy(tag, ref, out[0, heads][:, idx])
        assert pcc > 0.999, f"{tag}: pcc {pcc:.7f}"


# One invalid argument per call: the op rejects it before running (TT_FATAL raises RuntimeError).
INVALID = {  # id: (the one invalid argument, the TT_FATAL text it must raise)
    "block_size_32": (dict(block_size=32), "block_size must be a multiple of 64"),
    "block_size_96": (dict(block_size=96), "block_size must be a multiple of 64"),
    "block_size_192": (dict(block_size=192), "block_size 192 is not 64, 128 or 256"),
    "block_size_128_pooled": (dict(block_size=128, pooled=ttnn.bfloat16), "needs kept-blocks-only attention"),
    "pooled_k_only": (dict(pooled="k_only"), "pooled_k and pooled_v must be passed together"),
    "pooled_bf8": (dict(pooled=ttnn.bfloat8_b), "pooled_k / pooled_v must be tile in the dtype of k / v"),
    "q_bf8_kv_bf16": (dict(q_dtype=ttnn.bfloat8_b), "q must be bf16 or the dtype of k / v"),
    "mask_int32": (dict(mask_dtype=(ttnn.int32, torch.int32)), "block_mask must be uint32 row-major"),
    "mask_bf16": (dict(mask_dtype=(ttnn.bfloat16, torch.bfloat16)), "block_mask must be uint32 row-major"),
    "mask_width": (dict(mask_extra=16), "block_mask width"),
    "counts_shape": (dict(counts_rows=2), "block_counts must be"),
    "gqa": (dict(kv_heads=HEADS_PER_DEVICE * MESH_CONFIG.tp_size // 2), "supports MHA only"),
    "scale_0": (dict(scale=0.0), "scale must be finite and positive"),
    "scale_neg": (dict(scale=-1.0), "scale must be finite and positive"),
    "q_blocks_per_pass_0": (dict(q_blocks_per_pass=0), "q_blocks_per_pass must be in"),
    "q_blocks_per_pass_33": (dict(q_blocks_per_pass=33), "q_blocks_per_pass must be in"),
    "batch_2": (dict(batch=2), "batch 1 only"),
    "fp32_fast_exp": (dict(fp32=True, exp_approx_mode=True), "with fp32_dest_acc_en uses the accurate exponential"),
    "fp32_head_dim_160": (dict(fp32=True, head_dim=160), "head_dim 160 must be a multiple of 2 tiles"),
    "k_chunk_unset_pooled_tensor": (
        dict(k_chunk_size=None, pooled=ttnn.bfloat16, length_tensor=True),
        r"k_chunk_size unset \(derived per call\) needs kept-blocks-only attention",
    ),
    "k_pieces_129": (dict(rows=129 * BLOCK, k_chunk_size=BLOCK), r"at most 128 K pieces per shard \(129 given\)"),
}


@pytest.mark.parametrize("bad", list(INVALID))
def test_invalid_args(runtime, expect_error, bad):
    """The op rejects one invalid argument (on an otherwise valid kept-only call) with its own check's error."""
    spec, message = INVALID[bad]
    spec = dict(spec)
    geo = ALIGNED["r512k512"]
    if "rows" in spec:
        rows = spec.pop("rows")
        geo = Geometry(rows, rows * MESH_CONFIG.sp_size, geo.k_chunk)
    case = Case(runtime, geo)
    geo, S, H = case.geo, case.S, case.H
    batch, kv_heads, n, d = spec.pop("batch", 1), spec.pop("kv_heads", H), S * geo.rows, spec.pop("head_dim", D)
    q = case._upload(torch.zeros(batch, H, n, d), case.seq_dims, dtype=spec.pop("q_dtype", ttnn.bfloat16))
    k, v = (case._upload(torch.zeros(batch, kv_heads, n, d), case.seq_dims) for _ in range(2))
    bufs = {
        f"persistent_output_buffer_{x}": case._upload(torch.zeros(batch, kv_heads, n, d), case.dims(None, 1))
        for x in "kv"
    }
    mask = torch.nn.functional.pad(make_mask(geo, S, H, density=KEEP_ALL), (0, spec.pop("mask_extra", 0)))
    t_dtype, torch_dtype = spec.pop("mask_dtype", (ttnn.uint32, mask.dtype))
    t_mask = case._upload(mask.to(torch_dtype), case.dims(0, 1), dtype=t_dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
    pooled = spec.pop("pooled", None)
    pk = pv = None
    if pooled is not None:
        dtype = ttnn.bfloat16 if pooled == "k_only" else pooled
        pk = case._upload(torch.zeros(1, H, S * geo.nb_pad(), d), case.dims(None, 1), dtype=dtype)
        pv = None if pooled == "k_only" else pk
    if "k_chunk_size" in spec:
        spec["program_config"] = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=BLOCK,
            k_chunk_size=spec.pop("k_chunk_size"),
            exp_approx_mode=False,
        )
    if spec.pop("length_tensor", False):
        spec["logical_n_tensor"] = case.length_tensor(geo.logical_n)
    if "counts_rows" in spec:
        counts = torch.full((1, 1, spec.pop("counts_rows"), S * geo.nb_pad()), BLOCK, dtype=torch.int32)
        spec["block_counts"] = case._upload(
            counts, case.dims(None, None), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
    if spec.pop("fp32", False):
        spec["compute_kernel_config"] = compute_config(runtime, fp32=True)
    if "exp_approx_mode" in spec:
        spec["program_config"] = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=BLOCK,
            k_chunk_size=geo.k_chunk,
            exp_approx_mode=spec.pop("exp_approx_mode"),
        )
    with expect_error(RuntimeError, message):
        case.call(q, k, v, t_mask, pk, pv, **bufs, **spec)


# block_size F x 64: a mask entry per F x F blocks (VSA's 128- / 256-token tiles), checked bit for bit against
# block_size 64 on the same mask expanded to blocks.
def factor_inputs(geo, S, H, factor, *, structure, counts, seed):
    """(coarse mask, its expansion to blocks, block_counts or None) for block_size `factor` x 64: [S, H, words,
    S * words] with words = round_up(ceil(nb / factor), 32) entries per shard, i.e. words * factor blocks per shard.
    prefix: the first two entry rows of shard 0 keep everything (dense rows the load balancing spreads)."""
    words = _pad32(-(-geo.nb() // factor))
    g = torch.Generator().manual_seed(seed)
    coarse = (torch.rand(S, H, words, S * words, generator=g) < 0.2).to(torch.int64)
    if structure == "prefix":
        coarse[0, :, :2] = 1
    fine = coarse.repeat_interleave(factor, dim=2).repeat_interleave(factor, dim=3)
    given = None
    if counts:
        given = torch.zeros(S, words * factor, dtype=torch.int64)
        given[:, : geo.nb_pad()] = random_counts(geo, S, seed=seed).reshape(S, geo.nb_pad())
        given = given.reshape(-1)
    return coarse, fine, given


def run_factor(case, q, k, v, mask, given, factor, **kwargs):
    """The kept-only op at block_size `factor` x 64, its output to logical_n."""
    t_mask = case._upload(mask, case.dims(0, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    t_counts = (
        None
        if given is None
        else case._upload(
            given.reshape(1, 1, 1, -1), case.dims(None, None), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
    )
    tq, tk, tv = (case._upload(x, case.seq_dims) for x in (q, k, v))
    out = case.call(tq, tk, tv, t_mask, block_counts=t_counts, block_size=factor * BLOCK, **kwargs)
    return ttnn.to_torch(out, mesh_composer=case.composer).float()[:, :, : case.geo.logical_n]


@pytest.mark.parametrize("factor", [2, 4])
@pytest.mark.parametrize("structure", ["random", "prefix"])
@pytest.mark.parametrize("counts", [False, True], ids=["geometric", "block_counts"])
@pytest.mark.parametrize("geom", ["r1024k256", "r1184k256"])
def test_block_size(runtime, geom, counts, structure, factor):
    """A mask entry per factor x factor blocks equals factor 1 on the mask expanded to blocks, bit for bit."""
    case = Case(runtime, GEOMETRIES[geom])
    S = case.S
    coarse, fine, given = factor_inputs(case.geo, S, case.H, factor, structure=structure, counts=counts, seed=51)
    q, k, v = case.inputs(51)
    out = run_factor(case, q, k, v, coarse, given, factor)
    want = run_factor(case, q, k, v, fine, given, 1)
    diff = (out - want).abs().max().item()
    logger.info(f"[block_size {factor * BLOCK} {geom} {structure}] max |diff| to factor 1 {diff:.3e}")
    assert torch.equal(out, want), f"max |diff| to factor 1 {diff:.3e}"


@pytest.mark.parametrize("factor", [2, 4])
@pytest.mark.parametrize("counts", [False, True], ids=["geometric", "block_counts"])
def test_dynamic_local_n_block_size(runtime, counts, factor):
    """Runtime rows with a mask entry per factor x factor blocks: several row counts on one cached program, each
    bit-identical to factor 1 on the expanded mask (also runtime rows)."""
    case = _dynamic_case(runtime)
    S, dev = case.S, runtime.mesh_device
    capacity = factor_inputs(DYNAMIC_CAPACITY, S, case.H, factor, structure="prefix", counts=False, seed=0)[0]
    t_len = case.length_tensor(DYNAMIC_LENGTHS[0][1])
    placeholder = S * DYNAMIC_CAPACITY.rows
    dev.clear_program_cache()
    added = []
    for rows, n in DYNAMIC_LENGTHS:
        case.geo = geo = Geometry(rows, n, DYNAMIC_CAPACITY.k_chunk)
        coarse, fine, given = factor_inputs(geo, S, case.H, factor, structure="prefix", counts=counts, seed=rows)
        assert coarse.shape == capacity.shape, (coarse.shape, capacity.shape)
        q, k, v = case.inputs(rows)
        ttnn.copy_host_to_device_tensor(case.length_tensor(n, on_device=False), t_len)
        before = dev.num_program_cache_entries()
        out = run_factor(case, q, k, v, coarse, given, factor, logical_n=placeholder, logical_n_tensor=t_len)
        added.append(dev.num_program_cache_entries() - before)
        want = run_factor(case, q, k, v, fine, given, 1, logical_n=placeholder, logical_n_tensor=t_len)
        diff = (out - want).abs().max().item()
        logger.info(f"[runtime rows block_size {factor * BLOCK}] rows {rows}: max |diff| to factor 1 {diff:.3e}")
        assert torch.equal(out, want), f"rows {rows}: max |diff| to factor 1 {diff:.3e}"
    assert added[1:] == [0] * (len(added) - 1), f"program cache entries added per call {added}"


# Runtime logical length (logical_n_tensor): per geometry, three lengths of the same padded shape - the full length, one
# ending mid-tile, and one leaving the last shard empty (also mid-tile).
RUNTIME_LEN_GEOMETRIES = {"r1024k256": ALIGNED["r1024k256"], "r1184k512": RAGGED["r1184k512"]}


def _runtime_lengths(geo, S):
    full = S * geo.rows
    return [full, full - 472, (S - 1) * geo.rows - 40]


@pytest.mark.parametrize("counts", [False, True], ids=["geometric", "block_counts"])
@pytest.mark.parametrize("geom", list(RUNTIME_LEN_GEOMETRIES))
def test_runtime_len_one_program(runtime, geom, counts):
    """logical_n_tensor: three lengths of one padded shape run on ONE cached program (the host logical_n a fixed
    placeholder), each bit-identical to the per-length program without the tensor. block_counts: the length words
    follow the counts table in the counts page, and the counts are capped by the live length."""
    base = RUNTIME_LEN_GEOMETRIES[geom]
    case = Case(runtime, base)
    S = case.S
    lengths = _runtime_lengths(base, S)
    given_counts = random_counts(base, S, seed=41) if counts else None
    q, k, v = case.inputs(41)
    masks = [
        make_mask(replace(base, logical_n=n), S, case.H, density=0.2, seed=41, counts=given_counts) for n in lengths
    ]

    dev = runtime.mesh_device
    dev.clear_program_cache()
    refs = []
    start = dev.num_program_cache_entries()
    for n, mask in zip(lengths, masks):
        case.geo = replace(base, logical_n=n)
        refs.append(case.run(q, k, v, mask, want_dense=False, want_ref=False, counts=given_counts)["sparse"])
    tag = f"runtime_len {geom} {'block_counts' if counts else 'geometric'}"
    logger.info(f"[{tag}] without the tensor: {dev.num_program_cache_entries() - start} new programs")

    t_len = case.length_tensor(lengths[0])
    # An earlier test may have built the tensor's program for this shape (the length is not keyed).
    dev.clear_program_cache()
    added = []
    for i, (n, mask) in enumerate(zip(lengths, masks)):
        case.geo = replace(base, logical_n=n)
        ttnn.copy_host_to_device_tensor(case.length_tensor(n, on_device=False), t_len)
        before = dev.num_program_cache_entries()
        got = case.run(
            q,
            k,
            v,
            mask,
            want_dense=False,
            want_ref=False,
            counts=given_counts,
            logical_n_tensor=t_len,
            host_logical_n=lengths[0],
        )["sparse"]
        added.append(dev.num_program_cache_entries() - before)
        same = torch.equal(got, refs[i])
        diff = (got - refs[i]).abs().max().item()
        logger.info(f"[{tag}] logical_n {n}: new programs {added[-1]}, bit-identical {same}, max |diff| {diff:.3e}")
        assert same, f"logical_n {n}: differs from the per-length program, max |diff| {diff:.3e}"
    assert added == [1, 0, 0], f"program cache entries added per call {added}: expected one program for every length"


def test_runtime_len_trace_replay(runtime):
    """One trace captured at one length, replayed at others with only the inputs and logical_n_tensor rewritten in
    place: each replay bit-identical to the per-length program without the tensor."""
    base = RUNTIME_LEN_GEOMETRIES["r1184k512"]
    case = Case(runtime, base)
    S = case.S
    dev = runtime.mesh_device
    lengths = _runtime_lengths(base, S)
    q, k, v = case.inputs(43)
    per_len = []
    refs = []
    for n in lengths:
        case.geo = geo = replace(base, logical_n=n)
        mask = make_mask(geo, S, case.H, density=0.2, seed=43)
        pooled = [case.quantize(pool(x, geo, S)) for x in (k, v)]
        per_len.append((mask, pooled))
        refs.append(case.run(q, k, v, mask, want_dense=False, want_ref=False)["sparse"])

    tq, tk, tv = (case._upload(x, case.seq_dims) for x in (q, k, v))
    mask_args = (case.dims(0, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    t_mask = case._upload(per_len[0][0], *mask_args)
    t_pk, t_pv = (case._upload(x, case.dims(None, 1)) for x in per_len[0][1])
    t_len = case.length_tensor(lengths[0])

    def call():
        return case.call(tq, tk, tv, t_mask, t_pk, t_pv, logical_n=lengths[0], logical_n_tensor=t_len)

    ttnn.deallocate(call())
    ttnn.synchronize_device(dev)
    trace_id = ttnn.begin_trace_capture(dev, cq_id=0)
    out = call()
    ttnn.end_trace_capture(dev, trace_id, cq_id=0)
    ttnn.synchronize_device(dev)
    try:
        for i in [1, 2, 0, 2, 1]:
            n = lengths[i]
            mask, (pk, pv) = per_len[i]
            ttnn.copy_host_to_device_tensor(case._upload(mask, *mask_args, on_device=False), t_mask)
            ttnn.copy_host_to_device_tensor(case._upload(pk, case.dims(None, 1), on_device=False), t_pk)
            ttnn.copy_host_to_device_tensor(case._upload(pv, case.dims(None, 1), on_device=False), t_pv)
            ttnn.copy_host_to_device_tensor(case.length_tensor(n, on_device=False), t_len)
            ttnn.execute_trace(dev, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(out, mesh_composer=case.composer).float()[:, :, :n]
            same = torch.equal(got, refs[i])
            diff = (got - refs[i]).abs().max().item()
            logger.info(
                f"[runtime_len trace] replay at logical_n {n} (captured at {lengths[0]}): bit-identical {same}, "
                f"max |diff| {diff:.3e}"
            )
            assert same, f"replay at logical_n {n}: max |diff| {diff:.3e}"
    finally:
        ttnn.release_trace(dev, trace_id)


# Runtime rows (logical_n_tensor, the op's dynamic_local_n mode): the per-device rows are a runtime quantity. The
# gathered buffers hold DYNAMIC_CAPACITY rows per device and every row count below shares its nb_pad (32), so one mask
# layout serves the runtime-rows program and the per-shape one. (rows, logical_n): a ragged last block at the capacity,
# a logical_n off a tile, and a short shard set.
DYNAMIC_CAPACITY = Geometry(1184, 1184 * MESH_CONFIG.sp_size, 256)
DYNAMIC_LENGTHS = [
    (1184, 1184 * MESH_CONFIG.sp_size),
    (640, 640 * MESH_CONFIG.sp_size),
    (1024, 1024 * MESH_CONFIG.sp_size - 40),
]


def _dynamic_case(runtime, capacity=DYNAMIC_CAPACITY, lengths=DYNAMIC_LENGTHS, heads_per_device=HEADS_PER_DEVICE):
    """A case whose gathered buffers hold `capacity` rows per device, every row count of `lengths` at its nb_pad."""
    case = Case(runtime, capacity, heads_per_device=heads_per_device)
    for rows, _ in lengths:
        assert Geometry(rows, 1, capacity.k_chunk).nb_pad() == capacity.nb_pad(), rows
    return case


# The same at more than 64 K pieces per shard (88, 81 and 84 of 256 rows), kept blocks only and one pass (production
# size: a sliced reference).
PIECES_88_LENGTHS = [
    (22528, 22528 * MESH_CONFIG.sp_size - 100),
    (20608, 20608 * MESH_CONFIG.sp_size - 40),
    (21504, 21504 * MESH_CONFIG.sp_size),
]


@pytest.mark.parametrize("capacity", ["r1184k256", *(pytest.param(g, marks=SLOW) for g in PIECES_88)])
@pytest.mark.parametrize("pooled", [False, True], ids=["kept_only", "pooled"])
@pytest.mark.parametrize("passes", [1, 2], ids=["one_pass", "two_passes"])
@pytest.mark.parametrize("counts", [False, True], ids=["geometric", "block_counts"])
def test_dynamic_local_n_one_program(runtime, counts, passes, pooled, capacity):
    """Runtime rows: several row counts of one gathered capacity run on ONE cached program, each bit-identical to the
    program built at that row count (a cache miss there) and matching the reference; the difference to the per-shape
    program without the tensor is logged (both balance load; their pass split can differ, which reorders the steps'
    accumulation). two_passes: at most 2 Q blocks per core per pass, so the busiest core's pass count differs per row
    count."""
    big = capacity in PIECES_88
    if big and (pooled or passes == 2):
        pytest.skip("more than 64 K pieces: kept blocks only, one pass")
    capacity_geo, lengths = (PIECES_88[capacity], PIECES_88_LENGTHS) if big else (DYNAMIC_CAPACITY, DYNAMIC_LENGTHS)
    case = _dynamic_case(runtime, capacity_geo, lengths, PIECES_88_HEADS_PER_DEVICE if big else HEADS_PER_DEVICE)
    tag = f"runtime rows {capacity} {'block_counts' if counts else 'geometric'} {passes} pass(es) {_mode(pooled)}"
    counts_for = (lambda geo, S: vsa_counts(geo, S, grid=(8, 8, 16), prefix=(300,))) if counts else None
    _check_one_program(
        case,
        lengths,
        tag,
        counts_for=counts_for,
        pooled=pooled,
        q_blocks_per_pass=2 if passes == 2 else None,
        want_ref="slice" if big else True,
    )


def _check_one_program(case, lengths, tag, *, counts_for, pooled, q_blocks_per_pass=None, want_ref=True):
    """Every (rows, logical_n) of `lengths` on ONE runtime-rows program, each bit-identical to the program built at
    that row count and matching the reference. counts_for(geo, S): the block_counts input, or None."""
    capacity_geo = case.geo
    S, dev = case.S, case.rt.mesh_device
    t_len = case.length_tensor(lengths[0][1])

    def run(i, tensor=True, **kwargs):
        geo, q, k, v, mask, given = inputs[i]
        case.geo = geo
        ttnn.copy_host_to_device_tensor(case.length_tensor(geo.logical_n, on_device=False), t_len)
        return case.run(
            q,
            k,
            v,
            mask,
            want_dense=False,
            pooled=pooled,
            counts=given,
            logical_n_tensor=t_len if tensor else None,
            q_blocks_per_pass=q_blocks_per_pass,
            **kwargs,
        )

    inputs = []
    for rows, n in lengths:
        geo = Geometry(rows, n, capacity_geo.k_chunk)
        given = counts_for(geo, S) if counts_for else None
        mask = make_mask(geo, S, case.H, density=0.2, seed=rows, keep_block0=counts_for is None, counts=given)
        case.geo = geo
        inputs.append((geo, *case.inputs(rows), mask, given))
    static = [run(i, tensor=False, want_ref=False)["sparse"] for i in range(len(inputs))]
    fresh = []
    for i in range(len(inputs)):
        dev.clear_program_cache()
        fresh.append(run(i, want_ref=False)["sparse"])

    dev.clear_program_cache()
    added = []
    for i in [0, 1, 2, 1, 0]:
        geo, _, _, _, mask, given = inputs[i]
        before = dev.num_program_cache_entries()
        r = run(i, host_logical_n=S * capacity_geo.rows, want_ref=want_ref)
        added.append(dev.num_program_cache_entries() - before)
        same = torch.equal(r["sparse"], fresh[i])
        diff = (r["sparse"] - fresh[i]).abs().max().item()
        static_diff = (r["sparse"] - static[i]).abs().max().item()
        logger.info(
            f"[{tag}] rows {geo.rows} logical_n {geo.logical_n}: new programs {added[-1]}, bit-identical to the "
            f"program built at these rows {same} (max |diff| {diff:.3e}), max |diff| to the per-shape program "
            f"without the tensor {static_diff:.3e}"
        )
        _check(f"{tag} rows {geo.rows}", r, _density(mask, geo, S, given), dense_min=None, ref_min=0.999)
        assert same, f"rows {geo.rows}: differs from the program built at these rows, max |diff| {diff:.3e}"
    assert added == [1, 0, 0, 0, 0], f"program cache entries added per call {added}: expected one program in all"


# A capacity with fewer Q blocks than cores (4 blocks x 14 heads per device): one resident Q block per core and pass.
ONE_SLOT_CAPACITY = Geometry(256, 256 * MESH_CONFIG.sp_size, 256)
ONE_SLOT_LENGTHS = [(rows, rows * MESH_CONFIG.sp_size) for rows in (256, 128, 64)]


@pytest.mark.parametrize("counts", [False, True], ids=["geometric", "block_counts"])
def test_dynamic_local_n_one_slot_capacity(runtime, counts):
    """Runtime rows at a capacity that gives every core at most one Q block: the CBs hold one slot, which is enough."""
    case = _dynamic_case(runtime, ONE_SLOT_CAPACITY, ONE_SLOT_LENGTHS)
    tag = f"one-slot capacity {'block_counts' if counts else 'geometric'}"
    counts_for = (lambda geo, S: random_counts(geo, S, seed=geo.rows)) if counts else None
    _check_one_program(case, ONE_SLOT_LENGTHS, tag, counts_for=counts_for, pooled=False)


def test_dynamic_local_n_balance(runtime):
    """Runtime rows with dense prefix rows (the uneven load balancing evens out): several row counts on one cached
    program, each matching the per-shape program without the tensor (the same balanced plan) and the reference."""
    case = _dynamic_case(runtime)
    S, dev = case.S, runtime.mesh_device
    t_len = case.length_tensor(DYNAMIC_LENGTHS[0][1])
    inputs = []
    for rows, n in DYNAMIC_LENGTHS:
        geo = Geometry(rows, n, DYNAMIC_CAPACITY.k_chunk)
        mask = balance_mask(geo, S, case.H, kind="prefix", seed=rows, dense_blocks=4)
        case.geo = geo
        inputs.append((geo, *case.inputs(rows), mask))

    def run(i, tensor=True, **kwargs):
        geo, q, k, v, mask = inputs[i]
        case.geo = geo
        ttnn.copy_host_to_device_tensor(case.length_tensor(geo.logical_n, on_device=False), t_len)
        return case.run(
            q, k, v, mask, want_dense=False, pooled=False, logical_n_tensor=t_len if tensor else None, **kwargs
        )

    static = [run(i, tensor=False, want_ref=False)["sparse"] for i in range(len(inputs))]
    dev.clear_program_cache()
    added = []
    for i in [0, 1, 2, 0]:
        geo, *_, mask = inputs[i]
        before = dev.num_program_cache_entries()
        r = run(i, host_logical_n=S * DYNAMIC_CAPACITY.rows)
        added.append(dev.num_program_cache_entries() - before)
        diff = (r["sparse"] - static[i]).abs().max().item()
        tag = f"runtime rows balance prefix rows {geo.rows}"
        logger.info(f"[{tag}] max |diff| to the per-shape program without the tensor {diff:.3e}")
        _check(tag, r, _density(mask, geo, S), dense_min=None, ref_min=0.999)
        assert torch.equal(r["sparse"], static[i]), f"rows {geo.rows}: max |diff| to the per-shape program {diff:.3e}"
    assert added == [1, 0, 0, 0], f"program cache entries added per call {added}: expected one program in all"


@SLOW
def test_dynamic_local_n_balance_bound(runtime):
    """Runtime rows with a capacity past the balance kernel's bounds (7 heads per device: 332 Q blocks per head): a call
    within them is balanced and a call beyond them keeps its static split, on one cached program, each bit-identical
    to the per-shape program without the tensor (which balances the first and not the second). Production size:
    checked against the device op only."""
    capacity = Geometry(22528, 22528 * MESH_CONFIG.sp_size, 512)
    case = Case(runtime, capacity, heads_per_device=7)
    S, dev = case.S, runtime.mesh_device
    lengths = [(22528, 22528 * S - 100), (20608, 20608 * S - 40)]
    t_len = case.length_tensor(lengths[0][1])
    inputs = []
    for rows, n in lengths:
        geo = Geometry(rows, n, capacity.k_chunk)
        assert geo.nb_pad() == capacity.nb_pad(), rows
        mask = balance_mask(geo, S, case.H, kind="prefix", seed=rows, dense_blocks=8)
        case.geo = geo
        inputs.append((geo, *case.inputs(rows), mask))

    def run(i, tensor=True, **kwargs):
        geo, q, k, v, mask = inputs[i]
        case.geo = geo
        ttnn.copy_host_to_device_tensor(case.length_tensor(geo.logical_n, on_device=False), t_len)
        return case.run(
            q,
            k,
            v,
            mask,
            want_dense=False,
            want_ref=False,
            pooled=False,
            logical_n_tensor=t_len if tensor else None,
            **kwargs,
        )["sparse"]

    static = [run(i, tensor=False) for i in range(len(inputs))]
    dev.clear_program_cache()
    added = []
    for i in [0, 1, 0]:
        before = dev.num_program_cache_entries()
        out = run(i, host_logical_n=S * capacity.rows)
        added.append(dev.num_program_cache_entries() - before)
        diff = (out - static[i]).abs().max().item()
        logger.info(
            f"[runtime rows balance bound] rows {inputs[i][0].rows}: max |diff| to the per-shape program {diff:.3e}"
        )
        assert torch.isfinite(out).all()
        assert torch.equal(out, static[i]), f"rows {inputs[i][0].rows}: max |diff| to the per-shape program {diff:.3e}"
    assert added == [1, 0, 0], f"program cache entries added per call {added}: expected one program in all"


def test_dynamic_local_n_trace_replay(runtime):
    """Runtime rows: a trace captured at one row count below the capacity replays with the inputs and logical_n_tensor
    rewritten in place, each replay bit-identical to the per-shape program without the tensor at that length. (The rows
    themselves are fixed in a trace: its runtime args are recorded.)"""
    case = _dynamic_case(runtime)
    S, dev = case.S, runtime.mesh_device
    rows = 1024
    lengths = [S * rows, S * rows - 472, (S - 1) * rows - 40]
    case.geo = Geometry(rows, lengths[0], DYNAMIC_CAPACITY.k_chunk)
    q, k, v = case.inputs(47)
    masks, refs = [], []
    for n in lengths:
        case.geo = geo = Geometry(rows, n, DYNAMIC_CAPACITY.k_chunk)
        masks.append(make_mask(geo, S, case.H, density=0.2, seed=47))
        refs.append(case.run(q, k, v, masks[-1], want_dense=False, want_ref=False, pooled=False)["sparse"])

    tq, tk, tv = (case._upload(x, case.seq_dims) for x in (q, k, v))
    mask_args = (case.dims(0, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    t_mask = case._upload(masks[0], *mask_args)
    t_len = case.length_tensor(lengths[0])

    def call():
        return case.call(tq, tk, tv, t_mask, logical_n=lengths[0], logical_n_tensor=t_len)

    ttnn.deallocate(call())
    ttnn.synchronize_device(dev)
    trace_id = ttnn.begin_trace_capture(dev, cq_id=0)
    out = call()
    ttnn.end_trace_capture(dev, trace_id, cq_id=0)
    ttnn.synchronize_device(dev)
    try:
        for i in [1, 2, 0, 2, 1]:
            n = lengths[i]
            ttnn.copy_host_to_device_tensor(case._upload(masks[i], *mask_args, on_device=False), t_mask)
            ttnn.copy_host_to_device_tensor(case.length_tensor(n, on_device=False), t_len)
            ttnn.execute_trace(dev, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(out, mesh_composer=case.composer).float()[:, :, :n]
            same = torch.equal(got, refs[i])
            diff = (got - refs[i]).abs().max().item()
            logger.info(f"[runtime rows trace] replay at logical_n {n}: bit-identical {same}, max |diff| {diff:.3e}")
            assert same, f"replay at logical_n {n}: max |diff| {diff:.3e}"
    finally:
        ttnn.release_trace(dev, trace_id)


# k_chunk_size unset (None): the op derives the K chunk, the smallest multiple of the block that keeps a shard within
# 128 pieces, at least 256 rows (sparse_ring_k_chunk.hpp). Without logical_n_tensor from the per-device rows on the
# host; with it per call on device from the call's rows, under the gathered capacity's chunk (the ceiling).
def derived_k_chunk(rows):
    return max(256, -(-rows // (128 * BLOCK)) * BLOCK)


# Rows per device whose derived chunks are 256 (51, 88 and 128 pieces) and 320 (104 pieces), and a capacity whose
# ceiling is 320. Seven heads per device (2 would need more group-delivery rectangles than the factory allows).
DERIVED_ROWS = [12928, 22528, 32768, 33152]
DERIVED_CAPACITY = Geometry(33152, 33152 * MESH_CONFIG.sp_size, None)
DERIVED_HEADS_PER_DEVICE = 7


def _capacity_mask(mask, geo, capacity, S):
    """`mask` laid out at the capacity's nb_pad (the runtime-rows layout): a shard's blocks past geo's are padding."""
    nb, cap = geo.nb_pad(), capacity.nb_pad()
    out = torch.zeros(S, mask.shape[1], cap, S * cap, dtype=mask.dtype)
    for s in range(S):
        out[:, :, :nb, s * cap : s * cap + nb] = mask[:, :, :, s * nb : (s + 1) * nb]
    return out


def run_kept_only(case, q, k, v, mask, k_chunk, **kwargs):
    """The kept-only op at k_chunk_size `k_chunk` (None: derived) on the given mask, its output to logical_n."""
    config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=case.rt.sdpa_compute_grid,
        q_chunk_size=BLOCK,
        k_chunk_size=k_chunk,
        exp_approx_mode=False,
    )
    t_mask = case._upload(mask, case.dims(0, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    tq, tk, tv = (case._upload(x, case.seq_dims) for x in (q, k, v))
    out = case.call(tq, tk, tv, t_mask, program_config=config, **kwargs)
    return ttnn.to_torch(out, mesh_composer=case.composer).float()[:, :, : case.geo.logical_n]


@SLOW
def test_derived_k_chunk_fixed_length(runtime):
    """Without logical_n_tensor, k_chunk_size None is the explicit program at the derived chunk, bit for bit, on its
    own program cache entry."""
    case = Case(runtime, DERIVED_CAPACITY, heads_per_device=DERIVED_HEADS_PER_DEVICE)
    S, dev = case.S, runtime.mesh_device
    for rows in DERIVED_ROWS:
        case.geo = geo = Geometry(rows, rows * S - 40, None)
        mask = make_mask(geo, S, case.H, density=0.2, seed=rows)
        q, k, v = case.inputs(rows)
        before = dev.num_program_cache_entries()
        derived = run_kept_only(case, q, k, v, mask, None)
        explicit = run_kept_only(case, q, k, v, mask, derived_k_chunk(rows))
        added = dev.num_program_cache_entries() - before
        diff = (derived - explicit).abs().max().item()
        logger.info(f"[derived k_chunk fixed] rows {rows} (chunk {derived_k_chunk(rows)}): max |diff| {diff:.3e}")
        assert torch.equal(derived, explicit), f"rows {rows}: max |diff| {diff:.3e}"
        assert added == 2, f"rows {rows}: {added} programs for None and the explicit chunk, expected 2"


@pytest.mark.parametrize("shape", ["dynamic_capacity", pytest.param("production", marks=SLOW)])
def test_derived_k_chunk_one_program(runtime, shape):
    """With logical_n_tensor, k_chunk_size None: one program at a capacity serves row counts of different derived
    chunks (production: 256 and 320 under a ceiling of 320), each bit-identical to the fixed-length program
    at the explicit derived chunk; no program is added after the first call."""
    if shape == "production":
        capacity, heads = DERIVED_CAPACITY, DERIVED_HEADS_PER_DEVICE
        lengths = [(rows, rows * MESH_CONFIG.sp_size - 40) for rows in DERIVED_ROWS]
    else:
        capacity, heads = DYNAMIC_CAPACITY, HEADS_PER_DEVICE
        lengths = DYNAMIC_LENGTHS
    case = Case(runtime, capacity, heads_per_device=heads)
    S, dev = case.S, runtime.mesh_device
    t_len = case.length_tensor(lengths[0][1])
    inputs = []
    for rows, n in lengths:
        geo = Geometry(rows, n, None)
        mask = make_mask(geo, S, case.H, density=0.2, seed=rows)
        case.geo = geo
        inputs.append((geo, case.inputs(rows), mask))
    fixed = []
    for geo, qkv, mask in inputs:
        case.geo = geo
        fixed.append(run_kept_only(case, *qkv, mask, derived_k_chunk(geo.rows)))

    dev.clear_program_cache()
    added = []
    for geo, qkv, mask in inputs:
        case.geo = geo
        ttnn.copy_host_to_device_tensor(case.length_tensor(geo.logical_n, on_device=False), t_len)
        before = dev.num_program_cache_entries()
        out = run_kept_only(
            case,
            *qkv,
            _capacity_mask(mask, geo, capacity, S),
            None,
            logical_n=S * capacity.rows,
            logical_n_tensor=t_len,
        )
        added.append(dev.num_program_cache_entries() - before)
        want = fixed[len(added) - 1]
        diff = (out - want).abs().max().item()
        logger.info(
            f"[derived k_chunk one program {shape}] rows {geo.rows} (chunk {derived_k_chunk(geo.rows)}, ceiling "
            f"{derived_k_chunk(capacity.rows)}): new programs {added[-1]}, max |diff| to the fixed-length program "
            f"{diff:.3e}"
        )
        assert torch.equal(out, want), f"rows {geo.rows}: max |diff| to the fixed-length program {diff:.3e}"
    assert added[1:] == [0] * (len(added) - 1), f"program cache entries added per call {added}"


@SLOW
def test_derived_k_chunk_trace_replay(runtime):
    """With logical_n_tensor, k_chunk_size None: a trace captured at a row count whose derived chunk (256) is below the
    ceiling (320) replays with new lengths written into the tensor, each replay bit-identical to the eager call at that
    length. (A trace fixes the rows, so the derived chunk with them.)"""
    capacity = DERIVED_CAPACITY
    case = Case(runtime, capacity, heads_per_device=DERIVED_HEADS_PER_DEVICE)
    S, dev = case.S, runtime.mesh_device
    rows = DERIVED_ROWS[0]
    assert derived_k_chunk(rows) < derived_k_chunk(capacity.rows)
    lengths = [S * rows, S * rows - 472, (S - 1) * rows - 40]
    case.geo = Geometry(rows, lengths[0], None)
    q, k, v = case.inputs(53)
    masks = [
        _capacity_mask(make_mask(Geometry(rows, n, None), S, case.H, density=0.2, seed=53), case.geo, capacity, S)
        for n in lengths
    ]
    t_len = case.length_tensor(lengths[0])
    mask_args = (case.dims(0, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=runtime.sdpa_compute_grid,
        q_chunk_size=BLOCK,
        k_chunk_size=None,
        exp_approx_mode=False,
    )
    tq, tk, tv = (case._upload(x, case.seq_dims) for x in (q, k, v))
    t_mask = case._upload(masks[0], *mask_args)

    def call():
        return case.call(tq, tk, tv, t_mask, program_config=config, logical_n=S * capacity.rows, logical_n_tensor=t_len)

    def set_inputs(i):
        ttnn.copy_host_to_device_tensor(case._upload(masks[i], *mask_args, on_device=False), t_mask)
        ttnn.copy_host_to_device_tensor(case.length_tensor(lengths[i], on_device=False), t_len)

    eager = []
    for i in range(len(lengths)):
        set_inputs(i)
        out = call()
        eager.append(ttnn.to_torch(out, mesh_composer=case.composer).float()[:, :, : lengths[i]])
        ttnn.deallocate(out)
    set_inputs(0)
    ttnn.synchronize_device(dev)
    trace_id = ttnn.begin_trace_capture(dev, cq_id=0)
    out = call()
    ttnn.end_trace_capture(dev, trace_id, cq_id=0)
    ttnn.synchronize_device(dev)
    try:
        for i in [1, 2, 0, 2, 1]:
            set_inputs(i)
            ttnn.execute_trace(dev, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(out, mesh_composer=case.composer).float()[:, :, : lengths[i]]
            diff = (got - eager[i]).abs().max().item()
            logger.info(f"[derived k_chunk trace] replay at logical_n {lengths[i]}: max |diff| to eager {diff:.3e}")
            assert torch.equal(got, eager[i]), f"replay at logical_n {lengths[i]}: max |diff| {diff:.3e}"
    finally:
        ttnn.release_trace(dev, trace_id)
