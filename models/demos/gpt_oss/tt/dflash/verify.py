# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFlash verify of the gpt-oss target in one pass: the M = 8 block rows [last token, d1 .. d7] of one user at
positions p .. p + 7 through all layers at once, with the fused-decode streamed ops in their multi-row form
(fused_decode/: the residual stream in the row-tile layout of boundary.py, every weight read once for the M rows):

  embeddings -> entry boundary (row-tile residual + input norm)
  per layer: one program: QKV (+ RoPE + K / V cache write of the M rows) + attention of the M rows:
               sliding-window layers: row attention (dflash/row_attention.py: one core per (row, kv head));
               full-attention layers: block attention (dflash/block_attention.py: the rows share every K / V read)
             -> o_proj with the boundary all-reduce send
             -> one program: boundary (all-reduce + residual + post-attention norm) + router (per-row top-4 + union)
                + union-expert gate|up + down with the next boundary's send (dflash/moe_fused.py)
  LM head: two stages (BFP4 prescreen + BF8 rescore of each row's candidates, dflash/lm_rescore.py), then the
  on-device argmax merge (dflash/argmax.py): the round's acceptance and the next round's inputs.

The target's argmax for row r is its prediction for position p + r + 1; the K / V rows of rejected drafts sit past the
accepted length and are overwritten by the next block (attention reads positions <= each row's own). Layer outputs
1, 6, 11, 16, 21 (the drafter's context) are copied into the drafter's context buffer per round.
"""

import os

import torch

import ttnn

from ..experts.weights import load_decode_down_bal, load_decode_down_bal_split
from ..fused_decode.boundary import (
    KERNEL_DIR,
    DecodeBoundary,
    PendingBoundary,
    flat_memory_config,
    flat_shape,
    rowtile_pages,
)
from ..fused_decode.config import (
    GATE_UP_STREAM_READERS,
    LM_HEAD_STREAM_PREFETCH,
    OPROJ_DECODE_WEIGHT_DTYPE,
    QKV_DECODE_WEIGHT_DTYPE,
    QKV_STREAM_READERS,
    ROUTER_DECODE_WEIGHT_DTYPE,
)
from ..fused_decode.stream import LinearStream, QKVRopeCache, rope_rotation_tiles
from ..fused_decode.union import act_buffer, union_buffers
from .argmax import ArgmaxGather
from .block_attention import BlockAttention, free_cores
from .lm_head import padded_lm_head
from .lm_rescore import LMRescore
from .moe_fused import MoEFused
from .row_attention import RowAttention

TILE = ttnn.TILE_SIZE
BOUNDARY_HELPERS = 4  # the multi-core boundary's helper cores (grid row 2: no streamed-op worker sits there)
BOUNDARY_LINKS = 2  # one fabric sender per link (4093 -> 4067 us verify pass at ISL 256)
OPROJ_READERS = 3  # o_proj readers per bank (5.020 -> 4.997 ms round at ISL 256 vs 2)
DOWN_READERS = 3
BA_SLICES = 26  # block attention slices per (kv head, tile group), capped by the free cores
# block attention leaves (1..3, 1) free: leaders whose K / V reads starved for 100+ us in some layers at ISL 128K
# (block attention 228 -> 340-385 us there; 233 us flat without them, 23 slices instead of 24)
BA_EXCLUDE = [(1, 1), (2, 1), (3, 1)]
LM_READERS = 2  # the BF8 head's padded layout (the rescore reads it)
# SAMPLE: temperature / top-k / top-p DFlash (dflash/argmax.py sample, kernels/argmax_merge.cpp SAMPLE): the
# merge draws every verify row's token from the devices' candidates, each device's exact top SAMPLE_K per row (the
# sampled verify's LM head streams the BF8 head, not the BFP4 prescreen: see FusedVerify), so the draw's top
# min(top_k, 32) of the 4 x 32 is the row's global top min(top_k, 32) whatever the vocabulary shards hold
SAMPLE = True
# SAMPLE_LEV (with SAMPLE): the drafter merge draws its drafts from the drafter's candidates and the verify merge
# accepts them with min(1, p / q) (Leviathan; dflash/argmax.py lev). SAMPLE_LEV_N: each device's drafter candidates
# per row
SAMPLE_LEV = SAMPLE
SAMPLE_LEV_N = 8
# TREE (with SAMPLE_LEV, the 4-row batch-1 drafter round, vllm_batched_config.B1_V4): a gated 2-candidate tree in
# the 4 verify rows [last, a, a2, b] when the drafter's top weight at depth 1 is below 0.9 (exact multi-draft
# speculative sampling; kernels/argmax_merge.cpp TREE_DRAFT / TREE_VERIFY, row_attn_reader.cpp RA_TREE, ba_reader.cpp
# BA_SPEC_TREE, stream_linear_writer.cpp QKV_TREE, kv_move.cpp). Greedy rounds never draft a tree (q one-hot).
TREE = SAMPLE_LEV
LM_PRESCREEN = 12 if SAMPLE else 8  # each row's best candidates per BFP4 stage-1 core (the greedy verify, the drafter)
SAMPLE_K = 32  # (SAMPLE, <= 8 rows) each device's candidates per row: argmax.py MAX_SAMPLE_TOP_K
LM_PRESCREEN_READERS = 3  # the BFP4 stage-1 head's readers per bank
QKV_WAIT_SEM = 3  # the QKV writers -> the attention cores (Q and the block's K / V rows written)


def split_flag(res):
    """(B1_PEN, kernels/argmax_merge.cpp B1_PEN) a batch-1 verify result [block, argmaxes] -> (the result with
    block[0] restored, the first committed row whose penalised or masked argmax is not certain, or None)."""
    w = int(res[0]) & 0xFFFFFFFF
    if not w >> 31:
        return res, None
    res = list(res)
    res[0] = w & 0xFFFFF
    return res, (w >> 20) & 7


def _ba_perm(cores):
    """The block attention's cores in column-major order."""
    return sorted(cores, key=lambda c: (c.x, c.y))


def _native_stream(dtype):
    """Whether a decode expert stream of this dtype is a GPTQ-rounded native stream: plain BFP4 bytes in transposed
    tiles (fused_decode/stream.py _native_round_only: "split_r0" with GPT_OSS_DECODE_SPLIT_ROUND_ONLY and
    GPT_OSS_DECODE_SPLIT_NATIVE)."""
    from ..fused_decode import mxfp4_split as ms
    from ..fused_decode.stream import _native_round_only

    return _native_round_only(*ms.split_spec(dtype))


def _exact_split_stream(dtype):
    """Whether a decode expert stream of this dtype is an exact top-k split stream with a rounded part ("split_r<k>",
    k > 0, GPT_OSS_DECODE_SPLIT_RANKS: [BFP4 part][BFP2 part][rounded BFP4 part] per segment)."""
    from ..fused_decode import mxfp4_split as ms

    is_split, ranks = ms.split_spec(dtype)
    return is_split and ranks is not None and ranks > 0


def _split_ranks(dtype):
    """The exact routed ranks of a "split_r<k>" decode expert stream (k), else None."""
    from ..fused_decode import mxfp4_split as ms

    return ms.split_spec(dtype)[1]


class FusedVerify:
    def __init__(
        self,
        model,
        page_table,
        kv_cache,
        rows=8,
        capture_layers=(1, 6, 11, 16, 21),
        users=1,
        share=None,
        alias=None,
    ):
        """model: the fused-decode gpt-oss Model (one user); page_table: its [1, blocks] INT32 page table (torch);
        kv_cache: per layer [k_cache, v_cache]. users = 2 (rows = 8): two users side by side, rows 0-3 user 0's block
        [last, d1 .. d3] and rows 4-7 user 1's, each with its own positions and page-table rows (set_users).
        share: another FusedVerify of the same rows whose weight copies (balanced down streams, LM heads), boundary
        partial and DecodeBoundary this one reads (r1x)."""
        assert users in (1, 2) and (users == 1 or rows == 8), "two users of 4 rows"
        self.U = users
        self.model = model
        mesh = self.mesh = model.mesh_device
        cfg = model.hf_config
        self.M = M = rows
        self.H = H = cfg.hidden_size
        self.layers = model.layers
        self.kv_cache = kv_cache
        self.capture_layers = list(capture_layers)
        attn0 = self.layers[0].self_attn.config
        tp = mesh.shape[1]
        self.nq, self.nkv, self.hd = attn0.num_heads // tp, attn0.num_kv_heads // tp, attn0.head_dim
        q_cols, k_cols = self.nq * self.hd // TILE, self.nkv * self.hd // TILE
        # (r1x) share: another FusedVerify of the same rows whose DecodeBoundary (its ~147 KB of resident L1 per core:
        # fabric / exchange buffers) this one reuses; the two never run at once (one command queue)
        self.boundary = (
            share.boundary
            if share is not None and share.M == M
            else DecodeBoundary(
                mesh,
                H,
                cfg.rms_norm_eps,
                cluster_axis=1,
                rows=M,
                links=BOUNDARY_LINKS,
                ccl="fabric",
                helpers=[(x, 2) for x in range(BOUNDARY_HELPERS)],
            )
        )
        b = self.boundary
        self.gamma_in = [b.flat_gamma(L.input_layernorm) for L in self.layers]
        self.gamma_post = [b.flat_gamma(L.post_attention_layernorm) for L in self.layers]
        self.gamma_final = b.flat_gamma(model.norm)

        self.qkv = LinearStream(
            mesh,
            H // TILE,
            (self.nq + 2 * self.nkv) * self.hd,
            QKV_DECODE_WEIGHT_DTYPE,
            readers=QKV_STREAM_READERS,
            out_mode=3,
            heads=(q_cols, k_cols),
            rows=M,
        )
        self.o_proj = LinearStream(
            mesh,
            self.nq * self.hd // TILE,
            H,
            OPROJ_DECODE_WEIGHT_DTYPE,
            readers=OPROJ_READERS,
            x_pages=self.hd // TILE,
            out_mode=5,
            rows=M,
            gather_split=True,
        )
        mlp0 = self.layers[0].mlp
        self.top_k, self.n_experts = mlp0.router.top_k, mlp0.router.num_experts
        self.router = LinearStream(
            mesh,
            H // TILE,
            self.n_experts,
            ROUTER_DECODE_WEIGHT_DTYPE,
            readers=1,
            out_mode=4,
            out_page_bytes=128,
            heads=(self.top_k, self.n_experts),
            rows=M,
            # off the DRAM bank rows (the MoE's readers take them, dflash/moe_fused.py)
            exclude=[(x, 9) for x in range(mesh.compute_with_storage_grid_size().x)],
        )
        ex = mlp0.experts
        inter_pad = ex.decode_weights.intermediate_padded
        # the QKV program's attention cores: clear of the QKV writers and the boundary cores
        taken = {(c.x, c.y) for c in ttnn.corerange_to_cores(self.qkv.cores, row_wise=True)}
        taken |= {(c.x, c.y) for c in ttnn.corerange_to_cores(b.cores, row_wise=True)}
        taken |= {(h.x, h.y) for h in b.helpers}
        grid = mesh.compute_with_storage_grid_size()
        # sliding-window layers: row attention, 8 x 2 cores; each core holds one row's window: the window's positions
        # span at most window / 32 + 1 chunks of 32
        window = max(L.self_attn.config.sliding_window or 0 for L in self.layers)
        free = [
            (x0, y0)
            for y0 in range(grid.y - 1 if M * self.nkv <= 16 else grid.y - (M * self.nkv) // 8 + 1)
            for x0 in range(grid.x - 7)
            if not any((x0 + i % 8, y0 + i // 8) in taken for i in range(M * self.nkv))
        ]
        self.row_attn = RowAttention(
            mesh,
            M,
            self.nq,
            self.nkv,
            self.hd,
            kv_cache[0][0].shape[2],
            max_chunks=-(-window // TILE) + 1,
            cores_start=(0, 5) if (0, 5) in free else (free[0] if free else (0, 0)),
            core_list=None if free else free_cores(mesh, taken, M * self.nkv),
            user_rows=M // users,
        )
        # full-attention layers: block attention
        full = [i for i, L in enumerate(self.layers) if not L.self_attn.config.sliding_window]
        ba_taken = taken | set(BA_EXCLUDE)
        per_slice = BlockAttention.cores_needed(self.nkv, M, 1, False)
        S = min(BA_SLICES, (grid.x * grid.y - len(ba_taken)) // per_slice)
        # the batch-1 4-row verify's block attention on 32 slices, capped by the free cores
        b1att = M == 4 and users == 1
        if b1att:
            S = min(32, (grid.x * grid.y - len(ba_taken)) // per_slice)
        from loguru import logger as _lg

        _lg.info(
            f"verify block attention: {S} slices, {len(ba_taken)} cores taken of {grid.x * grid.y}, M {M}"
        )
        self.block_attn = BlockAttention(
            mesh,
            M,
            self.nq,
            self.nkv,
            self.hd,
            kv_cache[full[0]][0].shape[2],
            _ba_perm(free_cores(mesh, ba_taken, BlockAttention.cores_needed(self.nkv, M, S, False))),
            S,
            tt_users=users == 2,
        )
        if b1att:
            # the pipelined fixed-reference loop with G = 4 chunks per group, 2 groups in flight: fewer K / V bytes in
            # flight per core spread the DRAM service over the cores, the pipelined loop hides the exps behind P . V
            self.block_attn.b1att = dict(G=4, cap=2)
            _lg.info(f"verify block attention: b1att {self.block_attn.b1att}, {S} slices")
        _lg.info(f"verify block attention cores: {[(c.x, c.y) for c in self.block_attn.core_list]}")
        # the MoE's down weights in the balanced layout (experts/weights.py load_decode_down_bal: one more copy per
        # layer, ~57 MB per device)
        self.down_bal, bal_plan = {}, None
        # per layer, the expert stream layout (the release settings' GPT_OSS_DECODE_EXPERTS_SPLIT):
        #   transposed: the GPTQ-rounded native streams (GPT_OSS_DECODE_SPLIT_NATIVE: plain BFP4 bytes in transposed
        #               tiles; the union kernels read them with W_TRANSPOSED);
        #   split:      the exact top-1 expert layers (GPT_OSS_DECODE_SPLIT_RANKS, "split_r<k>", k > 0): exact MXFP4
        #               split parts + a GPTQ-rounded part; as one-user decode, each row reads its top-1 expert
        #               exactly and its other experts rounded (fused_decode/union.py split=True: an exact and a
        #               rounded union entry for an expert that is both).
        self.w_transposed, self.w_split = {}, {}
        for li, L in enumerate(self.layers):
            e = L.mlp.experts
            # each stream's own dtype decides (the layer's decode_weight_dtype only when a stream has none): a
            # BF8-listed layer whose gate|up and down are both split streams holds no BF8 stream; an unsplit BF8
            # stream fails the check below
            dw = e.decode_weights
            dts = (dw.gate_up_dtype or e.decode_weight_dtype, dw.down_dtype or e.decode_weight_dtype)
            native = [_native_stream(d) for d in dts]
            split = [_exact_split_stream(d) for d in dts]
            if not all(n or x or d in (None, ttnn.bfloat4_b) for n, x, d in zip(native, split, dts)):
                # bf8 streams and the all-exact split streams (no rounded part) are laid out for the one-user decode
                # streams only
                raise NotImplementedError(
                    f"DFlash reads BFP4 / GPTQ-rounded / exact top-k split decode expert streams, but layer {li} holds "
                    f"other streams (gate|up {dw.gate_up_dtype}, down {dw.down_dtype})"
                )
            assert native[0] == native[1] and split[0] == split[1], f"layer {li}: gate|up / down of different layouts"
            if split[0] and any(_split_ranks(d) != 1 for d in dts):
                # the router marks only each row's top-1 expert exact (MOE_EXACT_TOP1, stream_linear_writer.cpp),
                # while decode reads k ranks exactly
                raise NotImplementedError(
                    f"DFlash verify reads the exact parts of each row's top-1 expert only, but layer {li} holds exact "
                    f"top-k streams with k > 1 (gate|up {dw.gate_up_dtype}, down {dw.down_dtype})"
                )
            self.w_transposed[li], self.w_split[li] = native[0], split[0]
            if share is not None:  # (r1x share: the same balanced down weights, one DRAM copy)
                self.down_bal[li], plan = share.down_bal[li], share._bal_plan
            elif split[0]:
                self.down_bal[li], plan = load_decode_down_bal_split(
                    mesh, e.config, e.mesh_config, e.decode_weights, e.tensor_cache_path
                )
            else:
                self.down_bal[li], plan = load_decode_down_bal(
                    mesh, e.config, e.mesh_config, e.decode_weights, e.weight_dtype, e.tensor_cache_path
                )
            assert bal_plan is None or plan == bal_plan, "every layer's balanced down plan is the same"
            bal_plan = plan
        self._bal_plan = self.bal_plan = bal_plan
        self.moe_fused = MoEFused(
            mesh,
            b,
            self.router,
            H,
            inter_pad,
            ex.config.swiglu_limit,
            ex.config.alpha,
            M,
            gate_up_readers=GATE_UP_STREAM_READERS,
            down_readers=DOWN_READERS,
            real_inter=cfg.intermediate_size // tp,
            down_bal_plan=bal_plan,
        )
        # LM head, two stages: the BFP4 head keeps each row's LM_PRESCREEN best columns per core; the device's best
        # per row are rescored with the BF8 weights (laid out round-robin over the banks for the rescore's reads).
        # The sampled verify (SAMPLE, <= 8 rows: exact top-k draws) streams the BF8 head itself instead (the
        # same round-robin weights, the same logits as the rescore's) keeping each row's SAMPLE_K best per core; the
        # device's SAMPLE_K best per row (LMRescore select) go to the merge. A BFP4 prescreen cannot guarantee a
        # device's true top 32: a column ranked below its prescreen cut can still rank in the BF8 top 32.
        term = model.decode_terminal
        self.vd = term.vd
        cache_dir = os.environ.get("TT_CACHE_PATH")
        if share is not None:  # (r1x share: the same padded LM head weights)
            self.lm_w8, lm_n, self.lm_weights, n4 = share.lm_w8, share._lm_n, share.lm_weights, share.lm_n4
        else:
            self.lm_w8, lm_n = padded_lm_head(mesh, term, LM_READERS, cache_dir, round_robin=True)
            self.lm_weights, n4 = padded_lm_head(mesh, term, LM_PRESCREEN_READERS, cache_dir, dtype=ttnn.bfloat4_b)
        self._lm_n = lm_n
        # both streams keep the vocab's column order (only the padding past vd differs): same column indices
        assert n4 >= self.vd and lm_n >= self.vd
        self.lm_n4 = n4
        self.lm_n = lm_n
        self.lm_exact = SAMPLE and M <= 8  # (the sample merge's verifies: ArgmaxGather sample below)
        self.lm_k = SAMPLE_K if self.lm_exact else LM_PRESCREEN
        if self.lm_exact:
            banks = mesh.dram_grid_size().x
            self.lm_head = LinearStream(
                mesh,
                H // TILE,
                lm_n,
                ttnn.bfloat8_b,
                readers=LM_READERS,
                out_mode=6,
                prefetch_cols=LM_HEAD_STREAM_PREFETCH,
                rows=M,
                out_page_bytes=8 * self.lm_k,
            )
            # (stream_linear_writer.cpp LM_RR_C: slot n of the round-robin layout is column tile (n % C) banks + n / C)
            self.lm_defines = [("LM_TOPK", str(self.lm_k)), ("LM_RR_C", str(lm_n // TILE // banks)),
                               ("LM_RR_B", str(banks))]  # fmt: skip
            self.lm_head_w = self.lm_w8
        else:
            self.lm_head = LinearStream(
                mesh,
                H // TILE,
                n4,
                ttnn.bfloat4_b,
                readers=LM_PRESCREEN_READERS,
                out_mode=6,
                prefetch_cols=LM_HEAD_STREAM_PREFETCH,
                rows=M,
                out_page_bytes=8 * LM_PRESCREEN,  # the top-K lists: one page per (core, row)
            )
            self.lm_defines = [("LM_TOPK", str(LM_PRESCREEN))]
            self.lm_head_w = self.lm_weights
        self.rescore = LMRescore(mesh, M, self.lm_k, len(self.lm_head.assignments), H, select=self.lm_exact)

        rep = ttnn.ReplicateTensorToMesh(mesh)
        dram, l1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
        # [1, M, heads, head_dim] (tile-padded to 32 head rows): the QKV output row attention reads
        self.q = ttnn.from_torch(
            torch.zeros(1, M, self.nq, self.hd),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=l1,  # (row attention's Q reads skip DRAM latency)
            mesh_mapper=rep,
        )
        self.pages = rowtile_pages(H, M)
        # (r1x share: the residual scratch, 46 KB on the boundary core, the lowest resident buffer there)
        self.partial_pages = self.pages
        self.partial = (
            share.partial
            if share is not None
            else ttnn.from_torch(
                torch.zeros(flat_shape(H, self.partial_pages)),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=flat_memory_config(mesh, H, self.partial_pages),
                mesh_mapper=rep,
            )
        )
        self.union, self.weights = union_buffers(mesh, M)
        self.act = act_buffer(mesh, inter_pad, M)
        self.lists1 = ttnn.from_torch(  # the BFP4 stage's per-core top-K lists
            torch.zeros(len(self.lm_head.assignments) * M, self.lm_k * 2, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=l1,
            mesh_mapper=rep,
        )
        self.lists = ttnn.from_torch(
            torch.zeros(1, self.lm_k * M * 2, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=l1,
            mesh_mapper=rep,
        )
        # inputs: token ids (written by the drafter's argmax merge), row positions, the rows' page table (user 0's row
        # repeated)
        self.tokens = ttnn.from_torch(
            torch.zeros(1, M, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=l1,
            mesh_mapper=rep,
        )
        self.pos = ttnn.from_torch(
            torch.zeros(M, dtype=torch.int32), dtype=ttnn.int32, device=mesh, memory_config=dram, mesh_mapper=rep
        )
        pt = page_table.reshape(1, -1).int()
        self.page_table = ttnn.from_torch(
            pt.repeat(M, 1), dtype=ttnn.int32, device=mesh, memory_config=dram, mesh_mapper=rep
        )
        # (SWR: the sliding-window layers' ring page table, rewritten per request by the vLLM class)
        self.swa_page_table = ttnn.from_torch(torch.zeros_like(pt).repeat(M, 1), dtype=ttnn.int32, device=mesh,
                                              memory_config=dram, mesh_mapper=rep)  # fmt: skip
        if alias is not None:  # (img_b1k B1_V4) the 8-row verify's positions and page tables ([>= M] rows, row r
            # read by row r): the 4-row verify reads their first 4 rows, so no table / position writes of its own
            assert alias.M >= M and alias.U == 1
            self.pos, self.page_table, self.swa_page_table = alias.pos, alias.page_table, alias.swa_page_table
            self.tokens = (
                alias.tokens
            )  # (the drafter's argmax merge writes [last, 7 drafts] there; rows 0 .. M - 1 read)
        self.rot = rope_rotation_tiles(mesh)
        self.cos_table, self.sin_table = model.rope_setup.cos_matrix, model.rope_setup.sin_matrix
        # the on-device merge of the rescored lists (dflash/argmax.py): result = [block tokens, 8 target argmaxes]
        # (UINT32 [1, 2 M], read by read_result)
        # (TREE) the 4-row batch-1 verify of drafter rounds (an alias of the 8-row one's positions / tokens)
        self.tree = TREE and M == 4 and users == 1 and alias is not None
        self.argmax_gather = ArgmaxGather(
            mesh,
            M,
            self.lm_k,
            self.vd,
            kind=1,
            sample=SAMPLE and M <= 8,
            lev=SAMPLE_LEV and M <= 8,
            tree=self.tree,
        )
        if self.tree:
            self.row_attn.tree = True
            self.block_attn.spec_tree = True
        self.result = ttnn.from_torch(
            torch.zeros(1, 2 * M, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=l1,
            mesh_mapper=rep,
        )
        # set by the drafter (dflash/runner.py): its context buffer and its per-round input tensors
        self.ctx_buffer = self.accept = None

    def attach_pen(self, pen):
        """(B1_PEN) penalties in this batch-1 verify's merge (kernels/argmax_merge.cpp B1_PEN): the select merge
        passes each row's threshold key on (kernels/lm_rescore_reader.cpp RS_SELECT RS_THR). Before the first pass
        (compile) and any trace capture."""
        assert self.U == 1 and self.M <= 8 and self.rescore.select  # (the sampled verify's select merge: RS_THR)
        self.argmax_gather.attach_pen(pen)
        self.rescore.thr = True

    def set_context_buffer(self, buf, split):
        """The drafter's per-device row-tile context buffer (FusedDraft.ctx_buf): device d receives global context tiles
        split[d] = [s, e) of the layer-major 5 x hidden features (whole [M, 32] tiles, one L1 copy per layer)."""
        self.ctx_buffer = (buf, split)

    def set_accept(self, mask_id, inputs, draft_rows=None):
        """inputs = [verify positions, drafter tokens, positions, RoPE rows, attention bound, context positions, context
        RoPE rows]: the argmax merge computes each round's acceptance and writes the next round's inputs on device
        (dflash/argmax.py ACCEPT)."""
        self.accept = (mask_id, inputs) if draft_rows is None or draft_rows == self.M else (mask_id, inputs, draft_rows)

    def read_result(self):
        """Host: (block tokens, target argmaxes) from device 0's result buffer (B1_PEN: block[0]'s flag bits
        cleared; split_flag)."""
        r = ttnn.to_torch(ttnn.get_device_tensors(self.result)[0]).reshape(-1).long().tolist()
        r, _ = split_flag(r)
        return r[: self.M], r[self.M : 2 * self.M]

    def set_users(self, page_tables, starts, tokens):
        """Two-user rounds (host inputs): page_tables[u] user u's [blocks] page table, starts[u] its first row's position,
        tokens the M block tokens (user u's at rows 4 u .. 4 u + 3)."""
        R = self.M // self.U
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        pt = torch.stack([page_tables[r // R].reshape(-1).int() for r in range(self.M)])
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pt, dtype=ttnn.int32, mesh_mapper=rep), self.page_table)
        pos = torch.tensor([starts[r // R] + r % R for r in range(self.M)], dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pos, dtype=ttnn.int32, mesh_mapper=rep), self.pos)
        tok = torch.tensor([tokens], dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(tok, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), self.tokens
        )

    def set_positions(self, start):
        """The first round's row positions start .. start + M - 1 (later rounds: written on device)."""
        p = ttnn.from_torch(
            torch.arange(start, start + self.M, dtype=torch.int32),
            dtype=ttnn.int32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(p, self.pos)

    def forward(self):
        """The verify pass on the current inputs: the argmax merge writes [block, target argmaxes] into self.result and
        the next round's inputs; the captured layer outputs go to the drafter's context buffer."""
        assert (
            getattr(self, "standalone", False)
            or self.U > 1
            or (self.M == 4 and self.ctx_buffer is not None)
            or (self.ctx_buffer is not None and self.accept is not None)
        ), "set_context_buffer / set_accept"
        # (two users, for now: host-set tokens / positions, no drafter context capture and no device acceptance)
        M, b = self.M, self.boundary
        ba = self.block_attn
        emb = ttnn.embedding(
            self.tokens, self.model.embedding_weight, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        nt = int(self.tokens.shape[-1])
        emb = ttnn.reshape(emb, (1, 1, nt, self.H))
        if nt != M:  # (B1_V4: the 8-row verify's token input, rows 0 .. M - 1)
            emb = ttnn.slice(emb, [0, 0, 0, 0], [1, 1, M, self.H], memory_config=ttnn.L1_MEMORY_CONFIG)
        pending = PendingBoundary(b, emb, self.gamma_in[0], entry=True)
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            k_cache, v_cache = self.kv_cache[i]
            sliding = bool(attn.config.sliding_window)
            ptl = self.swa_page_table if sliding else self.page_table
            rk = QKVRopeCache.rows(
                self.rot, self.cos_table, self.sin_table, self.pos, ptl, k_cache, v_cache, users=self.U
            )
            wait = (QKV_WAIT_SEM, len(self.qkv.assignments))
            _tq = [("QKV_TREE", "1")] if self.tree else None  # (TREE: row 3's RoPE position from its slot)
            if sliding:  # row attention fused into the QKV program
                kern, cbs, io = self.row_attn.parts(
                    self.q,
                    k_cache,
                    v_cache,
                    self.pos,
                    ptl,
                    attn.weights.decode_sinks,
                    attn.config.scaling,
                    window=attn.config.sliding_window,
                    wait=wait,
                )
                fuse = (kern, cbs, io, self.row_attn.noc_cores(), QKV_WAIT_SEM, [])
                self.qkv(
                    pending,
                    attn.weights.wqkv_stream,
                    (self.q, self.q, self.q),
                    rope_kv=rk,
                    fuse=fuse,
                    extra_defines=_tq,
                )
                sdpa = self.row_attn.out
            else:  # block attention fused into the QKV program (Q in its packed layout)
                kern, cbs, io = ba.parts(
                    ba.q,
                    k_cache,
                    v_cache,
                    self.pos,
                    self.page_table,
                    attn.weights.decode_sinks,
                    attn.config.scaling,
                    wait=wait,
                )
                fuse = (kern, cbs, io, ba.notify_order(), QKV_WAIT_SEM, ba.semaphores())
                self.qkv(
                    pending,
                    attn.weights.wqkv_stream,
                    (ba.q, ba.q, ba.q),
                    rope_kv=rk,
                    spec_tt=ba.Tt,
                    fuse=fuse,
                    extra_defines=_tq,
                )
                sdpa = ba.out
            res = pending.residual_out
            pending.x.deallocate(True)
            pending.residual.deallocate(True)
            if i - 1 in self.capture_layers and self.ctx_buffer is not None:  # layer i - 1's output = layer i's input
                self._capture(i - 1, res)
            # (the attention outputs are persistent: reused by every layer)
            self.o_proj(
                sdpa,
                attn.weights.o_proj_stream,
                self.partial,
                send=(b, "attn"),
                spec_tt=None if sliding else ba.Tt,
            )
            pending = PendingBoundary(b, res, self.gamma_post[i], self.partial, "attn", sent=True)
            dw = layer.mlp.experts.decode_weights
            self.moe_fused(
                pending,
                layer.mlp.router.weight_stream,
                self.union,
                self.weights,
                dw.gate_up_stream,
                self.act,
                self.down_bal[i],
                self.partial,
                layer=i,
                transposed=self.w_transposed[i],
                split=self.w_split[i],
            )
            res = pending.residual_out
            pending.residual.deallocate(True)
            pending.x.deallocate(True)
            gamma = self.gamma_final if i + 1 == len(self.layers) else self.gamma_in[i + 1]
            pending = PendingBoundary(b, res, gamma, self.partial, "moe", sent=True)
        self.lm_head(pending, self.lm_head_w, self.lists1, extra_defines=self.lm_defines)
        self.rescore(self.lists1, pending.x, self.lm_w8, self.lists)
        self.argmax_gather(self.lists, self.tokens, self.result, accept=self.accept)
        pending.x.deallocate(True)
        pending.residual.deallocate(True)
        pending.residual_out.deallocate(True)
        if self.tree:
            self.kv_move()

    def kv_move(self):
        """(TREE) after the merge: when the tree's second candidate b was accepted, every layer's K / V row of b
        moves from slot p + 3 to p + 1 (kernels/kv_move.cpp; the merge's record argmax_gather.tree_mv; a no-op
        otherwise). Layers spread over KV_MOVE_CORES cores (one 32-row tile per (layer, K / V, kv head, head tile))."""
        mesh = self.model.mesh_device
        rec = self.argmax_gather.tree_mv
        n = len(self.layers)
        ncores = min(n, 8)
        cores = [ttnn.CoreCoord(x, 7) for x in range(ncores)]
        k0, v0 = self.kv_cache[0]
        kv_tile = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}[k0.dtype]
        nkv, block = k0.shape[1], k0.shape[2]
        pt_full, pt_swa = self.page_table, self.swa_page_table
        ct = [nkv, block, kv_tile, pt_full.shape[-1] * 4]
        for t in (rec, k0, pt_full):
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        rt = ttnn.RuntimeArgs()
        for c, core in enumerate(cores):
            mine = list(range(c, n, ncores))
            args = [rec.buffer_address(), pt_full.buffer_address(), pt_swa.buffer_address(), len(mine)]
            for i in mine:
                kc, vc = self.kv_cache[i]
                # (SWR: the sliding layers' ring caches have fewer blocks; tiles are addressed by block id)
                assert kc.dtype == k0.dtype and tuple(kc.shape)[1:] == tuple(k0.shape)[1:], (i, kc.shape, k0.shape)
                sliding = bool(self.layers[i].self_attn.config.sliding_window)
                args += [kc.buffer_address(), vc.buffer_address(), 1 if sliding else 0]
            rt[core.x][core.y] = args
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "kv_move.cpp"),
            core_ranges=crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        cb = ttnn.CBDescriptor(
            total_size=192 + 8 * kv_tile,
            core_ranges=crs,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=192 + 8 * kv_tile)
            ],
        )
        io = [rec, pt_full, pt_swa] + [t for kv in self.kv_cache for t in kv]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb]))

    def _capture4(self, L, res):
        """(B1_V4) _capture of a 4-row verify into the drafter's 8-row context tiles: per [4, 32] row tile
        (256 B: faces of [4, 16], 128 B each), face f to byte 256 f of the [8, 32] tile (kernels/l1_copy_rows.cpp)."""
        buf, split = self.ctx_buffer
        slot = self.capture_layers.index(L)
        b, kt = self.boundary, self.H // TILE
        tb, tbd, ch = 256, 512, 128
        lo, hi = slot * kt, (slot + 1) * kt
        mesh_program = ttnn.MeshProgramDescriptor()
        for coord in b.coords:
            s_, e = split[coord[1]]
            a, z = max(lo, s_), min(hi, e)
            n = max(0, z - a)
            rt = ttnn.RuntimeArgs()
            shard = b.PH * 2048
            src0, src1 = (a - lo) * tb, (a - lo) * tb + n * tb
            for h, c in enumerate(b.helpers):
                u, v = max(src0, h * shard), min(src1, (h + 1) * shard)
                assert (u - src0) % ch == 0 and (v - u) % ch == 0
                rt[c.x][c.y] = [
                    res.buffer_address() + (u - h * shard) if v > u else 0,
                    buf.buffer_address() + (a - s_) * tbd + (u - src0) * 2 if v > u else 0,
                    max(0, v - u) // ch,
                    ch,
                    2 * ch,
                ]
            kernel = ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "l1_copy_rows.cpp"),
                core_ranges=b.helper_cores,
                compile_time_args=[1 if buf.memory_config().buffer_type == ttnn.BufferType.DRAM else 0],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                ),
            )
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=[kernel], semaphores=[], cbs=[]
            )
        ttnn.generic_op([res, buf], mesh_program)

    def _capture(self, L, res):
        """Layer L's output rows (row-tile residual, sharded over the boundary helpers) -> this device's slice of the
        drafter's context buffer (kernels/l1_copy.cpp on the helpers)."""
        buf, split = self.ctx_buffer
        if self.M == 4:
            return self._capture4(L, res)
        slot = self.capture_layers.index(L)
        b, kt = self.boundary, self.H // TILE
        tb = self.M * 64
        lo, hi = slot * kt, (slot + 1) * kt
        mesh_program = ttnn.MeshProgramDescriptor()
        for coord in b.coords:
            s_, e = split[coord[1]]
            a, z = max(lo, s_), min(hi, e)
            n = max(0, z - a)
            rt = ttnn.RuntimeArgs()
            # each helper copies its part of the range (the residual is sharded over them, b.PH pages each)
            shard = b.PH * 2048
            src0, src1 = (a - lo) * tb, (a - lo) * tb + n * tb
            for h, c in enumerate(b.helpers):
                u, v = max(src0, h * shard), min(src1, (h + 1) * shard)
                rt[c.x][c.y] = [
                    res.buffer_address() + (u - h * shard) if v > u else 0,
                    buf.buffer_address() + (a - s_) * tb + (u - src0) if v > u else 0,
                    max(0, v - u),
                ]
            kernel = ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "l1_copy.cpp"),
                core_ranges=b.helper_cores,
                compile_time_args=[1 if buf.memory_config().buffer_type == ttnn.BufferType.DRAM else 0],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                ),
            )
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=[kernel], semaphores=[], cbs=[]
            )
        ttnn.generic_op([res, buf], mesh_program)
