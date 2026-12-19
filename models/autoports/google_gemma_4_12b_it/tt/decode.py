"""Decode path of gemma-4-12B-it on p300 (1x2, TP=2).

Per layer: P1 (fused: qkv projection, q/k/v head norms, rope; writes q/k/v per user) -> stock paged_update_cache
(k, v) -> stock paged SDPA decode -> stock nlp_concat_heads_decode (into a fixed buffer) -> P4 (fused: o projection,
all-reduce, post-attn norm + residual, gate/up, gelu, down, all-reduce, post-ff norm + residual, layer scalar).
Why the stock ops (REPORT.md): the paged cache write is a read-modify-write of bfp8 tiles and the SDPA is a
separate multi-core flash-decode; both are v1 stand-ins to be fused into the layer program.

Activations between programs: residual x fp32 and its bf16 copy, [TH, 3840] in [TH, 32] tiles (TH = tile height
of the batch bucket), ping-pong buffers in DRAM.
"""
import os
from dataclasses import dataclass

import torch

import ttnn

from .fused import post_attn as p4
from .fused import pre_attn as p1
from .fused.pre_attn import tensor_cores
from .model_config import Gemma4Config

SDPA_GRID = None


def tiny_tensor(mesh, rows, cols, dtype, th, value=None):
    t = torch.zeros(th, cols) if value is None else value
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile([th, 32]),
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


@dataclass
class Bucket:
    """Per batch-bucket device buffers shared by all layers."""

    B: int
    th: int
    xf: list  # 2 x fp32 [th, 3840]
    xb: list  # 2 x bf16 [th, 3840]
    qkv: dict  # "sliding"/"global" -> (q, k, v) sharded
    attn: dict  # "sliding"/"global" -> concat-heads output [1, 1, B, 8*hd] (fixed buffer read by P4)
    pos: ttnn.Tensor  # int32 [B]
    rope: dict  # "sliding"/"global" -> this step's rope tiles at pos (pre_attn.rope_tiles_tensor), read by P1
    kv8: dict = None  # "sliding"/"global" -> (k8, v8) bfp8 new K/V rows written by P1 for P2's cache update


BUCKET_START = {
    1: 0,
    2: 0,
    4: 0,
    8: 0,
    16: 0,
    32: 0,
}  # first user core per bucket (stock SDPA decode reads q from cores 0..B-1)


def make_bucket(mesh, cfg: Gemma4Config, B, th):
    xf = [tiny_tensor(mesh, th, 3840, ttnn.float32, th) for _ in range(2)]
    xb = [tiny_tensor(mesh, th, 3840, ttnn.bfloat16, th) for _ in range(2)]
    qkv = {
        "sliding": p1.qkv_out_tensors(
            mesh, B, 8, cfg.s_kv_heads // cfg.tp, cfg.s_head_dim, BUCKET_START[B], skip_p4=FUSED_ATTN
        ),
        "global": p1.qkv_out_tensors(mesh, B, 8, 1, cfg.g_head_dim, BUCKET_START[B], skip_p4=FUSED_ATTN),
    }
    attn = {}
    for kind, hd in (("sliding", cfg.s_head_dim), ("global", cfg.g_head_dim)):
        attn[kind] = concat_out_tensor(mesh, B, 8, hd, ATTN_CORE0)
    pos = ttnn.from_torch(
        torch.zeros(B, dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    rope = {
        "sliding": p1.rope_tiles_tensor(mesh, cfg.s_head_dim, th),
        "global": p1.rope_tiles_tensor(mesh, cfg.g_head_dim, th),
    }
    kv8 = {
        "sliding": p1.kv8_tensors(mesh, cfg.s_kv_heads // cfg.tp, cfg.s_head_dim, th),
        "global": p1.kv8_tensors(mesh, 1, cfg.g_head_dim, th),
    }
    return Bucket(B, th, xf, xb, qkv, attn, pos, rope, kv8)


FUSED_ATTN = os.environ.get("GEMMA4_FUSED_ATTN", "1") == "1"  # P2 (fused/attn.py); 0: stock SDPA + concat ops
# P2 also writes the step's new K/V rows into the paged cache (replaces the two paged_update_cache programs): P1 packs
# its bf16 k/v outputs to bfp8 (kv8 tensors, same packer quantization as the stock op), P2 copies user u's row bytes
# into the cache tile it holds for attention and writes the tile back.
P2_KVUPD = os.environ.get("GEMMA4_P2_KVUPD", "1") == "1"
# largest batch bucket using it (larger buckets keep the stock programs; chosen by measured step time, REPORT.md:
# at 72113b5e0a1 b8/4K 18.34 -> 18.21 ms with it, b16/4K 21.11 -> 21.16)
P2_KVUPD_MAXB = int(os.environ.get("GEMMA4_P2_KVUPD_MAXB", "8"))


def kv_fused(B):
    """Does the B bucket write its new K/V rows inside P2 (else the two stock paged_update_cache programs)?"""
    return FUSED_ATTN and P2_KVUPD and B <= P2_KVUPD_MAXB


# P4 weight ring depth in blocks per worker (at most 12: one NoC transaction id each): deep enough to keep DRAM streaming through the all-reduce /
# all-gather waits between its matmul stages
P4_NBUF = int(os.environ.get("GEMMA4_P4_NBUF", "12"))
P4_BLOCK = int(
    os.environ.get("GEMMA4_P4_BLOCK", "20")
)  # tiles per ring block (measured best at 24 workers; 0: largest that divides every stage)
ABLATE = set(filter(None, os.environ.get("DM_ABLATE", "").split(",")))  # timing ablations (test_decode_model)
# P4 of layer i fills the first PRELOAD_K blocks of layer i + 1's P1 weight ring after its own weights (DRAM is idle
# in P4's all-reduce / norm tail); that P1 starts with them in L1 (p4_reader.cpp PRE_OUT / PRE_IN)
PRELOAD = os.environ.get("GEMMA4_PRELOAD", "1") == "1"
PRELOAD_K = int(os.environ.get("GEMMA4_PRELOAD_K", "8"))
# buckets B > 4 (longer P4 tail). Sweep at ring 35 + P1 -> P4 12 (ms, b1/4K, b16/4K): 8: 15.76 / 21.00, 12 (with
# GEMMA4_PRE_EARLY): 15.78 / 20.92, 16: 16.04 / 20.99
PRELOAD_K_BIG = int(os.environ.get("GEMMA4_PRELOAD_K_BIG", "12"))


def preload_k(B):
    return PRELOAD_K if B <= 4 else PRELOAD_K_BIG


# weight ring sizes in 20-tile blocks (11 reads in flight either way): deep rings keep DRAM streaming through
# P4's O -> gate/up exchange and P1's wait for x. P4's 32 (the most that fits L1 next to the served buffers) holds
# the blocks P1 and P2 preload plus the reads during the O exchange: with a 28-block ring the ring was already full
# at gate/up's start and the P1 -> P4 preload gained nothing (b1/4K 16.03 -> 15.97). 32: in the vLLM server the
# persistent L1 buffers (prefill traces' 1D matmul outputs and the server's own) start at 1322688 on every core and a
# 32-block ring ends at 1306816 (33 ends at 1328576, 35 at 1372096: they fit only offline). b1/4K, b16/4K ms:
# 35 15.75 / 20.90, 33 15.75 / 20.91, 32 15.87 / 21.02, 28 15.97 / 21.24.
P4_RING = int(os.environ.get("GEMMA4_P4_RING", "32"))
# P2 of a sliding layer at B <= PRE2_MAXB reads the first PRE2_K blocks of the same layer's P4 weights into P4's ring
# on its 24 cores (P2 workers avoid them then), starting GEMMA4_PRE2_DELAY_US (default 14, fused/attn.py) into P2 so
# P2's own KV reads go first: P2 leaves DRAM mostly idle there (window-bounded KV reads). Sweep (b1/4K, ms): off
# 16.30, K=12 at 14 us 15.95, K=10 at 16 us 15.94, K=20 at 0 us 16.99 (P2's KV reads wait behind the preload);
# B=4 slower with every setting tried (16.86 off vs 17.03-17.92)
PRE2_K = int(os.environ.get("GEMMA4_PRE2_K", "12"))
PRE2_MAXB = int(os.environ.get("GEMMA4_PRE2_MAXB", "2"))
PRE_TAG2 = 0x60000
P1_RING = int(os.environ.get("GEMMA4_P1_RING", "28"))
PRE_TAG0 = 0x50000
# P1 of layer i reads the first PRE14_K blocks of the same layer's P4 weights into the ring once its own weights are
# in (DRAM idles in P1's head norm / rope tail); at B <= PRE2_MAXB P2 then adds PRE2_K blocks after them. P4 finds
# P1's tag at ring block TAGR - 1 and P2's at TAGR - 2 (p4_reader.cpp PRE_IN, two tags). Sweep at ring 35 (b1/4K,
# b16/4K ms): 0: 15.99 / 21.36, 12: 15.76 / 21.00, 14: 15.84 / 20.92, 16 (P2 10): 15.87 / 20.98, 20 (P2 6): 15.97 / 21.00
PRE14_K = int(os.environ.get("GEMMA4_PRE14_K", "12"))
PRE_TAG1 = 0x70000
TAGR = min(P1_RING, P4_RING)  # P4's preload tags sit at ring blocks TAGR - 1 (P1's) and TAGR - 2 (P2's)


KCHUNK = {True: int(os.environ.get("GEMMA4_SDPA_KC_G", "256")), False: int(os.environ.get("GEMMA4_SDPA_KC_S", "128"))}


def sdpa_cores_per_head(glob):
    """Cores per (user, kv head) cap of stock SDPA decode. Its split of a user's keys (and so its reduction order)
    follows min(grid, cap * B * kv_heads) / B: with the default cap 16 it changes with the bucket size B, so a user's
    result depends on how many others are in the batch. GEMMA4_BATCH_INVARIANT=1 fixes the split at what B=16 gets
    (sliding 4 kv heads/chip: 1 core; global 1 kv head: 6 cores of 100) for every bucket."""
    if os.environ.get("GEMMA4_BATCH_INVARIANT", "0") == "1":
        return 6 if glob else 1
    return int(os.environ.get("GEMMA4_SDPA_CAP_G" if glob else "GEMMA4_SDPA_CAP_S", "16"))


# attention outputs (one q head per core) on cores 3..10 of row 0: not P4 workers, so their per-bucket L1 buffers
# leave P4's cores room for the 35-block weight ring (served, with every bucket allocated)
ATTN_CORE0 = 3 if FUSED_ATTN else 0  # the stock path (GEMMA4_FUSED_ATTN=0) keeps the op's own layout from core 0


def concat_out_tensor(mesh, B, nh, hd, start=0):
    """Output of nlp_concat_heads_decode (sub-grid path), as the op lays it out: [1, 1, 32, nh*hd] width-sharded,
    one head per core, row-major from the first user core. Allocated once so the P4 program can name its address."""
    g = mesh.compute_with_storage_grid_size()
    full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
    c0 = ttnn.CoreCoord(start % g.x, start // g.x)
    grid = ttnn.num_cores_to_corerangeset_in_subcoregrids(c0, nh, full, row_wise=True)
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [32, hd], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, nh * hd]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, mem)


def sdpa_ck():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


class DecodeLayer:
    def __init__(self, mesh, cfg: Gemma4Config, i, lw=None, wdtype=ttnn.bfloat8_b):
        from . import weights

        self.mesh, self.cfg, self.i = mesh, cfg, i
        self.glob = cfg.is_global(i)
        self.kind = "global" if self.glob else "sliding"
        lw = lw or [weights.layer_weights(i, cfg, c) for c in range(cfg.tp)]
        self.pre = p1.PreAttnWeights(mesh, lw, cfg, i, wdtype)
        self.post = p4.PostAttnWeights(mesh, lw, cfg, i, wdtype)
        self.progs = {}
        self.p2 = {}
        # set by DecodeModel: the layer whose P1 runs right after this layer's P4 (None: something else runs
        # between), and whether this layer's P1 runs right after another layer's P4
        self.next_layer = None
        self.has_prev = False

    def pre14(self):
        assert PRE14_K < TAGR - 1, "P1 -> P4 preload: ring geometry"
        return FUSED_ATTN and PRE14_K > 0 and PRELOAD and not ({"p1", "p4", "sdpa"} & ABLATE)

    def pre2(self, B):
        """Does this layer's P2 preload its P4's first weight blocks at batch B?"""
        assert PRE14_K + PRE2_K <= TAGR - 2 and P4_BLOCK == 20, "P2 -> P4 preload: ring geometry"
        return FUSED_ATTN and PRE2_K > 0 and not self.glob and B <= PRE2_MAXB and not ({"sdpa", "p4"} & ABLATE)

    def build(self, bk: Bucket, ready_sem, parity):
        """Programs for this layer in bucket bk; reads x[parity], writes x[1 - parity]."""
        key = (bk.B, bk.th, parity)
        if key in self.progs:
            return self.progs[key]
        q, k, v = bk.qkv[self.kind]
        rope = bk.rope[self.kind]
        kv8 = bk.kv8[self.kind] if kv_fused(bk.B) else None
        assert kv8 is None or bk.th == 16, "the fused KV-cache update uses [16, 32] k / v tiles"
        pre_on = PRELOAD and "p1" not in ABLATE and "p4" not in ABLATE
        want = PRE_TAG0 + self.i if (pre_on and self.has_prev) else 0
        pre14 = pre_on and self.pre14()
        pr1 = p1.build_program(
            self.mesh,
            self.pre,
            bk.xb[parity],
            rope,
            bk.pos,
            q,
            k,
            v,
            bk.B,
            bk.th,
            kv8=kv8,
            pre_want=want,
            ring_blocks=P1_RING,
            pre=(self.post, PRE_TAG1 + self.i, PRE14_K, TAGR) if pre14 else None,
        )
        io1 = [bk.xb[parity], rope, bk.pos, q, k, v, self.pre.w, self.pre.gam(bk.th)] + (list(kv8) if kv8 else [])
        io1 += [self.post.w["o"]] if pre14 else []
        attn = bk.attn[self.kind]
        xres, xo, xob = bk.xf[parity], bk.xf[1 - parity], bk.xb[1 - parity]
        nx = self.next_layer
        assert not (pre_on and nx) or (P4_BLOCK == 20 and preload_k(bk.B) < P1_RING <= P4_RING), "preload geometry"
        # GEMMA4_P4_PROF_LAYER=i: layer i's P4 writes its stage stamps (tests/test_post_attn.py show_prof) to self.p4prof
        prof = None
        if os.environ.get("GEMMA4_P4_PROF_LAYER") == str(self.i):
            prof = self.p4prof = ttnn.from_torch(
                torch.zeros(p4.NW + 3, 64, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        pr4 = p4.build_program(
            self.mesh,
            self.post,
            attn,
            xres,
            xo,
            xob,
            bk.B,
            ready_sem,
            th=bk.th,
            num_bufs=P4_NBUF,
            block_tiles=P4_BLOCK,
            prof=prof,
            pre=(nx.pre, PRE_TAG0 + nx.i, preload_k(bk.B), P1_RING) if (pre_on and nx is not None) else None,
            ring_blocks=P4_RING,
            pre_in=(
                (PRE_TAG1 + self.i if pre14 else 0, TAGR - 1, PRE_TAG2 + self.i if self.pre2(bk.B) else 0)
                if (pre14 or self.pre2(bk.B))
                else None
            ),
        )
        io4 = [attn, xres, xo, xob, self.post.w["o"], self.post.w["gu"], self.post.w["d"], self.post.gam(bk.th)]
        io4 += [nx.pre.w] if (pre_on and nx is not None) else []
        io4 += [prof] if prof is not None else []
        self.progs[key] = (pr1, io1, pr4, io4)
        return self.progs[key]

    def attn_program(self, bk: Bucket, k_cache, v_cache, page_table):
        """P2 for this bucket and these cache / page-table buffers (cached by their addresses)."""
        from .fused import attn as p2

        q, kn, vn = bk.qkv[self.kind]
        out = bk.attn[self.kind]
        key = (
            bk.B,
            kv_fused(bk.B),
            self.pre2(bk.B),
            q.buffer_address(),
            kn.buffer_address(),
            vn.buffer_address(),
            out.buffer_address(),
            k_cache.buffer_address(),
            v_cache.buffer_address(),
            page_table.buffer_address(),
        )
        hit = self.p2.get(key)
        if hit is None:
            upd = kv_fused(bk.B)
            k8, v8 = bk.kv8[self.kind]
            prog = p2.build_program(
                self.mesh,
                self.kind,
                bk.B,
                self.cfg,
                q,
                k_cache,
                v_cache,
                page_table,
                bk.pos,
                out,
                tensor_cores(q),
                k_new=k8 if upd else None,
                v_new=v8 if upd else None,
                pre=(
                    (self.post, PRE_TAG2 + self.i, PRE2_K, TAGR - 2, PRE14_K if self.pre14() else 0)
                    if self.pre2(bk.B)
                    else None
                ),
                keep_blocks=TAGR if self.pre14() else 0,
            )
            hit = (prog, [q, k_cache, v_cache, page_table, bk.pos, out] + ([k8, v8] if upd else []))
            if self.pre2(bk.B):
                hit[1].extend([self.post.w["o"], self.post.w["gu"]])
            self.p2[key] = hit
        return hit

    def forward(self, bk: Bucket, ready_sem, parity, k_cache, v_cache, page_table):
        """bk.rope must hold this step's rope tiles (the step's embedding program, or p1.rope_prep)."""
        pr1, io1, pr4, io4 = self.build(bk, ready_sem, parity)
        q, k, v = bk.qkv[self.kind]
        if "p1" not in ABLATE:
            ttnn.generic_op(io1, pr1)
        if "upd" not in ABLATE and not (kv_fused(bk.B) and "sdpa" not in ABLATE):
            ttnn.experimental.paged_update_cache(k_cache, k, update_idxs_tensor=bk.pos, page_table=page_table)
            ttnn.experimental.paged_update_cache(v_cache, v, update_idxs_tensor=bk.pos, page_table=page_table)
        if FUSED_ATTN and "sdpa" not in ABLATE:
            pr2, io2 = self.attn_program(bk, k_cache, v_cache, page_table)
            ttnn.generic_op(io2, pr2)
            ttnn.generic_op(io4, pr4)
            return
        if "sdpa" in ABLATE or ("sdpa_g" if self.glob else "sdpa_s") in ABLATE:  # timing ablation only (wrong results)
            if "concat" not in ABLATE:
                g = self.mesh.compute_with_storage_grid_size()
                full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
                ttnn.experimental.nlp_concat_heads_decode(
                    q, num_heads=8, output_tensor=bk.attn[self.kind], sub_core_grids=full
                )
            ttnn.generic_op(io4, pr4)
            return
        grid = self.mesh.compute_with_storage_grid_size()
        y = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q,
            k_cache,
            v_cache,
            page_table,
            cur_pos_tensor=bk.pos,
            scale=1.0,
            sliding_window_size=None if self.glob else self.cfg.window,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y),
                q_chunk_size=32,
                k_chunk_size=KCHUNK[self.glob],
                exp_approx_mode=False,
                max_cores_per_head_batch=sdpa_cores_per_head(self.glob),
            ),
            compute_kernel_config=sdpa_ck(),
            memory_config=ttnn.L1_MEMORY_CONFIG,  # GQA decode SDPA has no sharded output
        )
        ys = ttnn.to_memory_config(y, q.memory_config())
        ttnn.deallocate(y)
        g = self.mesh.compute_with_storage_grid_size()
        full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        # sub_core_grids: B > 11 users span two grid rows, which the op only takes on its sub-grid path
        if "concat" not in ABLATE:
            ttnn.experimental.nlp_concat_heads_decode(
                ys, num_heads=8, output_tensor=bk.attn[self.kind], sub_core_grids=full
            )
        ttnn.deallocate(ys)
        ttnn.generic_op(io4, pr4)


class DecodeModel:
    """48 decode layers + embedding + LM head + device sampler. One step (traceable, no host work):
    embed(tok) -> layers -> LM head (logits + per-worker top-64) -> sampler -> tok; pos += 1."""

    def __init__(self, mesh, cfg: Gemma4Config = None, layers=None, max_pos=262144 + 1024, wdtype=ttnn.bfloat8_b):
        import time

        from .fused import lm_head as lm
        from .kv_cache import vllm_layer_groups

        self.mesh = mesh
        self.cfg = cfg = cfg or Gemma4Config()
        self.layer_ids = list(range(cfg.n_layers)) if layers is None else list(layers)
        self.groups = vllm_layer_groups(cfg)
        t0 = time.time()
        self.layers = [DecodeLayer(mesh, cfg, i, wdtype=wdtype) for i in self.layer_ids]
        for a, b in zip(self.layers, self.layers[1:]):
            a.next_layer, b.has_prev = b, True
        t1 = time.time()
        self.table = lm.load_embedding(mesh)
        self.lm = lm.LMHeadWeights(mesh, cfg)
        from . import weights

        self.ropes = {}
        for kind in ("sliding", "global"):
            cos, sin = weights.rope_tables(cfg, kind, max_pos)
            self.ropes[kind] = p1.rope_table(mesh, cos, sin)
        from .fused.smm import crs

        self.ready = ttnn.create_global_semaphore(mesh, crs([p4.F_CORE]), 0)
        self.sampler = lm.Sampler(mesh, cfg)
        self.buckets = {}
        self.load_s = (t1 - t0, time.time() - t1)

    def bucket(self, B):
        from .fused import lm_head as lm

        if B not in self.buckets:
            assert not getattr(self, "_released", None), "bucket creation while decode L1 is released"
            th = 16 if B <= 16 else 32
            bk = make_bucket(self.mesh, self.cfg, B, th)
            bk.tok = ttnn.from_torch(
                torch.zeros(1, 1, 1, 32, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            bk.logits = lm.logits_tensor(self.mesh, self.cfg)
            bk.cand = lm.candidate_tensors(self.mesh, B)
            # the embedding program also builds this step's rope tiles for every layer's P1
            rk, rcb, rio = p1.rope_prep_parts(self.mesh, self.ropes, bk.pos, bk.rope, B, th)
            bk.p_embed = lm.build_embed_program(
                self.mesh, self.table, bk.tok, bk.xf[0], bk.xb[0], B, th, extra=(rk, rcb)
            )
            bk.io_embed = [bk.tok, self.table, *rio, bk.xf[0], bk.xb[0]]
            par = len(self.layer_ids) % 2
            bk.p_lm = lm.build_lm_program(self.mesh, self.lm, bk.xb[par], bk.logits, bk.cand, th, self.cfg)
            bk.io_lm = [bk.xb[par], self.lm.w, bk.logits, bk.cand[0], bk.cand[1]]
            bk.order = len(self.buckets)
            self.buckets[B] = bk
        return self.buckets[B]

    # ---------------------------------------------------------------- shared persistent L1 of the buckets
    # Every bucket's q/k/v and concat-heads buffers have the same per-bank size whatever B is, and only one bucket
    # runs at a time, so all buckets share one set of L1 addresses: build and capture a bucket, free its L1 buffers,
    # and the next bucket's land at the same addresses (checked). Only one set stays allocated (~192 KB per core;
    # L1 allocation is lockstep over cores, and prefill's static circular buffers need ~1.1 MB of the 1.5 MB).
    def l1_tensors(self, B):
        bk = self.buckets[B]
        return [*bk.qkv["sliding"], *bk.qkv["global"], bk.attn["sliding"], bk.attn["global"]]

    def l1_addrs(self, B):
        return [t.buffer_address() for t in self.l1_tensors(B)]

    def free_bucket_l1(self, B):
        bk = self.buckets[B]
        bk.l1_specs = [(tuple(t.shape), t.dtype, t.layout, t.memory_config()) for t in self.l1_tensors(B)]
        for t in self.l1_tensors(B):
            ttnn.deallocate(t)
        bk.l1_freed = True

    def realloc_bucket_l1(self, B):
        """Allocate a freed bucket's L1 buffers again (same specs) and point the bucket and its cached programs'
        io lists at the new tensors."""
        bk = self.buckets[B]
        old = self.l1_tensors(B)
        new = [
            ttnn.allocate_tensor_on_device(ttnn.Shape(list(sh)), dt, lay, self.mesh, mem)
            for sh, dt, lay, mem in bk.l1_specs
        ]
        swap = {id(o): n for o, n in zip(old, new)}
        bk.qkv = {k: tuple(swap[id(t)] for t in v) for k, v in bk.qkv.items()}
        bk.attn = {k: swap[id(t)] for k, t in bk.attn.items()}
        for L in self.layers:
            for key, (pr1, io1, pr4, io4) in L.progs.items():
                if key[0] == B:
                    L.progs[key] = (pr1, [swap.get(id(x), x) for x in io1], pr4, [swap.get(id(x), x) for x in io4])
            for key, (pr2, io2) in L.p2.items():
                if key[0] == B:
                    L.p2[key] = (pr2, [swap.get(id(x), x) for x in io2])
        bk.l1_freed = False
        return bk

    def set_inputs(self, bk, tok, pos):
        """Host -> device: tok [B] ints, pos [B] ints (-1 = inactive slot)."""
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        t = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
        t.view(-1)[: len(tok)] = torch.as_tensor(tok, dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), bk.tok
        )
        p = torch.as_tensor(pos, dtype=torch.int32).reshape(bk.B)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(p, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), bk.pos
        )

    def layers_forward(self, bk, cache, tables):
        for j, L in enumerate(self.layers):
            lc = cache.layer(L.i)
            L.forward(bk, self.ready, j % 2, lc.k, lc.v, tables[lc.group])

    def step(self, bk, cache, tables, sample=True):
        """tables: group id -> device page table [B, n] int32. Leaves the next tokens in bk.tok, pos advanced."""
        ttnn.generic_op(bk.io_embed, bk.p_embed)
        self.layers_forward(bk, cache, tables)
        ttnn.generic_op(bk.io_lm, bk.p_lm)
        if sample:
            self.sampler(bk.cand, out=bk.tok)
            ttnn.plus_one(bk.pos, skip_negative_entries=True)

    def logits_host(self, bk):
        lg = ttnn.to_torch(bk.logits, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=3)).float()
        return lg.reshape(32, -1)[: bk.B]
