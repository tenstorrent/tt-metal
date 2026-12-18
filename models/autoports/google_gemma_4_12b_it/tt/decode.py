"""Decode path of gemma-4-12B-it on p300 (1x2, TP=2).

Per layer: P1 (fused: qkv projection, q/k/v head norms, rope; writes q/k/v per user) -> stock paged_update_cache
(k, v) -> stock paged SDPA decode -> stock nlp_concat_heads_decode (into a fixed buffer) -> P4 (fused: o projection,
all-reduce, post-attn norm + residual, gate/up, gelu, down, all-reduce, post-ff norm + residual, layer scalar).
Why the stock ops (REPORT.md): the paged cache write is a read-modify-write of bfp8 tiles and the SDPA is a
separate multi-core flash-decode; both are v1 stand-ins to be fused into the layer program.

Activations between programs: residual x fp32 and its bf16 copy, [TH, 3840] in [TH, 32] tiles (TH = tile height
of the batch bucket), ping-pong buffers in DRAM.
"""
from dataclasses import dataclass

import torch

import ttnn

from .fused import post_attn as p4
from .fused import pre_attn as p1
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


BUCKET_START = {1: 0, 2: 1, 4: 3, 8: 7, 16: 15, 32: 31}  # first user core of each batch bucket


def make_bucket(mesh, cfg: Gemma4Config, B, th):
    xf = [tiny_tensor(mesh, th, 3840, ttnn.float32, th) for _ in range(2)]
    xb = [tiny_tensor(mesh, th, 3840, ttnn.bfloat16, th) for _ in range(2)]
    qkv = {
        "sliding": p1.qkv_out_tensors(mesh, B, 8, cfg.s_kv_heads // cfg.tp, cfg.s_head_dim, BUCKET_START[B]),
        "global": p1.qkv_out_tensors(mesh, B, 8, 1, cfg.g_head_dim, BUCKET_START[B]),
    }
    attn = {}
    for kind, hd in (("sliding", cfg.s_head_dim), ("global", cfg.g_head_dim)):
        attn[kind] = concat_out_tensor(mesh, B, 8, hd, BUCKET_START[B])
    pos = ttnn.from_torch(
        torch.zeros(B, dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    return Bucket(B, th, xf, xb, qkv, attn, pos)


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
    return ttnn.from_torch(
        torch.zeros(1, 1, 32, nh * hd),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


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

    def build(self, bk: Bucket, rope, ready_sem, parity):
        """Programs for this layer in bucket bk; reads x[parity], writes x[1 - parity]."""
        key = (bk.B, bk.th, parity)
        if key in self.progs:
            return self.progs[key]
        q, k, v = bk.qkv[self.kind]
        pr1 = p1.build_program(self.mesh, self.pre, bk.xb[parity], rope, bk.pos, q, k, v, bk.B, bk.th)
        io1 = [bk.xb[parity], rope, bk.pos, q, k, v, self.pre.w, self.pre.gam(bk.th)]
        attn = bk.attn[self.kind]
        xres, xo, xob = bk.xf[parity], bk.xf[1 - parity], bk.xb[1 - parity]
        pr4 = p4.build_program(self.mesh, self.post, attn, xres, xo, xob, bk.B, ready_sem, th=bk.th)
        io4 = [attn, xres, xo, xob, self.post.w["o"], self.post.w["gu"], self.post.w["d"], self.post.gam(bk.th)]
        self.progs[key] = (pr1, io1, pr4, io4)
        return self.progs[key]

    def forward(self, bk: Bucket, rope, ready_sem, parity, k_cache, v_cache, page_table):
        pr1, io1, pr4, io4 = self.build(bk, rope, ready_sem, parity)
        q, k, v = bk.qkv[self.kind]
        ttnn.generic_op(io1, pr1)
        ttnn.experimental.paged_update_cache(k_cache, k, update_idxs_tensor=bk.pos, page_table=page_table)
        ttnn.experimental.paged_update_cache(v_cache, v, update_idxs_tensor=bk.pos, page_table=page_table)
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
                k_chunk_size=256 if self.glob else 128,
                exp_approx_mode=False,
            ),
            compute_kernel_config=sdpa_ck(),
            memory_config=ttnn.L1_MEMORY_CONFIG,  # GQA decode SDPA has no sharded output
        )
        ys = ttnn.to_memory_config(y, q.memory_config())
        ttnn.deallocate(y)
        g = self.mesh.compute_with_storage_grid_size()
        full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        # sub_core_grids: B > 11 users span two grid rows, which the op only takes on its sub-grid path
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
            bk.p_embed = lm.build_embed_program(self.mesh, self.table, bk.tok, bk.xf[0], bk.xb[0], B, th)
            bk.io_embed = [bk.tok, self.table, bk.xf[0], bk.xb[0]]
            par = len(self.layer_ids) % 2
            bk.p_lm = lm.build_lm_program(self.mesh, self.lm, bk.xb[par], bk.logits, bk.cand, th, self.cfg)
            bk.io_lm = [bk.xb[par], self.lm.w, bk.logits, bk.cand[0], bk.cand[1]]
            bk.order = len(self.buckets)
            self.buckets[B] = bk
        return self.buckets[B]

    # ---------------------------------------------------------------- persistent L1 around prefill
    def _l1_slots(self):
        """(bucket, kind, index) of every persistent L1 tensor, in creation order (index None = attn)."""
        out = []
        for B in sorted(self.buckets, key=lambda b: self.buckets[b].order):
            for kind in ("sliding", "global"):
                for j in range(3):
                    out.append((B, kind, j))
            for kind in ("sliding", "global"):
                out.append((B, kind, None))
        return out

    def _get(self, slot):
        B, kind, j = slot
        bk = self.buckets[B]
        return bk.attn[kind] if j is None else bk.qkv[kind][j]

    def _set(self, slot, t):
        B, kind, j = slot
        bk = self.buckets[B]
        if j is None:
            bk.attn[kind] = t
        else:
            q = list(bk.qkv[kind])
            q[j] = t
            bk.qkv[kind] = tuple(q)

    def release_l1(self):
        """Free the decode buckets' persistent L1 buffers (q/k/v and concat-heads outputs) so prefill programs get
        the whole L1 (L1 allocation is lockstep over all cores: every sharded buffer reserves its shard on every
        core, and prefill's static circular buffers need ~1.1 MB). restore_l1() puts them back at the same
        addresses, which traces and programs have baked in."""
        assert not getattr(self, "_released", None)
        self._released = []
        for slot in self._l1_slots():
            t = self._get(slot)
            self._released.append((slot, t.shape, t.dtype, t.layout, t.memory_config(), t.buffer_address(), t))
            ttnn.deallocate(t)

    def _spacer(self, nbytes):
        """An L1 buffer of nbytes per bank (fills a gap so the next allocation lands below it)."""
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
                [1, nbytes // 2],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, nbytes // 2]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mem
        )

    def restore_l1(self):
        rel, self._released = self._released, None
        swap = {}
        self._spacers = getattr(self, "_spacers", [])
        # top-down allocator: re-create highest original address first, filling any freed gap with a spacer
        for slot, shape, dtype, layout, mem, addr, old in sorted(rel, key=lambda r: -r[5]):
            t = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, self.mesh, mem)
            if t.buffer_address() > addr:  # something above was freed meanwhile: fill the gap, then retry
                gap = t.buffer_address() - addr
                ttnn.deallocate(t)
                self._spacers.append(self._spacer(gap))
                t = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, self.mesh, mem)
            if t.buffer_address() != addr:
                try:
                    bufs = [
                        (b.address, b.max_size_per_bank)
                        for b in ttnn._ttnn.reports.get_buffers(self.mesh)
                        if "L1" in str(b.buffer_type)
                    ]
                    print("live L1 buffers (address, bytes per bank):", sorted(bufs, reverse=True)[:40], flush=True)
                except Exception as e:  # noqa: BLE001
                    print("buffer report unavailable", e)
                raise RuntimeError(f"decode L1 buffer {slot} came back at {t.buffer_address()} != {addr}")
            self._set(slot, t)
            swap[id(old)] = t
        for L in self.layers:  # cached program io lists name the tensors
            for key, (pr1, io1, pr4, io4) in L.progs.items():
                L.progs[key] = (pr1, [swap.get(id(x), x) for x in io1], pr4, [swap.get(id(x), x) for x in io4])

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
            L.forward(bk, self.ropes[L.kind], self.ready, j % 2, lc.k, lc.v, tables[lc.group])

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
