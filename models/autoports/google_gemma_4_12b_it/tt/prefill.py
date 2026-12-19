"""Prefill path for gemma-4-12B-it on p300 (mesh 1x2, TP=2), separate ttnn ops per stage.

prefill_forward(tokens, start_pos, end_pos, page_tables_per_layer, cache) computes tokens[i, start:end] at absolute
positions for every row i, writes K/V of those positions into the paged cache (tt/kv_cache.py) for all 48 layers, and
returns the final hidden state (before the final norm) of each row's last token: [rows padded to 32, 3840] bf16 TILE,
replicated on both chips.

Per layer (chip c of 2; residual x [1,1,S,3840] bf16 replicated):
  qkv  = x @ Wqkv                     (input-norm gamma folded into W; its 1/rms dropped: q/k/v norms are scale-free)
  q,k,v= heads; q=k_norm..; rope (rotary_embedding_hf); v = rmsnorm(v) (global: v from the k projection)
  paged_fill_cache(k, v)              (bfp8; unaligned starts splice the cached rows of the first block)
  attn = chunked paged SDPA over the cache (sliding: window 1024 on a re-based page table; scale 1.0)
  x   += post_attn_norm(allreduce(attn @ Wo))
  h    = rmsnorm(x) (no weight: pre-ff gamma folded into gate/up)
  x    = (x + post_ff_norm(allreduce((gelu_tanh(h@Wg) * (h@Wu)) @ Wd))) * layer_scalar
Chunks start at multiples of 256 (the global block size): a row whose start is not aligned recomputes up to 255
"dummy" query rows before it, whose K/V are NOT written (the first cache block is spliced with its cached rows).
"""
import math
import os
import time
from collections import defaultdict

import torch

import ttnn

from . import weights as W
from .fused import pnorm, pqkv
from .kv_cache import GLOBAL_BLOCK, SLIDING_BLOCK, KVCache
from .model_config import Gemma4Config

# Global-layer (causal, no window) chunked SDPA: opt-ins of the op (ttnn/cpp/ttnn/operations/gemma4_opt_in.hpp), read
# when a program is built, so set before the first one. SINGLE_Q deals Q chunks to cores singly instead of in zigzag
# pairs (8 heads x 32 Q chunks of a 4096 chunk on 110 cores: 4 on the busiest core -> 3); KV_CHAINS forwards K/V
# chunks along the cores of the 8 Q heads of the KV head. tests/probe_prefill_ops.py gbound, ms, 4096 rows at prefix
# 0 / 4096 / 28672 / 61440 / 126976: stock 2.68 / 7.48 / 36.9 / - / -; SINGLE_Q 2.60 / 6.29 / 29.6 / 61.4 / 125.5;
# both 3.27 / 6.68 / 27.9 / 57.1 / 116.5; 256 rows at 1280: 0.85 -> 0.50. Outputs equal (same pcc vs fp32 in every case).
for _k in ("TTNN_GEMMA4_CHUNKED_SINGLE_Q", "TTNN_GEMMA4_CHUNKED_KV_CHAINS"):
    os.environ.setdefault(_k, "1")

CACHE_ROOT = "/home/ttuser/bringup-gemma4-12b-p300/ttcache/prefill"
ALIGN = 256  # chunk start alignment (global block size; multiple of SDPA q/k chunk sizes and of the sliding block)
# chunks up to this many rows use _cfg_1d. Its kernel's numerics (fused GELU: ~1 bf16 ulp) differ from minimal_matmul's,
# so a row's result would depend on the chunk it falls in, which vLLM picks from what else is scheduled: off in the
# batch-invariant mode (GEMMA4_BATCH_INVARIANT=1, see decode.sdpa_cores_per_head).
_INV = os.environ.get("GEMMA4_BATCH_INVARIANT", "0") == "1"
MM1D_MAX_M = int(os.environ.get("GEMMA4_PREFILL_MM1D_MAX_M", "0" if _INV else "256"))
BUCKETS = (256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192)
# post-attention / post-feedforward norm + residual as one program each (tt/fused/pnorm.py) instead of
# rms_norm + add + rms_norm / rms_norm + add + multiply (bf16 residual only)
PREFILL_PN = os.environ.get("GEMMA4_PREFILL_PN", "1") == "1"
# q/k/v heads + q/k/v norms + rope as one program (tt/fused/pqkv.py) instead of nlp_create_qkv_heads + 3 rms_norm +
# 2 rotary_embedding_hf
PREFILL_PQ = os.environ.get("GEMMA4_PREFILL_PQ", "1") == "1"
# gate/up/multiply as one minimal_matmul with the GeGLU gate fused (one [K, 2N] tile-pair-interleaved weight) for chunks
# of at least GEGLU_MIN_M rows (shorter chunks keep the 1D gate and up matmuls, faster there)
PREFILL_GEGLU = os.environ.get("GEMMA4_PREFILL_GEGLU", "1") == "1"
GEGLU_MIN_M = int(os.environ.get("GEMMA4_PREFILL_GEGLU_MIN_M", "512"))
# 1D matmuls (chunks <= MM1D_MAX_M rows) write their outputs to L1 (interleaved) instead of DRAM, and the down
# projection (K = 7680) streams in0 in 24-tile blocks: probe_mm256 at 256 rows, µs DRAM-out -> L1-out: gate 122.6 -> 106,
# qkv 89.7 -> 82, o 54.5 -> 47.4, down 161 -> 156 (bw24: 147.7)
MM1D_L1 = os.environ.get("GEMMA4_PREFILL_MM_L1", "1") == "1"
# 1D down projection in0 block: 24 is ~0.6 ms faster per 256-row chunk but changes the K accumulation order and
# measured slightly worse served KL on all four texts (gpqa 0.0175 -> 0.0198 mean); 8 keeps the bf16-exact results
DOWN_BW = int(os.environ.get("GEMMA4_PREFILL_DOWN_BW", "8"))
# row-parallel o / down projections of chunks with at least RS_O_MIN / RS_D_MIN rows: fused matmul + reduce-scatter over
# rows (ttnn.experimental.matmul_reduce_scatter_prefill: the partials meet on the fabric and add in fp32) + all_gather,
# instead of minimal_matmul + all_reduce. tests/probe_mmrs.py, ms (o M=512/1024/2048/3072/4096): 0.201 -> 0.176,
# 0.365 -> 0.261, 0.703 -> 0.488, 0.971 -> 0.646, 1.274 -> 0.841; down M=512: 0.363 -> 0.369, 1024: 0.631 -> 0.522,
# 2048: 1.270 -> 0.853, 3072: 1.687 -> 1.296, 4096: 1.877 -> 1.897 (kept for 4096 too: one summation order for every
# chunk of 1024+ rows). In the model it gained ~1% at 4096 (0.487 -> 0.482 s) and moved the prefill logits vs fp32
# both ways (gpqa KL mean 0.0076 -> 0.0120, p95 0.0245 -> 0.0238; code top-1 0.9894 -> 0.9871): off by default.
PREFILL_RS = os.environ.get("GEMMA4_PREFILL_RS", "0") == "1" and not _INV
# minimal_matmul block sizes per per-chip weight shape (K, N): (M_block, K_block, N_block, subblock_h, subblock_w),
# from tests/probe_mm_cfg.py (4096 rows, interleaved rounds, median ms default -> table): qkv sliding 0.774 -> 0.628,
# qkv global 0.925 -> 0.793, o 0.365 -> 0.320 / 0.608 -> 0.564, GeGLU 2.710 -> 2.455, down 1.049 -> 1.034. The op's
# default is 8 x 8 x 8 with 2 x 2 subblocks for every shape. Independent of M, so a row's sums keep their order in any
# chunk length.
# prefill all-reduces in bfp8 for chunks of >= 512 rows (opt-in: see REPORT.md attempts)
PREFILL_AR_BF8 = os.environ.get("GEMMA4_PREFILL_AR_BF8", "0") == "1"
# opt-in (off): chunks of <= AR_AG_MAX rows sum the two chips' partials as all_gather + fast_reduce_nc, one Ethernet
# phase instead of reduce-scatter + all-gather: 68 vs 95 µs per call at 256 rows, 128-token prefill 50.0 -> 46.6 ms.
# Off because its sums round differently from all_reduce (1299 of 983040 values; tests/probe_ar.py), so a row prefilled
# in a short chunk no longer equals the same row in a long chunk (session reuse == cold prefill, served-check), and
# the exact variant (gather + slices + add) is as slow as all_reduce. REPORT attempts.
AR_AG_MAX = int(os.environ.get("GEMMA4_PREFILL_AR_AG_MAX", "0"))
ORDER_BY_START = True  # rows of one prefill call run writers first (see prefill_forward); False only in a test
PREFILL_MMCFG = os.environ.get("GEMMA4_PREFILL_MMCFG", "0") == "1"  # off: no in-model gain (see REPORT)
MM_BLOCKS = {
    (3840, 4096): (4, 4, 16, 1, 4),
    (3840, 5120): (4, 8, 16, 4, 1),
    (2048, 3840): (4, 8, 4, 1, 4),
    (4096, 3840): (4, 8, 4, 1, 4),
    (7680, 3840): (4, 8, 4, 4, 1),
    (3840, 15360): (2, 20, 16, 2, 2),  # fused GeGLU (gate/up pairs); 2.455 ms median (4:20:16: 1.42 MB of CBs)
}
# circular-buffer bytes a config may take: the static CB region starts at ~145 KB and must end below the lowest L1
# buffer, 1322688 in the vLLM server (decode's persistent L1): ~1.18 MB; configs above this budget use the default
MM_CB_BUDGET = int(os.environ.get("GEMMA4_PREFILL_MMCFG_CB", str(1100 << 10)))


def mm_cb_bytes(b, glu):
    mb, kb, nb = b[0], b[1], b[2]
    out = 2 * mb * nb * 2048 // (2 if glu else 1)
    return 2 * mb * kb * 2048 + 2 * kb * nb * 1088 + out + mb * nb * 4096


RS_O_MIN = int(os.environ.get("GEMMA4_PREFILL_RS_O_MIN", "512"))
RS_D_MIN = int(os.environ.get("GEMMA4_PREFILL_RS_D_MIN", "1024"))


def geglu_interleave(wg, wu):
    """[..., K, N] gate and up -> [..., K, 2N]: column tile 2p = gate tile p, 2p+1 = up tile p (minimal_matmul
    fuse_swiglu layout)."""
    *b, k, n = wg.shape
    return torch.stack([wg.reshape(*b, k, n // 32, 32), wu.reshape(*b, k, n // 32, 32)], -2).reshape(*b, k, 2 * n)


def _ck(fid, fp32=True, l1acc=False, approx=False):
    return ttnn.init_device_compute_kernel_config(
        ttnn.device.Arch.BLACKHOLE,
        math_fidelity=fid,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=l1acc,
    )


class Timer:
    """Optional per-part timing (synchronizes the device at part boundaries: use only for profiling runs)."""

    def __init__(self, mesh, on=False):
        self.mesh, self.on = mesh, on
        self.t = defaultdict(float)
        self.n = defaultdict(int)
        self._last = None

    def start(self):
        if self.on:
            ttnn.synchronize_device(self.mesh)
            self._last = time.perf_counter()

    def mark(self, name):
        if self.on:
            ttnn.synchronize_device(self.mesh)
            now = time.perf_counter()
            self.t[name] += now - self._last
            self.n[name] += 1
            self._last = now


class PrefillModel:
    def __init__(
        self,
        mesh,
        cfg: Gemma4Config = None,
        layers=None,
        max_pos=262144 + 8192,
        chunk=4096,
        mm_fidelity=ttnn.MathFidelity.HiFi2,
        cache_root=CACHE_ROOT,
        load_embedding=True,
        sdpa_chunks=None,
        weight_dtype=ttnn.bfloat8_b,
        sdpa_fp32_acc=None,
        residual_fp32=False,
    ):
        self.mesh = mesh
        self.cfg = cfg = cfg or Gemma4Config()
        self.layers = list(range(cfg.n_layers)) if layers is None else list(layers)
        self.chunk = chunk
        assert chunk % ALIGN == 0
        lcm = 24576  # every chunk bucket divides the rope tables' length (offset-free rope slices, _dyn_slice)
        self.max_pos = -(-max_pos // lcm) * lcm
        self.cache_root = cache_root
        self.wdt = weight_dtype
        self.res_dt = ttnn.float32 if residual_fp32 else ttnn.bfloat16
        self.mm_ck = _ck(mm_fidelity, fp32=True, l1acc=True)
        self.rs_ck = ttnn.ComputeConfigDescriptor(
            math_fidelity=mm_fidelity, fp32_dest_acc_en=True, math_approx_mode=False
        )
        self.norm_ck = _ck(ttnn.MathFidelity.HiFi4, fp32=True)
        # fp32_dest_acc_en=False would select the streaming SDPA kernel (K range narrowed to the window, 4x faster on
        # sliding layers) but it doubled the logits KL vs fp32 on selfref_2000 (doc/PREFILL.md): keep fp32 dest.
        acc = sdpa_fp32_acc or {"sliding": True, "global": True}
        self.sdpa_ck = {k: _ck(ttnn.MathFidelity.HiFi2, fp32=v) for k, v in acc.items()}
        grid = mesh.compute_with_storage_grid_size()
        sc = sdpa_chunks or {"sliding": (128, 256), "global": (128, 128)}
        self.sdpa_pc = {
            k: ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=grid, q_chunk_size=q, k_chunk_size=kk, exp_approx_mode=False
            )
            for k, (q, kk) in sc.items()
        }
        self.q_chunk = max(q for q, _ in sc.values())
        try:
            self.gelu_act = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH)
        except Exception:  # noqa
            self.gelu_act = None
        self.timer = Timer(mesh, False)
        self.pn = pnorm.PNorm(mesh, cfg.hidden, cfg.eps) if PREFILL_PN else None
        self.pq = pqkv.PQkv(mesh, cfg.eps) if PREFILL_PQ else None
        self.w = {}
        for i in self.layers:
            self.w[i] = self._load_layer(i)
        self._load_rope()
        # embedding: the decode model's raw bf16 table (shared object when given) times the exact scale sqrt(H)
        # (the fp32 reference's scale; HF's bf16 checkpoint rounds it to 62.0, see REPORT.md)
        if isinstance(load_embedding, ttnn.Tensor):
            self.emb = load_embedding
        else:
            from .fused.lm_head import load_embedding as _le

            self.emb = _le(mesh) if load_embedding else None
        self.embed_scale = math.sqrt(cfg.hidden)
        self.io = {}  # persistent device inputs (_in)
        self._io_last = {}
        self._capturing, self._touched, self._recording = False, set(), None
        self.traces = {}  # trace_key -> trace id (capture_traces)
        self.slab_out = None
        self._io_frozen = False

    # ------------------------------------------------------------------ weights
    def _cached(self, name, make, dtype, layout=ttnn.TILE_LAYOUT, shard=True):
        """make() -> torch tensor [2, ...] (per chip, shard=True) or [...] (replicated). Cached on disk."""
        dn = {ttnn.bfloat8_b: "BFLOAT8_B", ttnn.bfloat16: "BFLOAT16", ttnn.float32: "FLOAT32"}[dtype]
        ln = "TILE" if layout == ttnn.TILE_LAYOUT else "ROW_MAJOR"
        base = os.path.join(self.cache_root, name)
        path = f"{base}_dtype_{dn}_layout_{ln}.tensorbin"
        mapper = ttnn.ShardTensorToMesh(self.mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(self.mesh)
        t = ttnn.as_tensor(
            None if os.path.isfile(path) else make(),
            dtype=dtype,
            layout=layout,
            device=None,
            mesh_mapper=mapper,
            cache_file_name=base,
        )
        return ttnn.to_device(t, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _load_layer(self, i):
        cfg = self.cfg
        glob = cfg.is_global(i)
        hd = cfg.head_dim(i)
        host = {}

        def hw():
            if not host:
                host[0] = W.layer_weights(i, cfg, 0)
                host[1] = W.layer_weights(i, cfg, 1)
            return host

        def qkv():
            out = []
            for c in (0, 1):
                w = hw()[c]
                if glob:
                    m = torch.cat([w["wq"], w["wk"], w["wk"]], 1)
                else:
                    m = torch.cat([w["wq"], w["wk"], w["wv"]], 1)
                out.append(m[None, None])
            return torch.cat(out, 0)

        per_chip = lambda key: (lambda: torch.cat([hw()[c][key][None, None] for c in (0, 1)], 0))
        rm = lambda key: (lambda: hw()[0][key].reshape(1, 1, -1, 32))
        p = f"L{i:02d}_"
        d = {
            "wqkv": self._cached(p + "wqkv", qkv, self.wdt),
            "wo": self._cached(p + "wo", per_chip("wo"), self.wdt),
            "wg": self._cached(p + "wg", per_chip("wg"), self.wdt),
            "wu": self._cached(p + "wu", per_chip("wu"), self.wdt),
            "wd": self._cached(p + "wd", per_chip("wd"), self.wdt),
            "q_norm": self._cached(p + "q_norm", rm("q_norm"), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, False),
            "k_norm": self._cached(p + "k_norm", rm("k_norm"), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, False),
            "post_attn_norm": self._cached(
                p + "post_attn_norm", rm("post_attn_norm"), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, False
            ),
            "post_ff_norm": self._cached(
                p + "post_ff_norm", rm("post_ff_norm"), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, False
            ),
        }
        if PREFILL_GEGLU:
            wgu = lambda: geglu_interleave(per_chip("wg")(), per_chip("wu")())
            d["wgu"] = self._cached(p + "wgu", wgu, self.wdt)
        if PREFILL_PQ:
            wt = lambda key: (lambda: pqkv.weight_tiles(hw()[0][key]))
            d["pq_wq"] = self._cached(p + "pq_wq", wt("q_norm"), ttnn.bfloat16, ttnn.TILE_LAYOUT, False)
            d["pq_wk"] = self._cached(p + "pq_wk", wt("k_norm"), ttnn.bfloat16, ttnn.TILE_LAYOUT, False)
        if PREFILL_PN:
            gt = lambda key: (lambda: pnorm.gamma_tiles(hw()[0][key]))
            d["pn_g_pa"] = self._cached(p + "pn_g_pa", gt("post_attn_norm"), ttnn.bfloat16, ttnn.TILE_LAYOUT, False)
            d["pn_g_pf"] = self._cached(p + "pn_g_pf", gt("post_ff_norm"), ttnn.bfloat16, ttnn.TILE_LAYOUT, False)
        sc_path = os.path.join(self.cache_root, f"{p}layer_scalar.txt")
        if not os.path.isfile(sc_path):
            os.makedirs(self.cache_root, exist_ok=True)
            with open(sc_path, "w") as f:
                f.write(repr(hw()[0]["layer_scalar"]))
        d["layer_scalar"] = float(open(sc_path).read())
        host.clear()
        return d

    def _load_rope(self):
        self.rope = {}
        for kind in ("sliding", "global"):
            mp = self.max_pos

            def mk(which, kind=kind, mp=mp):
                cos, sin = W.rope_tables(self.cfg, kind, mp)
                return (cos if which == 0 else sin)[None, None]

            self.rope[kind] = tuple(
                self._cached(f"rope_{kind}_{mp}_{n}", (lambda j=j: mk(j)), ttnn.bfloat16, shard=False)
                for j, n in enumerate(("cos", "sin"))
            )

    def _load_embedding(self):
        return self._cached(
            "embed_scaled", lambda: W.embedding_scaled(), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, shard=False
        )

    # ------------------------------------------------------------------ helpers
    def _in(self, name, t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT):
        """Persistent device input `name` set to the host tensor t (replicated). Allocated on first use (in the eager
        warmup, before any trace exists), then rewritten in place: chunks allocate no inputs, and a captured prefill
        trace reads them at fixed addresses."""
        if self._capturing:  # inside a trace capture: no writes; the inputs were set just before
            self._touched.add(name)
            return self.io[name]
        if self._recording is not None:
            self._recording.add(name)
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        if dtype in (ttnn.int32, ttnn.uint32):
            t = t.to(torch.int32)
        h = ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, mesh_mapper=rep)
        d = self.io.get(name)
        last = self._io_last.get(name)
        if d is not None and last is not None and last.dtype == t.dtype and torch.equal(last, t):
            return d  # unchanged (layers re-set the same block ids and masks within a chunk)
        self._io_last[name] = t.clone()
        if d is None:
            if self._io_frozen:
                raise RuntimeError(f"prefill input {name} first used after warmup")
            d = self.io[name] = ttnn.to_device(h, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            ttnn.copy_host_to_device_tensor(h, d)
        return d

    def _splice_mask(self, kind, keep_rows, nkv, blk, hd):
        """Mask keeping rows [0, keep_rows) of a block (persistent input, one per layer kind)."""
        m = torch.zeros(1, nkv, blk, hd)
        m[:, :, :keep_rows] = 1
        return self._in(f"mask_{kind}", m, ttnn.bfloat16, ttnn.TILE_LAYOUT)

    def _dyn_slice(self, t, name, start, dim, size, output_tensor=None):
        """t[start : start+size] along dim (other dims whole) with the offset in a device tensor (persistent input
        `name`): the program does not depend on the offset (a static ttnn.slice hashes its start, so every new offset
        would compile a new program after the decode traces are captured). Needs t.shape[dim] % size == 0."""
        shp = list(t.shape)
        ts, te = self._slice_inputs(name, shp, start, dim, size)
        return ttnn.slice(t, ts, te, slice_dim=dim, num_devices=shp[dim] // size, output_tensor=output_tensor)

    def _slice_inputs(self, name, shp, start, dim, size):
        assert shp[dim] % size == 0, (shp, dim, size)
        st = [0] * len(shp)
        st[dim] = start
        en = list(shp)
        en[dim] = start + size
        ts = self._in(name + ".start", torch.tensor(st), ttnn.uint32)
        te = self._in(name + f".end{size}x{shp[-1]}", torch.tensor(en), ttnn.uint32)
        return ts, te

    def embed(self, ids):
        """ids: torch [S] int -> [1,1,S,H] bf16 TILE."""
        t = self._in(f"ids{ids.numel()}", ids.reshape(1, -1), ttnn.uint32)
        x = ttnn.embedding(t, self.emb, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        xf = ttnn.typecast(x, ttnn.float32)
        ttnn.deallocate(x)
        x = ttnn.multiply(xf, self.embed_scale, dtype=self.res_dt)  # fp32 product, rounded once to the residual dtype
        ttnn.deallocate(xf)
        return ttnn.reshape(x, (1, 1, ids.numel(), self.cfg.hidden))

    def _bf(self, x):
        return x if x.dtype == ttnn.bfloat16 else ttnn.typecast(x, ttnn.bfloat16)

    def _res(self, x):
        return x if x.dtype == self.res_dt else ttnn.typecast(x, self.res_dt)

    def _mm(self, x, w, act=None):
        M, K, N = x.shape[-2], x.shape[-1], w.shape[-1]
        if M <= MM1D_MAX_M:
            return ttnn.matmul(
                x,
                w,
                program_config=self._cfg_1d(M, K, N, act),
                compute_kernel_config=self.mm_ck,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.L1_MEMORY_CONFIG if MM1D_L1 else ttnn.DRAM_MEMORY_CONFIG,
            )
        return ttnn.experimental.minimal_matmul(
            x, w, fused_activation=act, compute_kernel_config=self.mm_ck, dtype=ttnn.bfloat16, **self._mmcfg(K, N)
        )

    def _mmcfg(self, K, N):
        b = MM_BLOCKS.get((K, N)) if PREFILL_MMCFG else None
        if b is None or mm_cb_bytes(b, N == 15360) > MM_CB_BUDGET:
            return {}
        g = self.mesh.compute_with_storage_grid_size()
        return {
            "config": ttnn.MinimalMatmulConfig(
                M_block_size=b[0],
                K_block_size=b[1],
                N_block_size=b[2],
                subblock_h=b[3],
                subblock_w=b[4],
                compute_with_storage_grid_size=ttnn.CoreCoord(g.x, g.y),
            )
        }

    def _cfg_1d(self, M, K, N, act):
        """1D in0-multicast matmul for short chunks: each core reads its own weight columns once (probe_prefill_mm:
        at M=256 gate 126 vs 191 µs, down 166 vs 203, qkv 95 vs 115, o 60 vs 66 for minimal_matmul; slower from
        M=512)."""
        grid = self.mesh.compute_with_storage_grid_size()
        Mt, Kt, Nt = M // 32, K // 32, N // 32
        pn = -(-Nt // (grid.x * grid.y))
        while Nt % pn:
            pn += 1
        sw = max(w for w in range(1, 5) if pn % w == 0)
        sh = max(h for h in range(1, 5) if Mt % h == 0 and h * sw <= 4)
        bw = max(b for b in (8, 4, 2, 1) if Kt % b == 0)
        if MM1D_L1 and Kt >= 240 and Kt % DOWN_BW == 0:
            bw = DOWN_BW  # down projection (probe_mm256: 161 -> 147.7 µs at 24, see DOWN_BW)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            in0_block_w=bw,
            out_subblock_h=sh,
            out_subblock_w=sw,
            out_block_h=Mt,
            out_block_w=pn,
            per_core_M=Mt,
            per_core_N=pn,
            fuse_batch=True,
            fused_activation=act,
            mcast_in0=True,
        )

    def _heads(self, nh, S, hd):
        """A [1, nh, S, hd] bf16 DRAM head tensor (PQ outputs)."""
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, nh, S, hd]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def _act(self, S):
        """A [1, 1, S, H] bf16 DRAM activation (PN outputs)."""
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, S, self.cfg.hidden]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def _allreduce(self, x):
        if PREFILL_AR_BF8 and x.shape[-2] >= 512:
            # half the Ethernet bytes: the two partials are sent and summed as bfp8 (accuracy-for-speed, REPORT.md)
            x8 = ttnn.typecast(x, ttnn.bfloat8_b)
            r8 = ttnn.all_reduce(x8, cluster_axis=1, topology=ttnn.Topology.Linear)
            ttnn.deallocate(x8)
            r = ttnn.typecast(r8, ttnn.bfloat16)
            ttnn.deallocate(r8)
            return r
        if x.shape[-2] <= AR_AG_MAX:
            g = ttnn.all_gather(x, dim=1, cluster_axis=1, topology=ttnn.Topology.Linear)  # [1, 2, S, H]
            r = ttnn.experimental.fast_reduce_nc(g, dims=[1], output=None, compute_kernel_config=None)
            ttnn.deallocate(g)
            return r
        return ttnn.all_reduce(x, cluster_axis=1, topology=ttnn.Topology.Linear)

    def _mm_ar(self, x, w, min_rows):
        """Row-parallel projection summed over the two chips: fused matmul + reduce-scatter + all_gather for chunks
        of at least min_rows rows (PREFILL_RS), else matmul + all_reduce."""
        if PREFILL_RS and x.shape[-2] >= min_rows:
            w2 = w if len(w.shape) == 2 else ttnn.reshape(w, (w.shape[-2], w.shape[-1]))  # the op takes a 2D weight
            r = ttnn.experimental.matmul_reduce_scatter_prefill(
                x, w2, cluster_axis=1, scatter_dim=-2, topology=ttnn.Topology.Linear, compute_kernel_config=self.rs_ck
            )
            o = ttnn.all_gather(r, dim=2, cluster_axis=1, topology=ttnn.Topology.Linear)
            ttnn.deallocate(r)
            return o
        y = self._mm(x, w)
        o = self._allreduce(y)
        ttnn.deallocate(y)
        return o

    def _rms(self, x, w=None):
        return ttnn.rms_norm(x, epsilon=self.cfg.eps, weight=w, compute_kernel_config=self.norm_ck)

    # ------------------------------------------------------------------ one layer on one chunk
    def layer_forward(self, i, x, ctx):
        """x [1,1,S,H] for absolute positions [ctx.a, ctx.a+S). ctx: chunk context (rope slices, tables, splice)."""
        cfg, w, T = self.cfg, self.w[i], self.timer
        glob = cfg.is_global(i)
        kind = "global" if glob else "sliding"
        hd = cfg.head_dim(i)
        nkv = cfg.kv_heads_per_chip(i)
        nh = cfg.q_heads_per_chip()
        S = x.shape[-2]
        T.start()
        qkv = self._mm(self._bf(x), w["wqkv"])
        T.mark(f"{kind}.qkv_mm")
        cos, sin = ctx.rope[kind]
        if self.pq is not None:
            q, k, v = self._heads(nh, S, hd), self._heads(nkv, S, hd), self._heads(nkv, S, hd)
            self.pq(qkv, nh, nkv, hd, w["pq_wq"], w["pq_wk"], cos, sin, q, k, v)
            ttnn.deallocate(qkv)
        else:
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv, num_heads=nh, num_kv_heads=nkv, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            ttnn.deallocate(qkv)
            q = self._rms(q, w["q_norm"])
            k = self._rms(k, w["k_norm"])
            v = self._rms(v)
            q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, compute_kernel_config=self.norm_ck)
            k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, compute_kernel_config=self.norm_ck)
        T.mark(f"{kind}.qkv_post")
        lc = ctx.cache.layer(i)
        self._fill(lc.k, k, ctx, lc.group, lc.block_size)
        self._fill(lc.v, v, ctx, lc.group, lc.block_size)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        T.mark(f"{kind}.fill")
        pt, start = ctx.sdpa_table[lc.group]
        attn = ttnn.transformer.chunked_scaled_dot_product_attention(
            q,
            lc.k,
            lc.v,
            pt,
            chunk_start_idx_tensor=start,
            scale=1.0,
            program_config=self.sdpa_pc[kind],
            compute_kernel_config=self.sdpa_ck[kind],
            sliding_window_size=None if glob else cfg.window,
        )
        ttnn.deallocate(q)
        T.mark(f"{kind}.sdpa")
        attn = ttnn.experimental.nlp_concat_heads(attn, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        o = self._mm_ar(attn, w["wo"], RS_O_MIN)
        ttnn.deallocate(attn)
        T.mark(f"{kind}.o_mm+allreduce")
        pn = self.pn is not None and x.dtype == ttnn.bfloat16
        if pn:
            x2, h = self.pn("attn", o, x, w["pn_g_pa"], self._act(S), self._act(S))
            ttnn.deallocate(o)
        else:
            o2 = self._rms(o, w["post_attn_norm"])
            ttnn.deallocate(o)
            x2 = ttnn.add(x, self._res(o2))
            ttnn.deallocate(o2)
            h = self._bf(self._rms(x2))
        T.mark(f"{kind}.norms")
        if "wgu" in w and self.gelu_act is not None and S >= GEGLU_MIN_M and S > MM1D_MAX_M:
            m = ttnn.experimental.minimal_matmul(
                h,
                w["wgu"],
                fused_activation=self.gelu_act,
                fuse_swiglu=True,
                compute_kernel_config=self.mm_ck,
                dtype=ttnn.bfloat16,
                **self._mmcfg(h.shape[-1], w["wgu"].shape[-1]),
            )
            ttnn.deallocate(h)
            T.mark("mlp.geglu_mm")
        else:
            g = self._mm(h, w["wg"], self.gelu_act)
            if self.gelu_act is None:
                g = ttnn.gelu(g, variant=ttnn.GeluVariant.Tanh)
            u = self._mm(h, w["wu"])
            ttnn.deallocate(h)
            T.mark("mlp.gate_up_mm")
            m = ttnn.mul(g, u)
            ttnn.deallocate(g)
            ttnn.deallocate(u)
            T.mark("mlp.mul")
        y = self._mm_ar(m, w["wd"], RS_D_MIN)
        ttnn.deallocate(m)
        T.mark("mlp.down_mm+allreduce")
        if pn:
            out = self.pn("ff", y, x2, w["pn_g_pf"], self._act(S), scalar=w["layer_scalar"])
            ttnn.deallocate(y)
            ttnn.deallocate(x2)
        else:
            y2 = self._rms(y, w["post_ff_norm"])
            ttnn.deallocate(y)
            x3 = ttnn.add(x2, self._res(y2))
            ttnn.deallocate(x2)
            ttnn.deallocate(y2)
            out = ttnn.multiply(x3, w["layer_scalar"])
            ttnn.deallocate(x3)
        T.mark("norms+residual")
        return out

    def _fill(self, cache_t, kv, ctx, group, blk):
        """Write rows [ctx.s0, ctx.a+S) of kv ([1,nkv,S,hd] bf16 for positions ctx.a..) into the paged cache."""
        a, s0 = ctx.a, ctx.s0
        a_l = (s0 // blk) * blk
        off = a_l - a
        _, nkv, S, hd = kv.shape
        x = kv if off == 0 else ttnn.slice(kv, (0, 0, off, 0), (1, nkv, S, hd))
        if s0 > a_l:  # splice the cached rows [a_l, s0) of the block holding s0
            b = int(ctx.rows_tables[group][s0 // blk])
            old = ttnn.typecast(self._dyn_slice(cache_t, f"blk_g{group}", b, 0, 1), ttnn.bfloat16)
            n = S - off
            head = ttnn.slice(x, (0, 0, 0, 0), (1, nkv, blk, hd)) if n > blk else x
            kind = "global" if group == 5 else "sliding"
            head = ttnn.where(self._splice_mask(kind, s0 - a_l, nkv, blk, hd), old, head)
            x = head if n == blk else ttnn.concat([head, ttnn.slice(x, (0, 0, blk, 0), (1, nkv, n, hd))], dim=2)
        x = ttnn.typecast(x, cache_t.dtype)
        ttnn.experimental.paged_fill_cache(cache_t, x, ctx.fill_table[group])
        ttnn.deallocate(x)

    # ------------------------------------------------------------------ chunk / row drivers
    def _chunk_ctx(self, cache, row_tables, a, s0, S, e=0):
        """Device inputs for a chunk at [a, a+S) whose new rows start at s0. row_tables: {group: 1-D torch int}."""

        class C:
            pass

        ctx = C()
        ctx.cache, ctx.a, ctx.s0, ctx.rows_tables, ctx.e_valid = cache, a, s0, row_tables, e
        ctx.rope = {k: tuple(self._dyn_slice(t, "rope", a, 2, S) for t in v) for k, v in self.rope.items()}
        ctx.fill_table, ctx.sdpa_table = self._table_inputs(row_tables, a, s0, e)
        return ctx

    def _table_inputs(self, row_tables, a, s0, e=0):
        """Fill and SDPA page tables (persistent inputs) of a chunk at a whose new rows start at s0."""
        fill_table, sdpa_table = {}, {}
        win = self.cfg.window
        for g, row in row_tables.items():
            blk = GLOBAL_BLOCK if g == 5 else SLIDING_BLOCK
            if e > 0 and (e - 1) // blk >= row.numel():
                raise ValueError(
                    f"page table of group {g} has {row.numel()} entries, position {e - 1} needs block index "
                    f"{(e - 1) // blk} (vLLM sliding tables use absolute block indices; see doc/PREFILL.md)"
                )
            a_l = (s0 // blk) * blk
            wf = self.chunk // blk + 2
            ft = torch.zeros(1, wf, dtype=torch.int32)
            seg = row[a_l // blk : a_l // blk + wf]
            ft[0, : seg.numel()] = seg
            fill_table[g] = self._in(f"fill_g{g}", ft)
            if g == 5:
                wg = self.max_pos // GLOBAL_BLOCK  # multiple of 8 (max_pos is a multiple of 24576)
                st = torch.zeros(1, wg, dtype=torch.int32)
                st[0, : min(wg, row.numel())] = row[:wg]
                sdpa_table[g] = (self._in(f"sdpa_g{g}", st), self._in(f"sdpa_start_g{g}", torch.tensor([a])))
            else:
                shift = max(0, a - win)  # keys below a-1023 are never attended: re-base the table
                ws = -(-((win + self.chunk) // SLIDING_BLOCK + 2) // 8) * 8  # SDPA: table rows of 32 B multiples
                st = torch.zeros(1, ws, dtype=torch.int32)
                seg = row[shift // SLIDING_BLOCK : shift // SLIDING_BLOCK + ws]
                st[0, : seg.numel()] = seg
                sdpa_table[g] = (
                    self._in(f"sdpa_g{g}", st),
                    self._in(f"sdpa_start_g{g}", torch.tensor([a - shift])),
                )
        return fill_table, sdpa_table

    # ------------------------------------------------------------------ traced chunks (short chunks are dispatch bound)
    @staticmethod
    def trace_key(S, a, s0):
        """Op sequence of a chunk: length bucket, sliding blocks skipped before s0's block, sliding / global splice."""
        a_s = (s0 // SLIDING_BLOCK) * SLIDING_BLOCK
        return (S, a_s - a, s0 > a_s, s0 % GLOBAL_BLOCK != 0)

    def _chunk_inputs(self, cache, ids_chunk, row_tables, a, s0, S, e, r):
        """Every persistent input a chunk (forward_chunk + the slab slice at row r) reads, with the same names and
        values the eager path writes; used before replaying a captured chunk."""
        self._in(f"ids{S}", ids_chunk.reshape(1, -1), ttnn.uint32)
        for t in self.rope.values():
            for x in t:
                self._slice_inputs("rope", list(x.shape), a, 2, S)
        self._table_inputs(row_tables, a, s0, e)
        for g in sorted(row_tables):
            lc = next((cache.layer(i) for i in self.layers if cache.layer(i).group == g), None)
            if lc is None:
                continue
            blk = lc.block_size
            a_l = (s0 // blk) * blk
            if s0 > a_l:
                b = int(row_tables[g][s0 // blk])
                self._slice_inputs(f"blk_g{g}", list(lc.k.shape), b, 0, 1)
                _, nkv, _, hd = lc.k.shape
                self._splice_mask("global" if g == 5 else "sliding", s0 - a_l, nkv, blk, hd)
        self._slice_inputs("slab", [1, 1, S, self.cfg.hidden], r // 32 * 32, 2, 32)

    def capture_traces(self, cache, sizes=(256, 512, 1024), offsets=(0, 64, 128, 192, 1, 65, 129, 193)):
        """Capture one trace per (bucket, op sequence) for short chunks (after warmup compiled every program, before
        decode traces exist). Returns the number captured."""
        if self.slab_out is None:
            self.slab_out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 32, self.cfg.hidden]),
                self.res_dt,
                ttnn.TILE_LAYOUT,
                self.mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
        tables = {g: torch.zeros(self.max_pos // SLIDING_BLOCK, dtype=torch.int32) for g in range(6)}
        todo = {}
        for S in sizes:
            if S > self.bucket(self.chunk):
                continue
            for d in offsets:
                key = self.trace_key(S, 0, d)
                if d < S and key not in self.traces:
                    todo.setdefault(key, (S, d))

        def chunk(S, d):
            x = self.forward_chunk(torch.zeros(S, dtype=torch.int64), cache, tables, 0, d, e=S)
            self._dyn_slice(x, "slab", S - 32, 2, 32, output_tensor=self.slab_out)
            ttnn.deallocate(x)

        # pass 1, eager: every program of every captured sequence compiles before the first capture
        eager = {}
        for key, (S, d) in todo.items():
            self._recording = set()
            chunk(S, d)
            eager[key], self._recording = self._recording, None
        ttnn.synchronize_device(self.mesh)
        # pass 2, capture
        for key, (S, d) in todo.items():
            self._recording = set()
            self._chunk_inputs(cache, torch.zeros(S, dtype=torch.int64), tables, 0, d, S, S, S - 1)
            rep_names, self._recording = self._recording, None
            self._capturing, self._touched = True, set()
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            chunk(S, d)
            ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
            self._capturing = False
            ttnn.synchronize_device(self.mesh)
            # the replay path must write exactly the inputs the chunk reads
            if rep_names != self._touched or eager[key] != self._touched:
                raise RuntimeError(
                    f"trace {key}: replay inputs {sorted(rep_names ^ self._touched)} / eager "
                    f"{sorted(eager[key] ^ self._touched)} differ from the captured chunk's"
                )
            self.traces[key] = tid
            if os.environ.get("GEMMA4_TRACE_PROBE") == "1":
                print(f"[prefill trace] captured {key} ({len(self.traces)})", flush=True)
        return len(self.traces)

    def _free_ctx(self, ctx):
        for v in ctx.rope.values():
            for t in v:
                ttnn.deallocate(t)

    def forward_chunk(self, ids_chunk, cache, row_tables, a, s0, x=None, layers=None, e=0):
        """Run layers on one chunk. ids_chunk: torch [S] (S a bucket). Returns x after the last layer [1,1,S,H]."""
        S = ids_chunk.numel() if x is None else x.shape[-2]
        ctx = self._chunk_ctx(cache, row_tables, a, s0, S, e)
        if x is None:
            x = self._res(self.embed(ids_chunk))
        for i in layers if layers is not None else self.layers:
            xn = self.layer_forward(i, x, ctx)
            ttnn.deallocate(x)
            x = xn
        self._free_ctx(ctx)
        return x

    @staticmethod
    def bucket(n):
        for b in BUCKETS:
            if b >= n:
                return b
        return math.ceil(n / ALIGN) * ALIGN

    def plan_row(self, start, end):
        """[(a, s0, e, S_pad)] chunks covering new positions [start, end)."""
        a = (start // ALIGN) * ALIGN
        out = []
        s0 = start
        while s0 < end:
            e = min(end, a + self.chunk)
            out.append((a, s0, e, self.bucket(e - a)))
            a, s0 = e, e
        return out

    def prefill_row(self, ids, start, end, row_tables, cache):
        """ids: torch [>= end] token ids of the row. Returns ([1,1,32,H] bf16 slab, row r): hidden of position end-1
        is row r of the slab."""
        last = None
        for a, s0, e, S in self.plan_row(start, end):
            chunk_ids = torch.zeros(S, dtype=torch.int64)
            chunk_ids[: e - a] = torch.as_tensor(ids[a:e])
            tid = self.traces.get(self.trace_key(S, a, s0))
            if tid is not None:
                r = (e - 1 - a) if e == end else (S - 1)
                self._chunk_inputs(cache, chunk_ids, row_tables, a, s0, S, e, r)
                ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
                if e == end:
                    h = ttnn.to_torch(ttnn.get_device_tensors(self.slab_out)[0]).reshape(32, -1)
                    last = (h.to(torch.bfloat16), r % 32)  # host rows (slab_out is rewritten by the next replay)
                continue
            x = self.forward_chunk(chunk_ids, cache, row_tables, a, s0, e=e)
            if e == end:
                r = e - 1 - a
                slab = self._bf(self._dyn_slice(x, "slab", r // 32 * 32, 2, 32))  # [1,1,32,H], row r % 32
                if self.traces:
                    # served path: no device output may outlive this row, since the next row of the same batch
                    # can replay a trace (TT_METAL_TRACE_ALLOC_TRACKING found the slab alive at that replay)
                    h = ttnn.to_torch(ttnn.get_device_tensors(slab)[0]).reshape(32, -1).to(torch.bfloat16)
                    ttnn.deallocate(slab)
                    slab = h
                last = (slab, r % 32)
            ttnn.deallocate(x)
        return last

    def warmup(self, cache: KVCache, max_chunk=None):
        """Compile every prefill program the served path can use, before decode traces are captured: one chunk per
        length bucket (<= bucket(chunk)) and per first-row offset within the aligned chunk start
        (0: aligned; 1, 65, 129, 193: splices of the first sliding/global block with 0..3 sliding blocks skipped).
        Programs do not depend on positions or block ids (see _dyn_slice), so this set is closed. Writes go to KV block
        0 (vLLM's null block). Returns the number of chunks run."""
        top = self.bucket(min(max_chunk or self.chunk, self.chunk))  # plan_row: chunks span <= self.chunk from a
        sizes = [b for b in BUCKETS if b <= top]
        tables = {g: torch.zeros(self.max_pos // SLIDING_BLOCK, dtype=torch.int32) for g in range(6)}
        n = 0
        for S in sizes:
            for d in (0, 1, 65, 129, 193):
                if d >= S:
                    continue
                ids = torch.zeros(S, dtype=torch.int64)
                x = self.forward_chunk(ids, cache, tables, 0, d, e=S)
                slab = self._bf(self._dyn_slice(x, "slab", S - 32, 2, 32))
                ttnn.deallocate(x)
                ttnn.deallocate(slab)
                n += 1
        ttnn.synchronize_device(self.mesh)
        return n

    def prefill_forward(self, tokens, start_pos, end_pos, page_tables_per_layer, cache: KVCache, host=False):
        """tokens [B, T] (history from position 0); start_pos[i], end_pos[i]: compute positions [start, end) of row i.
        page_tables_per_layer: list of 48 torch int tensors [B(+pad), W] (vLLM block tables, absolute block index).
        Returns [Bpad, 3840] bf16 TILE (Bpad = B rounded up to 32), last-token hidden state per row (zeros for pad);
        host=True: torch [B, 3840] (the served path: no program depends on B or on the row offsets)."""
        B = len(start_pos)
        groups = cache.groups
        rep_layer = {}
        for i, (g, _) in enumerate(groups):
            rep_layer.setdefault(g, i)
        # Rows run in ascending start position, not in the order given. vLLM marks a chunk's blocks as prefix-cache hits
        # when it SCHEDULES the chunk, so a row in this call may read blocks another row of the same call writes now
        # (two requests with one uncomputed prefix: the second starts where the first's current chunk ends). The
        # reader's start is past every block it shares, so it is greater than the writer's start: ascending start
        # runs every writer first. The plugin passes rows in batch-slot order, which put a reader first in served
        # tau2 (a reply garbled from its first token, 6912 cached tokens read while being written; REPORT).
        order = sorted(range(B), key=lambda r: int(start_pos[r])) if ORDER_BY_START else list(range(B))
        outs = [None] * B
        for r in order:
            s, e = int(start_pos[r]), int(end_pos[r])
            tables = {g: torch.as_tensor(page_tables_per_layer[i][r]).to(torch.int32) for g, i in rep_layer.items()}
            ids = torch.as_tensor(tokens[r])
            outs[r] = self.prefill_row(ids, s, e, tables, cache)
        if host:
            rows = []
            for slab, r in outs:
                if isinstance(slab, torch.Tensor):  # traced chunk: already on the host
                    rows.append(slab.float()[r])
                    continue
                rows.append(ttnn.to_torch(ttnn.get_device_tensors(slab)[0]).float().reshape(32, -1)[r])
                ttnn.deallocate(slab)
            return torch.stack(rows)
        assert not self.traces, "device output (host=False) is the eager test path"
        outs = [ttnn.slice(slab, (0, 0, r, 0), (1, 1, r + 1, self.cfg.hidden)) for slab, r in outs]
        bpad = max(32, math.ceil(B / 32) * 32)
        out = ttnn.concat(outs, dim=2) if B > 1 else outs[0]
        out = ttnn.reshape(out, (B, self.cfg.hidden))
        if bpad > B:
            out = ttnn.pad(out, [(0, bpad - B), (0, 0)], 0.0)
        return out


def host_logits(hidden_rows, cfg: Gemma4Config = None, lm=None):
    """hidden_rows [R, H] (torch, pre final norm) -> softcapped logits [R, V] fp32 (fp32 host LM head)."""
    cfg = cfg or Gemma4Config()
    if lm is None:
        lm = torch.cat([W.lm_head(cfg, 0), W.lm_head(cfg, 1)], 1)
    x = hidden_rows.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.eps)
    lg = x @ lm
    return torch.tanh(lg / cfg.final_softcap) * cfg.final_softcap
