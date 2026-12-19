"""vLLM TT plugin adapter for google/gemma-4-12B-it on p300 (1x2, TP=2). Contract: serving/PLUGIN_CONTRACT.md.

Decode: DecodeModel (fused P1 / P4 layers, fused LM head with per-worker top-64, device sampler), one trace per batch
bucket; token and position stay resident on device (decode_input_update_contract = 1, async decode).
Prefill: PrefillModel (chunked, absolute positions, paged cache shared with decode) -> last-token hidden rows ->
the decode LM head program -> device sampler or host logits.
Host-sampled decode steps are counted and printed (host_sampled_steps=N total_steps=M).
"""
import math
import os
import secrets
import time

import torch
from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

import ttnn

from .decode import DecodeModel
from .kv_cache import SLIDING_BLOCK, KVCache, allocate_from_plugin_specs
from .model_config import Gemma4Config
from .prefill import PrefillModel

BUCKETS = [1, 2, 4, 8, 16]
BLOCK_BYTES_PER_DEVICE = KVCache.bytes_per_block_per_device()  # sliding share + global share of one pool block


def _log(msg):
    print(f"[gemma4-adapter] {msg}", flush=True)


def _seed_stream(base, pos):
    """Per-request sampling stream start at an absolute position: the k-th sampled token of a request draws the same
    numbers whether it was chunked, preempted, moved between slots or batched differently."""
    return (int(base) * 1000003 + int(pos) * 7919) & 0x7FFFFFFF


class Gemma4ForCausalLM:
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("Use the TT prefill/decode interface")

    def forward(self, input_ids, positions, **kwargs):
        raise NotImplementedError("Use the TT prefill/decode interface")

    def compute_logits(self, hidden_states, **kwargs):
        raise NotImplementedError("Use the TT prefill/decode interface")

    model_capabilities = {
        "supports_prefix_caching": True,
        "supports_chunked_prefill": True,
        "supports_async_decode": True,
        "supports_sample_on_device": True,
        "supports_device_penalties": False,
        "max_device_top_k": 64,
        "fabric_config": {"config": ttnn.FabricConfig.FABRIC_1D},
    }
    decode_input_update_contract = 1
    _HYBRID_KV_CACHE_GROUPS_ENABLED = True
    tt_supported_decode_batch_sizes = BUCKETS

    # ------------------------------------------------------------------ setup
    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len=65536, tt_data_parallel=1, optimizations=None
    ):
        if tt_data_parallel != 1 or mesh_device.get_num_devices() != 2:
            raise ValueError("gemma-4-12B-it TT adapter runs TP=2 on a 1x2 p300 mesh")
        if max_batch_size > max(BUCKETS):
            raise ValueError(f"max_num_seqs {max_batch_size} > largest decode bucket {max(BUCKETS)}")
        obj = cls()
        obj.model_capabilities = dict(cls.model_capabilities)
        obj.mesh = mesh_device
        obj.cfg = Gemma4Config()
        obj.max_batch = max_batch_size
        obj.max_seq_len = max_seq_len
        obj.buckets = [b for b in BUCKETS if b <= max(max_batch_size, 1)] or [1]
        if obj.buckets[-1] < max_batch_size:
            obj.buckets.append(min(b for b in BUCKETS if b >= max_batch_size))
        obj.tt_supported_decode_batch_sizes = obj.buckets
        t0 = time.time()
        obj.dec = DecodeModel(mesh_device, obj.cfg, max_pos=max_seq_len + 1024)
        obj.dec.bucket(obj.buckets[0])  # shared bucket L1 at the top of L1 (see DecodeModel.l1_tensors)
        obj.l1_addrs = obj.dec.l1_addrs(obj.buckets[0])
        t1 = time.time()
        obj.pre = PrefillModel(mesh_device, obj.cfg, max_pos=max_seq_len + 8192, load_embedding=obj.dec.table)
        _log(
            f"initialized: decode weights {t1-t0:.0f}s, prefill weights {time.time()-t1:.0f}s, "
            f"max_batch {max_batch_size}, max_seq_len {max_seq_len}, buckets {obj.buckets}"
        )
        obj.cache = None
        obj.tables = {}  # bucket -> {group: device table [B, W]}
        obj.W = None
        obj.traces = {}
        obj.ptok = ttnn.from_torch(  # prefill's sampled tokens (same spec as a bucket's tok)
            torch.zeros(1, 1, 1, 32, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        obj._compiled = set()
        obj._prefill_warm = False
        obj._prefill_traced = False
        obj._l1_owner = obj.buckets[0]
        obj.base_seed = [None] * max(BUCKETS)
        obj.steps = 0
        obj.host_steps = 0
        obj.prefill_rows = 0
        obj.prefill_calls = 0  # served-speed accounting (evals/accounting.py): calls, multi-row calls, tokens, host s
        obj.prefill_multi = 0
        obj.prefill_tokens = 0
        obj.prefill_s = 0.0
        obj._last_report = time.time()
        return obj

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name=None, num_devices=2, tt_data_parallel=1, max_model_len=65536, max_num_seqs=16, **kwargs
    ):
        """Token budget of the KV pool from a per-chip DRAM budget (GEMMA4_KV_GB, default 14 GB per chip: the most
        that fits next to the decode and prefill weights; 16 runs out of DRAM at startup) at
        BLOCK_BYTES_PER_DEVICE per 64-token block; the plugin adds its per-user output and sliding headroom on top,
        which is subtracted here so the resulting pool stays inside the budget."""
        gb = float(os.environ.get("GEMMA4_KV_GB", "14"))
        blocks = int(gb * 1e9 / BLOCK_BYTES_PER_DEVICE)
        tokens = blocks * SLIDING_BLOCK
        tokens -= SLIDING_BLOCK * max_num_seqs + 1024 * max_num_seqs * 8
        # the budget, not max(budget, max_model_len): one request at max_model_len needs far fewer pool blocks than
        # max_model_len / 64 (global layers keep 256-token blocks, sliding ones only the window), and the plugin
        # raises the pool to upstream's admission floor for one such request by itself; inflating the count to
        # max_model_len made 262144 ask for 6160 blocks (20.6 GB per chip) and fail to allocate
        return tokens

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

        block = vllm_config.cache_config.block_size
        if block != SLIDING_BLOCK:
            raise ValueError(f"gemma4 TT cache requires --block-size {SLIDING_BLOCK}")
        cfg = Gemma4Config()
        out = {}
        for i in range(cfg.n_layers):
            if cfg.is_global(i):
                out[f"model.layers.{i}.self_attn"] = FullAttentionSpec(
                    block_size=block, num_kv_heads=cfg.g_kv_heads, head_size=cfg.g_head_dim, dtype=torch.bfloat16
                )
            else:
                out[f"model.layers.{i}.self_attn"] = SlidingWindowSpec(
                    block_size=block,
                    num_kv_heads=cfg.s_kv_heads,
                    head_size=cfg.s_head_dim,
                    dtype=torch.bfloat16,
                    sliding_window=cfg.window,
                )
        return out

    def allocate_kv_cache_per_layer(self, per_layer_specs):
        self.cache = allocate_from_plugin_specs(self.mesh, per_layer_specs, self.cfg)
        self.W = min(math.ceil(self.max_seq_len / SLIDING_BLOCK), self.cache.num_blocks)
        _log(
            f"KV pool {self.cache.num_blocks} blocks ({self.cache.bytes_per_device()/1e9:.2f} GB/chip), table width {self.W}"
        )
        return self.cache

    # ------------------------------------------------------------------ helpers
    def _bucket_of(self, n):
        for b in self.buckets:
            if b >= n:
                return b
        raise ValueError(f"batch {n} exceeds buckets {self.buckets}")

    def _tables_dev(self, B):
        if B not in self.tables:
            rep = ttnn.ReplicateTensorToMesh(self.mesh)
            self.tables[B] = {
                g: ttnn.from_torch(
                    torch.zeros(B, self.W, dtype=torch.int32),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=rep,
                )
                for g in range(6)
            }
        return self.tables[B]

    def _group_tables_host(self, page_table, page_tables_per_layer, B):
        """{group: [B, W] int32} from vLLM's per-layer tables (one representative layer per group)."""
        out = {}
        for i, (g, _) in enumerate(self.cache.groups):
            if g in out:
                continue
            src = page_table if page_tables_per_layer is None else page_tables_per_layer[i]
            src = torch.as_tensor(src).to(torch.int32)
            t = torch.zeros(B, self.W, dtype=torch.int32)
            r, c = min(B, src.shape[0]), min(self.W, src.shape[1])
            t[:r, :c] = src[:r, :c]
            out[g] = t
        return out

    def _upload_tables(self, B, host):
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        dev = self._tables_dev(B)
        for g, t in host.items():
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), dev[g]
            )

    def _sampling_rows(self, params, slots, positions):
        """vLLM TTSamplingParams (per-row lists, row r = submission row r) -> (k, p, temperature, seeds) for the 32
        sampler rows (sampler row r = submission row r); seed state is kept per vLLM slot slots[r]."""
        n = 32
        k, p, t, sd = [1] * n, [1.0] * n, [0.0] * n, [0] * n

        def col(name, default):
            v = getattr(params, name, None)
            if v is None:
                return [default] * len(slots)
            return list(v) if isinstance(v, (list, tuple)) else [v] * len(slots)

        ks, ps, ts, ss = col("top_k", 64), col("top_p", 1.0), col("temperature", 1.0), col("seed", None)
        for row, slot in enumerate(slots):
            k[row], p[row], t[row] = int(ks[row]), float(ps[row]), float(ts[row])
            if self.base_seed[slot] is None:
                self.base_seed[slot] = secrets.randbelow(1 << 30) if ss[row] is None else int(ss[row])
            sd[row] = _seed_stream(self.base_seed[slot], max(int(positions[row]), 0))
        return k, p, t, sd

    def _report(self):
        if time.time() - self._last_report > 60:
            self._last_report = time.time()
            _log(
                f"host_sampled_steps={self.host_steps} total_steps={self.steps} prefill_rows={self.prefill_rows} "
                f"prefill_calls={self.prefill_calls} prefill_multi={self.prefill_multi} "
                f"prefill_tokens={self.prefill_tokens} prefill_s={self.prefill_s:.1f}"
            )

    # ------------------------------------------------------------------ warmup / traces
    def _use_bucket_l1(self, B):
        """Make bucket B the owner of the shared decode L1 (DecodeModel.l1_tensors): free the current owner's
        buffers and allocate B's at the same addresses. Every decode step writes all of them before reading them,
        so they are scratch shared by all bucket traces; re-allocating them after a capture is an intentional,
        acknowledged overlap (corruptible_allocation_scope), checked here to land on the same addresses."""
        if self._l1_owner == B:
            return self.dec.bucket(B)
        if self._l1_owner is not None:
            self.dec.free_bucket_l1(self._l1_owner)
        with corruptible_allocation_scope(self.mesh):
            if B in self.dec.buckets and getattr(self.dec.buckets[B], "l1_freed", False):
                bk = self.dec.realloc_bucket_l1(B)
            else:
                bk = self.dec.bucket(B)
        if self.dec.l1_addrs(B) != self.l1_addrs:
            raise RuntimeError(f"bucket {B} L1 at {self.dec.l1_addrs(B)} != shared {self.l1_addrs}")
        self._l1_owner = B
        return bk

    def _compile(self, B):
        """Eager decode step of bucket B (compiles every program of the step, allocates its persistent inputs)."""
        bk = self._use_bucket_l1(B)
        tabs = self._tables_dev(B)
        self.dec.set_inputs(bk, [0] * B, [-1] * B)
        self.dec.step(bk, self.cache, tabs)
        ttnn.synchronize_device(self.mesh)

    def _trace(self, B):
        if B in self.traces:
            return self.traces[B]
        if B not in self._compiled:
            raise RuntimeError(f"decode bucket {B} captured before its eager warmup (programs would compile mid-trace)")
        bk = self._use_bucket_l1(B)
        tabs = self._tables_dev(B)
        self.dec.set_inputs(bk, [0] * B, [-1] * B)
        tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        self.dec.step(bk, self.cache, tabs)
        ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
        ttnn.synchronize_device(self.mesh)
        self.traces[B] = tid
        return tid

    def warmup_model_prefill(self, kv_cache=None, enable_trace=True, can_sample_on_device=True, **kwargs):
        """Eager pass (any enable_trace): compiles every prefill program the served path can use
        (PrefillModel.warmup), before any decode trace exists: a program compiled later would allocate its binaries
        behind the captured traces (the plugin's warmup contract; TT_METAL_TRACE_ALLOC_TRACKING checks it).
        enable_trace=True then captures the short-chunk prefill traces (PrefillModel.capture_traces; GEMMA4_PREFILL_TRACE
        =0 turns them off). Both run once and before decode capture."""
        if self.traces:
            if not self._prefill_warm or (enable_trace and not self._prefill_traced):
                raise RuntimeError("prefill warmup after decode capture")
            return
        if not self._prefill_warm:
            t0 = time.time()
            n = self.pre.warmup(self.cache)
            self._prefill_warm = True
            _log(f"prefill warmup: {n} chunks in {time.time()-t0:.0f}s")
        if enable_trace and not self._prefill_traced and os.environ.get("GEMMA4_PREFILL_TRACE", "1") == "1":
            t0 = time.time()
            n = self.pre.capture_traces(self.cache)
            _log(f"prefill traces: {n} captured in {time.time()-t0:.0f}s")
        self._prefill_traced = self._prefill_traced or enable_trace

    def warmup_model_decode(
        self,
        kv_cache=None,
        enable_trace=True,
        max_batch_size=None,
        num_blocks=None,
        can_sample_on_device=True,
        **kwargs,
    ):
        t0 = time.time()
        if not self._prefill_warm:
            self.warmup_model_prefill(kv_cache)
        for B in self.buckets:  # eager pass first: nothing compiles while a trace exists
            if B not in self._compiled:
                self._compile(B)
                self._compiled.add(B)
        if enable_trace:
            self.pre._io_frozen = True  # every prefill input exists now; a new one would land behind the traces
            for B in self.buckets:
                self._trace(B)
        _log(f"decode warmup (trace={enable_trace}) for buckets {self.buckets} in {time.time()-t0:.0f}s")

    # ------------------------------------------------------------------ prefill
    def prefill_forward(
        self,
        tokens,
        page_table=None,
        kv_cache=None,
        prompt_lens=None,
        empty_slots=None,
        enable_trace=True,
        sampling_params=None,
        start_pos=None,
        page_tables_per_layer=None,
        **kwargs,
    ):
        for key in (
            "pixel_values",
            "image_grid_thw",
            "mm_placeholder_offsets",
            "mm_placeholder_lengths",
            "mm_identifiers",
        ):  # the checkpoint is multimodal; text-only serving gets these empty
            v = kwargs.pop(key, None)
            if v is not None and any(x is not None for x in (v if isinstance(v, (list, tuple)) else [v])):
                raise ValueError(f"multimodal input ({key}) is not supported: text-only serving")
        if kwargs:
            raise TypeError(f"Unsupported prefill options: {list(kwargs)}")
        if kv_cache is not self.cache:
            raise ValueError("vLLM must pass the allocated cache")
        B = len(prompt_lens)
        starts = [int(s) for s in (start_pos if start_pos is not None else [0] * B)]
        ends = [int(e) for e in prompt_lens]
        slots = list(range(B)) if empty_slots is None else [int(s) for s in empty_slots]
        tabs = page_tables_per_layer if page_tables_per_layer is not None else [page_table] * self.cfg.n_layers
        Bb = self._bucket_of(B)
        if Bb not in self.traces:
            raise RuntimeError("prefill before decode warmup")
        t_pf = time.perf_counter()
        hh = self.pre.prefill_forward(tokens, starts, ends, tabs, self.cache, host=True)  # torch [B, 3840]
        # host wall of the prefill rows (synchronous: their last hidden rows are read back; includes waiting for a
        # decode step still in flight when the call starts)
        self.prefill_s += time.perf_counter() - t_pf
        self.prefill_calls += 1
        self.prefill_multi += int(B > 1)
        self.prefill_tokens += sum(e - s for s, e in zip(starts, ends))
        self.prefill_rows += B
        bk = self.dec.bucket(Bb)
        par = len(self.dec.layer_ids) % 2
        x = torch.zeros(bk.th, self.cfg.hidden)
        x[:B] = hh
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                x,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                tile=ttnn.Tile([bk.th, 32]),
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            ),
            bk.xb[par],
        )
        ttnn.generic_op(bk.io_lm, bk.p_lm)
        if sampling_params is None:
            lg = self.dec.logits_host(bk)  # [Bb, V]
            return lg[:B].unsqueeze(1)
        for row, slot in enumerate(slots):
            if starts[row] == 0:
                self.base_seed[slot] = None  # a request (re)starts: draw its seed afresh (or take its given one)
        k, p, t, sd = self._sampling_rows(sampling_params, slots, [e - 1 for e in ends])
        self.dec.sampler.set_params(k, p, t, sd)
        # own output tensor (not bk.tok, which resident decode reads next): same program as decode's sampler call
        tok = self.dec.sampler(bk.cand, out=self.ptok)
        return ttnn.to_torch(ttnn.get_device_tensors(tok)[0]).reshape(-1)[:B].long().reshape(-1, 1)

    # ------------------------------------------------------------------ decode
    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table,
        kv_cache,
        enable_trace=True,
        read_from_device=True,
        sampling_params=None,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
        page_tables_per_layer=None,
        slot_remap=None,
        **kwargs,
    ):
        if "reset_batch" in kwargs:
            raise TypeError("legacy reset_batch is not accepted (decode_input_update_contract = 1)")
        kwargs.pop("prompt_tokens", None)
        kwargs.pop("output_tokens", None)
        if kwargs:
            raise TypeError(f"Unsupported decode options: {list(kwargs)}")
        if kv_cache is not self.cache:
            raise ValueError("vLLM must pass the allocated cache")
        if reload_inputs and reload_page_table:
            raise ValueError("reload_inputs and reload_page_table are exclusive")
        n = int(tokens.shape[0])
        B = self._bucket_of(n)
        if B not in self.traces:
            raise RuntimeError(f"decode bucket {B} was not captured in warmup")
        bk = self.dec.bucket(B)
        tid = self.traces[B]
        if slot_remap is not None:
            remap = [int(r) for r in torch.as_tensor(slot_remap).flatten().tolist()]
            old = list(self.base_seed)
            for i, j in enumerate(remap):
                self.base_seed[i] = old[j]
        sampled = sampling_params is not None
        if reload_inputs:
            tok = torch.as_tensor(tokens).flatten()[:n].tolist() + [0] * (B - n)
            pos = torch.as_tensor(start_pos).flatten()[:n].tolist() + [-1] * (B - n)
            self.dec.set_inputs(bk, tok, pos)
            self._upload_tables(B, self._group_tables_host(page_table, page_tables_per_layer, B))
        elif reload_page_table:
            self._upload_tables(B, self._group_tables_host(page_table, page_tables_per_layer, B))
        if sampled and (reload_sampling_params or reset_sampling_state):
            if not reload_inputs and reset_sampling_state:
                raise ValueError("reset_sampling_state without reload_inputs")
            pos = torch.as_tensor(start_pos).flatten()[:n].tolist()
            k, p, t, sd = self._sampling_rows(sampling_params, list(range(n)), pos)
            self.dec.sampler.set_params(k, p, t, sd if reset_sampling_state else None)
        ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
        self.steps += 1
        if not sampled:
            self.host_steps += 1
        self._report()
        handle = ("tok" if sampled else "logits", bk, n)
        if not read_from_device:
            return handle
        return self.process_decode_output_host(self.read_decode_output(handle), is_tokens=sampled)

    def read_decode_output(self, tt_out, async_read=False):
        kind, bk, n = tt_out
        if kind == "tok":
            host = [ttnn.get_device_tensors(bk.tok)[0].cpu(blocking=not async_read)]
        else:
            host = [t.cpu(blocking=not async_read) for t in ttnn.get_device_tensors(bk.logits)]
        out = (kind, host, n)
        if async_read:
            return out, [ttnn.record_event(self.mesh, 0)]
        return out

    def process_decode_output_host(self, tt_out, is_tokens=False):
        if isinstance(tt_out, tuple) and len(tt_out) == 3 and not isinstance(tt_out[1], list):
            tt_out = self.read_decode_output(tt_out)
        kind, host, n = tt_out
        if kind == "tok":
            return ttnn.to_torch(host[0]).reshape(-1)[:n].long().reshape(-1, 1)
        lg = torch.cat([ttnn.to_torch(x).float().reshape(32, -1) for x in host], -1)
        return lg[:n].unsqueeze(1)

    def release_persistent_capture(self):
        for tid in self.traces.values():
            try:
                ttnn.release_trace(self.mesh, tid)
            except Exception:  # noqa: BLE001
                pass
        self.traces = {}
        _log(f"final host_sampled_steps={self.host_steps} total_steps={self.steps} prefill_rows={self.prefill_rows}")
