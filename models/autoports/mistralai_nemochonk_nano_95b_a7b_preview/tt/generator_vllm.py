"""vllm-tt-plugin adapter for NemoChonk-Nano (registered as NemoChonkForCausalLM through TT_MODEL_CLASS_OVERRIDES).

Interface: serving/README.md (plugin 67e1fac docs/MODEL_INTERFACE.md, DECODE_RELOAD_CONTRACT.md).
vLLM sees 8 attention layers of (blocks, 1, block_size, 256) (config.json num_hidden_layers = 8); the KV and DSA
indexer caches of the 8 MQA blocks are allocated by the model with the same block count, so vLLM's block ids index
them; GDP recurrent/conv state is slot-owned inside the model.
Host-vs-device sampled decode and prefill steps are counted and written every 20 decode steps to $NEMOCHONK_STATS_PATH
(json). Sampling under the card setup (serving/README.md "Device sampling under the card setup"):
  * vLLM grammar (the mistral parsers attach one to every chat request): plugin DEVICE_GRAMMAR_CONTRACT.md for decode
    (decode_forward(defer_device_sampling=True) + sample_deferred_decode) and its prefill extension
    (prefill_forward(defer_device_sampling=True) + sample_deferred_prefill, capability supports_device_grammar_prefill);
    the packed mask is applied to the logits on device before top-k (TTSampling grammar path, persistent buffer).
  * min_p on device (capability supports_device_min_p): TTSampling min_p on the gathered candidates.
$NEMOCHONK_MINP_PROBE (path, jsonl): for host-read logits rows, record how much min_p=0.005 probability mass lies beyond
rank 32 (the device sampler's candidate bound).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

import ttnn

from . import kv_budget
from .common import dram_free_bytes, fabric_router_config
from .generator import NemoGenerator

BLOCK = int(os.environ.get("NEMOCHONK_BLOCK_SIZE", "128"))
SNAPSHOTS = int(os.environ.get("NEMOCHONK_SNAPSHOTS", "64"))  # GDP prefix-snapshot pool (PrefixCache)


def _snapshot_bytes() -> int:
    """GDP prefix-snapshot pool per chip (tt/snapshots.py: conv + rec of every GDP layer per entry)."""
    if not PREFIX:
        return 0
    from . import ckpt
    from .gdp.decode import H_LOCAL, K, QKV_W, V

    n_gdp = sum(1 for b in ckpt.blocks() if b.mixer == "gdp")
    return SNAPSHOTS * n_gdp * (3 * QKV_W * 2 + H_LOCAL * K * V * 4)


def _log(msg):
    print("[nemochonk] " + msg, flush=True)


def _l1s(mesh):
    """L1_SMALL per bank (allocated, largest free) from the host allocator (no device sync), or None when
    NEMOCHONK_L1S_LOG=0. Every cached CCL program holds its global semaphores there for the process lifetime
    (rc_served4 died when the 24576 B per bank ran out); logged at start, after the warm-ups and with every sampling
    stats line."""
    if os.environ.get("NEMOCHONK_L1S_LOG", "1") == "0":
        return None
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
    return int(v.total_bytes_allocated_per_bank), int(v.largest_contiguous_bytes_free_per_bank)


def _l1s_log(mesh, label):
    a = _l1s(mesh)
    if a is not None:
        _log(f"L1_SMALL {label}: allocated {a[0]} B per bank, largest free {a[1]} B")


@dataclass
class _Deferred:
    """One forward whose sampling waits for vLLM's sample-time grammar mask (opaque to the plugin)."""

    kind: str  # "decode" | "prefill"
    positions: torch.Tensor  # decode: start_pos per row; prefill: last position per row
    slots: list = field(default_factory=list)  # prefill: destination slot per row
    rows: int = 0
    reload_sampling: bool = False  # decode: reload_sampling_params or reset_sampling_state captured at submission
    consumed: bool = False


def _minp_probe_rows(logits: torch.Tensor, path: str, kind: str, min_p=0.005, bound=32):
    """Per row (temperature 1): number of min_p survivors, their probability mass beyond rank `bound` (share of the
    min_p-filtered distribution the device sampler cannot draw), and the full-softmax mass beyond rank `bound`."""
    recs = []
    for row in logits.float():
        if not torch.isfinite(row).any() or float(row.abs().max()) == 0.0:
            continue
        p = torch.softmax(row, -1)
        sp, _ = torch.sort(p, descending=True)
        keep = sp >= min_p * sp[0]
        surv = int(keep.sum())
        kept = sp[keep]
        recs.append(dict(kind=kind, survivors=surv, minp_mass_beyond=float(kept[bound:].sum() / kept.sum()),
                         full_mass_beyond=float(sp[bound:].sum()), p_max=float(sp[0])))
    with open(path, "a") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


PREFIX = os.environ.get("NEMOCHONK_PREFIX_CACHING", "1") == "1"


class NemoChonkForCausalLM:
    model_capabilities = {
        "supports_prefix_caching": PREFIX,
        "prefix_cache_recurrent_state_in_model": PREFIX,  # GDP state snapshots (tt/prefix.py)
        "supports_chunked_prefill": True,
        "supports_async_decode": True,
        "supports_sample_on_device": True,
        "max_device_top_k": 32,
        "supports_device_penalties": False,
        "supports_device_grammar": True,  # DEVICE_GRAMMAR_CONTRACT.md (decode)
        "supports_device_grammar_prefill": True,  # plugin extension: deferred grammar sampling of the final prefill chunk
        "supports_device_min_p": True,  # TTSampling min_p on the gathered candidates
        # unset top_k + min_p on device: exact while < 32 tokens pass min_p; counted on device (stats minp_bound_*)
        "supports_device_min_p_unset_top_k": True,
        "supports_original_prompt_lens": True,
        "supports_prefill_sampling_mask": True,
        "preserve_prefill_state_slots": True,
        "fabric_config": {"config": ttnn.FabricConfig.FABRIC_1D_RING, "router_config": fabric_router_config()},
    }
    decode_input_update_contract = 1

    # vLLM's registry wants a generative-model shape; the TT plugin never calls these.
    def compute_logits(self, hidden_states, sampling_metadata=None):
        raise NotImplementedError

    def embed_input_ids(self, input_ids):
        raise NotImplementedError

    def forward(self, input_ids, positions):
        raise NotImplementedError

    # ------------------------------------------------------------------ class hooks
    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len=None, tt_data_parallel=1,
                              optimizations=None, **kwargs):
        if tt_data_parallel != 1:
            raise ValueError("NemoChonk runs DP=1 on the whole mesh")
        torch.set_num_threads(8)
        max_seq_len = int(max_seq_len or 1048576)
        gen = NemoGenerator(mesh_device, max_batch=max_batch_size, max_seq_len=max_seq_len,
                            block_size=int(os.environ.get("NEMOCHONK_BLOCK_SIZE", "128")))
        return cls(gen)

    @classmethod
    def get_max_tokens_all_users(cls, model_name=None, num_devices=None, tt_data_parallel=1, max_model_len=None,
                                 max_num_seqs=None, **kwargs) -> int:
        """KV pool in tokens. MQA caches are replicated on every chip (1 KV head); sized from the DRAM left after
        weights (measured: NEMOCHONK_KV_TOKENS overrides)."""
        env = os.environ.get("NEMOCHONK_KV_TOKENS")
        if env:
            return int(env)
        # tt/kv_budget.py: (free DRAM after weights + decode build - GDP snapshot pool - prefill reserve) / bytes per
        # block, clamped to >= one request at max_model_len (+ the plugin's max_num_seqs output-reservation blocks);
        # the reserve is checked against the real free DRAM in allocate_kv_cache (startup fails if it does not fit).
        # Was a fixed 9216 x 128 tokens (9232 blocks = 2.82 GiB per chip with fp8idx): served_diag3 OOM in warm-up.
        _log(cls._budget_line(max_model_len, max_num_seqs)[1])
        n, d = cls._budget(max_model_len, max_num_seqs)
        return kv_budget.tokens_for_plugin(n, BLOCK, int(max_num_seqs or 16))

    @staticmethod
    def _budget(max_model_len, max_num_seqs):
        from .mqa import cache as mc

        return kv_budget.pool_blocks(int(max_model_len or 1048576), BLOCK, int(max_num_seqs or 16),
                                     mc.bytes_per_block(), _snapshot_bytes())

    @classmethod
    def _budget_line(cls, max_model_len, max_num_seqs):
        n, d = cls._budget(max_model_len, max_num_seqs)
        G = kv_budget.GIB
        return n, (f"KV pool {n} blocks ({d['pool_bytes'] / G:.3f} GiB per chip; fit {d['fit_blocks']}, floor "
                   f"{d['floor_blocks']}{', clamped to the floor' if d['clamped'] else ''}): free after build "
                   f"{d['free_after_build'] / G:.2f} GiB - snapshot pool {d['snapshot_bytes'] / G:.3f} - reserve "
                   f"{d['reserve'] / G:.2f} GiB; predicted free after allocation {d['predicted_free'] / G:.3f} GiB")

    def __init__(self, generator: NemoGenerator, vllm_config=None):
        self.gen = generator
        self.mesh_device = generator.mesh
        self.max_batch_size = generator.B
        # decode buckets with a captured trace each (generator.buckets; NEMOCHONK_DECODE_BUCKETS, default [B]): the plugin
        # pads decode to the smallest one >= the active rows
        self.tt_supported_decode_batch_sizes = list(generator.buckets)
        self.model_capabilities = dict(type(self).model_capabilities)
        self.kv_cache = None
        self.stats_path = os.environ.get("NEMOCHONK_STATS_PATH")
        self.minp_probe = os.environ.get("NEMOCHONK_MINP_PROBE")
        self.n_host = 0
        self.n_dev = 0
        self.n_grammar = 0
        self.n_prefill_host = 0
        self.n_prefill_dev = 0
        self.n_prefill_grammar = 0
        self._pending = None  # the one deferred forward awaiting sample_deferred_*
        self._failed = None  # failure latch (DEVICE_GRAMMAR_CONTRACT.md 2b.5)
        self.device_grammar_enabled = False
        # (min_p draws with unbounded top-k, of which >= SAMPLER_CANDIDATES (32) candidates passed min_p)
        self._bound = (0, 0)
        self._watch_seen = False  # a watched row was loaded since the last bound read
        self.prefix = None  # PrefixCache, built with the caches
        sc = getattr(vllm_config, "scheduler_config", None)
        self._warm_tokens = int(getattr(sc, "max_num_batched_tokens", None) or 8192)  # largest prefill chunk
        self._num_kv_blocks = 0
        if os.environ.get("NEMOCHONK_STEP_LOG"):  # opt-in host timeline of the plugin's calls (tt/step_log.py)
            from . import step_log

            step_log.install(self)
        if os.environ.get("NEMOCHONK_MEM_LOG"):  # opt-in DRAM accounting (allocator view + per-phase peaks)
            from . import memwatch

            memwatch.install(self)
        _l1s_log(self.mesh_device, "at adapter init")

    # ------------------------------------------------------------------ KV
    def allocate_kv_cache(self, shape, dtype, num_layers):
        num_blocks, heads, block_size, head = shape
        if heads != 1 or head != 256 or num_layers != 8 or block_size != self.gen.block_size:
            raise ValueError(f"unexpected KV spec {shape} layers={num_layers}")
        _log(f"allocate caches: {num_blocks} blocks x {block_size} tokens")
        self.kv_cache = self.gen.allocate_caches(num_blocks)
        self._num_kv_blocks = num_blocks
        if PREFIX:
            import vllm_tt_plugin

            from .prefix import PrefixCache

            self.prefix = PrefixCache(self.gen, block_size, SNAPSHOTS)
            vllm_tt_plugin.prefix_hit_clip = self.prefix.clip
            _log(f"prefix caching: GDP snapshot pool {self.prefix.snaps.capacity}")
        from .mqa import cache as mc

        # fail startup here (before warm-up) if the prefill reserve does not fit (tt/kv_budget.py); with
        # NEMOCHONK_RESERVE_CHECK=late this one only logs and the check after the decode traces raises
        _log(kv_budget.check_reserve(dram_free_bytes(self.mesh_device), num_blocks, mc.bytes_per_block(),
                                     strict=kv_budget.check_mode() == "early"))
        return self.kv_cache

    # ------------------------------------------------------------------ device grammar (plugin contract)
    def enable_device_grammar(self):
        """Persistent mask buffers are allocated with the sampler (before any trace); report whether they exist."""
        self.device_grammar_enabled = bool(self.gen.grammar_enabled)
        _log(f"device grammar enabled={self.device_grammar_enabled}")

    def _check_alive(self):
        if self._failed is not None:
            raise RuntimeError(f"NemoChonk adapter failed during deferred device sampling: {self._failed}")

    def _take_pending(self, payload, kind):
        """Validate the payload without consuming it (a stale payload leaves the pending one intact)."""
        self._check_alive()
        if not isinstance(payload, _Deferred) or payload.kind != kind:
            raise TypeError(f"expected a deferred {kind} payload, got {type(payload).__name__}")
        if payload.consumed or payload is not self._pending:
            raise RuntimeError(f"stale or already consumed deferred {kind} payload")

    def _validate_sampling(self, sampling_params, grammar_bitmask, rows):
        lp = getattr(sampling_params, "enable_log_probs", None)
        if lp is not None and any(bool(x) for x in (lp if isinstance(lp, list) else [lp])):
            raise ValueError("deferred device sampling does not support logprobs")
        if grammar_bitmask is not None:
            # dtype int32, rank 2, width ceil(V/32), at most 32 rows, no empty row (format_grammar_bitmask)
            self.gen.sampler.validate_grammar_bitmask(grammar_bitmask)

    def _fail(self, exc):
        self._failed = repr(exc)
        self._pending = None

    # ------------------------------------------------------------------ sampling params
    def _set_sampling(self, sp, slots, positions):
        def per_slot(name, default):
            v = getattr(sp, name, None)
            v = v if isinstance(v, list) else [v] * len(slots)
            out = [default] * self.gen.B
            for s, x in zip(slots, v):
                out[s] = default if x is None else x
            return out

        seeds = per_slot("seed", None)
        seeds = [int(s) if s is not None else int(torch.randint(0, 2**30, ())) for s in seeds]
        top_k, temps, min_p = per_slot("top_k", 1), per_slot("temperature", 0.0), per_slot("min_p", 0.0)
        # live rows (position >= 0; padded decode rows are -1) whose top-k is unbounded (unset -> vocab size) with
        # min_p: the sampler's candidate bound (generator.SAMPLER_CANDIDATES, 32) is the only cut there
        live = [False] * self.gen.B
        for s, p in zip(slots, torch.as_tensor(positions).flatten().tolist()):
            live[s] = p >= 0
        watch = [1.0 if (a and t > 0 and m > 0 and (k <= 0 or k > 32)) else 0.0
                 for a, k, t, m in zip(live, top_k, temps, min_p)]
        self._watch_seen |= any(watch)
        self.gen.set_sampling(top_k=top_k, top_p=per_slot("top_p", 1.0), temperature=temps, seed=seeds,
                              seed_positions=positions, min_p=min_p, min_p_watch=watch)

    # ------------------------------------------------------------------ prefill
    def prefill_forward(self, tokens, start_pos, prompt_lens, page_table, kv_cache, enable_trace=False,
                        empty_slots=None, sampling_params=None, original_prompt_lens=None,
                        prefill_sampling_mask=None, page_tables_per_layer=None, defer_device_sampling=False,
                        **kwargs):
        self._check_alive()
        if self._pending is not None:
            raise RuntimeError("a deferred forward is still awaiting its sample call")
        B = tokens.shape[0]
        slots = list(range(B)) if empty_slots is None else [int(s) for s in empty_slots]
        starts = [int(x) for x in torch.as_tensor(start_pos).reshape(-1)[:B]] if start_pos is not None else [0] * B
        ends = [int(x) for x in torch.as_tensor(prompt_lens).reshape(-1)[:B]]
        origs = ends if original_prompt_lens is None else [int(x) for x in original_prompt_lens]
        mask = [e >= o for e, o in zip(ends, origs)] if prefill_sampling_mask is None else \
            [bool(x) for x in prefill_sampling_mask]
        if self.prefix is not None:
            starts = self.prefix.prepare_rows(tokens, starts, ends, origs, slots, page_table)
        rows = self.gen.prefill(tokens, starts, ends, slots, page_table, mask)
        if self.prefix is not None:
            self.prefix.after_rows(tokens, ends, slots)
        pos = torch.full((self.gen.B,), 0, dtype=torch.int64)
        for s, e in zip(slots, ends):
            pos[s] = e - 1
        if defer_device_sampling:
            if sampling_params is not None:
                raise ValueError("defer_device_sampling comes without sampling_params")
            self._pending = _Deferred("prefill", pos, slots=slots, rows=len(rows))
            return self._pending
        if sampling_params is not None:
            self.n_prefill_dev += 1
            self._set_sampling(sampling_params, slots, pos)
            ids = self.gen.sample_prefill(slots) if rows else torch.zeros(len(slots), dtype=torch.int64)
            return ids.reshape(-1, 1)
        self.n_prefill_host += 1
        out = torch.zeros(B, 1, self.gen.vshard * self.gen.tp)
        if rows:
            lg = self.gen.read_logits_rows(slots)
            for i in range(B):
                out[i, 0] = lg[i]
            if self.minp_probe:
                _minp_probe_rows(lg[[i for i in range(B) if mask[i]]], self.minp_probe, "prefill")
        return out

    def sample_deferred_prefill(self, payload, sampling_params=None, *, grammar_bitmask=None):
        """Sample a deferred final prefill chunk once vLLM's grammar mask is known. Row i of grammar_bitmask is prefill
        row i (submitted order); it is applied to slot payload.slots[i]. Returns host token ids [B, 1]."""
        self._take_pending(payload, "prefill")
        self._validate_sampling(sampling_params, grammar_bitmask, len(payload.slots))
        payload.consumed = True
        self._pending = None
        try:
            slots = payload.slots
            if not payload.rows:
                return torch.zeros(len(slots), 1, dtype=torch.int64)
            self._set_sampling(sampling_params, slots, payload.positions)
            grammar = grammar_bitmask is not None
            if grammar:
                self.gen.update_grammar(torch.as_tensor(grammar_bitmask)[: len(slots)], slots=slots)
                self.n_prefill_grammar += 1
            ids = self.gen.sample_prefill(slots, grammar=grammar)
            self.n_prefill_dev += 1
            return ids.reshape(-1, 1)
        except Exception as e:
            self._fail(e)
            raise

    # ------------------------------------------------------------------ decode
    def decode_forward(self, tokens, start_pos, page_table, kv_cache, enable_trace=True, read_from_device=True,
                       sampling_params=None, reload_inputs=True, reload_page_table=False,
                       reload_sampling_params=False, reset_sampling_state=False, slot_remap=None,
                       prompt_tokens=None, output_tokens=None, page_tables_per_layer=None,
                       defer_device_sampling=False, **kwargs):
        self._check_alive()
        if self._pending is not None:
            raise RuntimeError("a deferred forward is still awaiting its sample call")
        if "reset_batch" in kwargs:
            raise TypeError("decode_input_update_contract=1 requires reload_inputs, not reset_batch")
        if reset_sampling_state and not reload_inputs:
            raise ValueError("reset_sampling_state requires reload_inputs")
        if slot_remap is not None:
            self.gen.remap_slots(slot_remap)
            if self.prefix is not None:
                self.prefix.remap(slot_remap)
        if defer_device_sampling and (sampling_params is not None or read_from_device):
            raise ValueError("defer_device_sampling: no sampling_params, read_from_device=False")
        sample = sampling_params is not None or defer_device_sampling
        if reload_inputs or not sample:
            self.gen.refresh_inputs(tokens, start_pos, page_table)
        elif reload_page_table:
            self.gen.refresh_page_table(page_table)
        if defer_device_sampling:
            self.gen.forward_decode()
            self._pending = _Deferred("decode", torch.as_tensor(start_pos).reshape(-1).clone(),
                                      rows=int(torch.as_tensor(start_pos).numel()),
                                      reload_sampling=bool(reload_sampling_params or reset_sampling_state))
            return self._pending
        if sample and (reload_sampling_params or reset_sampling_state):
            pos = torch.as_tensor(start_pos).reshape(-1)
            self._set_sampling(sampling_params, list(range(len(pos))), pos)
        out = self.gen.decode(sample=sample)
        self._count(sample)
        if read_from_device:
            return self.process_decode_output_host(self.gen.read_output(out), is_tokens=sample)
        return out

    def sample_deferred_decode(self, payload, sampling_params=None, *, grammar_bitmask=None):
        """DEVICE_GRAMMAR_CONTRACT.md 2b: sample the pending decode forward with the sample-time grammar mask (row r =
        decode row r = slot r; None = no structured row left). Returns device tokens, as the immediate path."""
        self._take_pending(payload, "decode")
        self._validate_sampling(sampling_params, grammar_bitmask, payload.rows)
        payload.consumed = True
        self._pending = None
        try:
            if payload.reload_sampling:
                self._set_sampling(sampling_params, list(range(len(payload.positions))), payload.positions)
            grammar = grammar_bitmask is not None
            if grammar:
                self.gen.update_grammar(torch.as_tensor(grammar_bitmask))
                self.n_grammar += 1
            out = self.gen.sample_decode(grammar=grammar)
            self._count(True)
            return out
        except Exception as e:
            self._fail(e)
            raise

    def _count(self, device):
        if device:
            self.n_dev += 1
        else:
            self.n_host += 1
        n = self.n_dev + self.n_host
        self._report(quiet=not (n == 1 or n % 20 == 0))  # file every step (exact per-run deltas), log every 20

    def _report(self, quiet=False):
        n = self.n_dev + self.n_host
        npf = self.n_prefill_dev + self.n_prefill_host
        rec = dict(decode_steps=n, host_sampled=self.n_host, device_sampled=self.n_dev,
                   host_share=self.n_host / max(n, 1), device_grammar_steps=self.n_grammar,
                   prefill_sampled_steps=npf, prefill_host=self.n_prefill_host, prefill_device=self.n_prefill_dev,
                   prefill_device_grammar=self.n_prefill_grammar,
                   prefill_host_share=self.n_prefill_host / max(npf, 1))
        if not quiet and self._watch_seen:  # device read (waits for queued work): every 20 steps, request end
            self._bound = self.gen.sampler.min_p_bound_counts()
        rec.update(minp_unbounded_draws=self._bound[0], minp_bound_may_bite=self._bound[1])
        rec.update(trace_captures=self.gen.stats["trace_captures"], trace_recaptures=self.gen.stats["trace_recaptures"],
                   trace_recapture_ms=self.gen.stats["trace_recapture_ms"])
        step = getattr(self.gen, "step", None)
        rec.update(decode_mqa=getattr(step, "mqa_choice", None) if step is not None else "interim decode path")
        if self.prefix is not None:
            rec.update(prefix=dict(self.prefix.stats), snapshots=dict(self.prefix.snaps.stats))
        l1s = _l1s(self.mesh_device) if not quiet else None
        if l1s is not None:
            rec.update(l1_small_alloc=l1s[0], l1_small_largest_free=l1s[1])
        if not quiet:
            _log(f"sampling stats {rec}")
        if self.stats_path:
            Path(self.stats_path).write_text(json.dumps(rec))

    def read_decode_output(self, output, async_read=False):
        return self.gen.read_output(output, async_read=async_read)

    def process_decode_output_host(self, output, is_tokens=True):
        host = self.gen.output_to_host(output, is_tokens=is_tokens)
        if not is_tokens and self.minp_probe:
            live = [i for i in range(self.gen.B) if int(self.gen.h_pos[i]) >= 0]
            _minp_probe_rows(host.reshape(self.gen.B, -1)[live], self.minp_probe, "decode")
        return host.reshape(-1, 1) if is_tokens else host.reshape(self.gen.B, 1, -1)

    # ------------------------------------------------------------------ warmup / lifecycle
    def warmup_model_prefill(self, kv_cache=None, can_sample_on_device=None, enable_trace=False, **kwargs):
        # every prefill shape bucket up to the served chunk size (model.PREFILL_BUCKETS), so no request compiles
        from .model import buckets_on

        if not buckets_on() or os.environ.get("NEMOCHONK_WARM_PREFILL", "1") == "0" or self.gen.step is None:
            _log("warmup prefill: skipped (compiled on first use)")
            return
        t = time.perf_counter()
        done = self.gen.warm_prefill(self._warm_tokens, self._num_kv_blocks)
        _log(f"warmup prefill: {len(done)} buckets in {time.perf_counter() - t:.1f} s {done}")
        _l1s_log(self.mesh_device, "after prefill warm-up")

    def warmup_model_decode(self, kv_cache=None, max_batch_size=None, num_blocks=None, can_sample_on_device=None,
                            enable_trace=True, **kwargs):
        self.gen.prepare_traces()
        # the free DRAM the server runs prefills with: the decode traces take ~1.5 GiB per chip (served_mem 60abb7a)
        from .mqa import cache as mc

        _log(kv_budget.check_reserve(dram_free_bytes(self.mesh_device), self._num_kv_blocks, mc.bytes_per_block(),
                                     stage="decode build, snapshot pool and decode traces",
                                     strict=kv_budget.check_mode() == "late"))
        _l1s_log(self.mesh_device, "after decode warm-up (traces)")

    def release_request(self, slot):
        # GDP state is reinitialised by the next prefill into that slot (start_pos 0 ignores old contents)
        if self._watch_seen:  # exact min_p bound counts in the stats file at each request end
            self._bound = self.gen.sampler.min_p_bound_counts()
            self._report(quiet=True)
        if self.prefix is not None:
            self.prefix.release(int(slot))

    def note_state_slots_moved(self, moves):
        # {old: new} after a move decode_forward's slot_remap already gathered on device: bookkeeping only
        # (MODEL_LIFECYCLE.md "do not repeat a device gather")
        if self.prefix is not None:
            self.prefix.moved(moves)

    def release_persistent_capture(self):
        self._report()
        self.gen.release_traces()
