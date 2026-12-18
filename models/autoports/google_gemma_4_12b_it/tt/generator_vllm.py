# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""vLLM adapter for google/gemma-4-12B-it on one Blackhole chip (vllm-tt-plugin, decode_input_update_contract 1).

Registration: the server passes ``--hf-overrides '{"architectures": ["Gemma4P150ForCausalLM"]}'`` and
``TT_MODEL_CLASS_OVERRIDES=Gemma4P150ForCausalLM=models.autoports.google_gemma_4_12b_it.tt.generator_vllm:Gemma4P150ForCausalLM``
so vLLM resolves a text-only class of our own instead of the checkpoint's multimodal
``Gemma4UnifiedForConditionalGeneration`` (whose plugin alias points at a removed demo).

Execution belongs to ``Gemma4Generator`` (tt/generator.py); this class translates the plugin's calls: hybrid KV groups
(``get_kv_cache_spec`` -> per-layer specs -> ``KVLayout``), page tables per group, the four decode reload commands,
device sampling parameters and seeds, async split readback, and the count of host-sampled decode steps.

Core selection: ``GEMMA4_CORE=fused`` (default, ``tt/core.py:Gemma4Core``) or ``GEMMA4_CORE=standin`` (the test
fixture ``tests/standin_core.py``; tooling only, never the served model).
"""

from __future__ import annotations

import json
import logging
import os
import time

import torch

import ttnn

from .generator import MAX_TOP_K, VOCAB, Gemma4Generator
from .kv_layout import (
    FULL_KV,
    N_LAYERS,
    SLIDING_KV,
    SLIDING_WINDOW,
    check_tables_consistent,
    kv_bytes_per_block,
    layer_kind,
    layout_from_per_layer_specs,
)

log = logging.getLogger("vllm.gemma4_p150")
if not log.handlers and not logging.getLogger("vllm").handlers:
    logging.basicConfig(level=logging.INFO)

ARCH = "Gemma4P150ForCausalLM"
SEED_NONE = -1  # vllm_tt_plugin.input_batch.SEED_NONE_SENTINEL
BLOCK_SIZE = 32  # vLLM --block-size; the full-attention group runs at 4x this
# Measured on this chip (scripts/measure_dram.py, see REPORT.md): DRAM the allocator can hand out, and what a decode
# step, the sampler, page tables, prefill activations and the trace region keep besides weights and KV.
DRAM_BYTES = int(os.environ.get("GEMMA4_DRAM_BYTES", 0)) or 34_111_622_144  # allocator total, 8 banks (measured)
RESERVE_BYTES = int(os.environ.get("GEMMA4_RESERVE_BYTES", 0)) or 3 * (1 << 30)
# DRAM_BYTES was measured with a 100 MB trace region (scripts/serve.sh). Traced prefill (GEMMA4_PREFILL_TRACE=1) needs
# a larger region (GEMMA4_TRACE_REGION, same value as the plugin's trace_region_size: serve.sh --prefill-trace) and
# keeps its per-length inputs (~40 MB at chunk 4096); both come out of the KV pool.
TRACE_REGION_BASE = 100_000_000
PREFILL_TRACE_INPUT_BYTES = 64 << 20


def _extra_reserve():
    extra = max(0, int(os.environ.get("GEMMA4_TRACE_REGION", TRACE_REGION_BASE)) - TRACE_REGION_BASE)
    if os.environ.get("GEMMA4_PREFILL_TRACE", "0") == "1":
        extra += PREFILL_TRACE_INPUT_BYTES
    return extra


def _core_class():
    which = os.environ.get("GEMMA4_CORE", "fused")
    if which == "standin":
        from models.autoports.google_gemma_4_12b_it.tests.standin_core import Gemma4StandinCore

        return Gemma4StandinCore
    from models.autoports.google_gemma_4_12b_it.tt.core import Gemma4Core

    return Gemma4Core


def _kv_tile_bytes():
    """Bytes of one K/V cache tile in the core's cache dtype (bfp8 1088, bf16 2048)."""
    return getattr(_core_class(), "KV_TILE_BYTES", 1088)


def kv_pool_blocks(max_batch: int) -> int:
    """Blocks of the shared KV pool: DRAM left after weights and the measured reserve, or GEMMA4_KV_BLOCKS.

    Runs before the model loads (the plugin sizes the pool first), so it uses the core's declared weight bytes; the
    allocation checks the result against the allocator's free DRAM after load.
    """
    forced = os.environ.get("GEMMA4_KV_BLOCKS")
    if forced:
        return int(forced)
    core = _core_class()
    try:
        weights = core.weight_dram_bytes() if hasattr(core, "weight_dram_bytes") else int(core.WEIGHT_DRAM_BYTES)
    except AttributeError as e:  # the plugin would swallow AttributeError and fall back to a fixed budget
        raise RuntimeError(f"{core.__name__} must declare WEIGHT_DRAM_BYTES or weight_dram_bytes()") from e
    free = DRAM_BYTES - weights - RESERVE_BYTES - _extra_reserve()
    return max(0, free // kv_bytes_per_block(BLOCK_SIZE, _kv_tile_bytes()))


class _DecodeOut:
    """Device output of one submitted decode; ``host`` is set once its read is enqueued."""

    __slots__ = ("handle", "rows", "host")

    def __init__(self, handle, rows):
        self.handle, self.rows, self.host = handle, rows, None


class Gemma4P150ForCausalLM:
    model_capabilities = {
        "supports_prefix_caching": True,
        "supports_chunked_prefill": True,
        "supports_async_decode": True,
        "supports_sample_on_device": True,
        "supports_device_penalties": False,
        "supports_prefill_sampling_mask": True,
        "max_device_top_k": MAX_TOP_K,
    }
    decode_input_update_contract = 1
    # Pool size comes from measured DRAM (get_max_tokens_all_users), not from the plugin's sliding-window heuristic.
    _HYBRID_KV_CACHE_GROUPS_ENABLED = False

    # vLLM inspection protocol; the TT worker drives the low-level calls below.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("Use the TT prefill/decode interface")

    def forward(self, input_ids, positions, **kwargs):
        raise NotImplementedError("Use the TT prefill/decode interface")

    def compute_logits(self, hidden_states, **kwargs):
        raise NotImplementedError("Use the TT prefill/decode interface")

    # ------------------------------------------------------------ construction
    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len=262144, tt_data_parallel=1, optimizations=None
    ):
        if tt_data_parallel != 1 or mesh_device.get_num_devices() != 1:
            raise ValueError("Gemma 4 12B p150 runs on one chip, data parallel 1")
        text = getattr(hf_config, "text_config", hf_config)
        if text.vocab_size != VOCAB or text.num_hidden_layers != N_LAYERS or text.sliding_window != SLIDING_WINDOW:
            raise ValueError("expected the google/gemma-4-12B-it checkpoint")
        if max_batch_size > 32:
            raise ValueError("max_num_seqs is at most 32")
        torch.set_num_threads(8)
        obj = cls()
        obj.mesh_device = mesh_device
        obj.max_batch = max_batch_size
        obj.max_seq_len = max_seq_len
        t0 = time.perf_counter()
        log.info("Gemma4P150 model code from %s", os.path.dirname(os.path.abspath(__file__)))
        core_cls = _core_class()
        obj.core = core_cls(mesh_device, max_seq_len=max_seq_len)
        obj.generator = Gemma4Generator(obj.core, mesh_device, max_batch=max_batch_size, max_seq_len=max_seq_len)
        obj.tt_supported_decode_batch_sizes = list(obj.generator.buckets)
        obj.layout = None
        obj.stats_path = os.environ.get("GEMMA4_STATS_FILE")
        obj._decode_calls = 0
        obj._host_timing = os.environ.get("GEMMA4_HOST_TIMING", "1") == "1"
        obj._ht = dict(n=0, inputs=0.0, enqueue=0.0, gap=0.0, last=None)
        obj._tables_checked = 0
        obj._shapes_logged = set()
        log.info(
            "Gemma4P150: core=%s load %.1fs, max_batch=%d, max_seq_len=%d, decode buckets %s, max_device_top_k=%d",
            core_cls.__name__,
            time.perf_counter() - t0,
            max_batch_size,
            max_seq_len,
            obj.generator.buckets,
            MAX_TOP_K,
        )
        return obj

    @classmethod
    def get_max_tokens_all_users(cls, *, max_num_seqs=16, max_model_len=262144, **kwargs):
        blocks = kv_pool_blocks(max_num_seqs)
        # The plugin adds one block of output reservation per user; return the rest so its pool equals `blocks`.
        tokens = (blocks - max_num_seqs) * BLOCK_SIZE
        log.info(
            "Gemma4P150: KV pool %d blocks (%.2f GB) -> max_tokens_all_users %d",
            blocks,
            blocks * kv_bytes_per_block(BLOCK_SIZE, _kv_tile_bytes()) / 1e9,
            tokens,
        )
        return tokens

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

        bs = vllm_config.cache_config.block_size
        if bs != BLOCK_SIZE:
            raise ValueError(f"Gemma4P150 KV layout requires --block-size {BLOCK_SIZE}, got {bs}")
        specs = {}
        for i in range(N_LAYERS):
            if layer_kind(i) == "full":
                specs[f"model.layers.{i}.self_attn"] = FullAttentionSpec(
                    block_size=bs, num_kv_heads=FULL_KV[0], head_size=FULL_KV[1], dtype=torch.bfloat16
                )
            else:
                specs[f"model.layers.{i}.self_attn"] = SlidingWindowSpec(
                    block_size=bs,
                    num_kv_heads=SLIDING_KV[0],
                    head_size=SLIDING_KV[1],
                    dtype=torch.bfloat16,
                    sliding_window=SLIDING_WINDOW,
                )
        return specs

    def allocate_kv_cache_per_layer(self, per_layer_specs):
        layout = layout_from_per_layer_specs(per_layer_specs, self.max_seq_len)
        need = layout.num_blocks * kv_bytes_per_block(BLOCK_SIZE, _kv_tile_bytes())
        view = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.DRAM)
        free = view.total_bytes_free_per_bank * view.num_banks
        log.info(
            "Gemma4P150: KV groups %s; %d blocks need %.2f GB, DRAM free after load %.2f GB (largest per bank %.2f GB)",
            [(g.kind, g.block_size, len(g.layers), g.table_width) for g in layout.groups],
            layout.num_blocks,
            need / 1e9,
            free / 1e9,
            view.largest_contiguous_bytes_free_per_bank * view.num_banks / 1e9,
        )
        # One max-length request must fit: its full-group blocks plus, per sliding group, the window and one prefill
        # chunk (blocks that left the window are freed). The plugin keeps sliding tables at full width (a sliding
        # table may be wider than the pool: vllm-tt-plugin commit "sliding-window tables not clamped to the pool").
        one = 0
        for g in layout.groups:
            span = self.max_seq_len if g.kind == "full" else SLIDING_WINDOW + 4096 + g.block_size
            one += -(-span // g.block_size)
        if layout.num_blocks < one:
            raise ValueError(
                f"KV pool of {layout.num_blocks} blocks cannot hold one request at max_model_len {self.max_seq_len} "
                f"({one} blocks): lower --max-model-len"
            )
        if need > free - (256 << 20):
            raise ValueError(
                f"KV pool needs {need / 1e9:.2f} GB but only {free / 1e9:.2f} GB DRAM is free after load: "
                "set GEMMA4_KV_BLOCKS or GEMMA4_RESERVE_BYTES"
            )
        self.layout = layout
        self.kv_cache = self.generator.allocate(layout)
        self._write_stats(event="allocate", num_blocks=layout.num_blocks, kv_gb=need / 1e9, dram_free_gb=free / 1e9)
        return self.kv_cache

    # ------------------------------------------------------------------ warmup
    def warmup_model_prefill(self, kv_cache=None, enable_trace=False, can_sample_on_device=False, **kwargs):
        if not getattr(self, "_prefill_warm", False) and hasattr(self.core, "warmup_prefill"):
            t0 = time.perf_counter()
            self.core.warmup_prefill(self.kv_cache)
            log.info("Gemma4P150: prefill warmup %.1fs", time.perf_counter() - t0)
        self._prefill_warm = True

    def warmup_model_decode(
        self,
        kv_cache=None,
        enable_trace=False,
        max_batch_size=None,
        num_blocks=None,
        can_sample_on_device=False,
        **kwargs,
    ):
        if not self.generator.warmed:
            t0 = time.perf_counter()
            self.generator.warmup(prefill=False)
            log.info(
                "Gemma4P150: decode warmup + capture of %d buckets %.1fs",
                len(self.generator.buckets),
                time.perf_counter() - t0,
            )

    # ----------------------------------------------------------------- helpers
    def _tables(self, page_table, page_tables_per_layer, rows=None, where="decode"):
        if page_tables_per_layer is None:
            raise ValueError("hybrid KV groups expected: the plugin must pass page_tables_per_layer")
        if self._tables_checked < 64:
            check_tables_consistent(self.layout, page_tables_per_layer)
            self._tables_checked += 1
            if where not in self._shapes_logged:
                self._shapes_logged.add(where)
                log.info(
                    "Gemma4P150 %s page tables: page_table %s, per group %s",
                    where,
                    None if page_table is None else tuple(page_table.shape),
                    [tuple(page_tables_per_layer[g.layers[0]].shape) for g in self.layout.groups],
                )
        return self.layout.tables_from_per_layer(page_tables_per_layer, rows)

    @staticmethod
    def _rows(params, name, n, default):
        v = getattr(params, name)
        v = v if isinstance(v, (list, tuple)) else ([v] * n if not torch.is_tensor(v) else v.tolist())
        v = list(v)[:n]
        return v + [default] * (n - len(v))

    @classmethod
    def _seeds(cls, params, n):
        """Request seeds as Python ints; the plugin's SEED_NONE_SENTINEL (-1) and None mean unseeded."""
        return [None if s is None or int(s) == SEED_NONE else int(s) for s in cls._rows(params, "seed", n, None)]

    def _write_stats(self, **extra):
        if not self.stats_path:
            return
        g = self.generator
        dev, host = g.stats["device_sampled_steps"], g.stats["host_sampled_steps"]
        data = dict(
            time=time.time(),
            pid=os.getpid(),
            stats=dict(g.stats),
            host_sampled_share=(host / (dev + host)) if dev + host else None,
            **extra,
        )
        tmp = self.stats_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self.stats_path)

    # ----------------------------------------------------------------- prefill
    def prefill_forward(
        self,
        tokens,
        page_table=None,
        kv_cache=None,
        prompt_lens=None,
        *,
        start_pos=None,
        empty_slots=None,
        enable_trace=False,
        sampling_params=None,
        page_tables_per_layer=None,
        prefill_sampling_mask=None,
        **kwargs,
    ):
        if kwargs:
            raise TypeError(f"unsupported prefill options {sorted(kwargs)}")
        ends = [int(x) for x in torch.as_tensor(prompt_lens).reshape(-1).tolist()]
        rows = len(ends)
        starts = [0] * rows if start_pos is None else [int(x) for x in torch.as_tensor(start_pos).reshape(-1).tolist()]
        tables = self._tables(page_table, page_tables_per_layer, rows, where="prefill")
        sampling = None
        if sampling_params is not None:
            sampling = dict(
                temperature=self._rows(sampling_params, "temperature", rows, 0.0),
                top_k=self._rows(sampling_params, "top_k", rows, 1),
                top_p=self._rows(sampling_params, "top_p", rows, 1.0),
                seed_bases=[self.generator.seed_base(s) for s in self._seeds(sampling_params, rows)],
            )
        if prefill_sampling_mask is not None and len(prefill_sampling_mask) != rows:
            raise ValueError("prefill_sampling_mask must have one entry per row")
        return self.generator.prefill(
            torch.as_tensor(tokens), starts, ends, tables, sampling=sampling, emit=prefill_sampling_mask
        )

    # ------------------------------------------------------------------ decode
    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table=None,
        kv_cache=None,
        *,
        enable_trace=True,
        read_from_device=True,
        sampling_params=None,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
        page_tables_per_layer=None,
        slot_remap=None,
        prompt_tokens=None,
        output_tokens=None,
        **kwargs,
    ):
        if "reset_batch" in kwargs:
            raise TypeError("decode_input_update_contract=1: reset_batch is not accepted")
        if kwargs:
            raise TypeError(f"unsupported decode options {sorted(kwargs)}")
        if reload_inputs and reload_page_table:
            raise ValueError("reload_inputs and reload_page_table are exclusive")
        if reset_sampling_state and not reload_inputs:
            raise ValueError("reset_sampling_state requires reload_inputs")
        if prompt_tokens is not None or output_tokens is not None:
            raise ValueError("device penalties are not supported (declared supports_device_penalties=False)")
        if not enable_trace:
            raise ValueError("Gemma4P150 decode runs traced only (tt.trace_mode all or decode_only)")
        _t_in = time.perf_counter()
        g = self.generator
        rows = int(torch.as_tensor(start_pos).numel())
        if slot_remap is not None:
            remap = [int(x) for x in torch.as_tensor(slot_remap).reshape(-1).tolist()]
            if sorted(remap) != list(range(len(remap))):
                raise ValueError(f"slot_remap is not a permutation: {remap}")
            # No slot-indexed state outlives a commanded reset: KV is paged by block, seeds are rebuilt from
            # (request seed, absolute position) on reset_sampling_state, and unseeded rows draw a new random base.
        sample = sampling_params is not None
        if reload_inputs or not sample:
            g.load_tokens_positions(torch.as_tensor(tokens).reshape(-1)[:rows], torch.as_tensor(start_pos).reshape(-1))
            g.load_page_tables(self._tables(page_table, page_tables_per_layer))
        elif reload_page_table:
            g.load_page_tables(self._tables(page_table, page_tables_per_layer))
        if sample and (reload_sampling_params or reset_sampling_state):
            g.set_sampling_params(
                self._rows(sampling_params, "temperature", rows, 0.0),
                self._rows(sampling_params, "top_k", rows, 1),
                self._rows(sampling_params, "top_p", rows, 1.0),
            )
        if sample and reset_sampling_state:
            seeds = self._seeds(sampling_params, rows)
            positions = torch.as_tensor(start_pos).reshape(-1).tolist()
            g.set_seeds([g.seed_base(s) for s in seeds] + [1] * (32 - rows), positions + [0] * (32 - rows))
        _t_pre = time.perf_counter()
        handle = g.decode(g.pick_bucket(rows), sample)
        _t_dec = time.perf_counter()
        # host-time accounting (GEMMA4_HOST_TIMING=1): inputs/tables, trace enqueue, and the gap since the last call
        if self._host_timing:
            acc = self._ht
            acc["n"] += 1
            acc["inputs"] += _t_pre - _t_in
            acc["enqueue"] += _t_dec - _t_pre
            if acc["last"] is not None:
                acc["gap"] += _t_in - acc["last"]
            acc["last"] = time.perf_counter()
            if acc["n"] % 256 == 0:
                n = acc["n"]
                log.info(
                    "Gemma4P150 host per decode call (ms, mean of %d): inputs %.2f, enqueue %.2f, between calls %.2f",
                    n,
                    acc["inputs"] / n * 1e3,
                    acc["enqueue"] / n * 1e3,
                    acc["gap"] / max(1, n - 1) * 1e3,
                )
        self._decode_calls += 1
        if self._decode_calls % 2048 == 0:
            st = g.stats
            log.info(
                "Gemma4P150 decode steps: device-sampled %d, host-sampled %d; page-table uploads %d; "
                "input reloads %d; prefill calls %d",
                st["device_sampled_steps"],
                st["host_sampled_steps"],
                st["page_table_uploads"],
                st["position_uploads"],
                st["prefill_calls"],
            )
            self._write_stats()
        out = _DecodeOut(handle, rows)
        if not read_from_device:
            return out
        return self.process_decode_output_host(self.read_decode_output(out), is_tokens=sample)

    def read_decode_output(self, tt_out, async_read=False):
        tt_out.host, events = self.generator.read(tt_out.handle, async_read=async_read)
        return (tt_out, events) if async_read else tt_out

    def process_decode_output_host(self, tt_out, is_tokens=False):
        if tt_out.host is None:
            self.read_decode_output(tt_out)
        kind = tt_out.handle[0]
        if is_tokens != (kind == "tokens"):
            raise RuntimeError(f"decode produced {kind} but the plugin asked for is_tokens={is_tokens}")
        out = Gemma4Generator.to_host(kind, tt_out.host, tt_out.rows)
        return out.reshape(tt_out.rows, 1) if is_tokens else out.reshape(tt_out.rows, 1, VOCAB)

    # ---------------------------------------------------------------- shutdown
    def release_persistent_capture(self):
        self._write_stats(event="release")
        g = getattr(self, "generator", None)
        if g is not None:
            log.info("Gemma4P150 final stats: %s", dict(g.stats))
            g.close()
