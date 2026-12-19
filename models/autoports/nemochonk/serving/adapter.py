# SPDX-License-Identifier: Apache-2.0
"""Translate vllm-tt-plugin front-packed requests to NemoChonk generator calls."""

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import torch

from .. import floors
from ..tt.cache_size import CacheSize, conversation_pool, default_tokens
from ..tt.dispatch import INDEX_OVERLAP, protected_w1

# Match the split expert trials. VC overrides only apply at 512 rows and above.
DUAL_PHASES = 2
DUAL_BALANCE = 0
DUAL_VC = "one"


def verify_shared(model, mode, protected):
    sensitive = protected_w1(os.getenv("NEMO_PROTECT_4K") == "1")
    count = 0
    # E belongs to the preceding mixer in the checkpoint. Match the
    # index supplied to MoE by Model, one below the execution index.
    for i, (kind, layer) in enumerate(zip(model.pattern, model.layers, strict=True), start=-1):
        if kind != "E":
            continue
        native = bool(mode) and not (protected and i in sensitive)
        if (layer.short_w1 is not None, layer.batch_native_w1) != (native, native and mode == 2):
            raise ValueError(f"Incorrect shared W1 layout at layer {i}")
        count += native
    if count != floors.MOE - len(sensitive) * protected:
        raise ValueError("Incomplete shared W1 layer coverage")
    print("Verified native shared W1 layers", count, "mode", mode, flush=True)


def split_experts(model, moe, pipeline, prompt, *, bf16_million):
    # A server worker owns a single model. Set these before constructing
    # its layers so prompt, single-user and batched decode agree on layout.
    if moe.half_row or moe.bank_mode not in (None, 0, 1):
        raise ValueError("Split experts require the full activation row and conventional bank assignment")
    if not (
        pipeline.partition
        and pipeline.small_groups == pipeline.group_rows == 32
        and prompt.projection_ahead == 4
        and not (pipeline.pairs or pipeline.block)
    ):
        raise ValueError("Split prefill needs 32-row partition groups and four projection panels")
    model.bf16_million = bf16_million
    moe.dual = True
    moe.dual_phases = pipeline.phases = DUAL_PHASES
    pipeline.balance = DUAL_BALANCE
    pipeline.expert_vc = DUAL_VC
    moe.fast_dual = pipeline.fast_dual = True


def verify_split(model, cache, arena, slots):
    """Check the actual data layout, including the plugin's guard pages."""
    if slots != arena.slots:
        raise ValueError(f"Expected {arena.slots} KV slots including guards, got {slots}")
    expected = (slots // 2, 272) if arena.compact else (slots, 512)
    experts = attention = 0
    for i, (kind, layer) in enumerate(zip(model.pattern, model.layers, strict=True)):
        if kind == "E":
            if not (layer.dual and layer.input_groups):
                raise ValueError(f"Missing split expert storage at layer {i}")
            experts += 1
        elif kind == "*":
            kv, index, _ = cache[i]
            if tuple(kv.shape) != expected or tuple(index.shape) != (slots, 128):
                raise ValueError(f"Unexpected attention cache shape at layer {i}")
            attention += 1
    if (experts, attention) != (28, 8):
        raise ValueError("Incomplete split or attention layer coverage")
    print("Split experts verified, bytes per tile", 896, "KV bytes per chip", arena.kv_bytes, flush=True)


def configure_weights():
    """Use the same projections in the HTTP worker and standalone generator."""
    from ..tt.dense import Dense
    from ..tt.moe import MoE
    from ..tt.terminal.head import Head

    Head.weight_stream = os.getenv("NEMO_VOCAB_STREAM", "control")
    if "NEMO_WIDE_DENSE" in os.environ:
        Dense.wide_dense = os.environ["NEMO_WIDE_DENSE"] == "1"
    if "NEMO_DENSE_TP" in os.environ:
        Dense.dense_tp = os.environ["NEMO_DENSE_TP"] == "1"
    if "NEMO_SHARED_TP" in os.environ:
        MoE.shared_tp = os.environ["NEMO_SHARED_TP"] == "1"
    if os.getenv("NEMO_SHADOW_V") == "1":
        from ..tt.mixer import GDP
        from ..tt.prefill import Prefill
        from . import shadow

        shadow.configure(GDP, Prefill, os.getenv("NEMO_PROTECT_GDP"))
        GDP.parallel_gains = int(os.getenv("NEMO_GDP_GAINS", "0"))
        if os.getenv("NEMO_SHORT_PROJECTION") == "1":
            from ..tt.gdp.mixer import ProjectionPair

            ProjectionPair.short_w1_depth = 8
            ProjectionPair.short_pipeline = os.getenv("NEMO_GDP_SHORT", "control")
        Prefill.four_scatter = os.getenv("NEMO_FOUR_SCATTER") == "1"
        Prefill.retain_down = os.getenv("NEMO_RETAIN_DOWN") == "1"
        Prefill.tiled_up = os.getenv("NEMO_TILED_UP") == "1"
        Prefill.join_first = os.getenv("NEMO_JOIN_FIRST") == "1"
        Prefill.dense_alias = os.getenv("NEMO_DENSE_ALIAS") == "1"
        Prefill.dense_pipeline = int(os.getenv("NEMO_DENSE_PIPELINE", "1"))
        Prefill.rolling_gdp = os.getenv("NEMO_ROLLING_GDP") == "1"
        Prefill.tp_4096 = os.getenv("NEMO_GDP_TRANSPORT", "control")
        if os.getenv("NEMO_OVERLAP_DECODE") == "1":
            from ..tt.attention import Attention
            from ..tt.dense import Wide

            shadow.overlap(GDP, Wide, Attention)
            Wide.b1_input = int(os.getenv("NEMO_B1_INPUT", "0"))
            if os.getenv("NEMO_ROW_DECODE") == "1":
                GDP.single_row = True
                GDP.single_state_vc = 5

    if os.getenv("NEMO_DUAL") == "1":
        from ..tt.model import Model
        from ..tt.moe.prompt.front import Prompt
        from ..tt.moe.prompt.grouped import Pipeline

        split_experts(Model, MoE, Pipeline, Prompt, bf16_million=os.getenv("NEMO_BF16_MILLION") == "1")
        Model.reuse_mixed = os.getenv("NEMO_REUSE_MIXED") == "1"
        Model.conversation_pool = os.getenv("NEMO_CONVERSATION_POOL") == "1"
        Prompt.local_plans = os.getenv("NEMO_LOCAL_PLANS") == "1"
        Prompt.short_reads = None
        if short := os.getenv("NEMO_SHORT_READ"):
            from ..tt.read_channels import short_schedules

            Prompt.short_reads = short_schedules()[short]
        from ..tt.attention import Attention

        MoE.route_stage = int(os.getenv("NEMO_BATCH_STAGE", "0"))
        MoE.batch_transfer = int(os.getenv("NEMO_BATCH_TRANSFER", "0"))
        MoE.batch_idle = int(os.getenv("NEMO_BATCH_IDLE", "0"))
        MoE.batch_startup = int(os.getenv("NEMO_BATCH_STARTUP", "0"))
        schedule = os.getenv("NEMO_INDEX_OVERLAP")
        Attention.single_index_lead = INDEX_OVERLAP[schedule] if schedule else None
        Attention.batch_return = int(os.getenv("NEMO_BATCH_RETURN", "0"))
        MoE.shared_depth = int(os.getenv("NEMO_BATCH_SHARED_DEPTH", "1"))
        MoE.route_input = int(os.getenv("NEMO_ROUTE_INPUT", "0"))
        MoE.early_tp = int(os.getenv("NEMO_EARLY_TP", "0"))
        MoE.split_expansion = int(os.getenv("NEMO_SPLIT_EXPANSION", "0"))
        Prompt.short_fourth = 3 if os.getenv("NEMO_SHORT_FOURTH") == "1" else 0
        Prompt.medium_by_rows = {
            rows: mode for rows in (1024, 2048) if (mode := os.getenv(f"NEMO_EXPERT_READ_{rows}"))
        } or None
        Prompt.local_reads = {}
        if read := os.getenv("NEMO_EXPERT_READ"):
            from ..tt.read_channels import available

            Prompt.local_reads = available()[read]
        MoE.batch_unpack = 3 if os.getenv("NEMO_BATCH_UNPACK") == "1" else 0
        MoE.gate_fraction = int(os.getenv("NEMO_GATE_FRACTION", "0"))
        MoE.wide_shared = os.getenv("NEMO_WIDE_SHARED") == "1"
        MoE.routed_precision = int(os.getenv("NEMO_ROUTED_PRECISION", "0"))
        if MoE.routed_precision not in range(8) or (MoE.routed_precision and MoE.gate_fraction != 3):
            raise ValueError("Unexpected routed decode precision")
        if scale := os.getenv("NEMO_RMS_SCALE"):
            from ..tt.dense import Wide

            Wide.scalar_mode = scale
        if os.getenv("NEMO_BATCH_PROJECTION", "control") != "control":
            from ..tt.batch.wide import Boundary

            Boundary.mixed_w1 = os.environ["NEMO_BATCH_PROJECTION"]
        Attention.tall_projection = int(os.getenv("NEMO_BATCH_ATTENTION_DEPTH", "0"))
        if os.getenv("NEMO_RETAIN_BATCH") == "1":
            from ..tt.batch.wide import Boundary

            Boundary.retain_decode = 3
        if os.getenv("NEMO_DEEP_EXPERTS") == "1":
            MoE.cache_level = 6
        if route := os.getenv("NEMO_BATCH_ROUTE"):
            if route not in ("down", "both", "down14", "both14"):
                raise ValueError(f"Unknown batched routing schedule {route}")
            Attention.compact_bins = True
            MoE.batch_unpack = 2 if route.startswith("down") else 3
            MoE.batch_networks = 14 if route.endswith("14") else 0
        if os.getenv("NEMO_EARLY_EXPERTS") == "1":
            from ..tt.moe import LATENT

            MoE.ahead = (64000, 80, LATENT) if os.getenv("NEMO_ROW_DECODE") == "1" else (72000, 64, LATENT)
            MoE.next_input = None
            if depth := os.getenv("NEMO_STAGE_INPUT"):
                # The B1 GDP binder reserves disjoint shards of the
                # early expert workspace for input and gate projections.
                if depth not in ("4", "6") or os.getenv("NEMO_ROW_DECODE") != "1":
                    raise ValueError("Staging requires B1 row decode and 4 or 6 blocks")
                MoE.next_input = (100000, int(depth), "tail")
                MoE.ahead = (54000 if depth == "6" else 57000, 80, LATENT)
        if delay := int(os.getenv("NEMO_SPARSE_EXPERTS", "0")):
            from ..tt.moe import LATENT

            if delay not in (28, 48) or MoE.next_input != (100000, 6, "tail"):
                raise ValueError("Unexpected sparse expert staging configuration")
            MoE.sparse_ahead = (1000 * delay, 80, LATENT)
        wave = int(os.getenv("NEMO_SPARSE_WAVES", "0"))
        if wave and (delay != 48 or wave not in (24, 32, 40, 48)):
            raise ValueError("Unexpected sparse expert wave configuration")
        MoE.sparse_waves = (wave, True) if wave else None
        Model.stagger_input = os.getenv("NEMO_STAGGER_INPUT") == "1"
        MoE.parallel_tail = int(os.getenv("NEMO_B1_TAIL", "0"))
        if MoE.parallel_tail or int(os.getenv("NEMO_B1_INPUT", "0")):
            if not (
                Model.stagger_input
                and MoE.gate_fraction == 3
                and not MoE.shared_tp
                and MoE.parallel_tail in (0, 94, 96, 98, 100)
                and int(os.getenv("NEMO_B1_INPUT", "0")) in range(4)
            ):
                raise ValueError("Unexpected B1 expert residual or input schedule")
        if Model.stagger_input:
            if delay != 48 or MoE.next_input != (100000, 6, "tail"):
                raise ValueError("Unexpected staggered GDP staging configuration")
            MoE.next_input = (100000, 6, "stagger")
            MoE.ahead = (50000, 80, LATENT)
        if os.getenv("NEMO_STRIPE_DECODE") == "1":
            from ..tt.attention import Attention

            MoE.stripe_unpack = 3
            if Model.bf16_million:
                # B1 with a 32-token block and TP bitmap search. Keep
                # projection VCs intact and split index reads by X parity.
                Attention.tp_history = int(os.getenv("NEMO_TP_HISTORY", "0"))
                Attention.tp_packets = int(os.getenv("NEMO_TP_PACKETS", "0"))
                from ..tt.dsa import cache as kv_format

                kv_format.KV_PHASE = os.getenv("NEMO_KV_PHASE") == "1"
                Attention.key_network = 4
                Attention.pull_exchange = True
            else:
                Attention.projection_vc = 11


def verify_weights(model):
    if mode := int(os.getenv("NEMO_BFP8_W1", "0")):
        verify_shared(model, mode, os.getenv("NEMO_PROTECT_SHARED") == "1")
        if os.getenv("NEMO_SORT_SHARED") == "1":
            for i, (kind, layer) in enumerate(zip(model.pattern, model.layers, strict=True)):
                if kind == "E" and layer.sorted_shared != (layer.short_w1 is not None):
                    raise ValueError(f"Shared channel order disagrees with W1 storage at layer {i}")
            print("Verified shared W1 norm order on every native layer", flush=True)
    if os.getenv("NEMO_SHADOW_V") == "1":
        from ..tt.prefill import Prefill
        from . import shadow

        protection = os.getenv("NEMO_PROTECT_GDP")
        if protection:
            shadow.verify(model, Prefill, protection)
        else:
            shadow.verify(model, Prefill)
        print(
            f"Verified GDP mode {shadow.MODE}, BFP8_B columns {shadow.columns(protection=protection)} decode, {shadow.columns(512, protection=protection)} wide prompt",
            flush=True,
        )


class NemoChonkForCausalLM:
    decode_input_update_contract = 1
    model_capabilities = {
        "supports_async_decode": True,
        "supports_chunked_prefill": True,
        "supports_prefill_sampling_mask": True,
        "supports_original_prompt_lens": os.getenv("NEMO_STANDIN") != "1"
        and os.getenv("NEMO_REPLAY_GENERATED", "1") == "1",
        "preserve_prefill_state_slots": True,
        "supports_prefix_caching": int(os.getenv("NEMO_PREFIX_SLOTS", "0")) > 0,
        "prefix_cache_recurrent_state_in_model": True,
        "supports_sample_on_device": True,
        "supports_device_penalties": os.getenv("NEMO_DEVICE_PENALTIES") == "1",
        "supports_logprob_token_ids": True,
        "host_resume_sampling_history": True,
        "device_sampler_full_vocab": True,
        "device_seeded_companions": os.getenv("NEMO_DEVICE_SEEDED_COMPANIONS") == "1",
        "device_prefill_min_p": os.getenv("NEMO_DEVICE_PREFILL") == "1",
    }

    # ModelRegistry probes the upstream text-generation protocol before the
    # TT loader takes over and uses the plugin interface below.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("TT owns token embedding")

    def forward(self, input_ids, positions):
        raise NotImplementedError("Use prefill_forward or decode_forward")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("TT owns the language model head")

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None
    ):
        if tuple(mesh_device.shape) != (1, 4) or tt_data_parallel != 1:
            raise ValueError("NemoChonk requires one 1x4 mesh")
        if not 1 <= max_batch_size <= 16 or not 1 <= max_seq_len <= hf_config.max_position_embeddings:
            raise ValueError("Invalid serving dimensions")
        use_shadow = os.getenv("NEMO_SHADOW_V") == "1"
        if os.getenv("NEMO_STANDIN") == "1":
            if use_shadow:
                raise ValueError("--shadow-v requires the real model")
            from .standin import Generator
        else:
            from ..tt.generator import Generator

            configure_weights()

        cache_dir = os.getenv("NEMO_CACHE_DIR") if os.getenv("NEMO_STANDIN") != "1" else None
        pack = int(os.getenv("NEMO_PACK_PREFILL", "0"))
        generator = Generator(
            **({"pack_prefill": pack} if pack else {}),
            mesh_device=mesh_device,
            model_path=Path(os.environ["NEMO_MODEL_PATH"]),
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            **({"device_penalties": True} if cls.model_capabilities["supports_device_penalties"] else {}),
            **({"cache_dir": Path(cache_dir)} if cache_dir else {}),
        )
        if os.getenv("NEMO_STANDIN") != "1":
            verify_weights(generator.model)
        result = cls(generator, max_batch_size, hf_config.vocab_size)
        result.prefix_slots = int(os.getenv("NEMO_PREFIX_SLOTS", "0"))
        return result

    @classmethod
    def get_max_tokens_all_users(cls, *, max_model_len, max_num_seqs=1, **kwargs):
        budget = int(os.getenv("NEMO_KV_TOKENS", str(default_tokens(max_num_seqs, max_model_len))))
        if budget < max_model_len:
            raise ValueError("KV budget cannot hold one complete request")
        return budget

    def __init__(self, generator, capacity, vocab_size, *, vllm_config=None):
        self.generator = generator
        self.capacity = capacity
        self.vocab_size = vocab_size
        self.cache = None
        self.prefix_slots = 0
        self.release_kv_gate = None
        self.page_audit = None
        self.buckets = tuple(b for b in (1, 2, 4, 8) if b < capacity) + (capacity,)
        self.stats = open(os.environ["NEMO_STATS"], "a", buffering=1) if os.getenv("NEMO_STATS") else None

        self.decode_clock = open(path, "a", buffering=1) if (path := os.getenv("NEMO_DECODE_CLOCK")) else None

    def _record(self, start, **data):
        if self.stats:
            print(json.dumps({"start_ns": start, "end_ns": time.time_ns(), **data}), file=self.stats)

    def allocate_kv_cache(self, shape, dtype, num_layers):
        pages, heads, block_size, dim = shape
        if (heads, block_size, dim) != (1, 32, 256):
            raise ValueError(f"Unexpected KV spec {shape}")
        # The backend allocates only DSA layers and its own recurrent state.
        self.cache = self.generator.allocate_kv_cache(pages, block_size)
        if os.getenv("NEMO_DUAL") == "1":
            tokens = int(os.environ["NEMO_KV_TOKENS"])
            if self.generator.model.conversation_pool:
                arena = conversation_pool(tokens, self.capacity, self.generator.max_seq_len)
                arena.check_prefix(self.prefix_slots, int(os.environ["NEMO_PREFILL_CHUNK"]))
            else:
                arena = CacheSize(tokens, self.capacity, bf16_million=os.getenv("NEMO_BF16_MILLION") == "1")
            verify_split(self.generator.model, self.cache, arena, pages * block_size)
        if self.prefix_slots:
            import vllm_tt_plugin

            from ..tt.prefix.cache import PrefixCache
            from ..tt.prefix.state import StateStore

            consumed = os.getenv("NEMO_PREFIX_CONSUMED") == "1"
            prompt_only = os.getenv("NEMO_PREFIX_PROMPT_ONLY") == "1"
            if consumed and not prompt_only:
                raise ValueError("Consumed prompt eviction requires prompt-only KV publication")
            store = StateStore(self.generator.runtime.mesh, self.cache, self.prefix_slots)
            self.generator.prefix = PrefixCache(
                store,
                tail=os.getenv("NEMO_PREFIX_TAIL") == "1",
                generated=os.getenv("NEMO_PREFIX_GENERATED") == "1",
                consumed=consumed,
                retire=os.getenv("NEMO_PREFIX_RETIRE") == "1",
            )
            vllm_tt_plugin.prefix_hit_clip = self.generator.prefix.clip
            audit_path = os.getenv("NEMO_PREFIX_AUDIT")
            if prompt_only or audit_path:
                from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
                from vllm.v1.core.kv_cache_manager import KVCacheManager

                from .prompt_kv import PageAudit, install

                if audit_path:
                    self.page_audit = PageAudit(open(audit_path, "x"))
                self.release_kv_gate = install(
                    KVCacheCoordinator,
                    vllm_tt_plugin,
                    prompt_only=prompt_only,
                    audit=self.page_audit,
                    manager=KVCacheManager if prompt_only and os.getenv("NEMO_RESUME_HIT_CAP", "1") == "1" else None,
                )
            print(
                "Enabled GDP prefix snapshots",
                self.prefix_slots,
                "tail",
                self.generator.prefix.tail,
                "generated",
                self.generator.prefix.generated,
                "prefer consumed",
                consumed,
                "prompt-only KV",
                prompt_only,
                flush=True,
            )
        return self.cache

    def _check(self, cache):
        if self.cache is None or cache is not self.cache:
            raise ValueError("Expected the KV cache allocated for this engine")

    def warmup_model_prefill(self, kv_cache, can_sample_on_device, enable_trace):
        self._check(kv_cache)
        if enable_trace or can_sample_on_device != self.model_capabilities["device_prefill_min_p"]:
            raise ValueError("Prefill warmup must match the configured sampler and use decode-only traces")
        if can_sample_on_device:
            self.generator.enable_prefill_sampling()
        self.generator.warmup_prefill(kv_cache)

    def warmup_model_decode(self, kv_cache, max_batch_size, num_blocks, can_sample_on_device, enable_trace):
        self._check(kv_cache)
        if max_batch_size != self.capacity:
            raise ValueError("Decode warmup must cover the full batch")
        self.generator.warmup_decode(kv_cache, self.buckets, num_blocks, enable_trace)
        self.tt_supported_decode_batch_sizes = self.buckets

    def _check_seeded(self, plan, sampling_params, count):
        if plan is None:
            return
        if (
            not self.model_capabilities["device_seeded_companions"]
            or not self.model_capabilities["device_prefill_min_p"]
            or self.model_capabilities["supports_device_penalties"]
            or sampling_params is not None
            or plan.tokens.shape != (count,)
            or plan.tokens.dtype != torch.long
            or plan.tokens.device.type != "cpu"
            or not plan.rows
            or min(plan.rows) < 0
            or max(plan.rows) >= count
            or len(set(plan.rows)) != len(plan.rows)
            or len(plan.policy.seed) != count
        ):
            raise ValueError("Invalid mixed seed plan")

    def prefill_forward(
        self,
        *,
        tokens,
        start_pos,
        prompt_lens,
        page_table,
        kv_cache,
        enable_trace,
        prefill_sampling_mask,
        original_prompt_lens=None,
        empty_slots=None,
        sampling_params=None,
        seeded_plan=None,
    ):
        start = time.time_ns()
        self._check(kv_cache)
        if enable_trace:
            raise ValueError("Prefill captures are disabled")
        batch, width = tokens.shape
        starts = list(map(int, start_pos))
        ends = list(map(int, prompt_lens))
        slots = list(range(batch)) if empty_slots is None else list(map(int, empty_slots))
        final = prefill_sampling_mask
        if not all(len(x) == batch for x in (starts, ends, slots, final)) or any(type(x) is not bool for x in final):
            raise ValueError("Malformed prefill metadata")
        if len(set(slots)) != batch or not all(0 <= x < self.capacity for x in slots):
            raise ValueError("Invalid prefill slots")
        if not all(0 <= s < e <= width for s, e in zip(starts, ends)):
            raise ValueError("Invalid absolute prefill interval")
        chunks = [tokens[i, s:e] for i, (s, e) in enumerate(zip(starts, ends))]
        prefix = getattr(self.generator, "prefix", None)
        before = (prefix.reused, prefix.saved, prefix.skipped) if prefix else (0, 0, 0)
        retired = getattr(prefix, "retired", 0)
        extra = {"history": tokens} if prefix else {}
        replayed = 0
        if original_prompt_lens is not None:
            original = list(map(int, original_prompt_lens))
            if len(original) != batch or any(n < 1 for n in original):
                raise ValueError("Invalid original prompt lengths")
            replayed = sum(max(0, end - max(start, n)) for n, start, end in zip(original, starts, ends))
            if replayed:
                extra["original_prompt_lens"] = original
        device = sampling_params is not None
        if device:
            if not self.model_capabilities["device_prefill_min_p"] or self.page_audit:
                raise ValueError("First-token device sampling is disabled")
            extra["sampling"] = sampling_params
        self._check_seeded(seeded_plan, sampling_params, batch)
        if seeded_plan is not None:
            if any(not final[i] for i in seeded_plan.rows):
                raise ValueError("Intermediate prefill cannot supply a device draw")
            extra["seeded_plan"] = seeded_plan
        groups = getattr(self.generator, "packed_groups", 0)
        rows = getattr(self.generator, "packed_rows", 0)
        logits = self.generator.prefill(chunks, starts, page_table, slots, kv_cache, final, **extra)
        expected = (batch, 1) if device else (batch, 1, self.vocab_size)
        if not any(final) and logits is None:
            logits = torch.zeros(expected, dtype=torch.long if device else torch.float32)
        if logits.shape != expected:
            raise ValueError("Expected a last-token output per request")
        if self.page_audit:
            for i, valid in enumerate(final):
                if valid:
                    self.page_audit.logits(logits[i])
        counts = {}
        if replayed:
            counts["replayed_generated"] = replayed
        if prefix:
            counts.update(
                reused=prefix.reused - before[0], saved=prefix.saved - before[1], skipped=prefix.skipped - before[2]
            )
            if getattr(prefix, "retired", 0) > retired:
                counts["retired_pins"] = prefix.retired - retired
        if any(final):
            counts["device_first_tokens"] = sum(final) if device else 0
        if seeded_plan is not None:
            counts["device_first_tokens"] = len(seeded_plan.rows)
            counts["mixed_rows"] = list(seeded_plan.rows)
        packed_groups = getattr(self.generator, "packed_groups", 0) - groups
        if packed_groups:
            counts["packed_groups"] = packed_groups
            counts["packed_rows"] = self.generator.packed_rows - rows
        self._record(start, step="prefill", starts=starts, ends=ends, final=final, **counts)
        if self.stats and any(a // 65536 < b // 65536 for a, b in zip(starts, ends)):
            print("Long prefill progress", ends, flush=True)
        return logits

    def decode_forward(
        self,
        *,
        tokens,
        start_pos,
        page_table,
        kv_cache,
        enable_trace,
        read_from_device,
        reload_inputs,
        reload_page_table,
        reload_sampling_params,
        reset_sampling_state,
        slot_remap=None,
        sampling_params=None,
        prompt_tokens=None,
        output_tokens=None,
        seeded_plan=None,
    ):
        start = time.time_ns()
        self._check(kv_cache)
        if reload_inputs and reload_page_table or reset_sampling_state and not reload_inputs:
            raise ValueError("Invalid decode reload commands")
        if sampling_params is None and (not reload_inputs or reload_sampling_params or reset_sampling_state):
            raise ValueError("Host sampling requires a full input reload without sampler changes")
        if self.model_capabilities["supports_device_penalties"] and reload_inputs and sampling_params is not None:
            # A transition supplies authoritative histories in current decode order,
            # including the most recently generated token. Steady replay advances
            # counts and token positions entirely inside the sampler trace.
            self.generator.runtime.sampler.reload_history(
                sampling_params, prompt_tokens, output_tokens, tokens, start_pos
            )
        self._check_seeded(seeded_plan, sampling_params, len(tokens))
        output = self.generator.decode(
            tokens,
            start_pos,
            page_table,
            kv_cache,
            sampling_params,
            enable_trace=enable_trace,
            slot_remap=slot_remap,
            reload_inputs=reload_inputs,
            reload_page_table=reload_page_table,
            reload_sampling_params=reload_sampling_params,
            reset_sampling_state=reset_sampling_state,
            **({"seeded_plan": seeded_plan} if seeded_plan is not None else {}),
        )
        detail = {}
        if self.decode_clock and sampling_params is not None:
            output = replace(output, clock=(self.decode_clock, start))
        if self.stats and hasattr(self.generator, "active"):
            # Plugin tensors can be stale under async decode. The model
            # advances only active physical lanes, after each submission.
            positions = [self.generator.ends[i] - 1 for i in self.generator.active]
            if positions:
                detail = dict(active=len(positions), context_min=min(positions), context_max=max(positions))
                if getattr(self.generator, "route_observer", None) is not None:
                    detail["contexts"] = positions
        prefix = getattr(self.generator, "prefix", None)
        if seeded_plan is not None:
            detail["mixed_rows"] = list(seeded_plan.rows)
        if prefix and prefix.generated:
            detail.update(
                generated_snapshots=prefix.generated_saved,
                dropped_snapshots=prefix.deferred_dropped,
                snapshot_pressure=prefix.skipped,
            )
        self._record(
            start,
            step="decode",
            host=sampling_params is None,
            bucket=len(tokens),
            reload=reload_inputs,
            page_only=reload_page_table,
            **detail,
        )
        if read_from_device:
            handles, events = self.read_decode_output(output, async_read=False)
            if events:
                raise RuntimeError("Blocking read returned pending events")
            return self.process_decode_output_host(handles, is_tokens=sampling_params is not None)
        return output

    def read_decode_output(self, output, async_read):
        return self.generator.read_decode_output(output, async_read)

    def process_decode_output_host(self, handles, is_tokens):
        return self.generator.process_decode_output_host(handles, is_tokens)

    def release_request(self, slot):
        self.generator.release_request(slot)

    def release_persistent_capture(self):
        if self.release_kv_gate:
            self.release_kv_gate()
            self.release_kv_gate = None
        if self.prefix_slots:
            import vllm_tt_plugin

            if getattr(vllm_tt_plugin, "prefix_hit_clip", None) == self.generator.prefix.clip:
                del vllm_tt_plugin.prefix_hit_clip
        if self.stats:
            self.stats.close()
        if self.decode_clock:
            self.decode_clock.close()
        self.generator.release_persistent_capture()
