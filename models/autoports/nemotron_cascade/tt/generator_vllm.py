# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""vLLM TT plugin adapter for the TP4 Nemotron-H Cascade checkpoint."""

import json
import os
import struct
import time
from pathlib import Path

from .generator import build_cached_generator, build_generator


class PrefillWindow:
    """Keep at most two prompt submissions outstanding on CQ0."""

    def __init__(self, events):
        self.events = events
        self.pending = None

    def submitted(self, mesh):
        # A final draw or readout already waited for every preceding trace.
        if mesh is None:
            self.pending = None
            return None
        marker = self.events.record_event(mesh, 0)
        # The next chunk is in flight before we wait for the previous one.
        # Without this bound a single long request can fill the device queue
        # before the scheduler sees a cancellation or another arrival.
        self.drain()
        self.pending = marker
        return marker

    def drain(self):
        if self.pending is not None:
            self.events.event_synchronize(self.pending)
            self.pending = None


class CascadeForCausalLM:
    MAX_CONTEXT = 1048576
    MAX_USERS = 16
    model_capabilities = {
        "supports_chunked_prefill": True,
        "preserve_prefill_state_slots": True,
        "supports_prefix_caching": False,
        "supports_async_decode": False,
        "supports_sample_on_device": False,
    }
    factory = staticmethod(build_generator)

    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, **kwargs):
        if tuple(mesh_device.shape) != (1, 4) or tt_data_parallel != 1:
            raise ValueError("Cascade requires a 1x4 QB2 mesh with TP4")
        if not 1 <= max_batch_size <= cls.MAX_USERS or not 1 <= max_seq_len <= cls.MAX_CONTEXT:
            raise ValueError("Cascade capacity exceeded")
        if (hf_config.hidden_size, hf_config.vocab_size, hf_config.num_hidden_layers) != (2688, 131072, 52):
            raise ValueError("Unexpected model configuration")
        return cls(cls.factory(mesh_device, hf_config, max_batch_size, max_seq_len))

    @classmethod
    def get_max_tokens_all_users(cls, **kwargs):
        # The plugin adds one output page per user. Retain one more
        # private prompt page per user (the final page must be replayed)
        # and vLLM's sentinel block 0, outside the full context budget.
        return cls.MAX_CONTEXT + 128 * (cls.MAX_USERS + 1)

    def __init__(self, generator):
        self.generator = generator
        self.physical = list(range(generator.batch_size))
        extra = os.getenv("CASCADE_DECODE_BUCKETS", "2,4,6,8")
        sizes = {int(x) for x in extra.split(",")} if extra else set()
        if not sizes <= {1, 2, 4, 6, 8, 16}:
            raise ValueError("Unsupported Cascade batch bucket")
        sizes = {b for b in sizes if b <= generator.batch_size}
        self.tt_supported_decode_batch_sizes = tuple(sorted({1, generator.batch_size, *sizes}))
        if os.getenv("CASCADE_DIAG_B16") == "1":
            self.tt_supported_decode_batch_sizes = (generator.batch_size,)
        self.resident = None
        self.host_steps = 0
        self.total_steps = 0
        path = os.environ.get("CASCADE_SAMPLING_COUNTS")
        self.counts = Path(path).open("wb", buffering=0) if path else None
        self.timing = None
        self.recorder = None
        self.prompt_window = None
        if path and os.getenv("CASCADE_PROFILE_DECODE") == "1":
            from ..serving.step_timing import Recorder

            event_api = None
            if os.getenv("CASCADE_PROFILE_PREFILL_EVENTS") == "1":
                import ttnn as event_api
            self.recorder = Recorder(path, event_api, unions=os.getenv("CASCADE_PROFILE_UNIONS", "1") == "1")
        if path and os.getenv("CASCADE_PROFILE_PREFILL") == "1":
            self.timing = Path(path).with_name("prefill_timing.bin").open("wb", buffering=0)
            from ..serving.step_timing import PrefillCounter

            self.prefill_counts = PrefillCounter(path)
            self.prompt_calls = self.prompt_ns = 0

    # Methods inspected by the vLLM registry. The TT runner invokes the separate
    # prefill/decode calls below, which include embedding and output projection.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("Use the vLLM TT plugin")

    def forward(self, input_ids, positions):
        raise NotImplementedError("Use the vLLM TT plugin")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("Use the vLLM TT plugin")

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        pages, heads, block, dim = kv_cache_shape
        if (heads, block, dim) != (1, 128, 128):
            raise ValueError(f"Unexpected TP4 cache dimensions: {kv_cache_shape}")
        return self.generator.allocate_cache(pages, block)

    def _check_cache(self, kv_cache):
        if kv_cache is None or kv_cache is not self.generator.cache:
            raise ValueError("Invalid model cache")

    def prefill_forward(
        self,
        tokens,
        start_pos,
        prompt_lens,
        page_table,
        kv_cache,
        empty_slots=None,
        sampling_params=None,
        enable_trace=False,
        **kwargs,
    ):
        if self.recorder:
            self.recorder.mark(self.total_steps + 1, b"P")
        if self.timing:
            begin = time.perf_counter_ns()
        self._check_cache(kv_cache)
        if enable_trace or (
            sampling_params is not None and not self.model_capabilities.get("supports_prefill_sampling_mask")
        ):
            raise ValueError("Incompatible prefill mode")
        batch = tokens.shape[0]
        logical = list(range(batch)) if empty_slots is None else list(map(int, empty_slots))
        if len(logical) != batch or len(set(logical)) != batch or not set(logical).issubset(range(len(self.physical))):
            raise ValueError("Invalid prefill destinations")
        positions = list(map(int, start_pos))
        chunks = []
        for row, pos, end in zip(tokens, positions, prompt_lens, strict=True):
            if not 0 <= pos < end <= row.numel():
                raise ValueError("Invalid prefill history")
            chunks.append(row[pos : int(end)])
        # Prompt execution overwrites the same metadata used by resident decode.
        # The plugin issues an explicit reload even if slot ownership did not change.
        self.resident = None
        slots = [self.physical[s] for s in logical]
        readouts = None
        mask = None
        if self.model_capabilities.get("supports_prefill_sampling_mask"):
            mask = kwargs.get("prefill_sampling_mask", [True] * batch)
            readouts = [
                self._prompt_readout(i, slot, int(end), final, sampling_params)
                for i, (slot, end, final) in enumerate(zip(slots, prompt_lens, mask, strict=True))
            ]
        output = self.generator.prefill(
            chunks,
            positions,
            slots,
            page_table,
            readouts=readouts,
            histories=tokens,
            original_lens=kwargs.get("original_prompt_lens"),
        )
        asynchronous = mask is not None and not mask[-1]
        mesh = getattr(self.generator.model, "mesh", None) if asynchronous else None
        if mesh is not None and self.prompt_window is None:
            import ttnn

            self.prompt_window = PrefillWindow(ttnn)
        marker = self.prompt_window.submitted(mesh) if self.prompt_window else None
        if self.timing or self.recorder:
            finished = time.perf_counter_ns()
            original = kwargs.get("original_prompt_lens")
            if original is None:
                original = prompt_lens
            finals = (
                sum(mask)
                if mask is not None
                else sum(int(end) >= int(n) for end, n in zip(prompt_lens, original, strict=True))
            )
            if self.recorder:
                self.recorder.finish_prefill(self.total_steps + 1, batch, finals, mesh, marker)
        if self.timing:
            self.prompt_ns += finished - begin
            restored = self.generator.prefix.tokens if self.generator.prefix is not None else 0
            self.prefill_counts.update(sampling_params is not None, finals, positions, prompt_lens, original, restored)
            self.prompt_calls += 1
            self.timing.seek(0)
            self.timing.write(struct.pack("<QQ", self.prompt_calls, self.prompt_ns))
        return output

    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table,
        kv_cache,
        slot_remap=None,
        sampling_params=None,
        enable_trace=False,
        read_from_device=True,
        **kwargs,
    ):
        self._check_cache(kv_cache)
        if sampling_params is not None:
            raise ValueError("Use the resident sampler for token output")
        # Only permute the small ownership map, including slots outside the submitted
        # bucket. This avoids copying hundreds of MB of SSM state on compaction.
        physical = self.physical
        if slot_remap is not None:
            order = list(map(int, slot_remap))
            if sorted(order) != list(range(len(physical))):
                raise ValueError("Incomplete scheduler slot permutation")
            physical = [physical[s] for s in order]
        if self.recorder:
            self.recorder.mark(
                self.total_steps + 1, b"H", tokens.shape[0], sum(x >= 0 for x in start_pos.tolist()), True
            )
        output = self.generator.decode(tokens, start_pos, physical[: tokens.shape[0]], page_table)
        if self.recorder:
            self.recorder.mark(self.total_steps + 1, b"R")
        self.physical = physical
        self.total_steps += 1
        self.host_steps += int(sampling_params is None)
        if self.counts:
            self.counts.seek(0)
            self.counts.write(struct.pack("<QQ", self.host_steps, self.total_steps))
        return output

    def release_request(self, slot):
        self.generator.ends[self.physical[slot]] = 0

    def warmup_model_prefill(self, kv_cache, can_sample_on_device, enable_trace, **kwargs):
        self._check_cache(kv_cache)
        if enable_trace or (can_sample_on_device and not self.model_capabilities.get("supports_prefill_sampling_mask")):
            raise ValueError("Incompatible warmup mode")
        self.generator.prepare_traces(
            self.tt_supported_decode_batch_sizes, self.model_capabilities["supports_sample_on_device"]
        )
        self.generator.warmup_prefill()
        self._trace_bytes("prefill")

    def warmup_model_decode(self, kv_cache, can_sample_on_device, enable_trace, **kwargs):
        self._check_cache(kv_cache)
        if can_sample_on_device:
            raise ValueError("Incompatible warmup mode")
        if not enable_trace:
            self.generator.warmup_decode(self.tt_supported_decode_batch_sizes)

    def _trace_bytes(self, label):
        if os.getenv("CASCADE_TRACE_BYTES") == "1":
            import ttnn

            view = ttnn.get_memory_view(self.generator.model.mesh, ttnn.BufferType.TRACE)
            print("Cascade trace bytes", label, view.num_banks * view.total_bytes_allocated_per_bank, flush=True)

    def release_persistent_capture(self):
        try:
            if self.prompt_window:
                self.prompt_window.drain()
            if self.recorder:
                self.recorder.close()
        finally:
            self.generator.close()
        if self.counts:
            self.counts.close()
        if self.timing:
            self.timing.close()
            self.prefill_counts.close()
        print("Cascade decode counts", json.dumps({"host": self.host_steps, "total": self.total_steps}), flush=True)


class DeviceCascadeForCausalLM(CascadeForCausalLM):
    """Resident token-in/token-out variant for vLLM's explicit reload protocol."""

    model_capabilities = {
        **CascadeForCausalLM.model_capabilities,
        "supports_async_decode": True,
        "supports_sample_on_device": True,
        "supports_device_penalties": False,
        "supports_device_top_k_unset": True,
        "max_device_top_k": 1,
    }
    decode_input_update_contract = 1

    def __init__(self, generator):
        super().__init__(generator)
        self.streams = [None] * generator.batch_size

    def release_request(self, slot):
        if self.resident is not None and slot < len(self.resident[1]) and self.resident[1][slot]:
            self.resident = None
        self.streams[self.physical[slot]] = None
        super().release_request(slot)

    def warmup_model_decode(self, kv_cache, can_sample_on_device, enable_trace, **kwargs):
        self._check_cache(kv_cache)
        if not enable_trace:
            self.generator.warmup_decode(self.tt_supported_decode_batch_sizes)
            self._trace_bytes("host logits")
        if can_sample_on_device:
            for batch in self.tt_supported_decode_batch_sizes:
                self.generator.model._trace(batch, True, sample=True)
                self._trace_bytes(f"device B{batch}")

    def _draw_params(self, sampling_params, i, slot):
        import secrets

        t = sampling_params.temperature[i]
        k = sampling_params.top_k[i]
        if t > 0 and k not in (-1, 0, 1, 131072):
            raise ValueError("Explicit bounded top-k requires host sampling")
        # TT plugin input_batch maps explicit top_k=1 to top_p=0
        # for legacy samplers. Our greedy branch ignores nucleus mass.
        seed = sampling_params.seed[i]
        if seed is None or seed == -1:
            if self.streams[slot] is None:
                self.streams[slot] = secrets.randbits(63)
            seed = self.streams[slot]
        return (0.0, 1.0, seed) if k == 1 else (t, sampling_params.top_p[i], seed)

    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table,
        kv_cache,
        slot_remap=None,
        sampling_params=None,
        enable_trace=True,
        read_from_device=True,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
        **kwargs,
    ):
        self._check_cache(kv_cache)
        if (
            "reset_batch" in kwargs
            or (reload_inputs and reload_page_table)
            or (reset_sampling_state and not reload_inputs)
        ):
            raise ValueError("Incompatible decode reload commands")
        if sampling_params is None:
            if not reload_inputs:
                raise ValueError("Host sampling requires authoritative inputs")
            self.resident = None
            return super().decode_forward(tokens, start_pos, page_table, kv_cache, slot_remap=slot_remap)
        order = list(range(len(self.physical))) if slot_remap is None else list(map(int, slot_remap))
        if sorted(order) != list(range(len(self.physical))):
            raise ValueError("Invalid state slot permutation")
        physical = [self.physical[i] for i in order]
        batch = tokens.shape[0]
        slots = physical[:batch]
        if reload_inputs:
            active = [pos >= 0 for pos in start_pos.tolist()]
            for slot, pos in zip(slots, start_pos.tolist(), strict=True):
                if pos != -1 and (pos != self.generator.ends[slot] or pos >= self.generator.context):
                    raise ValueError(
                        f"Cannot decode position {pos} from slot {slot} with {self.generator.ends[slot]} tokens"
                    )
        else:
            if self.resident is None or self.resident[0] != slots:
                raise ValueError("Steady decode cannot change slot ownership")
            active = self.resident[1]
        model = self.generator.model
        if reload_sampling_params or reset_sampling_state:
            temperatures = []
            seeds = []
            ps = []
            for i, slot in enumerate(slots):
                if not active[i]:
                    temperatures.append(0.0)
                    ps.append(1.0)
                    seeds.append(0)
                    continue
                t, p, seed = self._draw_params(sampling_params, i, slot)
                temperatures.append(t)
                ps.append(p)
                seeds.append(seed)
            # The RNG is counter-based. A reset binds seeds above and absolute
            # positions through reload_inputs, with no mutable stream to advance.
            if os.getenv("CASCADE_DIAG_B16") == "1":
                print("Cascade sampling reload", self.total_steps, start_pos.tolist(), slots, seeds, temperatures, ps)
            model.sampler.set_params(temperatures, ps, seeds)
        if self.recorder:
            self.recorder.mark(self.total_steps + 1, b"D", batch, sum(active), reload_inputs)
            if self.recorder.unions is not None:
                self.recorder.contexts[self.total_steps + 1] = sum(
                    self.generator.ends[s] for s, live in zip(slots, active, strict=True) if live
                )
        result = model.decode_device(
            tokens, start_pos, slots, page_table, reload_inputs=reload_inputs, reload_page_table=reload_page_table
        )
        if self.recorder:
            self.recorder.mark(self.total_steps + 1, b"S")
        for slot, enabled in zip(slots, active, strict=True):
            self.generator.ends[slot] += int(enabled)
        self.physical = physical
        self.resident = slots, active
        self.total_steps += 1
        if self.counts:
            self.counts.seek(0)
            self.counts.write(struct.pack("<QQ", self.host_steps, self.total_steps))
        if read_from_device:
            if self.recorder and self.recorder.unions is not None:
                import ttnn

                values = ttnn.to_torch(ttnn.get_device_tensors(result)[0]).reshape(-1)
                self.recorder.record_union(self.total_steps, values, batch)
                output = values[:batch].long().reshape(-1, 1)
            else:
                output = model.sampler.read(result, batch)
            if self.recorder:
                self.recorder.mark(self.total_steps, b"R")
            return output
        return result, batch

    def read_decode_output(self, tt_out, async_read=False):
        import torch

        if isinstance(tt_out, torch.Tensor):
            return (tt_out, []) if async_read else tt_out
        import ttnn

        ids, batch = tt_out
        host = ttnn.get_device_tensors(ids)[0].cpu(blocking=not async_read)
        if self.recorder:
            self.recorder.enqueue(self.total_steps, host)
        copied = (host, batch)
        return (copied, [ttnn.record_event(self.generator.model.mesh, 0)]) if async_read else copied

    def process_decode_output_host(self, tt_out, is_tokens=False):
        if not is_tokens:
            return tt_out
        import ttnn

        ids, batch = tt_out
        if ttnn.is_tensor_storage_on_device(ids):
            ids, batch = self.read_decode_output(tt_out)
        values = ttnn.to_torch(ids).reshape(-1)
        result = values[:batch].long().reshape(-1, 1)
        if self.recorder:
            if self.recorder.unions is not None:
                self.recorder.record_union(self.recorder.pending[id(ids)], values, batch)
            self.recorder.ready(ids)
        return result


class CachedCascadeForCausalLM(DeviceCascadeForCausalLM):
    model_capabilities = {
        **DeviceCascadeForCausalLM.model_capabilities,
        "supports_prefix_caching": True,
        "prefix_cache_recurrent_state_in_model": True,
        "supports_original_prompt_lens": True,
    }
    factory = staticmethod(build_cached_generator)


class PromptCascadeForCausalLM(CachedCascadeForCausalLM):
    """Draw only completed requests and skip the head for intermediate chunks."""

    model_capabilities = {
        **CachedCascadeForCausalLM.model_capabilities,
        "supports_prefill_sampling_mask": True,
    }

    def warmup_model_prefill(self, kv_cache, can_sample_on_device, enable_trace, **kwargs):
        super().warmup_model_prefill(kv_cache, can_sample_on_device, enable_trace, **kwargs)
        if can_sample_on_device and os.getenv("CASCADE_TRACE_PROMPT_SAMPLER") == "1":
            model = self.generator.model
            model.traces[("prompt_sampler",)] = model.sampler.capture_prompt(model.logits, model.ids, model.meta)

    _load_threads = None

    def warmup_model_decode(self, kv_cache, can_sample_on_device, enable_trace, **kwargs):
        super().warmup_model_decode(kv_cache, can_sample_on_device, enable_trace, **kwargs)
        # The plugin gathers rows of the 8192-column block table every step.
        # Keep weight preparation and trace capture at their launch settings.
        if enable_trace and can_sample_on_device and os.getenv("CASCADE_WORKER_THREADS", "1") == "1":
            import torch

            if self._load_threads is None:
                self._load_threads = torch.get_num_threads()
                torch.set_num_threads(1)
                print(
                    f"Cascade worker torch threads after capture {self._load_threads} -> {torch.get_num_threads()}",
                    flush=True,
                )

    def release_persistent_capture(self):
        try:
            super().release_persistent_capture()
        finally:
            if self._load_threads is not None:
                import torch

                torch.set_num_threads(self._load_threads)
                self._load_threads = None

    def _prompt_readout(self, i, slot, end, final, sampling_params):
        import torch

        if not final:
            # Keep the plugin's row order. Intermediate results are discarded.
            if sampling_params is None:
                return False, lambda row: torch.zeros(131072)
            return False, lambda row: torch.tensor(0, dtype=torch.long)
        if sampling_params is None:
            return None
        model = self.generator.model
        params = self._draw_params(sampling_params, i, slot)
        return True, lambda row: model.sampler.sample_prompt(model.logits, model.ids, model.meta, row, end - 1, *params)
