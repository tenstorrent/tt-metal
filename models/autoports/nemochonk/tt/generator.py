# SPDX-License-Identifier: Apache-2.0
"""vLLM scheduler state, prefix continuations and persistent TP4 decode bindings."""

import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable

import numpy as np
import torch

from ..serving.sampler.reference import VOCAB, pack
from .cache_size import same_trace
from .page_order import check_order, index_pages


@dataclass
class _Binding:
    batch: int
    table: object
    logits: object
    forward: Callable
    sample: Callable
    forward_trace: object = None
    sample_trace: object = None


@dataclass(frozen=True)
class _Output:
    data: object
    count: int
    tokens: bool
    samples: tuple = ()
    draw: object = None
    destination: torch.Tensor | None = None
    clock: tuple | None = None


def _vector(values, fill=0):
    result = torch.full((1, 32), fill, dtype=torch.int32)
    result[0, : len(values)] = torch.as_tensor(values, dtype=torch.int32)
    return result


class _FirstToken:
    """One private policy and result buffer. Share the existing serialized sampler."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.tokens = runtime.zeros(1, 32, unsigned=True)
        self.view = runtime.token_view(self.tokens)
        self.positions = runtime.zeros(1, 32)
        self.policy = runtime.zeros(1, 64, unsigned=True)
        self.bindings = {}

    def sample(self, logits, params, row, end):
        # Only a final row requests a draw. The next decode samples at end.
        single = SimpleNamespace(
            **{name: [getattr(params, name)[row]] for name in ("seed", "temperature", "top_k", "top_p", "min_p")}
        )
        packed = pack(single)
        self.runtime.put(self.policy, torch.from_numpy(packed.view("int32")).reshape(1, 64))
        self.runtime.put(self.positions, _vector([end - 1], -1))
        # Each prompt head (ordinary or packed) reuses its own logits tensor.
        if id(logits) not in self.bindings:
            self.bindings[id(logits)] = self.runtime.bind_sample(
                logits, self.tokens, self.positions, 1, policy=self.policy
            )
        self.bindings[id(logits)]()
        return self.view


class Generator:
    """One engine with a fixed KV arena and recurrent lanes shared across buckets."""

    def __init__(
        self,
        *,
        mesh_device,
        model_path,
        max_batch_size,
        max_seq_len,
        model=None,
        runtime=None,
        cache_dir=None,
        device_penalties=False,
        pack_prefill=0,
    ):
        if not 1 <= max_batch_size <= 16 or not 1 <= max_seq_len <= 1048576:
            raise ValueError("Invalid engine dimensions")
        self.page_order = os.getenv("NEMO_PAGE_ORDER") or None
        check_order(self.page_order, max_batch_size, max_seq_len)
        self.page_map = None
        if model is None:
            from ..reference.fp32 import Checkpoint
            from .model import Model

            model = Model(mesh_device, Checkpoint(model_path), max_batch_size, max_seq_len, cache_dir=cache_dir)
        if runtime is None:
            from .runtime import Runtime

            runtime = Runtime(
                mesh_device, penalty_capacity=(1 << (max_batch_size - 1).bit_length()) if device_penalties else 0
            )
        self.model = model
        if pack_prefill:
            if pack_prefill not in (4, 8, 16) or max_batch_size < pack_prefill:
                raise ValueError("Use four, eight or sixteen packed lanes within the configured capacity")
            self.model.pack_prefill = pack_prefill
        self.packed_groups = 0
        self.packed_rows = 0
        self.runtime = runtime
        self.capacity = max_batch_size
        self.max_seq_len = max_seq_len
        self.width = ((max_seq_len + 1023) // 1024) * 32
        self.cache = None
        self.pages = 0
        self.prefix = None
        self.lanes = list(range(self.capacity))
        self.ends = [0] * self.capacity
        self.tokens = runtime.zeros(1, 32, unsigned=True)
        self.token_view = runtime.token_view(self.tokens)
        self.positions = runtime.zeros(1, 32)
        self.state_ids = runtime.zeros(1, 32)
        # Policy rows follow physical lanes even during host sampling.
        self.policy = np.zeros((16, 4), dtype=np.uint32)
        self.resident = None
        self.active = ()
        self.prefill_ready = False
        self.first_token = None
        self.bindings = {}
        self.route_observer = None

    def allocate_kv_cache(self, pages, block_size):
        if self.cache is not None or block_size != 32 or pages <= 1:
            raise ValueError("Expected a new cache including a reserved zero page")
        if self.page_order:
            if pages < 32769:
                raise ValueError("The million-token permutation needs 32768 usable pages and a null page")
            if self.page_order != "linear":
                self.page_map = index_pages(self.page_order, pages).int()
            print("Physical page order", self.page_order, "pages", pages, flush=True)
        self.pages = pages
        self.cache = self.model.allocate_kv_cache(pages, block_size)
        return self.cache

    def _check(self, cache):
        if self.cache is None or cache is not self.cache:
            raise ValueError("Wrong cache arena for this generator")

    def _bind(self, batch):
        if batch not in self.bindings:
            if any(b.forward_trace is not None for b in self.bindings.values()):
                raise RuntimeError("All buckets must bind before capture")
            table = self.runtime.zeros(batch, self.width)
            op, logits = self.model.bind_decode(self.cache, self.tokens, self.positions, table, self.state_ids, batch)
            sample = self.runtime.bind_sample(logits, self.tokens, self.positions, batch)
            self.bindings[batch] = _Binding(batch, table, logits, op, sample)
        return self.bindings[batch]

    def warmup_prefill(self, cache):
        self._check(cache)
        self.model.warmup_prefill(cache)
        self.model.reset(cache)
        self.prefill_ready = True

    def _prepare_warmup(self, binding):
        count = min(binding.batch, self.capacity, self.pages - 1)
        pages = torch.zeros(binding.batch, self.width, dtype=torch.int32)
        pages[:count, 0] = torch.arange(1, count + 1)
        self.runtime.put(binding.table, pages)
        self.runtime.put(self.tokens, _vector([1] * count))
        self.runtime.put(self.positions, _vector([0] * count, -1))
        self.runtime.put(self.state_ids, _vector(range(count)))
        self.runtime.set_policy(
            pack(
                SimpleNamespace(
                    seed=list(range(count)),
                    temperature=[1.0] * count,
                    top_k=[VOCAB] * count,
                    top_p=[1.0] * count,
                    min_p=[0.005] * count,
                )
            )
        )

    def warmup_decode(self, cache, buckets, table_width, capture):
        self._check(cache)
        if table_width * 32 < self.max_seq_len:
            raise ValueError("Page table does not cover the configured context")
        if not self.prefill_ready or self.resident is not None or any(self.ends):
            raise RuntimeError("Decode warmup must follow prefill warmup before requests")
        if not capture and os.environ.get("NEMO_ROUTE_AUDIT") == "1":
            from .route_observer import RouteObserver

            self.route_observer = RouteObserver(self.runtime, self.model)
        physical = sorted({1 << (n - 1).bit_length() for n in buckets})
        if capture and set(self.bindings) != set(physical):
            raise RuntimeError("Capture requires eager warmup for every bucket")
        try:
            for batch in physical:
                binding = self._bind(batch)
                if binding.forward_trace is not None:
                    raise RuntimeError("Bucket is already captured")
                self._prepare_warmup(binding)
                if capture:
                    binding.forward_trace = self.runtime.capture(binding.forward)
                    binding.sample_trace = self.runtime.capture(binding.sample)
                    if hasattr(self.runtime, "trace_budget"):
                        self.runtime.trace_budget(batch)
                else:
                    binding.forward()
                    binding.sample()
                self.model.reset(cache)
            self.runtime.sync()
            if capture and self.route_observer is not None:
                self.route_observer.reset()
            if not capture and hasattr(self.model, "capture_prefill"):
                self.model.capture_prefill()
        except BaseException:
            self.release_persistent_capture()
            raise

    def enable_prefill_sampling(self):
        if self.first_token is None:
            self.first_token = _FirstToken(self.runtime)

    def _table(self, page_table, count, batch):
        if page_table.ndim != 2 or page_table.shape[0] < count:
            raise ValueError("Expected one page-table row per request")
        width = min(self.width, page_table.shape[1])
        # The scheduler owns logical page IDs. Translate once when
        # uploading a new table. An unchanged resident trace never
        # visits this path. Both DSA arrays use the same page mapping.
        live = page_table[:count, :width]
        if self.page_map is not None:
            live = torch.index_select(self.page_map, 0, live.reshape(-1)).view(count, width)
            if count == batch and width == self.width:
                return live
        padded = torch.zeros(batch, self.width, dtype=torch.int32)
        padded[:count, :width] = live
        return padded

    def prefill(
        self,
        chunks,
        starts,
        page_table,
        slots,
        kv_cache,
        final,
        *,
        history=None,
        sampling=None,
        original_prompt_lens=None,
        seeded_plan=None,
    ):
        self._check(kv_cache)
        count = len(chunks)
        if self.route_observer is not None:
            self.route_observer.checkpoint()
        device = sampling is not None
        if device and (self.first_token is None or sampling.min_p is None or len(sampling.min_p) != count):
            raise ValueError("Device prefill needs per-row min_p and initialized first-token buffers")
        lanes = [self.lanes[i] for i in slots]
        table = self._table(page_table, count, count)
        ends = [s + len(c) for c, s in zip(chunks, starts)]
        original = original_prompt_lens if original_prompt_lens is not None else ends
        if len(original) != count or any(not 0 < n <= self.max_seq_len for n in original):
            raise ValueError("Invalid original prompt lengths")
        for i, (start, end, lane) in enumerate(zip(starts, ends, lanes)):
            if start and start != self.ends[lane] and (self.prefix is None or self.ends[lane]):
                raise ValueError("Missing recurrent state for this prefill continuation")
            if not 0 <= start < end <= self.max_seq_len:
                raise ValueError("Invalid prefill interval")
            pages = table[i, : (end + 31) // 32]
            if (pages <= 0).any() or (pages >= self.pages).any():
                raise ValueError("Invalid physical prefill page")
        # Restore all hits on CQ0 before any fresh snapshot can replace one.
        if self.prefix is not None:
            if history is None or len(history) != count:
                raise ValueError("The enabled prefix cache requires original token prefixes")
            for i, (start, lane) in enumerate(zip(starts, lanes)):
                if start and not self.ends[lane]:
                    self.prefix.restore(lane, history[i, :start])
                    self.ends[lane] = start
                    self.policy[lane] = 0
        # Each prompt has its own recurrent lane. The head reuses one device
        # buffer, so take a snapshot before submitting the next final row.
        self.resident = None
        results = []
        packed = getattr(self.model, "packed", None) if self.prefix is None else None
        outputs = {}
        for i, (chunk, start, end, lane, sample) in enumerate(zip(chunks, starts, ends, lanes, final)):
            # A partial last KV page cannot be shared. Save at the last
            # complete block, then evaluate the suffix exactly once.
            # A resumed chunk may straddle the original prompt or consist
            # entirely of generated IDs. Only prompt tokens use prefill math.
            prompt_end = min(original[i], end)
            replay = prompt_end < end
            boundary = self.prefix.boundary(prompt_end, sample or replay) if self.prefix is not None else 0
            inline = (
                self.prefix is not None
                and not replay
                and getattr(self.model, "inline_prefix", False)
                and same_trace(start, end, boundary, self.model.prompt.sizes)
            )
            if not inline and self.prefix is not None and start < boundary < prompt_end:
                self.model.prefill(kv_cache, [chunk[: boundary - start]], [start], table[i : i + 1], [lane], [False])
                self.prefix.save(lane, history[i, :boundary])
                chunk = chunk[boundary - start :]
                start = boundary
            if packed is not None and not outputs and count - i >= 3:
                group, indices = packed.gather(i, chunks, starts, ends, original, final)
                if group is not None:
                    # Packed heads have private output buffers. A skipped
                    # prompt may use the serial head while those are live.
                    # Drain all outputs before a later group can reuse them.
                    if indices[-1] == i + len(indices) - 1:
                        rows = slice(i, indices[-1] + 1)
                        projected = group.run(chunks[rows], lanes[rows], table[rows])
                    else:
                        projected = group.run([chunks[j] for j in indices], [lanes[j] for j in indices], table[indices])
                    outputs.update(zip(indices, projected, strict=True))
                    self.packed_groups += 1
                    self.packed_rows += len(indices)
            if replay:
                cut = max(0, prompt_end - start)
                if cut:
                    self.model.prefill(kv_cache, [chunk[:cut]], [start], table[i : i + 1], [lane], [False])
                    if self.prefix is not None and prompt_end == boundary:
                        self.prefix.save(lane, history[i, :prompt_end])
                output = self.model.replay_generated(chunk[cut:], start + cut, table[i : i + 1], lane, sample)
            elif i in outputs:
                output = outputs.pop(i)
            else:
                output = self.model.prefill(kv_cache, [chunk], [start], table[i : i + 1], [lane], [sample])
            if inline:
                # The GDP writers preserved the page boundary in a private
                # lane. Ownership and eviction still use the real lane.
                self.prefix.save(lane, history[i, :boundary], source=self.capacity)
            if self.prefix is not None and end == boundary:
                self.prefix.save(lane, history[i, :end])
            self.ends[lane] = end
            if starts[i] == 0:
                self.policy[lane] = 0
            if sample:
                if self.prefix is not None and self.prefix.generated:
                    self.prefix.begin(lane, history[i, :end])
                if output is None:
                    raise RuntimeError("A final prefill row requires last-token logits")
                # Earlier copies overlap later prompts on CQ0. The final read
                # fences the queue before any host tensor is inspected.
                if device:
                    output = self.first_token.sample(output, sampling, i, end)
                draw = destination = None
                if seeded_plan is not None and i in seeded_plan.rows:
                    draw = self.first_token.sample(output, seeded_plan.policy, i, end)
                    destination = seeded_plan.tokens[i : i + 1]
                handles, events = self.read_decode_output(
                    _Output(output, 1, device, draw=draw, destination=destination), async_read=any(final[i + 1 :])
                )
                results.append((i, handles, events))
        if not results:
            return None
        if count == 1:
            return self.process_decode_output_host(results[0][1], device)
        if device:
            ids = torch.zeros(count, 1, dtype=torch.long)
            for i, handles, _ in results:
                ids[i : i + 1] = self.process_decode_output_host(handles, True)
            return ids
        logits = torch.zeros(count, 1, VOCAB, dtype=torch.float32)
        for i, handles, _ in results:
            logits[i : i + 1] = self.process_decode_output_host(handles, False)
        return logits

    def _permutation(self, slot_remap):
        if slot_remap is None:
            return self.lanes
        indices = list(map(int, slot_remap))
        if sorted(indices) != list(range(self.capacity)):
            raise ValueError("Expected a full state-slot permutation")
        return [self.lanes[i] for i in indices]

    def _inputs(self, tokens, positions, lanes, count):
        pos = torch.as_tensor(positions).flatten()
        if pos.numel() != count or tokens.numel() != count:
            raise ValueError("Expected one token and position per decode row")
        active = []
        for lane, p in zip(lanes, pos.tolist()):
            if p == -1:
                continue
            if not 0 <= p < self.max_seq_len or p != self.ends[lane]:
                raise ValueError(f"Decode at {p} but recurrent lane {lane} ends at {self.ends[lane]}")
            active.append(lane)
        self.runtime.put(self.tokens, _vector(tokens.flatten()))
        self.runtime.put(self.positions, _vector(pos, -1))
        self.runtime.put(self.state_ids, _vector(lanes[:count]))
        return tuple(active)

    def _configure(self, params, lanes, count, reset):
        if len(params.temperature) != count:
            raise ValueError("Expected sampling rows in decode order")
        packed = self.policy.copy()
        packed[: self.capacity] = self.policy[lanes]
        packed = pack(params, packed, reset)
        self.runtime.set_policy(packed)
        self.policy[lanes[:count]] = packed[:count]

    def decode(
        self,
        tokens,
        positions,
        page_table,
        kv_cache,
        sampling,
        *,
        enable_trace,
        slot_remap,
        reload_inputs,
        reload_page_table,
        reload_sampling_params,
        reset_sampling_state,
        seeded_plan=None,
    ):
        self._check(kv_cache)
        count = len(tokens)
        if not 1 <= count <= self.capacity:
            raise ValueError("Invalid decode batch")
        batch = 1 << (count - 1).bit_length()
        if enable_trace and (batch not in self.bindings or self.bindings[batch].sample_trace is None):
            raise ValueError("Decode bucket has no capture")
        binding = self._bind(batch)
        device = sampling is not None
        lanes = self._permutation(slot_remap)
        if not reload_inputs and (not device or self.resident != count or lanes != self.lanes):
            raise ValueError("Decode transition requires an input reload")
        if reload_inputs:
            self.active = self._inputs(tokens, positions, lanes, count)
        elif any(self.ends[lane] >= self.max_seq_len for lane in self.active):
            raise ValueError("Resident decode exceeds the configured context")
        if reload_inputs or reload_page_table:
            self.runtime.put(binding.table, self._table(page_table, count, batch))
        if reload_sampling_params or reset_sampling_state:
            self._configure(sampling, lanes, count, reset_sampling_state)
        elif device and lanes != self.lanes:
            # Move a live sampler's slot data without reading host parameters.
            packed = self.policy.copy()
            packed[: self.capacity] = self.policy[lanes]
            self.runtime.set_policy(packed)

        # A host forward is a full reload. The next device forward rebuilds
        # the policy and inputs using authoritative host results.
        if seeded_plan is not None:
            if device or not reload_inputs or reload_sampling_params or reset_sampling_state:
                raise ValueError("Expected a host fallback with full input reload")
            self.runtime.set_policy(pack(seeded_plan.policy))
        if enable_trace:
            self.runtime.replay(binding.forward_trace)
            if device or seeded_plan is not None:
                self.runtime.replay(binding.sample_trace)
        else:
            binding.forward()
            if device or seeded_plan is not None:
                binding.sample()
        self.lanes = lanes
        self.resident = count if device else None
        samples = ()
        if self.prefix is not None and self.prefix.generated:
            current = tokens.flatten().tolist() if reload_inputs else None
            records = []
            for row, lane in enumerate(lanes[:count]):
                if lane in self.active:
                    token = current[row] if reload_inputs else None
                    cell = self.prefix.consume(lane, self.ends[lane], token, device)
                    if cell is not None:
                        records.append((row, cell))
            samples = tuple(records)
        for lane in self.active:
            self.ends[lane] += 1
        if seeded_plan is not None:
            return _Output(binding.logits, count, False, samples, self.token_view, seeded_plan.tokens)
        return _Output(self.token_view if device else binding.logits, count, device, samples)

    def read_decode_output(self, output, async_read):
        draw = None
        draw_events = []
        if output.draw is not None:
            draw, draw_events = self.runtime.read(output.draw, tokens=True, asynchronous=async_read)
        data, events = self.runtime.read(output.data, tokens=output.tokens, asynchronous=async_read)
        return _Output(data, output.count, output.tokens, output.samples, draw, output.destination, output.clock), [
            *draw_events,
            *events,
        ]

    def process_decode_output_host(self, handles, is_tokens):
        if handles.tokens != is_tokens:
            raise ValueError("Output kind does not match the decode submission")
        if handles.clock:
            from ..serving.decode_clock import observe

            if not is_tokens:
                raise RuntimeError("Only device token reads can carry a hardware interval")
            words = self.runtime.to_host(handles.data, tokens=True, count=32)
            observe(*handles.clock, handles.count, words)
            result = words[: handles.count]
        else:
            result = self.runtime.to_host(handles.data, tokens=is_tokens, count=handles.count)
        if handles.draw is not None:
            selected = self.runtime.to_host(handles.draw, tokens=True, count=handles.count)
            handles.destination.copy_(selected.reshape(-1))
        if handles.samples:
            # The normal token readback is sufficient. Never access cache
            # ownership or live lane identity from the completion thread.
            ids = result.flatten().tolist()
            for row, cell in handles.samples:
                cell[0] = ids[row]
        return result

    def release_request(self, slot):
        lane = self.lanes[slot]
        if self.prefix is not None:
            self.prefix.release(lane)
        self.ends[lane] = 0
        self.policy[lane] = 0
        # Async completion may report a release after compaction already
        # removed this lane from the resident decode. Only invalidate a
        # chain that still consumes the released lane.
        if lane in self.active:
            self.resident = None

    def release_persistent_capture(self):
        for binding in self.bindings.values():
            for name in ("sample_trace", "forward_trace"):
                trace = getattr(binding, name)
                if trace is not None:
                    self.runtime.release(trace)
                    setattr(binding, name, None)
        if hasattr(self.model, "release_prefill"):
            self.model.release_prefill()
