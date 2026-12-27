# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""vllm-tt-plugin adapter for Hy4.1-flash. The interface and its reasons: serve/CONTRACT.md.

The adapter owns token history, slot renumbering, page-table diffs, snapshots and accounting; the device work is a
Backend (tt/backend_api.py). HY41_BACKEND="module:Class" selects another backend (the host stand-in for tests).
"""

import importlib
import json
import logging
import os
import secrets
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
import torch

from .backend_api import PAD_ID, WINDOW, DecodeStep, Reload, Sampling
from .hf_config import load_text_config
from .prefix_index import BlockHashes, PrefixIndex

logger = logging.getLogger("vllm.hy41")  # below vLLM's logger, so it reaches the server log

DEFAULT_BACKEND = "models.autoports.tencent_hy4_1_flash.tt.backend:DeviceBackend"
SNAPSHOT_EVERY = 16384  # tokens between snapshots inside a long prompt


def backend_class():
    module, name = os.environ.get("HY41_BACKEND", DEFAULT_BACKEND).split(":")
    return getattr(importlib.import_module(module), name)


@dataclass
class Slot:
    """Host view of one physical state slot."""

    pages: np.ndarray  # what the backend's table holds
    hashes: BlockHashes
    ids: np.ndarray = field(default_factory=lambda: np.zeros(4096, np.int32))
    known: int = 0  # ids[:known] are final
    written: int = 0  # positions submitted to the device, including steps in flight
    seated: bool = False
    prefilling: bool = False
    seat: int = 0  # counts seatings; late results of an earlier one are dropped
    seed: int = 0  # used when the request has none
    prompt_end: bytes = None  # digest at the last whole block of the prompt

    def set_ids(self, start, new):
        end = start + len(new)
        if end > len(self.ids):
            self.ids = np.concatenate([self.ids, np.zeros(max(end, 2 * len(self.ids)) - len(self.ids), np.int32)])
        self.ids[start:end] = new
        self.known = end


@dataclass
class DecodeOutput:
    """Opaque to the plugin."""

    handle: object
    rows: list  # (row, physical slot, seat, position of the sampled token)
    want: str
    bucket: int
    submitted: float


class Hy41FlashForCausalLM:
    decode_input_update_contract = 1
    model_capabilities = {
        "supports_chunked_prefill": True,
        "supports_prefix_caching": True,
        "prefix_cache_recurrent_state_in_model": True,
        "preserve_prefill_state_slots": True,
        "supports_prefill_sampling_mask": True,
        "supports_original_prompt_lens": True,
        "supports_sample_on_device": True,
        "device_sampler_full_vocab": True,
        "supports_async_decode": True,
        "host_resume_sampling_history": True,
        "supports_logprob_token_ids": True,
        "reconcile_async_grammar_rows": True,
        "supports_device_penalties": False,
    }

    # vLLM inspects these to classify the class as a text generation model.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("TT models run through prefill_forward/decode_forward")

    def forward(self, input_ids, positions, **kwargs):
        raise NotImplementedError("TT models run through prefill_forward/decode_forward")

    def compute_logits(self, hidden_states, **kwargs):
        raise NotImplementedError("TT models run through prefill_forward/decode_forward")

    # ---- construction ----

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None
    ):
        if tt_data_parallel != 1:
            raise ValueError("Hy4.1-flash is served with data parallel size 1")
        path = hf_config.name_or_path
        text = load_text_config(path)
        plan = backend_class().plan(text, mesh_device.get_num_devices(), max_seq_len, max_batch_size)
        return cls.on_backend(backend_class()(mesh_device, path, text, plan), plan)

    @classmethod
    def on_backend(cls, backend, plan):
        self = cls()  # no __init__ of our own: vLLM accepts a model class only if __init__ could take vllm_config
        import vllm_tt_plugin

        self.backend, self.plan = backend, plan
        self.tt_supported_decode_batch_sizes = list(plan.decode_buckets)
        self.table_width = plan.max_len // plan.kv_block
        self.slots = [Slot(np.zeros(self.table_width, np.int32), BlockHashes(plan.kv_block)) for _ in range(plan.slots)]
        self.physical = list(range(plan.slots))  # the plugin's slot number -> physical slot
        self.batch = None  # (bucket, rows) resident on the device, None after a prefill
        self.last_want = None
        self.prefix = PrefixIndex(plan.kv_block, plan.snapshots)
        vllm_tt_plugin.prefix_hit_clip = self.prefix.clip
        self.lock = threading.Lock()  # process_decode_output_host may run on the executor's output thread
        self.counts = Counter()
        self.seconds = Counter()
        self.seats = deque(maxlen=512)  # (unix time, prompt tokens, tokens from the cache): when a request got a slot
        self.outstanding = 0
        self.idle_since = self.last_kind = None
        self.stats_path = os.environ.get("HY41_STATS_PATH")
        self.stats_written = 0.0
        return self

    @classmethod
    def get_max_tokens_all_users(cls, model_name, num_devices, max_model_len, max_num_seqs, **_):
        plan = backend_class().plan(load_text_config(model_name), num_devices, max_model_len, max_num_seqs)
        return plan.pool_tokens

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        """One plain full-attention group: vLLM manages only the paged latents."""
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        model, sched, cache = vllm_config.model_config, vllm_config.scheduler_config, vllm_config.cache_config
        text = load_text_config(model.model)
        chips = int(np.prod(_mesh_shape()))
        plan = backend_class().plan(text, chips, model.max_model_len, sched.max_num_seqs)
        if cache.block_size != plan.kv_block:
            raise ValueError(f"--block-size {cache.block_size}, the backend needs {plan.kv_block}")
        if sched.max_num_batched_tokens != plan.prefill_chunk:
            raise ValueError(
                f"--max-num-batched-tokens {sched.max_num_batched_tokens}, the backend's chunk is {plan.prefill_chunk}"
            )
        spec = FullAttentionSpec(
            block_size=cache.block_size, num_kv_heads=1, head_size=text["kv_lora_rank"], dtype=torch.bfloat16
        )
        return {f"model.layers.{i}.self_attn": spec for i in range(text["num_hidden_layers"])}

    def allocate_kv_cache(self, shape, dtype, num_layers):
        if shape[2] != self.plan.kv_block:
            raise ValueError(f"KV shape {tuple(shape)} does not have blocks of {self.plan.kv_block}")
        self.backend.allocate(int(shape[0]))
        self.kv_cache = ("paged latents", int(shape[0]))
        return self.kv_cache

    def warmup_model_prefill(self, kv_cache, enable_trace, **_):
        # The plugin warms prefill, then decode; the backend does both here, before anything is traced behind it.
        self.backend.warmup(trace=enable_trace)

    def warmup_model_decode(self, kv_cache, enable_trace, **_):
        pass

    # ---- shared helpers ----

    def _write_pages(self, slot, table_row):
        st = self.slots[slot]
        new = np.zeros(self.table_width, np.int32)
        new[: len(table_row)] = table_row
        cols = np.flatnonzero(new != st.pages)
        for run in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1) if len(cols) else ():
            self.backend.write_pages(slot, int(run[0]), new[run[0] : run[-1] + 1])
            self.counts["page_writes"] += 1
        st.pages = new

    def _snapshot(self, slot, pos, inner=False):
        """Keep the window that ends at `pos` (inner: inside a prompt, not at an end); the ring still holds it if at most a block and two steps are newer."""
        st = self.slots[slot]
        if pos <= 0:
            return
        if st.written - pos > self.plan.ring - WINDOW:
            raise RuntimeError(f"slot {slot}: window at {pos} already overwritten, {st.written} written")
        st.hashes.extend(st.ids[: st.known])
        digest = st.hashes.at(pos)
        if self.prefix.known(digest, inner):
            return
        entry = self.prefix.reserve(digest, pos, inner)
        if entry is not None:
            self.backend.snapshot_save(slot, pos, entry)

    def _seat(self, slot):
        st = self.slots[slot]
        if st.seated:
            raise RuntimeError(f"slot {slot} is seated again without release_request")
        st.seated, st.prefilling = True, True
        st.seat += 1
        st.known = st.written = 0
        st.prompt_end = None
        st.hashes = BlockHashes(self.plan.kv_block)
        st.seed = secrets.randbits(63)

    def _sampling(self, params, row, slot):
        t = float(params.temperature[row])
        if t != 0.0:
            top_k, top_p = int(params.top_k[row]), float(params.top_p[row])
            if top_p != 1.0 or 0 < top_k < self.plan.vocab:
                raise ValueError(f"row {row}: top_k={top_k} top_p={top_p} was routed to the full-vocabulary sampler")
        seed = params.seed[row]
        return Sampling(t, self.slots[slot].seed if seed is None else int(seed))

    # ---- prefill ----

    def prefill_forward(
        self,
        tokens,
        page_table,
        kv_cache,
        prompt_lens,
        start_pos,
        empty_slots,
        prefill_sampling_mask,
        original_prompt_lens,
        enable_trace=True,
        sampling_params=None,
        **unexpected,
    ):
        if unexpected:
            raise TypeError(f"prefill_forward got {sorted(unexpected)}, which this model does not declare")
        began = time.monotonic()
        self._device_busy(began, "prefill")
        self.prefix.tick()
        rows = tokens.shape[0]
        device = sampling_params is not None
        out = torch.zeros(rows, dtype=torch.int32) if device else torch.zeros(rows, 1, self.plan.vocab)
        ids, tables = tokens.numpy(), page_table.numpy()
        for row in range(rows):
            slot = self.physical[int(empty_slots[row])]
            start, end = int(start_pos[row]), int(prompt_lens[row])
            final = bool(prefill_sampling_mask[row])
            want = "none" if not final else "token" if device else "logits"
            result = self._prefill_row(
                slot,
                ids[row, :end],
                tables[row],
                start,
                end,
                int(original_prompt_lens[row]),
                want,
                sampling_params,
                row,
            )
            if want == "token":
                out[row] = result
            elif want == "logits":
                out[row, 0] = torch.from_numpy(result)
        self.batch = None
        now = time.monotonic()
        self.seconds["prefill"] += now - began
        self.idle_since = None if want == "none" else now  # none: the chunk may still run
        self._write_stats(now)
        return out

    def _prefill_row(self, slot, ids, table, start, end, prompt_len, want, params, row):
        st, block = self.slots[slot], self.plan.kv_block
        if start % block or not start < end:
            raise ValueError(f"prefill chunk [{start}, {end}) does not start on a block")
        continues = st.seated and st.prefilling and start == st.written and start > 0
        if continues:
            if not np.array_equal(st.ids[:start], ids[:start]):
                raise RuntimeError(f"slot {slot}: chunk at {start} continues another token history")
        else:
            self._seat(slot)
            self.seats.append((time.time(), prompt_len, start))
        self._write_pages(slot, table)
        st.set_ids(st.known, ids[st.known : end])
        if not continues and start > 0:
            st.hashes.extend(st.ids[:end])
            self.backend.snapshot_load(self.prefix.take(st.hashes.at(start), start), slot, start)
            st.written = start
            self.counts["prefix_hits"] += 1
            self.counts["prefix_hit_tokens"] += start
        sampling = self._sampling(params, row, slot) if want == "token" else None
        window = np.full(end - start + 2, PAD_ID, np.int32)
        have = min(start, 2)
        window[2 - have :] = ids[start - have : end]
        st.prefilling = False  # if the call raises, the slot's window is partly overwritten: nothing may continue it
        result = self.backend.prefill(slot, window, start, end, want, sampling)
        st.prefilling = True
        st.written = end
        self.counts["prefill_chunks"] += 1
        self.counts["prefill_tokens"] += end - start
        if want == "none":
            last = end == (prompt_len - 1) // block * block
            if last or end // SNAPSHOT_EVERY > start // SNAPSHOT_EVERY:
                self._snapshot(slot, end // block * block, inner=not last)
            return None
        self._snapshot(slot, (end - 1) // block * block)
        st.prompt_end = st.hashes.at((end - 1) // block * block) if end > block else None
        st.prefilling = False
        self.counts[f"prefill_final_{want}"] += 1
        if want == "token":
            st.set_ids(end, [result])
        return result

    # ---- decode ----

    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table,
        kv_cache,
        reload_inputs,
        reload_page_table,
        reload_sampling_params,
        reset_sampling_state,
        enable_trace=True,
        read_from_device=False,
        slot_remap=None,
        sampling_params=None,
        **unexpected,
    ):
        if unexpected:
            raise TypeError(f"decode_forward got {sorted(unexpected)}, which this model does not declare")
        if read_from_device:
            raise ValueError("decode output is read through read_decode_output")
        self.prefix.tick()
        if slot_remap is not None:
            remap = [int(x) for x in slot_remap]
            if sorted(remap) != list(range(self.plan.slots)):
                raise ValueError(f"slot_remap {remap} is not a permutation of the {self.plan.slots} slots")
            self.physical = [self.physical[x] for x in remap]
            self.counts["slot_remaps"] += remap != list(range(self.plan.slots))
        bucket = tokens.shape[0]
        want = "token" if sampling_params is not None else "logits"
        reload = None
        with self.lock:
            if reload_inputs:
                reload, rows = self._reload(tokens, start_pos, bucket, sampling_params)
            else:
                if self.batch is None or self.batch[0] != bucket or want != "token" or self.last_want != "token":
                    raise RuntimeError(f"steady {want} step at bucket {bucket} does not follow a device-sampled one")
                rows = self.batch[1]
                if [self.physical[r] for r, _ in rows] != [s for _, s in rows]:
                    raise RuntimeError("slots were renumbered without reload_inputs")
                if reload_sampling_params or reset_sampling_state:
                    raise RuntimeError("sampling state is reset without reload_inputs")
            if reload_inputs or reload_page_table:
                table = page_table.numpy()
                for row, slot in rows:
                    self._write_pages(slot, table[row])
            entries = []
            for row, slot in rows:
                st = self.slots[slot]
                st.written += 1
                entries.append((row, slot, st.seat, st.written))
        now = time.monotonic()
        self._device_busy(now, "decode")
        handle = self.backend.decode(DecodeStep(bucket, want, reload))
        self.batch, self.last_want = (bucket, rows), want
        with self.lock:
            self.outstanding += 1
        self.counts[f"decode_steps_{'device' if want == 'token' else 'host'}_sampled"] += 1
        self.counts[f"decode_steps_bucket_{bucket}"] += 1
        self.counts["decode_rows"] += len(rows)
        self.counts["decode_reloads"] += reload is not None
        self._write_stats(now)
        return DecodeOutput(handle, entries, want, bucket, now)

    def _reload(self, tokens, start_pos, bucket, params):
        slot_index = np.full(bucket, -1, np.int32)
        position = np.full(bucket, -1, np.int32)
        last3 = np.full((bucket, 3), PAD_ID, np.int32)
        sampling = [Sampling(0.0, 0)] * bucket
        rows = []
        for row in range(bucket):
            pos = int(start_pos[row])
            if pos < 0:
                continue
            slot, token = self.physical[row], int(tokens[row, 0])
            st = self.slots[slot]
            if not st.seated or st.prefilling or st.written != pos:
                raise RuntimeError(
                    f"row {row} slot {slot}: decode at {pos}, but seated={st.seated} prefilling={st.prefilling} "
                    f"written={st.written}"
                )
            if st.known == pos:  # the previous token was sampled on the host
                st.set_ids(pos, [token])
            elif st.known != pos + 1 or st.ids[pos] != token:
                raise RuntimeError(
                    f"row {row} slot {slot}: token {token} at {pos}, history has {st.known} ids ending {st.ids[max(0, st.known - 2):st.known]}"
                )
            slot_index[row], position[row] = slot, pos
            first = max(0, pos - 2)
            last3[row, 3 - (pos + 1 - first) :] = st.ids[first : pos + 1]
            if params is not None:
                sampling[row] = self._sampling(params, row, slot)
            rows.append((row, slot))
        if [r for r, _ in rows] != list(range(len(rows))):
            raise RuntimeError(f"active rows {[r for r, _ in rows]} are not packed to the front")
        return Reload(slot_index, position, last3, sampling), rows

    def read_decode_output(self, out, async_read=True):
        host, events = self.backend.read_begin(out.handle)
        return DecodeOutput(host, out.rows, out.want, out.bucket, out.submitted), events

    def process_decode_output_host(self, out, is_tokens):
        if is_tokens != (out.want == "token"):
            raise RuntimeError(f"step produced {out.want}, the plugin expects is_tokens={is_tokens}")
        data = self.backend.read_end(out.handle)
        now = time.monotonic()
        with self.lock:
            if is_tokens:
                for row, slot, seat, pos in out.rows:
                    st = self.slots[slot]
                    if st.seat == seat and st.seated:
                        if st.known != pos:
                            raise RuntimeError(f"slot {slot}: result for {pos} arrives with {st.known} ids known")
                        st.set_ids(pos, [int(data[row])])
            self.outstanding -= 1
            if self.outstanding == 0:
                self.idle_since = now
        self.seconds["decode_submit_to_result"] += now - out.submitted
        result = torch.from_numpy(np.ascontiguousarray(data))
        return result.to(torch.int32) if is_tokens else result.unsqueeze(1)

    # ---- request lifecycle ----

    def note_state_slots_moved(self, moves):
        pass  # decode_forward already applied slot_remap

    def release_request(self, slot):
        """Finished, aborted or preempted; the plugin does not say which."""
        slot = self.physical[int(slot)]
        st = self.slots[slot]
        if not st.seated:
            return
        with self.lock:
            # positions whose tokens are known; a step in flight may have written one or two more
            pos = min(st.written, st.known) // self.plan.kv_block * self.plan.kv_block
            self._snapshot(slot, pos)
            if st.prompt_end and pos:
                self.prefix.pair(st.prompt_end, st.hashes.at(pos))
            st.seated = st.prefilling = False
        self.backend.release(slot)
        self.counts["releases"] += 1

    def release_persistent_capture(self):
        self._write_stats(time.monotonic(), force=True)
        self.backend.close()

    # ---- accounting ----

    def _device_busy(self, now, kind):
        """The device had nothing queued since idle_since: host time between steps, by the kinds of the two steps."""
        with self.lock:
            if self.idle_since is not None and self.outstanding == 0:
                gap = now - self.idle_since
                if gap < 0.5:  # longer: no requests
                    for name in ("host_gap", f"host_gap_{self.last_kind}_{kind}"):
                        self.seconds[name] += gap
                        self.counts[name] += 1
            self.idle_since = None
            self.last_kind = kind

    def stats(self):
        device, host = (self.counts[f"decode_steps_{k}_sampled"] for k in ("device", "host"))
        return {
            "time": time.time(),
            "counts": dict(self.counts),
            "seconds": dict(self.seconds),
            "host_sampled_share": host / (device + host) if device + host else 0.0,
            "snapshots": dict(self.prefix.count, held=len(self.prefix.lru)),
            "seats": list(self.seats),
            "backend": self.backend.stats(),
        }

    def _write_stats(self, now, force=False):
        if not self.stats_path or (now - self.stats_written < 1.0 and not force):
            return
        self.stats_written = now
        tmp = f"{self.stats_path}.tmp"
        with open(tmp, "w") as f:
            json.dump(self.stats(), f)
        os.replace(tmp, self.stats_path)


def _mesh_shape():
    from vllm_tt_plugin.worker import get_mesh_grid

    return get_mesh_grid()
