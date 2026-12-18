# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Asynchronous decode for vLLM's version-1 reload contract.

Construct after KV allocation, before warming the generator. Replays of the
model trace and the selected sampler trace share CQ0. The plugin enqueues a
readback before the next forward may overwrite the same persistent tokens.
"""

import logging
import secrets
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch

import ttnn

from . import MAX_DEVICE_TOP_K, Sampler, _field
from .shapes import select_bucket

CAPABILITIES = {
    "supports_sample_on_device": True,
    "supports_async_decode": True,
    "supports_device_penalties": False,
    "supports_device_top_k_unset": True,
    "max_device_top_k": MAX_DEVICE_TOP_K,
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Output:
    tensor: object
    active: torch.Tensor
    width: int
    tokens: bool


class AsyncDecode:
    def __init__(self, generator):
        self.generator = generator
        self.mesh = generator.mesh
        if not generator.decode_plans:
            raise ValueError("Allocate decode plans before the sampler")
        self.samplers = {rows: Sampler(self.mesh, rows) for rows in generator.decode_plans}
        self.traces = {}
        self.steps = {"host": 0, "filtered": 0, "full": 0}
        self.active = None
        self.width = 0
        self.device_chain = False
        self.sampling = {}
        self.seeds = {}

    def warmup(self, *, trace):
        pending = []
        # GenericOp allocates program-cache storage at the first launch of
        # every distinct shape. Create all of it before starting any trace.
        for rows, plan in self.generator.decode_plans.items():
            sampler = self.samplers[rows]
            sampler.configure(
                SimpleNamespace(temperature=[0.0] * rows, top_k=[1] * rows, top_p=[1.0] * rows, seed=[0] * rows)
            )
            for mode in ("full", "filtered"):
                key = (rows, mode)
                if key in self.traces:
                    continue
                sampler.sample(plan.logits, plan.pos, plan.ids, mode=mode)
                pending.append((key, sampler, plan))
        ttnn.synchronize_device(self.mesh)
        if trace:
            for key, sampler, plan in pending:
                handle = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                try:
                    sampler.sample(plan.logits, plan.pos, plan.ids, mode=key[1])
                finally:
                    ttnn.end_trace_capture(self.mesh, handle, cq_id=0)
                self.traces[key] = handle

    def _remap(self, slot_remap):
        # Model history lives entirely in pages. The only slot-owned host
        # state is the parameter and unseeded-request key for each row.
        if slot_remap is None:
            return
        mapping = torch.as_tensor(slot_remap).flatten().tolist()
        for state in (self.sampling, self.seeds):
            old = state.copy()
            for dst, src in enumerate(mapping):
                if src in old:
                    state[dst] = old[src]
                else:
                    state.pop(dst, None)

    def _controls(self, params, reload, reset):
        fields = {
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "repetition_penalty": 1.0,
            "enable_log_probs": False,
            "seed": None,
        }
        selected = {name: [] for name in fields}
        for slot in self.active.tolist():
            if reload:
                self.sampling[slot] = {field: _field(params, field, slot, default) for field, default in fields.items()}
            if slot not in self.sampling:
                raise ValueError("Device decode before initial sampling reload")
            values = self.sampling[slot]
            # input_batch.py encodes top_k=1 with a zero nucleus sentinel.
            # Our sampler has an explicit k=1 argmax path. Pass the full
            # nucleus for that path so public probability validation stays strict.
            if values["top_k"] == 1 and values["top_p"] == 0.0:
                values["top_p"] = 1.0
            if reset:
                self.seeds[slot] = secrets.randbits(64)
            for field, value in values.items():
                if field == "seed" and value is None:
                    if slot not in self.seeds:
                        raise ValueError("Unseeded sampling requires initial reset_sampling_state")
                    value = self.seeds[slot]
                selected[field].append(value)
        return SimpleNamespace(**selected)

    def _pages(self, plan, page_table):
        table = page_table[self.active].int()
        self.generator._check_pages(table, self.initial_positions + self.advanced)
        padded = torch.zeros(plan.table_shape, dtype=torch.int32)
        width = min(padded.shape[1], table.shape[1])
        padded[: len(table), :width] = table[:, :width]
        plan._copy(padded, plan.pages)

    def decode(
        self,
        *,
        tokens,
        start_pos,
        page_table,
        sampling_params=None,
        enable_trace=False,
        read_from_device=True,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
        slot_remap=None,
    ):
        device = sampling_params is not None
        if (reload_inputs and reload_page_table) or (reset_sampling_state and not reload_inputs):
            raise ValueError("Inconsistent decode reload commands")
        if not reload_inputs and (not device or not self.device_chain or slot_remap is not None):
            raise ValueError("A resident decode requires an unchanged device-sampled layout")
        if not device and (reload_sampling_params or reset_sampling_state):
            raise ValueError("Host sampling cannot reload device parameters")
        self._remap(slot_remap)
        if reload_inputs:
            ids = tokens.flatten().int()
            pos = start_pos.flatten().int()
            if len(ids) != len(pos) or not len(pos) or int(pos.min()) < -1 or int(pos.max()) >= self.generator.context:
                raise ValueError((tokens.shape, start_pos.shape))
            self.generator._check_pages(page_table, pos)
            self.active = torch.where(pos >= 0)[0]
            self.width = len(ids)
            self.initial_positions = pos[self.active]
            self.advanced = 0
            self.bucket = select_bucket(self.generator.decode_plans, len(self.active))
        if not len(self.active):
            self.device_chain = False
            return (
                torch.zeros(self.width, 1, dtype=torch.int64)
                if device
                else torch.zeros(self.width, 1, MAX_DEVICE_TOP_K)
            )
        bucket = self.bucket
        plan = self.generator.decode_plans[bucket]
        sampler = self.samplers[bucket]
        if enable_trace and plan.trace is None:
            raise RuntimeError("Warm up generator traces before replay")
        if reload_inputs:
            plan.update(ids[self.active], self.initial_positions, page_table[self.active].int())
        elif reload_page_table:
            self._pages(plan, page_table)
        if device:
            if reload_sampling_params or reset_sampling_state or slot_remap is not None:
                sampler.configure(self._controls(sampling_params, reload_sampling_params, reset_sampling_state))
            elif not self.device_chain:
                raise ValueError("A transition to device sampling requires authoritative sampling parameters")
            mode = sampler.mode
            if enable_trace and (bucket, mode) not in self.traces:
                raise RuntimeError("Warm up sampler traces before replay")
        else:
            mode = "host"
        self.generator.buckets[bucket] = self.generator.buckets.get(bucket, 0) + 1
        if enable_trace:
            plan.execute()
        else:
            plan.eager()
        if device:
            # Token feedback and a single position advance are part of this
            # forward. Readback never touches the persistent device state.
            if enable_trace:
                ttnn.execute_trace(self.mesh, self.traces[bucket, mode], cq_id=0, blocking=False)
            else:
                sampler.sample(plan.logits, plan.pos, plan.ids, mode=mode)
            self.advanced += 1
        self.device_chain = device
        self.steps[mode] += 1
        out = Output(plan.ids if device else plan.logits, self.active, self.width, device)
        if not read_from_device:
            return out
        return self.process_decode_output_host(self.read_decode_output(out), is_tokens=device)

    def read_decode_output(self, output, async_read=False):
        if isinstance(output, torch.Tensor):
            return (output, []) if async_read else output
        host = replace(output, tensor=ttnn.from_device(output.tensor, blocking=not async_read))
        return (host, [ttnn.record_event(self.mesh, 0)]) if async_read else host

    def process_decode_output_host(self, output, *, is_tokens):
        if isinstance(output, torch.Tensor):
            return output
        if output.tokens != is_tokens:
            raise ValueError("Readback mode does not match the submitted forward")
        n = len(output.active)
        if is_tokens:
            replicas = ttnn.to_torch(output.tensor, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
            packed = replicas[0, :n].reshape(-1, 1).long()
        else:
            packed = self.generator.model.tail.to_host(output.tensor)[:n, None, :]
        if output.width == n:
            return packed
        result = packed.new_zeros((output.width, *packed.shape[1:]))
        result[output.active] = packed
        return result

    def close(self):
        ttnn.synchronize_device(self.mesh)
        for handle in self.traces.values():
            ttnn.release_trace(self.mesh, handle)
        self.traces.clear()
        self.device_chain = False
        logger.info("Inkling decode sampling counts %s", self.steps)
