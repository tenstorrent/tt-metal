# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tencent/Hy4-preview as a vLLM model class for the Tenstorrent vLLM plugin (``vllm_tt_plugin``), the way
MiMo-V2.6-Flash is served (``models/experimental/mimo_v2_6_flash/tt/generator_vllm.py``), over the decode model's
EXTENDED interface (PLAN.md 13). Not registered in the plugin's built-in table: select it with

    TT_MODEL_CLASS_OVERRIDES="HYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm:HYV4ForCausalLM"

What the class needs from the model object (``rows``, ``max_positions`` and):

    Model(mesh_device, max_positions=..., **kwargs)       built on the mesh the PLUGIN opened (HY4_VLLM_MODEL names
                                                          the factory, HY4_VLLM_MODEL_ARGS its keyword arguments)
    reset_row(row, keep=0)                                keep = 0: empty row; keep = k: the row keeps its first k
                                                          positions (``supports_rewind``; only a resumed prefill
                                                          that starts inside what the row holds needs it)
    step(tokens, positions, want_logits=False)            ids, or (ids, logits [rows, vocab] float on the host) for
                                                          the plugin's host sampler (``supports_logits``)
    release_trace()                                       optional; called before the plugin closes the mesh

How the plugin's calls map onto it (docs/MODEL_*.md of the plugin; PLAN.md 13 has the citations):

    prefill_forward   a LOOP of ``step`` calls: pass k feeds token k of every submitted row that still has one, the
                      model's other rows idle. A row whose chunk starts at 0 is reset first. The plugin never mixes
                      prefill and decode in one step, so a prompt of N tokens holds every generating row for N
                      passes: accepted for now. Returns host logits [B, 1, V] of each row's last token (ids when the
                      plugin asks for a device-sampled prefill).
    decode_forward    ONE ``step``: tokens [B, 1] at start_pos [B], -1 = idle row. With ``sampling_params`` the
                      plugin has chosen device sampling: ids int32 [B]. Without: host logits [B, 1, V].
    slots             a plugin slot is a model row through a table of this class (``slot_remap`` permutes the table:
                      nothing moves on the device); ``empty_slots`` names a prefill row's slot.
    KV                the model owns its storage per row: ``allocate_kv_cache`` returns a placeholder, page tables
                      are ignored, prefix caching and chunked prefill are not declared.

Sampling. The model's own choice is argmax. The class declares device sampling with ``max_device_top_k = 1``: the
plugin then keeps a batch on the device only when every row is greedy (temperature 0, or top_k 1) and asks for
logits, which its host sampler samples, as soon as one row wants anything else (temperature, top_p, penalties,
logprobs, structured output, logit bias ...). A temperature is therefore honoured, not ignored, at the price of one
logits read per pass. A model without ``supports_logits`` serves greedy requests only and fails loudly on the others.

Nothing here imports ttnn or vllm; the plugin's objects are used through the attributes its documentation names.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import threading
from typing import Optional, Sequence

import torch

DEFAULT_MODEL = "models.experimental.hy4_preview.fused.model.decode_model:DecodeModel"
MODEL_ENV, MODEL_ARGS_ENV = "HY4_VLLM_MODEL", "HY4_VLLM_MODEL_ARGS"
# keywords of the plugin's calls that carry nothing this model reads (KV addressing is the model's own; a penalty
# history is only sent for device penalties, which are not declared)
_IGNORED = {"page_tables_per_layer", "prompt_tokens", "output_tokens", "finishing_slots", "rope_deltas_all_users"}


log = logging.getLogger("vllm.tt.hy4")  # under vLLM's logger: its handlers print it

# What the device model's mesh is opened with (fused/model/decode_model.py mesh_requirements(); checked against it
# when that model is the one built): the plugin's worker opens the mesh, with its hardware defaults overlaid by the
# class's ``fabric_config`` and the launch's --additional-config (trace_region_size, l1_small_size).
FABRIC_PAYLOAD_BYTES = 12352
MESH_SHAPE = (8, 4)


def _fabric_config():
    """``ttnn.set_fabric_config`` keyword arguments for ``model_capabilities["fabric_config"]``: the 2D torus with
    relaxed init and the packet payload the model's senders are sized by. None where there is no real ttnn (the
    plugin's host stub, an environment without ttnn): nothing can open a mesh there."""
    try:
        import ttnn
    except ImportError:
        return None
    if not hasattr(ttnn, "FabricRouterConfig"):
        return None
    router = ttnn.FabricRouterConfig()
    router.max_packet_payload_size_bytes = FABRIC_PAYLOAD_BYTES
    return {
        "config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
        "router_config": router,
    }


def _where() -> str:
    t = threading.current_thread()
    return f"pid {os.getpid()} thread {t.name}{' (the main thread)' if t is threading.main_thread() else ' (NOT the main thread)'}"


def _ints(values, n=None) -> list:
    out = [int(v) for v in (values.tolist() if hasattr(values, "tolist") else values)]
    assert n is None or len(out) == n, (len(out), n)
    return out


class HYV4ForCausalLM:
    # Read by the plugin before the model is built (TTPlatform.check_and_update_config) and at run time.
    model_capabilities = {
        "supports_chunked_prefill": False,  # whole prompts; a chunk that continues a row is still accepted
        "supports_prefix_caching": False,  # the plugin's prefix cache shares KV blocks between slots: rows cannot
        "folds_dp_into_lanes": True,  # one engine, stable slots (the lane path), as MiMo
        "supports_sample_on_device": True,  # the model's argmax
        "max_device_top_k": 1,  # ... and nothing but argmax: any sampled row sends the batch to the host sampler
        "supports_device_top_p_without_top_k": False,
        "supports_device_penalties": False,
        "supports_device_logprobs": False,
        "supports_device_grammar": False,
        "supports_async_decode": False,  # every decode carries the host's tokens and positions
        "output_tokens_per_step": 1,
        "fabric_config": _fabric_config(),  # read by the plugin's worker before it opens the mesh
    }
    # docs/DECODE_RELOAD_CONTRACT.md: the four reload commands, not the old ``reset_batch``.
    decode_input_update_contract = 1

    def __init__(self, model, max_batch_size: int, max_seq_len: int, **vllm_kwargs):
        """(``**vllm_kwargs``: vLLM's model inspection asks whether ``__init__`` takes ``vllm_config``; nothing is
        ever passed.)"""
        self.model = model
        self.rows, self.max_positions = int(model.rows), int(model.max_positions)
        assert (
            1 <= max_batch_size <= self.rows
        ), f"--max-num-seqs {max_batch_size}: the model has {self.rows} rows a pass"
        assert (
            max_seq_len <= self.max_positions
        ), f"--max-model-len {max_seq_len}: a row holds {self.max_positions} positions"
        self.max_batch_size, self.max_seq_len = int(max_batch_size), int(max_seq_len)
        self.supports_logits = bool(getattr(model, "supports_logits", False))
        self.supports_rewind = bool(getattr(model, "supports_rewind", False))
        self.model_capabilities = dict(type(self).model_capabilities)
        self._row = list(range(self.rows))  # plugin slot -> model row
        self._pos = [None] * self.rows  # per model row: its next position; None before its first prefill
        self.vocab = None  # known from the first logits
        self.passes = {"prefill": 0, "decode": 0, "warmup": 0}
        # which thread of which process the plugin calls the model in (a device must be closed, and the process
        # left, by the thread that opened it: PLAN.md 18)
        self.called_in = {"init": _where()}
        log.info(
            "HYV4ForCausalLM built in %s: %d rows, %d positions a row",
            self.called_in["init"],
            self.rows,
            self.max_positions,
        )

    # ---- vLLM's protocol check ----------------------------------------------------------------------------------
    # The override registers this class under the checkpoint's own architecture name too, so vLLM's
    # ``is_text_generation_model`` (what makes ``--runner generate`` valid) inspects THIS class and not upstream's
    # torch model: it looks for ``embed_input_ids``, ``forward(input_ids, positions)`` and ``compute_logits``
    # (vllm/model_executor/models/interfaces_base.py; tt-metal's Gemma4 class carries the same shims). The plugin
    # never calls them.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("HYV4ForCausalLM runs through prefill_forward / decode_forward")

    def forward(self, input_ids, positions, **kwargs):
        raise NotImplementedError("HYV4ForCausalLM runs through prefill_forward / decode_forward")

    def compute_logits(self, hidden_states, **kwargs):
        raise NotImplementedError("HYV4ForCausalLM runs through prefill_forward / decode_forward")

    # ---- construction ------------------------------------------------------------------------------------------
    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
    ):
        """The plugin's factory (loader.py). ``mesh_device`` is open and stays the plugin's to close."""
        assert tt_data_parallel == 1, f"one model on the whole mesh; tt_data_parallel={tt_data_parallel}"
        module, _, name = os.environ.get(MODEL_ENV, DEFAULT_MODEL).partition(":")
        factory = importlib.import_module(module)
        for part in name.split("."):  # "module:Class" or "module:Class.constructor"
            factory = getattr(factory, part)
        args = json.loads(os.environ.get(MODEL_ARGS_ENV, "{}"))
        args.setdefault("max_positions", int(max_seq_len))
        if module.endswith(".decode_model"):  # the device model: the mesh must be what it was built for
            requirements = importlib.import_module(module).mesh_requirements()
            assert requirements["fabric_max_packet_payload_size_bytes"] == FABRIC_PAYLOAD_BYTES, requirements
            assert tuple(requirements["mesh_shape"]) == MESH_SHAPE, requirements
            shape = tuple(mesh_device.shape)
            assert shape == MESH_SHAPE, f"the mesh is {shape}; the model needs {MESH_SHAPE} (MESH_DEVICE='(8,4)')"
        return cls(factory(mesh_device, **args), int(max_batch_size), int(max_seq_len))

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name=None, num_devices=None, tt_data_parallel=1, max_model_len=0, max_num_seqs=1
    ):
        """The KV budget the plugin admits requests against: every row can hold a whole context of its own."""
        return int(max_model_len) * int(max_num_seqs)

    def allocate_kv_cache(self, shape, dtype, num_layers):
        """The plugin's logical KV blocks address nothing here: the model keeps each row's cache itself."""
        return [None] * int(num_layers)

    # ---- warmup and shutdown -----------------------------------------------------------------------------------
    def warmup_model_prefill(self, kv_cache=None, enable_trace=False, can_sample_on_device=False, **kwargs):
        """Prefill is decode passes: nothing of its own to prepare."""

    def warmup_model_decode(self, kv_cache=None, enable_trace=False, max_batch_size=None, num_blocks=None,can_sample_on_device=False, **kwargs):  # fmt: skip
        """Two passes of every row on token 0 (a device model compiles in its first step and captures its trace in
        its second), one of them with logits when the model has them; the rows are left as before their first
        prefill."""
        if enable_trace and self.passes["warmup"]:
            return  # the eager call has already been through both steps
        for row in range(self.rows):
            self.model.reset_row(row)
        for position in (0, 1):
            want = self.supports_logits and position == 1
            out = (
                self.model.step([0] * self.rows, [position] * self.rows, want_logits=True)
                if want
                else self.model.step([0] * self.rows, [position] * self.rows)
            )
            if want:
                self.vocab = int(out[1].shape[-1])
            self.passes["warmup"] += 1
        for row in range(self.rows):
            self.model.reset_row(row)
        self._pos = [None] * self.rows

    def release_persistent_capture(self):
        """TTModelRunner.shutdown, once, while the mesh is still open: the model gives back what it holds on the
        mesh. ``close()`` when it has one (the device model's releases its trace and its host-write registry and
        leaves a mesh it did not open to the plugin), else ``release_trace()``."""
        self.called_in["release"] = _where()
        log.info("HYV4ForCausalLM released in %s after %s passes", self.called_in["release"], self.passes)
        for name in ("close", "release_trace"):
            release = getattr(self.model, name, None)
            if callable(release):
                release()
                return

    # ---- request state (front-packed execution; the lane path calls none of these) -------------------------------
    def release_request(self, slot):
        """Nothing to free: a row is reset by the next prefill that starts at 0 in its slot."""

    def note_state_slots_moved(self, moves):
        """The move itself was applied by the decode that carried ``slot_remap``."""

    def _remap(self, slot_remap) -> None:
        if slot_remap is None:
            return
        remap = _ints(slot_remap)
        if remap == list(range(len(remap))):
            return
        assert (
            sorted(remap) == list(range(len(remap))) and len(remap) <= self.rows
        ), f"slot_remap {remap} is not a permutation"
        old = list(self._row)
        for slot, source in enumerate(remap):  # destination slot reads the state the old slot ``source`` had
            self._row[slot] = old[source]

    # ---- one pass ----------------------------------------------------------------------------------------------
    def _step(self, feed: dict, want_logits: bool, kind: str):
        """feed: {model row: token}. Returns ({row: id}, logits [rows, V] or None); positions advance."""
        if kind not in self.called_in:
            self.called_in[kind] = _where()
            log.info("HYV4ForCausalLM: first %s pass in %s", kind, self.called_in[kind])
        tokens, positions = [None] * self.rows, [None] * self.rows
        for row, token in feed.items():
            assert self._pos[row] < self.max_positions, f"row {row} is full ({self.max_positions} positions)"
            tokens[row], positions[row] = int(token), self._pos[row]
        if want_logits:
            if "logits" not in self.called_in:
                self.called_in["logits"] = kind
                log.info("HYV4ForCausalLM: first pass with logits for the host sampler (a %s pass)", kind)
            if not self.supports_logits:
                raise NotImplementedError(
                    "the plugin asked for logits (host sampling: a request with a temperature, top_p, penalties, "
                    "logprobs or structured output, or a host-sampled prefill) and this model returns ids only"
                )
            ids, logits = self.model.step(tokens, positions, want_logits=True)
            self.vocab = int(logits.shape[-1])
        else:
            ids, logits = self.model.step(tokens, positions), None
        for row in feed:
            self._pos[row] += 1
        self.passes[kind] += 1
        return {row: int(ids[row]) for row in feed}, logits

    # ---- prefill -----------------------------------------------------------------------------------------------
    def prefill_forward(self, tokens, start_pos, prompt_lens, page_table=None, kv_cache=None, enable_trace=False,empty_slots=None, sampling_params=None, **kwargs):  # fmt: skip
        """Row i runs ``tokens[i, start_pos[i]:prompt_lens[i]]`` at those positions in slot ``empty_slots[i]``.
        Returns float32 logits [B, 1, V] of each row's last token, or int32 ids [B] when ``sampling_params`` is
        given (a device-sampled prefill)."""
        unknown = set(kwargs) - _IGNORED
        if unknown:
            raise TypeError(f"prefill_forward: unsupported arguments {sorted(unknown)}")
        B = int(tokens.shape[0])
        starts, ends = _ints(start_pos, B), _ints(prompt_lens, B)
        slots = list(range(B)) if empty_slots is None else _ints(empty_slots, B)
        assert len(set(slots)) == B and all(0 <= s < self.rows for s in slots), f"empty_slots {slots}"
        rows = [self._row[s] for s in slots]
        for i, row in enumerate(rows):
            start, end = starts[i], ends[i]
            assert (
                0 <= start < end <= self.max_positions
            ), f"row {i}: chunk [{start}, {end}) of {self.max_positions} positions"
            held = self._pos[row]
            if start == 0:
                self.model.reset_row(row)
            elif held is None or start > held:
                raise ValueError(
                    f"slot {slots[i]}: a prefill from position {start} into a row that holds {held or 0} positions "
                    "(a prefix-cache hit? this model keeps no KV that another slot could share)"
                )
            elif start < held:
                if not self.supports_rewind:
                    raise NotImplementedError(
                        f"slot {slots[i]}: back to position {start} of {held} needs reset_row(row, keep=)"
                    )
                self.model.reset_row(row, keep=start)
            self._pos[row] = start
        want_logits = sampling_params is None
        last_ids, last_logits = [None] * B, [None] * B
        for k in range(max(e - s for s, e in zip(starts, ends))):
            feed = {rows[i]: int(tokens[i, starts[i] + k]) for i in range(B) if starts[i] + k < ends[i]}
            ending = [i for i in range(B) if starts[i] + k == ends[i] - 1]
            ids, logits = self._step(feed, want_logits and bool(ending), "prefill")
            for i in ending:
                last_ids[i] = ids[rows[i]]
                if logits is not None:
                    last_logits[i] = logits[rows[i]].to(torch.float32).clone()
        if want_logits:
            return torch.stack(last_logits).unsqueeze(1)
        return torch.tensor(last_ids, dtype=torch.int32)

    # ---- decode ------------------------------------------------------------------------------------------------
    def decode_forward(self, tokens, start_pos, page_table=None, kv_cache=None, enable_trace=False, read_from_device=True, slot_remap=None, sampling_params=None, reload_inputs=True, reload_page_table=False, reload_sampling_params=False, reset_sampling_state=False,**kwargs):  # fmt: skip
        """One pass: slot i runs ``tokens[i, 0]`` at ``start_pos[i]`` (-1: idle). Returns int32 ids [B] when the
        plugin samples on the device (``sampling_params`` given), else float32 logits [B, 1, V]; idle rows are 0."""
        if "reset_batch" in kwargs:
            raise TypeError(
                "decode_forward: reset_batch belongs to the reload contract's version 0; this class declares 1"
            )
        unknown = set(kwargs) - _IGNORED
        if unknown:  # spec_mode, defer_device_sampling, ...: nothing declared, nothing accepted
            raise TypeError(f"decode_forward: unsupported arguments {sorted(unknown)}")
        if not reload_inputs:
            raise ValueError(
                "decode_forward(reload_inputs=False): the model has no resident inputs; every pass takes the host's "
                "tokens and positions (supports_async_decode is not declared)"
            )
        self._remap(slot_remap)
        B = int(tokens.shape[0])
        assert B <= self.rows, f"{B} decode rows for {self.rows} model rows"
        positions = _ints(start_pos, B)
        feed, live = {}, []
        for slot, position in enumerate(positions):
            if position < 0:
                continue
            row = self._row[slot]
            if self._pos[row] != position:
                raise ValueError(
                    f"slot {slot}: the plugin decodes position {position}, the row holds {self._pos[row]} positions"
                )
            feed[row] = int(tokens[slot, 0])
            live.append((slot, row))
        assert feed, "a decode without a live row"
        on_device = sampling_params is not None
        ids, logits = self._step(feed, not on_device, "decode")
        if on_device:
            out = torch.zeros(B, dtype=torch.int32)
            for slot, row in live:
                out[slot] = ids[row]
            return out
        out = torch.zeros(B, 1, self.vocab, dtype=torch.float32)
        for slot, row in live:
            out[slot, 0] = logits[row]
        return out
