# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen38FlashNextForCausalLM (the vLLM wrapper) on the host, with a recording stand-in model."""

import dataclasses
import math
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tt import qwen38_vllm
from models.demos.qwen38_flash_next.tt.gdn import GDN_STATE_BF16_ENV, gdn_state_dtype
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.prefix_cache import STRIDE, PrefixSnapshotIndex, plan_resume
from models.demos.qwen38_flash_next.tt.qwen38_vllm import (
    MESH_SHAPE,
    Qwen38FlashNextForCausalLM,
    check_serving_config,
    model_seq_len,
    served_max_position,
)
from models.demos.qwen38_flash_next.tt.run_config import GDN_DECODE_FUSED_ENV, PrefillPathCosts
from models.demos.qwen38_flash_next.tt.slots import SlotTable

ROWS, COLS = MESH_SHAPE
VOCAB = 64
ONE_M = 1 << 20
SPLIT_LIMIT = 10_000  # RecordingModel.split_fits: longer prompts do not fit the split's padded steps
LONG = 2049  # just above the default split_min_tokens (PREFILL_CHUNK_TOKENS)


class RecordingModel:
    """Records prefill_slots / decode_slots and keeps the slot table like Qwen38FlashNextModel; the logits of chip
    slot s peak at s."""

    def __init__(self, prefill_chunk=3 * PREFILL_CHUNK, max_seq_len=4096, prefix_snapshots=0):
        self.rows, self.cols = ROWS, COLS
        self.prefill_chunk = prefill_chunk
        self.split_chunk = 2 * PREFILL_CHUNK  # a row-split step covers ROWS * split_chunk tokens
        self.args = SimpleNamespace(max_seq_len=max_seq_len)
        self.mesh = None  # what check_trace_region is given (patched: no device)
        self.vocab = VOCAB
        self.slots = SlotTable(ROWS, COLS)
        self.prefix_cache = PrefixSnapshotIndex(ROWS, COLS, prefix_snapshots) if prefix_snapshots else None
        self.prefills, self.decodes, self.splits = [], [], []
        self.starts, self.saves = [], []  # per prefill_slots call: its start and save_at
        self.warm_ups = 0
        self.snapshots = []  # snapshot_slot calls: (slot, position)
        self.split_unsupported = None  # Qwen38FlashNextModel.row_split_unsupported
        self.preload_waits = 0  # wait_for_ngram_preload calls
        # Host sampling here (tests/test_device_sampling.py drives the wrapper with device sampling).
        self.device_sampling, self.device_sampler = False, None

    def wait_for_ngram_preload(self, timeout_s=None):
        self.preload_waits += 1
        return "off"

    def row_split_unsupported(self):
        return self.split_unsupported

    # No start-up row-split traces here (Qwen38FlashNextModel.capture_split_traces).
    split_trace = None

    def captures_split_at_startup(self):
        return False

    def capture_split_traces(self):
        return None

    def capture_decode_traces(self, decode_trace):  # Qwen38FlashNextModel.capture_decode_traces: no split to release
        return decode_trace.warm_up()

    def log_serving_dram(self):  # Qwen38FlashNextModel: after every start-up trace
        self.dram_logs = getattr(self, "dram_logs", 0) + 1
        if hasattr(self, "events"):
            self.events.append("serving_dram")

    def warm_up_prefill(self):
        assert not self.slots.live.any()
        self.warm_ups += 1

    def plan_prefix_resume(self, slot, tokens, cached):
        """Qwen38FlashNextModel.plan_prefix_resume: the same planning (prefix_cache.plan_resume) on this stand-in's
        slot table and snapshot index."""
        return plan_resume(self.prefix_cache, self.slots.chip(slot), tokens, cached)

    def prefill_slots(self, prompts, start=0, save_at=None):
        """The host side of Qwen38FlashNextModel.prefill_slots' prefix caching (the snapshot index), no device."""
        self.prefills.append({s: p.clone() for s, p in prompts.items()})
        self.starts.append(start)
        self.saves.append({s: dict(q) for s, q in (save_at or {}).items()})
        self.slots.start(prompts)
        index = self.prefix_cache
        for s, p in prompts.items():
            chip = self.slots.chip(s)
            self.slots.position[chip] = p.numel()
            if index is not None:
                index.begin(chip, p)
                if start:
                    index.use(chip, start)
                for q, kinds in (save_at or {}).get(s, {}).items():
                    index.allocate(chip, q, kinds)
                index.commit(chip, p)
        return {s: torch.nn.functional.one_hot(torch.tensor(s), VOCAB).float() for s in prompts}

    def prefill_slot_split(self, slot, tokens):
        others = [s for s in range(self.slots.n_slots) if s != slot and bool(self.slots.live[self.slots.chip(s)])]
        if others:  # as Qwen38FlashNextModel.prefill_slot_split
            raise ValueError(f"slots {others} hold live users")
        self.splits.append((slot, tokens.clone()))
        if self.prefix_cache is not None:  # as Qwen38FlashNextModel.prefill_slot_split: every chip's KV is overwritten
            self.prefix_cache.overwritten()
            self.prefix_cache.commit(self.slots.chip(slot), tokens)
        self.slots.start([slot])
        self.slots.position[self.slots.chip(slot)] = tokens.numel()
        return torch.nn.functional.one_hot(torch.tensor(slot), VOCAB).float()

    def split_fits(self, n):
        return n <= SPLIT_LIMIT

    def snapshot_slot(self, slot, kinds=("end",)):
        """Qwen38FlashNextModel.snapshot_slot's bookkeeping: a snapshot at the slot's position."""
        chip = self.slots.chip(slot)
        q = int(self.slots.position[chip])
        assert q % self.prefill_chunk == 0 and self.prefix_cache.tokens[chip].numel() >= q
        self.snapshots.append((slot, q))
        self.prefix_cache.allocate(chip, q, set(kinds))
        return q

    def decode_slots(self, tokens, active):
        self.decodes.append((tokens.clone(), active.clone()))
        self.slots.position[active] += 1
        return torch.nn.functional.one_hot(torch.arange(ROWS * COLS), VOCAB).float().reshape(ROWS, COLS, VOCAB)

    def decode_slots_outputs(self, tokens, active):
        return _StepOutputs(self.decode_slots(tokens, active))


class _StepOutputs:
    """DecodeStepOutputs of the recording model: greedy ids and full logits (no sampled request uses candidates)."""

    def __init__(self, logits):
        self.full, self.closed = logits, False

    def greedy(self):
        return self.full.argmax(-1)

    def logits(self):
        return self.full

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def logged_configs(monkeypatch):
    """The active-configuration lines the wrapper logs (run_config.log_active_config reads a real model's layers, which
    the recording model does not have): (traced, sample_on_device) per call."""
    calls = []
    monkeypatch.setattr(
        qwen38_vllm,
        "log_active_config",
        lambda model, traced, sample_on_device=False, extra=None: calls.append((traced, sample_on_device)),
    )
    return calls


@pytest.fixture(autouse=True)
def trace_region_checks(monkeypatch):
    """The meshes whose trace region the wrapper checks (slot_trace.check_trace_region reads a real mesh)."""
    checked = []
    monkeypatch.setattr(qwen38_vllm, "check_trace_region", checked.append)
    return checked


@pytest.fixture
def wrapper():
    return Qwen38FlashNextForCausalLM(RecordingModel(), per_lane=COLS)


class RecordingTrace:
    """Stands in for SlotDecodeTrace: records warm_up and the replayed steps; the logits of chip slot s peak at
    VOCAB - 1 - s, so they differ from the untraced RecordingModel's."""

    instances = []

    def __init__(self, model):
        self.model = model
        self.warm_ups, self.decodes = 0, []
        RecordingTrace.instances.append(self)

    def warm_up(self):
        self.warm_ups += 1

    def decode(self, tokens, active):
        self.decodes.append((tokens.clone(), active.clone()))
        self.model.slots.position[active] += 1
        peak = VOCAB - 1 - torch.arange(ROWS * COLS)
        return torch.nn.functional.one_hot(peak, VOCAB).float().reshape(ROWS, COLS, VOCAB)

    def decode_outputs(self, tokens, active):
        return _StepOutputs(self.decode(tokens, active))


@pytest.fixture
def traced(monkeypatch):
    RecordingTrace.instances = []
    monkeypatch.setattr(qwen38_vllm, "SlotDecodeTrace", RecordingTrace)
    return Qwen38FlashNextForCausalLM(RecordingModel(), per_lane=COLS)


def _prefill(wrapper, prompts, slots, occupied_slots=None):
    """prompts: lists of token ids; vLLM right-pads the batch to its longest prompt."""
    tokens = torch.zeros(len(prompts), max(map(len, prompts)), dtype=torch.int32)
    for i, p in enumerate(prompts):
        tokens[i, : len(p)] = torch.tensor(p)
    return wrapper.prefill_forward(
        tokens,
        page_table=None,
        kv_cache=[],
        prompt_lens=[len(p) for p in prompts],
        start_pos=torch.zeros(len(prompts), dtype=torch.int32),
        empty_slots=slots,
        occupied_slots=occupied_slots,
    )


def test_prefill_puts_each_request_in_its_slot_without_padding(wrapper):
    logits = _prefill(wrapper, [[3, 4, 5], list(range(1, 201))], slots=[6, 29])
    [prompts] = wrapper.model.prefills
    # vLLM slot lane * 4 + i is chip (lane, i): 6 -> (1, 2) = chip slot 6, 29 -> (7, 1) = chip slot 29.
    assert sorted(prompts) == [6, 29]
    assert prompts[6].tolist() == [3, 4, 5] and prompts[29].tolist() == list(range(1, 201))
    # [k, 1, vocab] in call order.
    assert logits.shape == (2, 1, VOCAB) and logits[:, 0].argmax(-1).tolist() == [6, 29]


def test_slots_map_lanes_to_mesh_rows_with_fewer_slots_per_lane():
    """--max_num_seqs 2: vLLM slot lane * 2 + i is chip (lane, i)."""
    w = Qwen38FlashNextForCausalLM(RecordingModel(), per_lane=2)
    assert [w._chip_slot(s) for s in (0, 1, 2, 3, 15)] == [0, 1, 4, 5, 29]


def test_decode_steps_every_active_slot_at_its_position(wrapper):
    _prefill(wrapper, [[1] * 5, [2] * 9], slots=[0, 13])
    tokens = torch.zeros(32, 1, dtype=torch.int32)
    start = torch.full((32,), -1)
    tokens[0], tokens[13] = 7, 8
    start[0], start[13] = 5, 9

    logits = wrapper.decode_forward(tokens, start_pos=start)

    grid_tokens, active = wrapper.model.decodes[0]
    assert active.nonzero().tolist() == [[0, 0], [3, 1]]
    assert grid_tokens[0, 0] == 7 and grid_tokens[3, 1] == 8
    assert logits.shape == (32, 1, VOCAB) and logits[13, 0].argmax() == 13
    assert wrapper.model.slots.position[3, 1] == 10


def _decode_slots_0_and_13(wrapper, step, enable_trace):
    """Slots 0 and 13 (chips (0, 0) and (3, 1)) after prompts of 5 and 9 tokens, at decode step `step`."""
    tokens = torch.zeros(32, 1, dtype=torch.int32)
    start = torch.full((32,), -1)
    tokens[0], tokens[13] = 7, 8
    start[0], start[13] = 5 + step, 9 + step
    return wrapper.decode_forward(tokens, start_pos=start, enable_trace=enable_trace)


def test_untraced_decode_runs_op_by_op(traced):
    """enable_trace=False (vllm-tt-plugin's trace_mode "none") keeps the eager path and captures nothing."""
    _prefill(traced, [[1] * 5, [2] * 9], slots=[0, 13])
    traced.warmup_model_decode(enable_trace=False)

    logits = _decode_slots_0_and_13(traced, 0, enable_trace=False)

    assert not RecordingTrace.instances and len(traced.model.decodes) == 1
    assert logits[13, 0].argmax() == 13


def test_traced_warmup_captures_the_decode_trace(traced):
    traced.warmup_model_decode(enable_trace=True)
    traced.warmup_model_decode(enable_trace=True)
    [trace] = RecordingTrace.instances
    assert (
        trace.model is traced.model and trace.warm_ups == 2
    )  # one trace object; SlotDecodeTrace.warm_up skips a captured width
    assert traced.model.dram_logs == 2, "after every traced decode warm-up's captures"
    assert not traced.model.decodes


def test_the_first_decode_warmup_waits_for_the_ngram_preload(traced):
    """Startup ends with the n-gram table in the page cache: the first decode warmup (vllm-tt-plugin runs the untraced
    one first) waits for the preload, once; a decode warmup before any other does too when it is the traced one."""
    traced.warmup_model_decode(enable_trace=False)
    assert traced.model.preload_waits == 1
    traced.warmup_model_decode(enable_trace=True)
    traced.warmup_model_decode(enable_trace=True)
    assert traced.model.preload_waits == 1


def test_active_configuration_is_logged_at_warmup_and_on_a_mode_change(traced, logged_configs):
    """The traced warmup logs the line at start-up (the untraced warmup the plugin runs first does not), and a later
    change of decode mode logs it again; sample-on-device is supported, and off unless the plugin's warmup turns it
    on (can_sample_on_device)."""
    traced.warmup_model_decode(enable_trace=False)
    assert logged_configs == []
    traced.warmup_model_decode(enable_trace=True)
    _prefill(traced, [[1] * 5, [2] * 9], slots=[0, 13])
    _decode_slots_0_and_13(traced, 0, enable_trace=True)
    _decode_slots_0_and_13(traced, 1, enable_trace=False)

    assert logged_configs == [(True, "off"), (True, "off"), (False, "off")]


def test_the_line_shows_sampling_on_device_when_the_plugin_sets_it_up(traced, logged_configs):
    traced.warmup_model_decode(enable_trace=True, can_sample_on_device=True)
    assert logged_configs == [(True, "on")]


def test_the_traced_warmup_checks_the_trace_region(traced, trace_region_checks):
    """The serving spec sets the trace region apart from the model: the traced warmup checks it before capturing."""
    traced.warmup_model_decode(enable_trace=False)
    assert trace_region_checks == []
    traced.warmup_model_decode(enable_trace=True)
    assert len(trace_region_checks) == 1 and not RecordingTrace.instances[0].decodes


def test_the_server_line_lists_its_row_split_and_revisions(traced, monkeypatch):
    """The server's line adds its own settings and the plugin / server revisions, before tt_metal."""
    extras = []
    monkeypatch.setattr(
        qwen38_vllm, "log_active_config", lambda model, traced, sample_on_device=False, extra=None: extras.append(extra)
    )
    monkeypatch.setattr(qwen38_vllm, "repo_commit", lambda path: "unknown" if path is None else "abc1234567")
    # serving_revisions finds the plugin's checkout by importing it: a stand-in, so the test does not depend on
    # vllm_tt_plugin being installed where the tests run.
    plugin = types.ModuleType("vllm_tt_plugin")
    plugin.__file__ = "/srv/vllm-tt-plugin/src/vllm_tt_plugin/__init__.py"
    monkeypatch.setitem(sys.modules, "vllm_tt_plugin", plugin)
    monkeypatch.setenv("APP_DIR", "/srv/tt-inference-server/vllm-tt-metal/src")
    traced.warmup_model_decode(enable_trace=True)
    assert extras == [
        {
            "row_split": "on",
            "split_min_tokens": 2048,
            "vllm_tt_plugin": "abc1234567",
            "tt_inference_server": "abc1234567",
        }
    ]


@pytest.mark.parametrize(
    "row_split, unsupported, mode",
    [(True, None, "on"), (False, None, "off"), (True, "bf16_gdn_state", "unsupported(bf16_gdn_state)")],
)
def test_the_line_shows_the_row_split_as_it_can_run(traced, monkeypatch, row_split, unsupported, mode):
    traced.row_split = row_split
    traced.model.split_unsupported = unsupported
    assert traced.row_split_mode() == mode


@pytest.mark.parametrize(
    "supported, can_sample, mode", [(False, True, "unsupported"), (True, False, "off"), (True, True, "on")]
)
def test_sample_on_device_is_what_the_server_runs(traced, logged_configs, supported, can_sample, mode):
    """Not the capability alone: on only when the class supports it and vllm-tt-plugin set it up for this server
    (can_sample_on_device of its warmup calls)."""
    traced.model_capabilities = {**traced.model_capabilities, "supports_sample_on_device": supported}
    traced.warmup_model_decode(enable_trace=True, can_sample_on_device=can_sample)
    assert traced.sample_on_device_mode() == mode
    assert logged_configs[-1] == (True, mode)


def test_traced_decode_replays_the_trace_across_requests(traced):
    """The trace of the warmup serves every step, also after a later prefill; nothing runs op by op."""
    traced.warmup_model_decode(enable_trace=True)
    _prefill(traced, [[1] * 5, [2] * 9], slots=[0, 13])

    logits = _decode_slots_0_and_13(traced, 0, enable_trace=True)
    _prefill(traced, [[3] * 4], slots=[20])
    _decode_slots_0_and_13(traced, 1, enable_trace=True)

    [trace] = RecordingTrace.instances
    assert not traced.model.decodes and len(trace.decodes) == 2
    grid_tokens, active = trace.decodes[0]
    assert active.nonzero().tolist() == [[0, 0], [3, 1]]
    assert grid_tokens[0, 0] == 7 and grid_tokens[3, 1] == 8
    assert logits.shape == (32, 1, VOCAB) and logits[13, 0].argmax() == VOCAB - 1 - 13
    assert traced.model.slots.position[3, 1] == 11


def test_traced_decode_without_warmup_creates_the_trace(traced):
    _prefill(traced, [[1] * 5, [2] * 9], slots=[0, 13])
    _decode_slots_0_and_13(traced, 0, enable_trace=True)
    [trace] = RecordingTrace.instances
    assert len(trace.decodes) == 1 and not traced.model.decodes


def test_decode_mode_is_logged_when_it_changes(traced, monkeypatch):
    """A step without enable_trace after the traced warmup is reported (warning), not silent."""
    messages = []
    monkeypatch.setattr(qwen38_vllm.logger, "info", lambda m, *a, **k: messages.append(("info", m)))
    monkeypatch.setattr(qwen38_vllm.logger, "warning", lambda m, *a, **k: messages.append(("warning", m)))
    traced.warmup_model_decode(enable_trace=True)
    _prefill(traced, [[1] * 5, [2] * 9], slots=[0, 13])
    messages.clear()

    _decode_slots_0_and_13(traced, 0, enable_trace=True)
    _decode_slots_0_and_13(traced, 1, enable_trace=True)
    assert traced.decode_mode == "traced" and [lvl for lvl, _ in messages] == ["info"]

    _decode_slots_0_and_13(traced, 2, enable_trace=False)
    assert traced.decode_mode == "op by op"
    assert messages[-1][0] == "warning" and "although a decode trace was captured" in messages[-1][1]


def test_decode_rejects_a_position_the_model_is_not_at(wrapper, expect_error):
    _prefill(wrapper, [[1] * 5], slots=[2])
    start = torch.full((32,), -1)
    start[2] = 6
    with expect_error(RuntimeError, "at position 6, the model at 5"):
        wrapper.decode_forward(torch.zeros(32, 1, dtype=torch.int32), start_pos=start)


def test_prefill_rejects_a_resumed_prompt_without_prefix_caching(wrapper, expect_error):
    with expect_error(ValueError, "QWEN38_PREFIX_CACHE=1"):
        wrapper.prefill_forward(
            torch.zeros(1, 4, dtype=torch.int32),
            page_table=None,
            kv_cache=[],
            prompt_lens=[4],
            start_pos=torch.tensor([128]),
            empty_slots=[0],
        )


def test_warmup_runs_the_model_warm_up_and_leaves_no_user(wrapper):
    """Every prefill variant (Qwen38FlashNextModel.warm_up_prefill) runs before the decode trace is captured, then one
    short prefill and one decode step; a second call does nothing."""
    wrapper.warmup_model_prefill(kv_cache=[], enable_trace=False)
    wrapper.warmup_model_prefill(kv_cache=[], enable_trace=False)
    assert wrapper.model.warm_ups == 1
    [prompts] = wrapper.model.prefills
    assert list(prompts) == [0] and prompts[0].numel() == PREFILL_CHUNK
    assert len(wrapper.model.decodes) == 1
    assert not wrapper.model.slots.live.any()


def test_failed_warmup_leaves_no_user_and_runs_again(wrapper, expect_error):
    """A warm-up that fails (here its decode step) is not marked done and leaves no user, so the next call runs it
    again from the start."""
    model = wrapper.model
    decode = model.decode_slots

    def fail(tokens, active):
        raise RuntimeError("decode failed")

    model.decode_slots = fail
    with expect_error(RuntimeError, "decode failed"):
        wrapper.warmup_model_prefill(kv_cache=[], enable_trace=False)
    assert not model.slots.live.any()
    assert not getattr(wrapper, "already_warmed_up_prefill", False)
    model.decode_slots = decode
    wrapper.warmup_model_prefill(kv_cache=[], enable_trace=False)
    assert model.warm_ups == 2 and len(model.decodes) == 1
    assert not model.slots.live.any()


def test_warmup_prompt_stays_below_max_seq_len():
    w = Qwen38FlashNextForCausalLM(RecordingModel(max_seq_len=PREFILL_CHUNK), 4)
    w.warmup_model_prefill(kv_cache=[], enable_trace=False)
    assert [p[0].numel() for p in w.model.prefills] == [PREFILL_CHUNK - 1]


def test_max_tokens_cover_the_lanes_requests():
    assert Qwen38FlashNextForCausalLM.get_max_tokens_all_users(max_model_len=1024, max_num_seqs=4) == 4096


def test_capabilities_declare_what_is_implemented():
    """Lane DP, model-owned RoPE (text only, no M-RoPE deltas), on-device sampling and speculative decoding with its own
    (MTP) drafts; prefix caching (with its row-local KV) only with QWEN38_PREFIX_CACHE=1; nothing else."""
    caps = dict(Qwen38FlashNextForCausalLM.model_capabilities)
    assert caps.pop("supports_tt_lane_dp") is True
    assert caps.pop("supports_model_owned_rope_deltas") is True
    assert caps.pop("accepts_prefill_occupied_slots") is True
    assert caps.pop("exposes_row_split_decision") is True
    assert caps.pop("supports_prefix_caching") is qwen38_vllm.PREFIX_CACHE
    assert caps.pop("has_row_local_kv_cache") is qwen38_vllm.PREFIX_CACHE
    assert caps.pop("supports_sample_on_device") is True
    assert caps.pop("supports_model_owned_spec_decode") is True
    assert caps and not any(caps.values()), caps


@pytest.mark.parametrize("enabled, env, expected", [(False, "8", 0), (True, None, 4), (True, "2", 2)])
def test_prefix_snapshots_follow_the_environment(monkeypatch, enabled, env, expected):
    monkeypatch.setattr(qwen38_vllm, "PREFIX_CACHE", enabled)
    if env is None:
        monkeypatch.delenv("QWEN38_PREFIX_CACHE_SNAPSHOTS", raising=False)
    else:
        monkeypatch.setenv("QWEN38_PREFIX_CACHE_SNAPSHOTS", env)
    assert qwen38_vllm.prefix_snapshots() == expected


def test_prefix_snapshots_reject_an_empty_pool(monkeypatch, expect_error):
    monkeypatch.setattr(qwen38_vllm, "PREFIX_CACHE", True)
    monkeypatch.setenv("QWEN38_PREFIX_CACHE_SNAPSHOTS", "0")
    with expect_error(ValueError, "at least one snapshot"):
        qwen38_vllm.prefix_snapshots()


@pytest.fixture
def cached():
    """A wrapper over a RecordingModel with prefix caching (4 snapshots per chip)."""
    return Qwen38FlashNextForCausalLM(RecordingModel(max_seq_len=1 << 17, prefix_snapshots=4), per_lane=COLS)


def _prefill_cached(wrapper, prompts, slots, start_pos):
    tokens = torch.zeros(len(prompts), max(map(len, prompts)), dtype=torch.int32)
    for i, p in enumerate(prompts):
        tokens[i, : len(p)] = torch.as_tensor(p)
    return wrapper.prefill_forward(
        tokens,
        page_table=None,
        kv_cache=[],
        prompt_lens=[len(p) for p in prompts],
        start_pos=torch.tensor(start_pos, dtype=torch.int32),
        empty_slots=slots,
    )


def test_a_repeated_prefix_resumes_from_a_stride_snapshot_then_where_vllm_hit(cached):
    """highcache-like waves on one chip: the first prompt saves every STRIDE tokens (and its end); the next, a vLLM hit
    of 2.5 strides, resumes at the 2-stride snapshot and learns the hit; the one after resumes exactly there."""
    model = cached.model
    prefix = torch.arange(3 * STRIDE) % 1000 + 1
    first = torch.cat([prefix, torch.full((300,), 7)])
    _prefill_cached(cached, [first], slots=[5], start_pos=[0])
    end = first.numel() // 128 * 128
    assert model.starts == [0]
    assert model.saves[0] == {5: {STRIDE: {"stride"}, 2 * STRIDE: {"stride"}, 3 * STRIDE: {"stride"}, end: {"end"}}}

    hit = 2 * STRIDE + STRIDE // 2  # vLLM: the blocks the two prompts share (here inside the shared prefix)
    second = torch.cat([prefix[:hit], torch.full((STRIDE,), 9)])
    _prefill_cached(cached, [second], slots=[5], start_pos=[hit])
    assert model.starts[-1] == 2 * STRIDE
    assert model.saves[-1] == {5: {hit: {"learn"}, 3 * STRIDE: {"stride"}, second.numel() // 128 * 128: {"end"}}}

    third = torch.cat([prefix[:hit], torch.full((500,), 11)])
    logits = _prefill_cached(cached, [third], slots=[5], start_pos=[hit])
    assert model.starts[-1] == hit
    assert logits[:, 0].argmax(-1).tolist() == [5]


def test_requests_that_resume_at_different_positions_are_prefilled_apart(cached):
    """Prefill passes are shared by a call's users: a resumed request and a new one go in two calls (the new one
    first, by resume position), and the logits stay in vLLM's call order."""
    prefix = torch.arange(STRIDE + 256) % 500 + 1
    _prefill_cached(cached, [prefix], slots=[0], start_pos=[0])
    model = cached.model
    model.prefills.clear(), model.starts.clear()
    logits = _prefill_cached(cached, [prefix[: STRIDE + 200], [4] * 300], slots=[0, 9], start_pos=[STRIDE, 0])
    assert model.starts == [0, STRIDE]
    assert [list(p) for p in model.prefills] == [[9], [0]]
    assert logits[:, 0].argmax(-1).tolist() == [0, 9]


def test_a_hit_the_chip_does_not_hold_is_recomputed(cached, monkeypatch):
    """vLLM reports more cached tokens than the chip's KV holds (it never prefilled them): the prompt is prefilled
    from 0, with a warning."""
    warnings = []
    monkeypatch.setattr(qwen38_vllm.logger, "warning", warnings.append)
    _prefill_cached(cached, [list(range(1, 2 * STRIDE))], slots=[3], start_pos=[STRIDE])
    assert cached.model.starts == [0]
    assert warnings and "holds 0" in warnings[0]


def test_warmup_forgets_its_prompts(cached):
    """The warm-up's pad prompts (the snapshot programs are part of Qwen38FlashNextModel.warm_up_prefill) are no prefix
    of any request."""
    cached.warmup_model_prefill(kv_cache=[], enable_trace=False)
    assert cached.model.warm_ups == 1
    assert cached.model.prefix_cache.tokens == {}


def _age(index, seconds):
    """Every snapshot of the index `seconds` older: its clock runs ahead."""
    now = index.now
    index.now = lambda: now() + seconds


def _finished_on_another_chip(cached, strides=2):
    """A request ran and finished on slot 0: its chip holds stride snapshots up to strides * STRIDE, just saved."""
    prefix = torch.arange(strides * STRIDE) % 500 + 1
    _prefill_cached(cached, [prefix], slots=[0], start_pos=[0])  # occupied_slots unknown: no split
    cached.model.slots.free(cached._chip_slot(0))


def test_a_request_with_a_hit_alone_keeps_the_recent_snapshots_of_other_chips(cached, monkeypatch):
    """Between two waves of a load the mesh goes idle and the next wave's first request comes alone. With a snapshot
    hit it resumes rather than split (estimated faster here: 9 passes left against a flat split), so the other chips
    keep the snapshots the wave before them just saved."""
    infos = []
    monkeypatch.setattr(qwen38_vllm.logger, "info", infos.append)
    _finished_on_another_chip(cached)
    model = _resume_or_split(cached, 9 * 384)
    decision = cached.row_split_decision
    assert decision.resume == 2 * STRIDE and decision.t_split < decision.t_resume  # the split alone would win
    assert not decision.split and decision.recent_chips == 1
    assert not model.splits and model.starts == [2 * STRIDE]
    chip0 = model.slots.chip(cached._chip_slot(0))
    assert model.prefix_cache.find(chip0, 2 * STRIDE) is not None  # still there
    assert "keeps the recent snapshots of 1 other chips" in infos[-1]
    # The statistics of the keep: what it preserved, what the request lost by not splitting, what was reused since.
    assert decision.kept_tokens == 2 * STRIDE and decision.extra_s == pytest.approx(
        decision.t_resume - decision.t_split
    )
    keeps = model.prefix_cache.keeps
    assert (keeps.decisions, keeps.kept_tokens, keeps.reuses) == (1, 2 * STRIDE, 0)
    # What rebuilding the kept 2 * STRIDE tokens costs: a slot prefill from 0 (FLAT_COSTS: ~1 ms a token).
    # (weighted by age: a few milliseconds old here, so all but exactly the full value)
    assert decision.kept_value_s == pytest.approx(FLAT_COSTS.t_resume(0, 2 * STRIDE, model.prefill_chunk), rel=1e-3)
    assert f"({2 * STRIDE} tokens, worth {decision.kept_value_s:.2f} s, +{decision.extra_s:.2f} s" in infos[-1]
    assert "snapshot keeping so far: 1 keeps" in infos[-1]


def test_a_shallow_snapshot_is_not_worth_a_long_resume(cached):
    """The kept snapshots are weighed by what rebuilding them would cost: 2 * STRIDE tokens (~16 s with FLAT_COSTS)
    do not justify a resume ~27 s slower than the split, so it splits."""
    _finished_on_another_chip(cached)
    model = _resume_or_split(cached, 30000)
    decision = cached.row_split_decision
    assert decision.recent_chips == 1 and decision.extra_s > decision.kept_value_s
    assert decision.split and model.splits and model.prefix_cache.keeps.decisions == 0


def test_a_deep_snapshot_is_worth_the_same_resume(cached):
    """The same request keeps a 6 * STRIDE snapshot (~49 s to rebuild) on another chip: it resumes (with the cap on a
    keep's cost raised past its ~27 s, see the next test)."""
    cached.split_keep_max_extra_s = 60.0
    _finished_on_another_chip(cached, strides=6)
    model = _resume_or_split(cached, 30000)
    decision = cached.row_split_decision
    assert decision.recent_chips == 1 and decision.extra_s < decision.kept_value_s
    assert not decision.split and not model.splits and model.prefix_cache.keeps.decisions == 1


def test_a_resume_faster_than_the_split_anyway_keeps_nothing(cached, monkeypatch):
    """With few tokens left the resume beats the split on its own: the other chips' snapshots survive, but the
    policy prevented no split, so the decision keeps nothing and is counted apart (Nenad's review)."""
    infos = []
    monkeypatch.setattr(qwen38_vllm.logger, "info", infos.append)
    _finished_on_another_chip(cached)
    model = _resume_or_split(cached, 1000)
    decision = cached.row_split_decision
    assert not decision.split and decision.t_resume < decision.t_split and decision.extra_s == 0
    keeps = model.prefix_cache.keeps
    assert (keeps.decisions, keeps.free) == (0, 1) and model.prefix_cache.kept == {}
    assert "the resume is faster anyway, the recent snapshots of 1 other chips" in infos[-1]
    assert "0 keeps," in infos[-1] and "; 1 resumed anyway" in infos[-1]


def test_no_keep_adds_more_than_the_cap_to_a_request(cached, monkeypatch):
    """Nenad's review: requests arriving meanwhile wait behind a slower resume, which the estimate does not see, so a
    keep never adds more than split_keep_max_extra_s (10 s): the same ~27 s resume splits although the snapshot is
    worth ~49 s, and the log says the cap decided."""
    infos = []
    monkeypatch.setattr(qwen38_vllm.logger, "info", infos.append)
    assert cached.split_keep_max_extra_s == 10.0
    _finished_on_another_chip(cached, strides=6)
    model = _resume_or_split(cached, 30000)
    decision = cached.row_split_decision
    assert decision.extra_s > cached.split_keep_max_extra_s and decision.extra_s < decision.kept_value_s
    assert decision.split and decision.capped and model.splits and model.prefix_cache.keeps.decisions == 0
    assert "over the most a keep may add" in infos[-1]


def test_a_kept_snapshot_weighs_less_as_it_ages(cached):
    """Nenad's review: a snapshot's value falls linearly with its age, to 0 at split_keep_snapshots_s; half way
    through the window it weighs half its rebuild cost."""
    _finished_on_another_chip(cached)
    index = cached.model.prefix_cache
    full = FLAT_COSTS.t_resume(0, 2 * STRIDE, cached.model.prefill_chunk)
    cached.path_costs = FLAT_COSTS
    chip = cached.model.slots.chip(cached._chip_slot(0))
    _age(index, cached.split_keep_snapshots_s / 2)
    assert cached.kept_value_s({chip: 2 * STRIDE}) == pytest.approx(full / 2, rel=1e-3)


def test_the_reuse_factor_scales_what_a_kept_snapshot_is_worth(cached):
    """QWEN38_SPLIT_KEEP_REUSE: the expected reuses of a fresh kept snapshot. At 0.25 the 2 * STRIDE snapshot (~16 s
    to rebuild) is worth ~4 s, below the 30000-token resume's ~27 s extra: it splits (with the cap out of the way)."""
    cached.split_keep_max_extra_s = 60.0
    cached.split_keep_reuse = 0.25
    _finished_on_another_chip(cached)
    full = FLAT_COSTS.t_resume(0, 2 * STRIDE, cached.model.prefill_chunk)
    model = _resume_or_split(cached, 30000)
    decision = cached.row_split_decision
    assert decision.kept_value_s == pytest.approx(full / 4, rel=1e-3) and decision.split and model.splits


def test_snapshots_count_as_recent_from_when_their_request_finished(cached):
    """A long answer keeps a chip busy for minutes after its prefill saved the snapshots: they count as recent from
    when its request finished (the next prefill's occupied_slots shows it gone), not from when they were saved."""
    prefix = torch.arange(2 * STRIDE) % 500 + 1
    _prefill_cached(cached, [prefix], slots=[0], start_pos=[0])  # slot 0 stays live: its request is decoding
    _age(cached.model.prefix_cache, cached.split_keep_snapshots_s + 1)  # saved long ago
    model = _resume_or_split(cached, 9 * 384)  # occupied_slots=[]: slot 0's request has finished just now
    decision = cached.row_split_decision
    assert not decision.split and decision.recent_chips == 1 and not model.splits


def test_a_request_without_a_hit_splits_whatever_other_chips_hold(cached):
    """Without a snapshot hit there is nothing to resume: a slot prefill from 0 would cost several times the split, and
    a miss often means the load changed (the other chips' snapshots are the least likely to be reused), so it splits,
    as before, even over another chip's deep snapshot (6 * STRIDE, ~49 s to rebuild)."""
    _finished_on_another_chip(cached, strides=6)
    cached.path_costs = FLAT_COSTS
    cached.model.split_fits = lambda n: True
    _prefill(cached, [list(range(1, 20001))], slots=[5], occupied_slots=[])
    decision = cached.row_split_decision
    assert decision.split and decision.resume == 0 and decision.recent_chips == 0
    assert cached.model.splits and cached.model.prefix_cache.keeps.decisions == 0


def test_snapshots_older_than_the_window_do_not_hold_back_the_split(cached):
    """Snapshots not saved or resumed from for split_keep_snapshots_s (another conversation, long done) are not kept:
    the request with a hit takes the faster path, as before."""
    _finished_on_another_chip(cached)
    _age(cached.model.prefix_cache, cached.split_keep_snapshots_s + 1)
    _resume_or_split(cached, 9 * 384)
    decision = cached.row_split_decision
    assert decision.split and decision.recent_chips == 0


def test_the_window_can_be_turned_off(cached):
    cached.split_keep_snapshots_s = 0
    _finished_on_another_chip(cached)
    _resume_or_split(cached, 9 * 384)
    assert cached.row_split_decision.split and cached.row_split_decision.recent_chips == 0


def test_a_row_split_drops_every_chips_snapshots(cached):
    """The row split overwrites every chip's KV: a prefix another chip snapshotted cannot be resumed after it, and a
    hit vLLM reports for the split request is recomputed by the split."""
    prefix = torch.arange(2 * STRIDE) % 500 + 1
    _prefill_cached(cached, [prefix], slots=[0], start_pos=[0])  # occupied_slots unknown: no split
    model = cached.model
    chip0 = model.slots.chip(cached._chip_slot(0))
    assert model.prefix_cache.find(chip0, STRIDE) is not None
    model.slots.free(cached._chip_slot(0))  # the request finished
    _age(model.prefix_cache, cached.split_keep_snapshots_s + 1)  # long done: the split owes it nothing
    lone = list(range(1, 3000))
    tokens = torch.as_tensor([lone], dtype=torch.int32)
    cached.prefill_forward(
        tokens,
        page_table=None,
        kv_cache=[],
        prompt_lens=[len(lone)],
        start_pos=torch.tensor([128], dtype=torch.int32),
        empty_slots=[5],
        occupied_slots=[],
    )
    assert len(model.splits) == 1
    assert list(model.prefix_cache.tokens) == [model.slots.chip(cached._chip_slot(5))]
    assert all(e is None for e in model.prefix_cache.entries[chip0])
    assert cached.model.plan_prefix_resume(cached._chip_slot(0), prefix, STRIDE).resume == 0


# A resume costs 1 ms per token left (RecordingModel's passes of 384 tokens: left counts are whole passes here), a row
# split 3.072 s at any length.
FLAT_COSTS = PrefillPathCosts(resume=((0, ((0, 0.0), (1 << 17, 131.072))),), split=((0, 3.072), (1 << 17, 3.072)))


def _resume_or_split(cached, left, monkeypatch=None, costs=FLAT_COSTS):
    """A request alone whose first 2 * STRIDE tokens a finished request prefilled in its slot (a stride snapshot at
    2 * STRIDE, vLLM's hit), with `left` tokens after them -> the model's calls of its prefill."""
    model = cached.model
    model.split_fits = lambda n: True
    cached.path_costs = costs
    prefix = torch.arange(2 * STRIDE + 256) % 700 + 1
    _prefill_cached(cached, [prefix], slots=[5], start_pos=[0])  # occupied_slots unknown: no split
    model.prefills.clear(), model.starts.clear()
    prompt = torch.cat([prefix[: 2 * STRIDE], torch.full((left,), 3)])
    cached.prefill_forward(
        prompt[None].to(torch.int32),
        page_table=None,
        kv_cache=[],
        prompt_lens=[prompt.numel()],
        start_pos=torch.tensor([2 * STRIDE], dtype=torch.int32),
        empty_slots=[5],
        occupied_slots=[],
    )
    return model


@pytest.mark.parametrize(
    "left, split",
    [(7 * 384, False), (8 * 384, False), (9 * 384, True)],
    ids=["resume-faster", "equal-keeps-the-resume", "split-faster"],
)
def test_a_snapshot_hit_takes_the_faster_path(cached, monkeypatch, left, split):
    """With a snapshot hit the request alone splits only when the row split is estimated faster than resuming from the
    snapshot (strictly: a tie keeps the snapshots), and row_split_prefilled says which path it took."""
    infos = []
    monkeypatch.setattr(qwen38_vllm.logger, "info", infos.append)
    model = _resume_or_split(cached, left)
    decision = cached.row_split_decision
    n = 2 * STRIDE + left
    q = (n - 3) // 384 * 384  # a conversation turn: the split stops at a snapshot, the rest resumes from it
    assert decision.resume == 2 * STRIDE and decision.t_resume == pytest.approx(left / 1000)
    assert decision.snapshot == q and decision.t_split == pytest.approx(3.072 + (n - q) / 1000)
    assert cached.row_split_prefilled is split and decision.split is split
    if split:
        assert [t.numel() for _, t in model.splits] == [q] and model.starts == [q]
    else:
        assert not model.splits and model.starts == [2 * STRIDE]
    line = infos[-1]
    assert f"snapshot at {2 * STRIDE}, {left} tokens left" in line
    assert f"estimated resume {left / 1000:.2f} s, row split {decision.t_split:.2f} s" in line
    assert ("path row split to" if split else f"path resume at {2 * STRIDE}") in line


def test_the_slot_prefill_resumes_from_the_plan_the_path_was_chosen_by(cached, monkeypatch):
    """A request alone whose resume wins: the plan use_row_split estimated from is the one the slot prefill runs (one
    lookup), so the prefill resumes exactly where the estimate assumed."""
    model = cached.model
    lookups = []
    plan_prefix_resume = model.plan_prefix_resume

    def counting(slot, tokens, cached_tokens):
        lookups.append(int(torch.as_tensor(tokens).numel()))
        return plan_prefix_resume(slot, tokens, cached_tokens)

    monkeypatch.setattr(model, "plan_prefix_resume", counting)
    left = 7 * 384
    _resume_or_split(cached, left)
    decision = cached.row_split_decision
    assert not decision.split and model.starts == [decision.resume] == [2 * STRIDE]
    assert lookups.count(2 * STRIDE + left) == 1


def test_the_split_turn_counts_its_snapshot(cached):
    """A split conversation turn adds a snapshot_slot between its split and its resume: its cost
    (PrefillPathCosts.snapshot) is part of the split's estimate. 9 passes left split without it (3.33 s against a
    3.46 s resume) and resume with 0.5 s for the snapshot (3.83 s)."""
    costs = dataclasses.replace(FLAT_COSTS, snapshot=0.5)
    model = _resume_or_split(cached, 9 * 384, costs=costs)
    decision = cached.row_split_decision
    n = 2 * STRIDE + 9 * 384
    q = (n - 3) // 384 * 384
    assert decision.t_split == pytest.approx(3.072 + 0.5 + (n - q) / 1000)
    assert not decision.split and not model.splits and model.starts == [2 * STRIDE]


def _turn(wrapper, prompt, cached_tokens):
    """One request alone (the earlier ones finished) with vLLM's hit of cached_tokens."""
    prompt = torch.as_tensor(prompt)
    return wrapper.prefill_forward(
        prompt[None].to(torch.int32),
        page_table=None,
        kv_cache=[],
        prompt_lens=[prompt.numel()],
        start_pos=torch.tensor([cached_tokens], dtype=torch.int32),
        empty_slots=[5],
        occupied_slots=[],
    )


def test_a_split_conversation_turn_leaves_a_snapshot_for_the_next(cached):
    """A turn alone that vLLM mostly has cached but no snapshot covers (the turn before was split, which saves none)
    splits only up to the last 384-token position leaving 3 tokens, snapshots there and resumes the rest; the next
    turn resumes from that snapshot instead of splitting its whole prompt again."""
    model = cached.model
    model.split_fits = lambda n: True
    cached.path_costs = FLAT_COSTS
    first = torch.arange(2 * STRIDE) % 900 + 1
    _turn(cached, first, 0)  # a first turn: split whole, no snapshot
    assert [t.numel() for _, t in model.splits] == [first.numel()] and not model.snapshots
    second = torch.cat([first, torch.full((1000,), 5)])
    logits = _turn(cached, second, first.numel())
    q = (second.numel() - 3) // 384 * 384
    assert cached.row_split_decision.resume == 0 and cached.row_split_decision.snapshot == q
    assert [t.tolist() for _, t in model.splits[1:]] == [second[:q].tolist()]
    assert model.snapshots == [(cached._chip_slot(5), q)] and model.starts == [q]
    assert model.prefills[-1][cached._chip_slot(5)].tolist() == second.tolist()
    assert int(logits[0, 0].argmax()) == cached._chip_slot(5)
    third = torch.cat([second, torch.full((500,), 6)])
    _turn(cached, third, second.numel() // 128 * 128)
    assert cached.row_split_decision.resume == q and not cached.row_split_prefilled
    assert len(model.splits) == 2 and model.starts[-1] == q
    # A conversation turn that resumed: its decision names where the split would have stopped, but nothing is saved.
    decision = cached.row_split_decision
    assert not decision.split and decision.snapshot > 0 and model.snapshots == [(cached._chip_slot(5), q)]


def test_a_prompt_vllm_has_little_of_splits_whole(cached):
    """Less than half the prompt cached (a first turn, unrelated prompts): no snapshot, so no extra pass."""
    cached.model.split_fits = lambda n: True
    prompt = list(range(1, 3001))
    _turn(cached, prompt, 1408)
    assert cached.row_split_decision.snapshot == 0
    assert [t.numel() for _, t in cached.model.splits] == [3000] and not cached.model.prefills


def test_without_a_snapshot_hit_the_split_is_taken_as_before(cached, monkeypatch):
    """No snapshot to resume from: a request that can split splits whatever the estimates, and there is no resume to
    estimate (inf, logged as n/a): the resume table starts at a snapshot at 8K, not at a prefill from 0."""
    infos = []
    monkeypatch.setattr(qwen38_vllm.logger, "info", infos.append)
    cached.path_costs = PrefillPathCosts(resume=((0, ((0, 0.0),)),), split=((0, 99.0), (1 << 17, 99.0)))
    _prefill(cached, [list(range(LONG))], slots=[5], occupied_slots=[])
    assert len(cached.model.splits) == 1 and cached.row_split_prefilled
    decision = cached.row_split_decision
    assert decision.resume == 0 and decision.split and decision.t_resume == math.inf
    assert "no snapshot hit; estimated resume n/a, row split 99.00 s" in infos[-1]


def test_a_failed_split_does_not_report_the_row_split(cached, monkeypatch, expect_error):
    """row_split_prefilled says what ran: a split that raises leaves it False, even after an earlier split set it."""
    _prefill(cached, [list(range(LONG))], slots=[5], occupied_slots=[])
    assert cached.row_split_prefilled
    cached.model.slots.live[:] = False

    def fail(slot, tokens):
        raise RuntimeError("device error")

    monkeypatch.setattr(cached.model, "prefill_slot_split", fail)
    with expect_error(RuntimeError, "device error"):
        _prefill(cached, [list(range(LONG))], slots=[5], occupied_slots=[])
    assert cached.row_split_decision.split and cached.row_split_prefilled is False


def test_a_prefill_that_cannot_split_records_no_decision(wrapper):
    _prefill(wrapper, [list(range(LONG))], slots=[5], occupied_slots=[0])
    assert wrapper.row_split_decision is None and wrapper.row_split_prefilled is False


class _Sampling:
    """vllm-tt-plugin's TTSamplingParams as the model gets them: one list entry per slot (or per prefilled request)."""

    def __init__(self, n, greedy=True, logprobs=False, seed=None):
        self.temperature = [0.0 if greedy else 0.8] * n
        self.top_k = [VOCAB] * n
        self.top_p = [1.0] * n
        self.presence_penalty = [0.0] * n
        self.frequency_penalty = [0.0] * n
        self.repetition_penalty = [1.0] * n
        self.seed = [seed] * n
        self.num_logprobs = [0 if logprobs else -2] * n
        self.enable_log_probs = [logprobs] * n


def test_decode_with_sampling_params_returns_token_ids(wrapper):
    """On-device sampling: the next token of every slot (chip slot s's logits peak at s), 0 for empty slots, as
    int32 [N]; with logprobs (tokens, logprobs [N])."""
    _prefill(wrapper, [[1, 2, 3], [4, 5]], slots=[1, 6])
    n = ROWS * COLS
    start_pos = torch.full((n,), -1)
    start_pos[1], start_pos[6] = 3, 2
    out = wrapper.decode_forward(torch.zeros(n, dtype=torch.long), start_pos, sampling_params=_Sampling(n))
    assert out.dtype == torch.int32 and out.shape == (n,)
    assert int(out[1]) == wrapper._chip_slot(1) and int(out[6]) == wrapper._chip_slot(6)
    assert int(out[0]) == 0
    start_pos[1], start_pos[6] = 4, 3
    tokens, logprobs = wrapper.decode_forward(
        torch.zeros(n, dtype=torch.long), start_pos, sampling_params=_Sampling(n, logprobs=True)
    )
    expected = torch.nn.functional.one_hot(torch.tensor(0), VOCAB).float().log_softmax(-1)[0]
    assert int(tokens[6]) == wrapper._chip_slot(6) and logprobs[6] == pytest.approx(float(expected))


def test_decode_with_sparse_slots_and_mixed_sampling(wrapper):
    """Active slots 2, 9 and 14 of N, with different settings per slot: 2 greedy with logprobs, 9 sampled without
    (temperature 0.8, seeded), 14 greedy without; an inactive slot (5) has logprobs on. Tokens and logprobs stay in
    vLLM's slot order, the sampled logprob is the active slot's own, and the output is the (tokens, logprobs) tuple
    whenever any slot of the batch has logprobs on (the plugin's own test), even an inactive one."""
    _prefill(wrapper, [[1, 2], [3, 4, 5], [6]], slots=[2, 9, 14])
    n = ROWS * COLS
    start_pos = torch.full((n,), -1)
    start_pos[2], start_pos[9], start_pos[14] = 2, 3, 1
    sampling = _Sampling(n)
    sampling.temperature[9], sampling.seed[9] = 0.8, 7
    for slot in (2, 5):
        sampling.num_logprobs[slot], sampling.enable_log_probs[slot] = 0, True
    tokens, logprobs = wrapper.decode_forward(torch.zeros(n, dtype=torch.long), start_pos, sampling_params=sampling)
    assert tokens.shape == (n,) and logprobs.shape == (n,)
    expected = torch.nn.functional.one_hot(torch.tensor(0), VOCAB).float().log_softmax(-1)[0]
    assert int(tokens[2]) == wrapper._chip_slot(2) and logprobs[2] == pytest.approx(float(expected))
    assert int(tokens[14]) == wrapper._chip_slot(14) and float(logprobs[14]) == 0.0
    assert 0 <= int(tokens[9]) < VOCAB and float(logprobs[9]) == 0.0
    assert int(tokens[5]) == 0 and float(logprobs[5]) == 0.0
    inactive_only = _Sampling(n)
    inactive_only.num_logprobs[5], inactive_only.enable_log_probs[5] = 0, True
    start_pos[2], start_pos[9], start_pos[14] = 3, 4, 2
    out = wrapper.decode_forward(torch.zeros(n, dtype=torch.long), start_pos, sampling_params=inactive_only)
    assert isinstance(out, tuple) and out[1].abs().sum() == 0


def test_traced_decode_with_sampling_params_replays_the_trace(traced):
    """On-device sampling with enable_trace: the token ids come from the trace's outputs (chip slot s peaks at
    VOCAB - 1 - s there), nothing runs op by op, and the outputs are read before the next replay."""
    _prefill(traced, [[1] * 5, [2] * 9], slots=[0, 13])
    n = ROWS * COLS
    tokens = torch.zeros(n, dtype=torch.long)
    start_pos = torch.full((n,), -1)
    for step in range(2):
        start_pos[0], start_pos[13] = 5 + step, 9 + step
        out = traced.decode_forward(tokens, start_pos, sampling_params=_Sampling(n), enable_trace=True)
        assert out.dtype == torch.int32 and out.shape == (n,)
        assert int(out[0]) == VOCAB - 1 - traced._chip_slot(0) and int(out[13]) == VOCAB - 1 - traced._chip_slot(13)
    [trace] = RecordingTrace.instances
    assert len(trace.decodes) == 2 and traced.model.decodes == []


def test_prefill_with_sampling_params_returns_the_first_tokens(wrapper):
    out = _prefill_sampled(wrapper, [[1, 2, 3], [4, 5]], slots=[1, 6], sampling=_Sampling(2))
    assert out.dtype == torch.int32 and out.tolist() == [wrapper._chip_slot(1), wrapper._chip_slot(6)]
    tokens, logprobs = _prefill_sampled(wrapper, [[7]], slots=[2], sampling=_Sampling(1, greedy=False, logprobs=True))
    assert tokens.shape == (1,) and logprobs.shape == (1,)


def _prefill_sampled(wrapper, prompts, slots, sampling, occupied_slots=None):
    tokens = torch.zeros(len(prompts), max(map(len, prompts)), dtype=torch.int32)
    for i, p in enumerate(prompts):
        tokens[i, : len(p)] = torch.tensor(p)
    return wrapper.prefill_forward(
        tokens,
        page_table=None,
        kv_cache=[],
        prompt_lens=[len(p) for p in prompts],
        start_pos=torch.zeros(len(prompts), dtype=torch.int32),
        empty_slots=slots,
        occupied_slots=occupied_slots,
        sampling_params=sampling,
    )


def test_served_max_position_follows_the_rope_parameters():
    """1M positions with the serving spec's YaRN --hf-overrides, the checkpoint's 262,144 without them."""
    assert served_max_position(ref.text_config(rope_parameters=ref.YARN_ROPE_PARAMETERS)) == ONE_M
    plain = ref.text_config(rope_parameters={**ref.YARN_ROPE_PARAMETERS, "rope_type": "default"})
    assert served_max_position(plain) == 262144


@pytest.mark.parametrize(("max_model_len", "expected"), [(1920, 1920), (2000, 2048), (ONE_M, ONE_M)])
def test_model_seq_len_is_whole_tiles_within_the_rope(max_model_len, expected):
    assert model_seq_len(max_model_len, ONE_M) == expected


@pytest.mark.parametrize("per_lane", [1, 4])
def test_serving_config_accepts_lane_dp_on_the_galaxy(per_lane):
    check_serving_config(MESH_SHAPE, 8 * per_lane, ONE_M, tt_data_parallel=8, max_position=ONE_M)


@pytest.mark.parametrize(
    ("mesh_shape", "max_batch_size", "max_seq_len", "tt_data_parallel", "match"),
    [
        ((4, 8), 8, 1024, 8, "mesh"),
        (MESH_SHAPE, 1, 1024, 1, "one lane per mesh row"),
        (MESH_SHAPE, 40, 1024, 8, "one lane per mesh row"),
        (MESH_SHAPE, 8, ONE_M + 1, 8, "max-model-len"),
    ],
)
def test_serving_config_rejects_what_it_cannot_serve(
    mesh_shape, max_batch_size, max_seq_len, tt_data_parallel, match, expect_error
):
    with expect_error(ValueError, match):
        check_serving_config(mesh_shape, max_batch_size, max_seq_len, tt_data_parallel, max_position=ONE_M)


class _Mesh:
    shape = MESH_SHAPE


def test_initialize_passes_the_served_config_to_the_model_args(monkeypatch):
    """vLLM's hf_config (with --hf-overrides) reaches Qwen38FlashNextModelArgs, the model runs one user per chip, and
    the per-lane slot count comes from the global batch."""
    seen = {}

    class Args:
        def __init__(self, mesh, **kwargs):
            seen.update(kwargs)

        def checkpoint(self):
            return None

        def weight_cache_path(self):
            return None

    def model(*args, **kwargs):
        seen["slot_users"] = kwargs.get("slot_users")
        return RecordingModel()

    monkeypatch.setenv("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    monkeypatch.setattr(qwen38_vllm, "Qwen38FlashNextModelArgs", Args)
    monkeypatch.setattr(qwen38_vllm, "Qwen38FlashNextModel", model)
    hf_config = ref.text_config(rope_parameters=ref.YARN_ROPE_PARAMETERS)

    wrapper = Qwen38FlashNextForCausalLM.initialize_vllm_model(hf_config, _Mesh(), 32, ONE_M, tt_data_parallel=8)

    assert seen["hf_config"] is hf_config and seen["slot_users"] is True
    assert seen["max_seq_len"] == ONE_M and seen["max_batch_size"] == 1
    assert wrapper.per_lane == 4


def test_one_long_request_alone_takes_the_row_split(wrapper):
    """Concurrency 1: no other slot in use, longer than split_min_tokens -> prefill_slot_split in its slot."""
    out = _prefill(wrapper, [list(range(LONG))], slots=[5], occupied_slots=[])
    model = wrapper.model
    assert not model.prefills and len(model.splits) == 1
    slot, tokens = model.splits[0]
    assert slot == wrapper._chip_slot(5) and tokens.tolist() == list(range(LONG))
    assert out.shape == (1, 1, VOCAB) and int(out[0, 0].argmax()) == slot


def test_row_split_with_sampling_params_returns_the_first_token(wrapper):
    """On-device sampling with the row split: the split's logits go through the same sampling as prefill_slots
    (token ids, logprobs on request), and the split user then decodes with sampling from its slot."""
    model = wrapper.model
    slot = wrapper._chip_slot(5)
    out = _prefill_sampled(wrapper, [list(range(LONG))], slots=[5], sampling=_Sampling(1), occupied_slots=[])
    assert len(model.splits) == 1 and not model.prefills
    assert out.dtype == torch.int32 and out.tolist() == [slot]
    model.slots.free(slot)
    tokens, logprobs = _prefill_sampled(
        wrapper, [list(range(LONG))], slots=[5], sampling=_Sampling(1, logprobs=True), occupied_slots=[]
    )
    assert len(model.splits) == 2 and tokens.tolist() == [slot] and logprobs.shape == (1,)
    n = ROWS * COLS
    start_pos = torch.full((n,), -1)
    start_pos[5] = LONG
    step = wrapper.decode_forward(torch.zeros(n, dtype=torch.long), start_pos, sampling_params=_Sampling(n))
    assert int(step[5]) == slot and int(model.slots.position[model.slots.chip(slot)]) == LONG + 1


def test_slots_of_finished_requests_are_freed_before_the_split(wrapper):
    """vLLM does not tell the model when a request finishes: a slot of a finished request still shows live in the
    model's table. The wrapper frees every slot vLLM no longer holds (occupied_slots) first, so the split runs."""
    model = wrapper.model
    finished = wrapper._chip_slot(2)
    model.slots.start([finished])
    _prefill(wrapper, [list(range(LONG))], slots=[5], occupied_slots=[])
    assert len(model.splits) == 1 and not bool(model.slots.live[model.slots.chip(finished)])


def test_slots_vllm_still_holds_stay_live(wrapper):
    """A slot another live request holds stays live through a prefill of new requests."""
    model = wrapper.model
    held = wrapper._chip_slot(2)
    model.slots.start([held])
    _prefill(wrapper, [list(range(100))], slots=[5], occupied_slots=[2])
    assert bool(model.slots.live[model.slots.chip(held)]) and len(model.prefills) == 1


@pytest.mark.parametrize(
    "prompts, slots, occupied, why",
    [
        ([list(range(LONG))], [5], None, "occupancy unknown"),
        ([list(range(LONG))], [5], [0], "another request in flight"),
        ([list(range(LONG)), list(range(LONG))], [5, 6], [], "two new requests"),
        ([list(range(2048))], [5], [], "not above split_min_tokens"),
        ([list(range(SPLIT_LIMIT + 1))], [5], [], "the split's padded steps do not fit"),
    ],
)
def test_other_prefills_keep_the_slot_prefill(wrapper, prompts, slots, occupied, why):
    _prefill(wrapper, prompts, slots, occupied_slots=occupied)
    assert not wrapper.model.splits, why
    assert len(wrapper.model.prefills) == 1, why


@pytest.mark.parametrize("bf16_state", [False, True], ids=["fp32-state", "bf16-state"])
def test_bf16_gdn_state_keeps_the_slot_prefill(monkeypatch, bf16_state):
    """The row split's scan needs the fp32 GDN state: with QWEN35_GDN_STATE_BF16=1 the model's own split_fits refuses
    it, so a long request alone takes prefill_slots and the split (which resets every slot) never starts."""
    if bf16_state:
        monkeypatch.setenv(GDN_STATE_BF16_ENV, "1")
        monkeypatch.setenv(GDN_DECODE_FUSED_ENV, "0")  # bf16 state needs the unfused GDN decode (tt/run_config.py)
    else:
        monkeypatch.delenv(GDN_STATE_BF16_ENV, raising=False)
    model = RecordingModel(max_seq_len=1 << 17)
    # The attributes Qwen38FlashNextModel.split_fits reads, set as the model's __init__ sets them.
    model.split_chunk = 2048
    model.split_state_fp32 = gdn_state_dtype() == ttnn.float32
    model._qsa_budget = lambda: None
    model.split_fits = Qwen38FlashNextModel.split_fits.__get__(model)
    wrapper = Qwen38FlashNextForCausalLM(model, per_lane=COLS)
    _prefill(wrapper, [list(range(LONG))], slots=[5], occupied_slots=[])
    if bf16_state:
        assert not model.splits and len(model.prefills) == 1
    else:
        assert len(model.splits) == 1 and not model.prefills


def test_row_split_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("QWEN38_ROW_SPLIT", "0")
    wrapper = Qwen38FlashNextForCausalLM(RecordingModel(), per_lane=COLS)
    _prefill(wrapper, [list(range(LONG))], slots=[5], occupied_slots=[])
    assert not wrapper.model.splits and len(wrapper.model.prefills) == 1


@pytest.mark.parametrize("fabric2d", ["0", "1"])
def test_fabric_router_config_follows_the_fabric2d_switch(monkeypatch, fabric2d):
    """vllm-tt-plugin opens the serving mesh with the wrapper's fabric_router_config: the fabric-2D MoE's larger
    packets with QWEN38_SPARSE_FABRIC2D on, ttnn's default routers (None) with it off."""
    from models.demos.qwen38_flash_next.tt.run_config import SPARSE_FABRIC2D_ENV
    from models.demos.qwen38_flash_next.tt.sparse_moe import FABRIC2D_MAX_PAYLOAD_BYTES

    monkeypatch.setenv(SPARSE_FABRIC2D_ENV, fabric2d)
    config = Qwen38FlashNextForCausalLM.fabric_router_config(vllm_config=None)
    if fabric2d == "0":
        assert config is None
    else:
        assert config.max_packet_payload_size_bytes == FABRIC2D_MAX_PAYLOAD_BYTES


def test_prefill_cache_dispatch_with_empty_save_plans():
    """vLLM's empty save plans must not disable prefill replay."""
    from unittest.mock import Mock

    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    model = object.__new__(Qwen38FlashNextModel)
    model.slot_prefill_cache_enabled = True
    model._prefill_slots_cached = Mock(return_value={0: "cached"})
    model._prefill_slots_eager = Mock(return_value={0: "eager"})

    prompts = {0: [1, 2, 3]}

    # vLLM passes a non-empty outer dictionary even without snapshots.
    result = model.prefill_slots(
        prompts,
        start=0,
        save_at={0: {}},
    )
    assert result == {0: "cached"}
    model._prefill_slots_cached.assert_called_once()
    model._prefill_slots_eager.assert_not_called()

    model._prefill_slots_cached.reset_mock()
    model._prefill_slots_eager.reset_mock()

    # Real snapshot requests must retain eager semantics.
    result = model.prefill_slots(
        prompts,
        start=0,
        save_at={0: {128: {"gdn"}}},
    )
    assert result == {0: "eager"}
    model._prefill_slots_cached.assert_not_called()
    model._prefill_slots_eager.assert_called_once()

    model._prefill_slots_cached.reset_mock()
    model._prefill_slots_eager.reset_mock()

    # Prefix resume must also remain eager.
    result = model.prefill_slots(
        prompts,
        start=128,
        save_at={0: {}},
    )
    assert result == {0: "eager"}
    model._prefill_slots_cached.assert_not_called()
    model._prefill_slots_eager.assert_called_once()


@pytest.fixture
def prefill_cache_startup(traced, monkeypatch):
    """Record startup ordering without allocating device buffers."""
    events = []
    model = traced.model
    model.slot_prefill_cache_enabled = True

    warm_prefill = model.warm_up_prefill

    def record_prefill():
        events.append("prefill_capture")
        return warm_prefill()

    def record_decode_capture(trace):
        events.append("decode_capture")
        trace.warm_ups += 1

    monkeypatch.setattr(model, "warm_up_prefill", record_prefill)
    monkeypatch.setattr(
        model,
        "release_slot_prefill_trace_cache",
        lambda: events.append("prefill_release"),
        raising=False,
    )
    monkeypatch.setattr(
        RecordingTrace,
        "warm_up_programs",
        lambda self: events.append("decode_programs"),
        raising=False,
    )
    monkeypatch.setattr(
        RecordingTrace,
        "prepare_capture_inputs",
        lambda self: events.append("decode_inputs"),
        raising=False,
    )
    monkeypatch.setattr(
        RecordingTrace,
        "release",
        lambda self: events.append("decode_release"),
        raising=False,
    )
    monkeypatch.setattr(RecordingTrace, "warm_up", record_decode_capture)

    return traced, events


def test_prefill_warmup_reserves_decode_inputs_before_capture(
    prefill_cache_startup,
):
    wrapper, events = prefill_cache_startup

    wrapper.warmup_model_prefill(enable_trace=False)
    prepared = wrapper._decode_trace

    wrapper.warmup_model_prefill(enable_trace=False)
    wrapper.warmup_model_decode(enable_trace=True)

    assert events == [
        "decode_programs",
        "decode_inputs",
        "prefill_capture",
        "decode_capture",
    ]
    assert wrapper._decode_trace is prepared
    assert len(RecordingTrace.instances) == 1
    assert not wrapper.model.slots.live.any()


def test_prefill_warmup_without_trace_cache(prefill_cache_startup):
    wrapper, events = prefill_cache_startup
    wrapper.model.slot_prefill_cache_enabled = False

    wrapper.warmup_model_prefill(enable_trace=False)

    assert wrapper._decode_trace is None
    assert events == ["prefill_capture"]

    wrapper.warmup_model_decode(enable_trace=True)

    assert events == ["prefill_capture", "decode_capture"]


def test_failed_prefill_warmup_releases_prepared_decode_inputs(prefill_cache_startup, monkeypatch, expect_error):
    wrapper, events = prefill_cache_startup

    def fail():
        events.append("prefill_capture")
        raise RuntimeError("prefill capture failed")

    with monkeypatch.context() as patch:
        patch.setattr(wrapper.model, "warm_up_prefill", fail)

        with expect_error(RuntimeError, "prefill capture failed"):
            wrapper.warmup_model_prefill(enable_trace=False)

    assert events == [
        "decode_programs",
        "decode_inputs",
        "prefill_capture",
        "prefill_release",
        "decode_release",
    ]
    assert wrapper._decode_trace is None
    assert not wrapper.already_warmed_up_prefill
    assert not wrapper.model.slots.live.any()

    events.clear()
    wrapper.warmup_model_prefill(enable_trace=False)
    wrapper.warmup_model_decode(enable_trace=True)

    assert events == [
        "decode_programs",
        "decode_inputs",
        "prefill_capture",
        "decode_capture",
    ]


def test_failed_decode_capture_invalidates_prefill_cache(prefill_cache_startup, monkeypatch, expect_error):
    wrapper, events = prefill_cache_startup

    wrapper.warmup_model_prefill(enable_trace=False)

    def fail(self):
        events.append("decode_capture")
        raise RuntimeError("decode capture failed")

    with monkeypatch.context() as patch:
        patch.setattr(RecordingTrace, "warm_up", fail)

        with expect_error(RuntimeError, "decode capture failed"):
            wrapper.warmup_model_decode(enable_trace=True)

    assert events == [
        "decode_programs",
        "decode_inputs",
        "prefill_capture",
        "decode_capture",
        "prefill_release",
        "decode_release",
    ]
    assert wrapper._decode_trace is None
    assert not wrapper.already_warmed_up_prefill

    events.clear()
    wrapper.warmup_model_prefill(enable_trace=False)
    wrapper.warmup_model_decode(enable_trace=True)

    assert events == [
        "decode_programs",
        "decode_inputs",
        "prefill_capture",
        "decode_capture",
    ]


class _RecordingVerify:
    """Stands in for spec_trace.SlotVerifyTrace: registers on the model (as the real one does) and records its calls."""

    def __init__(self, model, k, sampled=False):
        self.model, self.k = model, k
        model.verify_traces.append(self)
        model.events.append(f"verify_new k={k}")

    def compile(self):
        self.model.events.append("verify_compile")

    def release(self):
        self.model.verify_traces.remove(self)
        self.model.events.append("verify_release")


@pytest.fixture
def spec_startup(monkeypatch):
    """A speculative server (k = 3) whose model captures row-split traces at start-up: records the start-up order."""
    model = RecordingModel()
    model.events, model.verify_traces = [], []
    model.slot_prefill_cache_enabled = False
    model.captures_split_at_startup = lambda: True
    model.split_trace = SimpleNamespace(traces=[], release=lambda: model.events.append("split_release"))

    def capture_split():
        model.events.append(f"split_capture with {len(model.verify_traces)} verify set(s) to reserve for")
        model.split_trace.traces = ["split"]

    model.capture_split_traces = capture_split
    warm_prefill = model.warm_up_prefill
    monkeypatch.setattr(model, "warm_up_prefill", lambda: (model.events.append("prefill"), warm_prefill())[1])
    RecordingTrace.instances = []
    monkeypatch.setattr(qwen38_vllm, "SlotDecodeTrace", RecordingTrace)
    monkeypatch.setattr(
        RecordingTrace, "warm_up_programs", lambda self: model.events.append("decode_programs"), raising=False
    )
    monkeypatch.setattr(RecordingTrace, "prepare_capture_inputs", lambda self: None, raising=False)
    monkeypatch.setattr(RecordingTrace, "release", lambda self: model.events.append("decode_release"), raising=False)
    monkeypatch.setattr(qwen38_vllm, "SlotVerifyTrace", _RecordingVerify)
    captures = {"fail": 0}

    def warm_up_all(verify_traces, decode_trace):
        if captures["fail"]:
            captures["fail"] -= 1
            model.events.append("decode_verify_capture failed")
            raise RuntimeError("trace region full")
        model.events.append(f"decode_verify_capture of {len(verify_traces)} verify set(s)")

    monkeypatch.setattr(qwen38_vllm, "warm_up_all", warm_up_all)
    wrapper = Qwen38FlashNextForCausalLM(model, per_lane=COLS, spec_tokens=3)
    return wrapper, model, captures


def test_speculative_start_up_captures_the_split_traces_after_compiling_the_verify_steps(spec_startup):
    """Speculative serving captures the row-split traces at start-up as plain serving does (they used to be captured
    by the first request of each prompt length, 12-17 s each in its TTFT): every verify step compiles first (no
    program may compile once a trace exists), and the split capture keeps room for the verify traces."""
    wrapper, model, _ = spec_startup
    wrapper.warmup_model_prefill(enable_trace=False)
    wrapper.warmup_model_decode(enable_trace=True)
    events = model.events
    assert events[:5] == [
        "decode_programs",
        "prefill",
        "verify_new k=3",
        "verify_compile",
        "split_capture with 1 verify set(s) to reserve for",
    ]
    assert events[-2:] == ["decode_verify_capture of 1 verify set(s)", "serving_dram"]  # with every trace live
    assert events.count("verify_new k=3") == 1  # the decode warm-up reuses the compiled verify trace
    assert "split_release" not in events
    assert not model.slots.live.any()


def test_dram_census_names_what_the_start_up_split_capture_keeps(spec_startup, monkeypatch):
    """QWEN38_DRAM_CENSUS: the start-up logs which model attributes the row-split capture left device memory in (the
    census before and after it), then the baseline the first served prefill is compared with."""
    from loguru import logger

    wrapper, model, _ = spec_startup
    wrapper.dram_census = True
    mib = 1 << 20

    def census(root):
        assert root is model
        traced = len(model.split_trace.traces)
        return {"model.kv": 100 * mib, **{f"model.split_trace.traces[{i}][2]": 10 * mib for i in range(traced)}}

    monkeypatch.setattr(qwen38_vllm, "device_tensor_census", census)
    lines = []
    sink = logger.add(lambda msg: lines.append(str(msg)), level="INFO")
    try:
        wrapper.warmup_model_prefill(enable_trace=False)
        wrapper.warmup_model_decode(enable_trace=True)
    finally:
        logger.remove(sink)
    over = [s for s in lines if "DRAM census over the start-up split capture" in s]
    assert len(over) == 1 and "tracked 110 MiB (+10.0); model.split_trace.traces[*][*] +10.0 MiB" in over[0]
    assert any("DRAM census after start-up: tracked 110 MiB" in s for s in lines)


def test_speculative_traces_that_do_not_fit_next_to_the_split_traces_release_them(spec_startup):
    """As capture_decode_traces without speculative decoding: the split traces are released (their steps run
    eagerly) and the decode and verify traces captured again, so the server still starts."""
    wrapper, model, captures = spec_startup
    captures["fail"] = 1
    wrapper.warmup_model_prefill(enable_trace=False)
    wrapper.warmup_model_decode(enable_trace=True)
    after = model.events[model.events.index("decode_verify_capture failed") :]
    assert after == [
        "decode_verify_capture failed",
        "split_release",
        "verify_release",
        "decode_release",
        "verify_new k=3",
        "verify_compile",
        "decode_verify_capture of 1 verify set(s)",
        "serving_dram",
    ]


def test_a_failure_without_split_traces_is_not_retried(spec_startup, expect_error):
    wrapper, model, captures = spec_startup
    model.captures_split_at_startup = lambda: False
    captures["fail"] = 1
    wrapper.warmup_model_prefill(enable_trace=False)
    with expect_error(RuntimeError, "trace region full"):
        wrapper.warmup_model_decode(enable_trace=True)
