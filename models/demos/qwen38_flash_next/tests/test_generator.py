# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen38FlashNextGenerator on the host: user placement on the slots, prompts of any length, EOS early stop and
trimming, with a scripted stand-in for the one-user-per-chip model."""

import pytest
import torch

from models.demos.qwen38_flash_next.tt import generator as generator_module
from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator, user_slots
from models.demos.qwen38_flash_next.tt.slots import SlotTable

ROWS, COLS = 8, 4
VOCAB = 16
IM_END, ENDOFTEXT = 14, 15  # stand-ins for <|im_end|> and <|endoftext|>


@pytest.fixture(autouse=True)
def logged_configs(monkeypatch):
    """The active-configuration lines the generator logs (run_config.log_active_config reads a real model's layers,
    which the scripted model does not have): traced per call."""
    calls = []
    monkeypatch.setattr(generator_module, "log_active_config", lambda model, traced, extra=None: calls.append(traced))
    return calls


class ScriptedModel:
    """Greedy-decodes a script per slot: prefill returns its token 0, each decode step of the slot the next one (the
    last one repeats). Records the prompts and the active slots of every step."""

    def __init__(self, scripts_by_slot):
        self.rows, self.cols = ROWS, COLS
        self.slots = SlotTable(ROWS, COLS)
        self.scripts = scripts_by_slot
        self.steps = {s: 0 for s in scripts_by_slot}
        self.prompts, self.active = None, []
        self.splits = []  # (slot, prompt) of every row-split prefill
        self.vocab = VOCAB
        self.device_sampling, self.device_sampler = False, None  # greedy scripts: no sampling

    def split_fits(self, n):  # Qwen38FlashNextModel.split_fits: every prompt fits the split's padded steps here
        return True

    def row_split_unsupported(self):
        return None

    def prefill_slot_split(self, slot, tokens):
        self.splits.append((slot, tokens.clone()))
        self.prompts = {slot: tokens}
        self.slots.start({slot: tokens})
        return self._logits(slot)

    def _logits(self, slot):
        script = self.scripts[slot]
        out = torch.zeros(VOCAB)
        out[script[min(self.steps[slot], len(script) - 1)]] = 1.0
        return out

    def prefill_slots(self, prompts):
        self.prompts = prompts
        self.slots.start(prompts)
        return {s: self._logits(s) for s in prompts}

    def decode_slots(self, tokens, active, greedy=False):
        self.active.append(active.clone())
        self.greedy = greedy
        out = torch.zeros(ROWS, COLS, VOCAB)
        for s in self.scripts:
            rc = divmod(s, COLS)
            if active[rc]:
                self.steps[s] += 1
            out[rc] = self._logits(s)
        return out.argmax(dim=-1) if greedy else out

    def wait_for_ngram_preload(self):
        return None

    # No start-up row-split traces here (Qwen38FlashNextModel.capture_split_traces).
    split_trace = None

    def captures_split_at_startup(self):
        return False

    def capture_split_traces(self):
        return None

    def capture_decode_traces(self, decode_trace):  # Qwen38FlashNextModel.capture_decode_traces: no split to release
        return decode_trace.capture_all()

    def pin_kv_pads(self):  # Qwen38FlashNextModel: start-up done, no capture after it (TEN-162)
        self.kv_pads_pinned = getattr(self, "kv_pads_pinned", 0) + 1
        return True

    def log_serving_dram(self):  # Qwen38FlashNextModel: after every start-up trace (TEN-162)
        self.dram_logs = getattr(self, "dram_logs", 0) + 1


def _generate(scripts, max_new_tokens, prompts=None, **kwargs):
    """scripts: one per user, in batch order."""
    slots = user_slots(len(scripts), ROWS, COLS)
    model = ScriptedModel(dict(zip(slots, scripts)))
    generator = Qwen38FlashNextGenerator(model, eos_token_ids=(IM_END, ENDOFTEXT))
    prompts = prompts or [torch.zeros(5, dtype=torch.long)] * len(scripts)
    return model, generator.generate(prompts, max_new_tokens, **kwargs)


def test_users_spread_over_the_rows_first():
    assert user_slots(10, ROWS, COLS) == [0, 4, 8, 12, 16, 20, 24, 28, 1, 5]
    assert sorted(user_slots(32, ROWS, COLS)) == list(range(32))


def test_prompts_of_any_length_go_to_their_slots():
    prompts = [torch.arange(3), torch.arange(200), torch.arange(129)]
    model, _ = _generate([[1], [2], [3]], max_new_tokens=1, prompts=prompts)
    assert {s: p.numel() for s, p in model.prompts.items()} == {0: 3, 4: 200, 8: 129}


def test_generate_stops_once_every_user_reached_eos():
    model, result = _generate([[1, 2, IM_END, 3, 4], [5, 6, 7, ENDOFTEXT, 8]], max_new_tokens=10)
    # User 1 ends on its 4th token: 4 tokens, 3 decode steps, no more.
    assert result.tokens.tolist() == [[1, 2, IM_END, IM_END], [5, 6, 7, ENDOFTEXT]]
    assert len(model.active) == result.decode_steps == 3
    assert result.finished == [True, True]
    assert [result.row(0), result.row(1)] == [[1, 2], [5, 6, 7]]
    # User 0 (slot 0) reached its EOS after 2 steps and takes no step after it.
    assert [bool(a[0, 0]) for a in model.active] == [True, True, False]


def test_prefill_logs_the_active_configuration(logged_configs):
    """Every batch logs the active-configuration line (log_active_config logs it again only when it changes), with the
    decode mode the generator runs."""
    _generate([[1, 2, IM_END]], max_new_tokens=3)
    assert logged_configs == [False]


def test_generate_runs_to_max_while_a_user_is_running():
    model, result = _generate([[1, IM_END], [2, 3, 4, 5, 6, 7]], max_new_tokens=5)
    assert result.tokens.tolist() == [[1, IM_END, IM_END, IM_END, IM_END], [2, 3, 4, 5, 6]]
    assert len(model.active) == result.decode_steps == 4
    assert result.finished == [True, False]
    assert [result.row(0), result.row(1)] == [[1], [2, 3, 4, 5, 6]]


def test_rejects_a_model_without_slots(expect_error):
    """The generator places users on slots: a model built without slot_users=True fails at construction."""
    model = ScriptedModel({})
    model.slots = None
    with expect_error(AssertionError, "slot_users=True"):
        Qwen38FlashNextGenerator(model)


@pytest.mark.parametrize(
    "n_prompts, length, row_split, path",
    [
        (1, 2049, True, "row split"),  # one prompt longer than split_min_tokens (2048): as the server takes it
        (1, 2048, True, "slots"),  # not longer than the threshold
        (2, 4096, True, "slots"),  # more than one user
        (1, 4096, False, "slots"),  # QWEN38_ROW_SPLIT=0
    ],
)
def test_one_long_prompt_takes_the_row_split_as_on_the_server(monkeypatch, n_prompts, length, row_split, path):
    monkeypatch.setenv("QWEN38_ROW_SPLIT", "1" if row_split else "0")
    slots = user_slots(n_prompts, ROWS, COLS)
    model = ScriptedModel({s: [1, 2, 3] for s in slots})
    generator = Qwen38FlashNextGenerator(model, eos_token_ids=(IM_END, ENDOFTEXT))
    result = generator.generate([torch.zeros(length, dtype=torch.long)] * n_prompts, max_new_tokens=3)
    assert generator.last_prefill_path == path
    assert len(model.splits) == (1 if path == "row split" else 0)
    assert result.tokens.tolist() == [[1, 2, 3]] * n_prompts  # decode continues the user either way


def test_the_stored_configuration_has_the_row_split(monkeypatch):
    """generator.active_config() (what the bench stores) is the logged line: with the row split, before tt_metal."""
    monkeypatch.setattr(
        generator_module, "active_config", lambda model, traced: {"traced_decode": "off", "tt_metal": "abc"}
    )
    monkeypatch.setenv("QWEN38_ROW_SPLIT", "0")
    generator = Qwen38FlashNextGenerator(ScriptedModel({0: [1]}), eos_token_ids=(IM_END,))
    assert list(generator.active_config().items()) == [
        ("traced_decode", "off"),
        ("row_split", "off"),
        ("split_min_tokens", 2048),
        ("tt_metal", "abc"),
    ]


def test_generate_picks_decode_tokens_on_device():
    model, result = _generate([[1, 2, 3]], max_new_tokens=3)
    assert model.greedy, "generate reads only the greedy ids of a decode step"
    assert result.tokens.tolist() == [[1, 2, 3]]


@pytest.mark.parametrize("failure_stage", [None, "prepare", "prefill", "decode"])
def test_generator_prefill_cache_startup_order(monkeypatch, failure_stage, expect_error):
    """Reserve decode inputs before prefill capture and release them last on failure."""
    events = []
    model = ScriptedModel({})
    model.slot_prefill_cache_enabled = True

    def record(stage):
        events.append(stage)
        if stage == failure_stage:
            raise RuntimeError(f"{stage} failed")
        return {}

    class RecordingTrace:
        def __init__(self, model):
            self.model = model

        def warm_up_programs(self):
            return record("programs")

        def prepare_capture_inputs(self):
            return record("prepare")

        def capture_all(self):
            return record("decode")

        def release(self):
            events.append("decode_release")

    monkeypatch.setattr(generator_module, "SlotDecodeTrace", RecordingTrace)
    monkeypatch.setattr(model, "warm_up_prefill", lambda: record("prefill"), raising=False)
    monkeypatch.setattr(
        model, "release_slot_prefill_trace_cache", lambda: events.append("prefill_release"), raising=False
    )

    generator = Qwen38FlashNextGenerator(model, eos_token_ids=(IM_END,))

    startup = ["programs", "prepare", "prefill", "decode"]

    if failure_stage is None:
        report = generator.warm_up()
        assert generator.warm_up() is report
        assert events == startup
    else:
        with expect_error(RuntimeError, f"{failure_stage} failed"):
            generator.warm_up()

        expected = startup[: startup.index(failure_stage) + 1]
        assert events == expected + ["prefill_release", "decode_release"]
        assert generator.warm_up_report is None
