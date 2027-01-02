# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The SFT data of ``ttml.jobs`` (templates, providers) and its command line, with an offline word-level
tokenizer."""

from __future__ import annotations

import importlib
import json
import logging
import sys
import uuid
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ttml.jobs import DataSettings, PluginError, TrainingJob, dataset_provider_names, read_config
from ttml.jobs.data import check_dataset_options
from ttml.jobs.sft_data import (
    ALPACA_PROMPT_INTRO,
    ALPACA_PROMPT_INTRO_NO_INPUT,
    IGNORED_INDEX,
    SPLIT_SEED,
    SST2_LABELS,
    SST2_PROMPT_TEMPLATE,
    SST2_RESPONSE_TEMPLATE,
    AlpacaProvider,
    CustomProvider,
    PromptResponseProvider,
    SST2Provider,
    _carve,
    alpaca_prompt,
    resolve_column_mapping,
    tokenize_example,
)

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

WORDS = "Below is an instruction that describes a task . Write response appropriately completes the request ### : \
Instruction Input Response add two numbers 1 2 3 sum of"


@pytest.fixture(autouse=True)
def _isolate_plugin_env(monkeypatch):
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)
    real_eps = metadata.entry_points
    monkeypatch.setattr(
        metadata,
        "entry_points",
        lambda *a, **kw: [] if kw.get("group") == "ttml.jobs.plugins" else real_eps(*a, **kw),
    )


def word_tokenizer():
    """A whitespace word-level tokenizer of a few dozen words, 128 ids at most: no download."""
    vocab = {"<unk>": 0, "<pad>": 1, "</s>": 2, "<s>": 3}
    for word in WORDS.split():
        vocab.setdefault(word, len(vocab))
    model = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    model.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=model, unk_token="<unk>", pad_token="<pad>", eos_token="</s>", bos_token="<s>"
    )


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _data(provider: str, **options) -> DataSettings:
    return DataSettings(provider, batch_size=1, validation_batch_size=1, options=options)


def _stub_checkpoints(tmp_path: Path, monkeypatch):
    from ttml.jobs.checkpoint import Checkpoints, CheckpointSettings

    fake_provider = SimpleNamespace(exports_hf=True, base_model="org/base", tokenizer=None)
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="tt"), {"ok": 1}, fake_provider)
    saved_calls: list[str] = []
    monkeypatch.setattr(ckpts, "_state_io", lambda *_: SimpleNamespace(save=lambda tr, p: saved_calls.append(str(p))))
    return ckpts, saved_calls


def test_the_templates_are_the_inference_contract():
    assert SST2_PROMPT_TEMPLATE.substitute(input="a fine film") == "Review: a fine film\nOutput:"
    assert SST2_RESPONSE_TEMPLATE.substitute(label=SST2_LABELS[0]) == '{"label": "negative"}'
    assert SST2_RESPONSE_TEMPLATE.substitute(label=SST2_LABELS[1]) == '{"label": "positive"}'
    assert alpaca_prompt("Add two numbers", "1 2") == (
        f"{ALPACA_PROMPT_INTRO}\n\n### Instruction:\nAdd two numbers\n\n### Input:\n1 2\n\n### Response:\n"
    )
    expected_no_input = f"{ALPACA_PROMPT_INTRO_NO_INPUT}\n\n### Instruction:\nAdd two numbers\n\n### Response:\n"
    assert alpaca_prompt("Add two numbers", "  ") == expected_no_input
    assert alpaca_prompt("Add two numbers", None) == expected_no_input


def test_each_position_is_labelled_with_the_next_response_token(expect_error):
    """sft_collate_fn scores labels[t] against position t: the label is the next token, not the token itself."""
    tokenizer = word_tokenizer()
    example = tokenize_example(tokenizer, "add two numbers", "3")
    prompt = tokenizer("add two numbers")["input_ids"]
    response = tokenizer("3", add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    assert example["input_ids"] == prompt + response
    # The prompt's last position predicts the response's first token; the EOS position predicts nothing.
    assert example["labels"] == [IGNORED_INDEX] * (len(prompt) - 1) + response + [IGNORED_INDEX]
    ids, labels = example["input_ids"], example["labels"]
    assert all(labels[t] in (IGNORED_INDEX, ids[t + 1]) for t in range(len(ids) - 1))

    with expect_error(ValueError, "zero tokens"):
        tokenize_example(tokenizer, "", "3")

    # Tokenizers with add_eos_token=True must not place an EOS token between prompt and response.
    class _AddEosTokenizer:
        eos_token_id = 2
        add_eos_token = True

        def __call__(self, text, truncation=False, padding=False, add_special_tokens=True):
            ids = [10, 11] if text else []
            if add_special_tokens:
                ids = [3] + ids + [self.eos_token_id]
            return {"input_ids": ids}

    eos_ex = tokenize_example(_AddEosTokenizer(), "hi", "ok")
    assert eos_ex["input_ids"] == [3, 10, 11, 10, 11, 2]
    assert eos_ex["labels"] == [IGNORED_INDEX, IGNORED_INDEX, 10, 11, 2, IGNORED_INDEX]

    # A prompt that only emitted a single auto-EOS token still raises cleanly after stripping.
    class _OnlyEosTokenizer(_AddEosTokenizer):
        def __call__(self, text, truncation=False, padding=False, add_special_tokens=True):
            return {"input_ids": [self.eos_token_id] if add_special_tokens else [10]}

    with expect_error(ValueError, "zero tokens"):
        tokenize_example(_OnlyEosTokenizer(), "", "ok")


@pytest.mark.parametrize(
    "bad_eos, pattern",
    [
        (None, "eos_token_id"),
        (True, "must be an integer"),
        ([1, 2], "must be an integer"),
        (-1, r"must be in \[0,"),
        (2**32, r"must be in \[0,"),
    ],
    ids=["none", "bool", "list", "negative", "above_uint32"],
)
def test_tokenize_example_refuses_bad_eos_token_id(bad_eos, pattern, expect_error):
    with expect_error(ValueError, pattern):
        tokenize_example(SimpleNamespace(eos_token_id=bad_eos), "add", "3")


def test_sst2_and_alpaca_providers_render_metadata_and_guard_rows(expect_error):
    tok = word_tokenizer()
    with expect_error(ValueError, "needs the model's tokenizer"):
        SST2Provider({}, None, 128)

    sst = SST2Provider({}, tok, 128)
    assert sst.metadata() == {"dataset_loader": "SST2"}
    assert sst.prompt_and_response({"sentence": "good", "label": 1}) == (
        "Review: good\nOutput:",
        '{"label": "positive"}',
    )
    with expect_error(ValueError, "null 'sentence'"):
        sst.prompt_and_response({"sentence": None, "label": 1})
    for bad_label in (-1, True, 2):
        with expect_error(ValueError, "invalid 'label'"):
            sst.prompt_and_response({"sentence": "good", "label": bad_label})

    alp = AlpacaProvider({}, tok, 128)
    assert alp.metadata() == {"dataset_loader": "Alpaca"}
    p_none, r_none = alp.prompt_and_response({"instruction": "Add", "input": None, "output": "3"})
    assert "### Input" not in p_none and r_none == "3"
    p_int, _ = alp.prompt_and_response({"instruction": "Add", "input": 123, "output": "3"})
    assert "### Input:\n123\n" in p_int
    with expect_error(ValueError, "null 'instruction'"):
        alp.prompt_and_response({"instruction": None, "output": "3"})
    with expect_error(ValueError, "null 'output'"):
        alp.prompt_and_response({"instruction": "Add", "output": None})


def test_carve_splits_disjointly_with_fixed_seed_and_refuses_empty(expect_error):
    seen_seeds: list[int] = []

    class _FakeDS:
        def __init__(self, items):
            self._items = list(items)

        def __len__(self):
            return len(self._items)

        def shuffle(self, seed):
            seen_seeds.append(seed)
            return self

        def select(self, indices):
            return [self._items[i] for i in indices]

    tr_s, val_s = _carve(_FakeDS(range(10)), 0.2)
    assert seen_seeds == [SPLIT_SEED]
    assert len(tr_s) == 8 and len(val_s) == 2 and set(tr_s) | set(val_s) == set(range(10))
    assert set(tr_s).isdisjoint(val_s)
    with expect_error(ValueError, "empty split"):
        _carve(_FakeDS(range(10)), 0.01)


def test_prompt_response_capping_and_atomic_load_recovery(expect_error):
    """max_<split>_examples caps kept examples (excluding dropped over-length rows); failed _load leaves no partial cache."""
    tok = word_tokenizer()
    short = {"instruction": "add", "output": "3"}
    long_row = {"instruction": " ".join(["add"] * 40), "output": "3"}
    calls = {"raw": 0, "fail_val": True}

    class _StubProvider(PromptResponseProvider):
        def raw_splits(self):
            calls["raw"] += 1
            val = [{"instruction": "FAIL", "output": "3"}, short] if calls["fail_val"] else [short, short, short]
            return [long_row, short, short, short], val

        def prompt_and_response(self, example):
            if example["instruction"] == "FAIL":
                raise RuntimeError("bad validation row")
            return example["instruction"], example["output"]

    prov = _StubProvider({"max_train_examples": 2, "max_validation_examples": 1}, tok, max_sequence_length=16)
    with expect_error(RuntimeError, "bad validation row"):
        prov.train_examples()
    assert prov._train is None, "failed validation load must not cache partial train split"

    calls["fail_val"] = False
    assert len(prov.train_examples()) == 2 and len(prov.validation_examples()) == 1
    assert calls["raw"] == 2
    # Memoized after successful load.
    assert len(prov.train_examples()) == 2 and calls["raw"] == 2


def test_a_custom_file_is_read_through_its_column_mapping(tmp_path, monkeypatch):
    tok = word_tokenizer()
    rows = [{"q": "add two numbers", "ctx": "1 2", "a": "3"}, {"q": "sum of", "ctx": None, "a": "3"}]
    train = _jsonl(tmp_path / "train.jsonl", rows)
    options = {"train_path": str(train), "column_mapping": {"instruction": "q", "input": "ctx", "output": "a"}}
    provider = CustomProvider(options, tok, max_sequence_length=128)
    assert len(provider.train_examples()) == 2 and provider.validation_examples() is None
    assert provider.metadata() == {"dataset_loader": "Alpaca"}

    # Validation split omitting optional input, AND validation split having input when train lacks it.
    tr_with_in = _jsonl(tmp_path / "tr_in.jsonl", [{"instruction": "add two numbers", "input": "1 2", "output": "3"}])
    va_no_in = _jsonl(tmp_path / "va_no_in.jsonl", [{"instruction": "add two numbers", "output": "3"}])
    p1 = CustomProvider({"train_path": str(tr_with_in), "validation_path": str(va_no_in)}, tok, 128)
    assert len(p1.train_examples()) == 1 and len(p1.validation_examples()) == 1

    tr_no_in = _jsonl(tmp_path / "tr_no_in.jsonl", [{"instruction": "add two numbers", "output": "3"}])
    va_with_in = _jsonl(tmp_path / "va_in.jsonl", [{"instruction": "add two numbers", "input": "1 2", "output": "3"}])
    p2 = CustomProvider({"train_path": str(tr_no_in), "validation_path": str(va_with_in)}, tok, 128)
    # Validation row with 'input' must keep its longer "### Input:" prompt rather than silently dropping it.
    assert len(p2.validation_examples()[0]["input_ids"]) > len(p2.train_examples()[0]["input_ids"])

    # Expands `~` and handles literal paths containing glob metacharacters (`[`, `]`).
    bracket_dir = tmp_path / "dir[1]"
    bracket_dir.mkdir()
    bracket_file = _jsonl(
        bracket_dir / "train.jsonl", [{"instruction": "add two numbers", "input": "1 2", "output": "3"}]
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    tilde_prov = CustomProvider({"train_path": "~/dir[1]/train.jsonl"}, tok, max_sequence_length=64)
    assert len(tilde_prov.train_examples()) == 1 and bracket_file.is_file()


def test_custom_provider_reads_csv_and_file_type_override(tmp_path):
    tok = word_tokenizer()
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("instruction,output\nadd two numbers,3\n", encoding="utf-8")
    assert len(CustomProvider({"train_path": str(csv_path)}, tok, 128).train_examples()) == 1
    aliased = _jsonl(tmp_path / "rows.data", [{"instruction": "add two numbers", "output": "3"}])
    assert len(CustomProvider({"train_path": str(aliased), "file_type": "JSONL"}, tok, 128).train_examples()) == 1


@pytest.mark.parametrize(
    "train_rows, val_rows, mapping, pattern",
    [
        ([{"q": "add", "a": "3"}], None, {"instruction": "missing"}, "no dataset columns"),
        ([{"q": "add", "a": "3"}], None, {"instruction": "q"}, r"needs \['output'\]"),
        (
            [{"instruction": "add", "output": "3"}],
            [{"instruction": "add"}],
            None,
            r"missing required columns \['output'\]",
        ),
        ([{"instruction": None, "output": "3"}], None, None, "null instruction"),
        ([{"instruction": "add", "output": None}], None, None, "null output"),
    ],
    ids=["missing_mapped_col", "unmapped_required", "val_missing_required", "null_instruction", "null_output"],
)
def test_custom_provider_refuses_bad_columns_and_null_rows(
    tmp_path, train_rows, val_rows, mapping, pattern, expect_error
):
    opts: dict = {"train_path": str(_jsonl(tmp_path / "train.jsonl", train_rows))}
    if val_rows is not None:
        opts["validation_path"] = str(_jsonl(tmp_path / "val.jsonl", val_rows))
    if mapping is not None:
        opts["column_mapping"] = mapping
    with expect_error(ValueError, pattern):
        CustomProvider(opts, word_tokenizer(), 128).train_examples()


def test_resolve_column_mapping_refuses_unknown_template_and_field(expect_error):
    with expect_error(ValueError, "is not one of"):
        resolve_column_mapping("chatml", None, {"instruction", "output"})
    with expect_error(ValueError, r"reads no \['bogus'\]"):
        resolve_column_mapping("Alpaca", {"bogus": "q"}, {"instruction", "output"})


def test_examples_longer_than_the_model_takes_are_dropped(tmp_path, caplog):
    rows = [{"instruction": "add two numbers", "output": "3"}]
    provider = CustomProvider({"train_path": str(_jsonl(tmp_path / "t.jsonl", rows))}, word_tokenizer(), 8)
    with caplog.at_level(logging.WARNING, logger="ttml.jobs.sft_data"):
        assert provider.train_examples() == []
    assert (
        "custom data: dropped 1 of the 1 train examples read, longer than transformer_config.max_sequence_length "
        "(8 tokens)" in caplog.text
    )


def test_the_providers_are_registered():
    assert {"sst2", "alpaca", "custom"} <= set(dataset_provider_names())


@pytest.mark.parametrize(
    "data, message",
    [
        (
            _data("sst2", max_validation_exmaples=64),
            r"options\.max_validation_exmaples: Extra inputs are not permitted \(it takes max_train_examples, "
            r"max_validation_examples\)",
        ),
        (_data("sst2", max_train_examples=True), r"options\.max_train_examples"),
        (_data("custom", train_path="json"), r"options: the train file's extension is not a type the custom data"),
        (_data("custom", train_path="t.jsonl", template="chatml"), r"options\.template: 'chatml' is not one of"),
        (_data("custom", train_path="t.xlsx"), r"options: the train file's extension is not a type the custom data"),
        (_data("custom", train_path="t.jsonl", file_type="xml"), r"options: file_type 'xml' is not a type"),
        (_data("custom", train_path="t.jsonl", file_type="   "), r"options\.file_type"),
        (_data("custom", train_path="t.jsonl", validation_path="   "), r"options\.validation_path"),
        (
            _data("custom", train_path="t.jsonl", validation_path="v.xlsx"),
            r"options: the validation file's extension is not a type",
        ),
        (_data("custom", train_path="t.jsonl", column_mapping={"instruction": "   "}), r"options\.column_mapping"),
        (
            _data("custom", train_path="t.jsonl", column_mapping={"instrction": "q"}),
            r"options: column_mapping: .*reads no \['instrction'\]",
        ),
    ],
    ids=[
        "unknown_key",
        "bool_limit",
        "no_extension",
        "unknown_template",
        "unknown_train_ext",
        "unknown_file_type",
        "blank_file_type",
        "blank_validation_path",
        "unknown_val_ext",
        "blank_column_mapping_val",
        "unknown_column_mapping_field",
    ],
)
def test_the_data_options_are_checked(data, message, expect_error):
    with expect_error(ValueError, f"training_config.sft_config.data.{message}"):
        check_dataset_options(data)


def test_the_custom_data_takes_its_type_and_template_in_any_case():
    """As a request names them: tt-inference-server passes them on as given."""
    prov = CustomProvider(
        {"train_path": "train.data", "file_type": "JSONL", "template": "Alpaca"}, word_tokenizer(), 64
    )
    assert prov.settings.file_type == "jsonl" and prov.settings.template == "alpaca"
    assert prov.settings.reader_for("train.data") == "json" and prov.dataset_loader == "Alpaca"


def test_misspelled_data_options_are_refused_before_the_model_is_fetched(tmp_path, expect_error):
    config = {
        "training_config": {
            # The hf model provider would refuse it (no such directory) if it ran before the data's options are checked.
            "model_source": str(tmp_path / "not-fetched"),
            "max_steps": 1,
            "optimizer": {"type": "AdamW", "lr": 1.0e-4},
            "sft_config": {"data": {"provider": "sst2", "options": {"max_validation_exmaples": 64}}},
        },
    }
    with expect_error(ValueError, "data.options.max_validation_exmaples: Extra inputs are not permitted"):
        TrainingJob().setup(config)


@pytest.mark.parametrize(
    "bad_meta, pat",
    [
        (["bad"], "must return a mapping"),
        ([], "must return a mapping"),
        ("", "must return a mapping"),
        (0, "must return a mapping"),
        (False, "must return a mapping"),
        ({"bad": float("nan")}, "not finite"),
        ({1: "a"}, "would turn into a string"),
    ],
    ids=["list", "empty_list", "empty_str", "zero", "false", "nan", "int_key"],
)
def test_dataset_metadata_refuses_invalid_payloads_before_saving_state(
    tmp_path, monkeypatch, bad_meta, pat, expect_error
):
    from ttml.jobs.checkpoint import TRAINER_STATE

    ckpts, saved_calls = _stub_checkpoints(tmp_path, monkeypatch)
    ckpts.dataset = SimpleNamespace(metadata=lambda: bad_meta)
    with expect_error(ValueError, pat):
        ckpts.save(SimpleNamespace(step=1, epoch=0))
    assert saved_calls == [], f"must not save weights/state on invalid metadata {bad_meta!r}"
    assert not (tmp_path / "ckpt-step-1" / TRAINER_STATE).exists()


def test_dataset_metadata_written_before_trainer_state_and_cleaned_on_overwrite(tmp_path, monkeypatch, expect_error):
    """dataset_metadata.json is written before trainer_state.json and absent when overwritten without metadata."""
    import ttml.jobs.checkpoint as ckpt_mod
    from ttml.jobs.checkpoint import DATASET_METADATA, TRAINER_STATE

    ckpts, saved_calls = _stub_checkpoints(tmp_path, monkeypatch)
    meta_path = tmp_path / "ckpt-step-2" / DATASET_METADATA

    # Failing while writing dataset_metadata.json must leave no trainer_state.json commit marker.
    real_write = ckpt_mod._write_json_atomic
    written: list[str] = []

    def _fail_on_meta(path: Path, payload: dict) -> None:
        written.append(path.name)
        if path.name == DATASET_METADATA:
            raise OSError("meta write failed")
        real_write(path, payload)

    monkeypatch.setattr(ckpt_mod, "_write_json_atomic", _fail_on_meta)
    ckpts.dataset = SimpleNamespace(metadata=lambda: {"dataset_loader": "SST2"})
    with expect_error(OSError, "meta write failed"):
        ckpts.save(SimpleNamespace(step=1, epoch=0))
    assert written == [DATASET_METADATA]
    assert not (tmp_path / "ckpt-step-1" / TRAINER_STATE).exists()
    monkeypatch.setattr(ckpt_mod, "_write_json_atomic", real_write)

    # Valid metadata writes dataset_metadata.json alongside trainer_state.json.
    ckpts.save(SimpleNamespace(step=2, epoch=0))
    assert json.loads(meta_path.read_text(encoding="utf-8")) == {"dataset_loader": "SST2"}

    # Overwriting step 2 with no metadata (or empty {}) removes stale dataset_metadata.json.
    for empty_meta in (None, {}):
        ckpts.dataset = SimpleNamespace(metadata=lambda: {"dataset_loader": "SST2"})
        ckpts.save(SimpleNamespace(step=2, epoch=0))
        ckpts.dataset = SimpleNamespace(metadata=lambda m=empty_meta: m)
        ckpts.save(SimpleNamespace(step=2, epoch=0))
        assert not meta_path.exists()

    # Symlink at dataset_metadata.json is replaced atomically (never written through) and dangling symlinks removed.
    ext_target = tmp_path / "external_meta.json"
    ext_target.write_text('{"keep": true}', encoding="utf-8")
    meta_path.symlink_to(ext_target)
    ckpts.dataset = SimpleNamespace(metadata=lambda: {"dataset_loader": "Alpaca"})
    ckpts.save(SimpleNamespace(step=2, epoch=0))
    assert not meta_path.is_symlink() and json.loads(meta_path.read_text()) == {"dataset_loader": "Alpaca"}
    assert json.loads(ext_target.read_text()) == {"keep": True}

    meta_path.unlink()
    meta_path.symlink_to(tmp_path / "nonexistent_target.json")
    ckpts.dataset = SimpleNamespace(metadata=lambda: None)
    ckpts.save(SimpleNamespace(step=2, epoch=0))
    assert not meta_path.is_symlink() and not meta_path.exists()

    # Existing directory at dataset_metadata.json is refused before writing state.
    saved_calls.clear()
    (tmp_path / "ckpt-step-3" / DATASET_METADATA).mkdir(parents=True)
    with expect_error(ValueError, "exists and is a directory"):
        ckpts.save(SimpleNamespace(step=3, epoch=0))
    assert saved_calls == []

    # Failed overwrite invalidates the prior trainer_state.json commit marker so a mixed checkpoint is never complete.
    monkeypatch.setattr(
        ckpts, "_state_io", lambda *_: SimpleNamespace(save=lambda tr, p: (_ for _ in ()).throw(OSError("disk full")))
    )
    assert (tmp_path / "ckpt-step-2" / TRAINER_STATE).is_file()
    with expect_error(OSError, "disk full"):
        ckpts.save(SimpleNamespace(step=2, epoch=0))
    assert not (tmp_path / "ckpt-step-2" / TRAINER_STATE).exists()


def test_sft_strategy_prepare_validates_and_attaches_dataset_metadata(tmp_path, expect_error):
    from jobs_test_helpers import job_config, refused_before_device, restore_registries, snapshot_registries
    from ttml.jobs import EmptyOptions, register_model_provider
    from ttml.jobs.strategies import get_strategy

    saved_regs = snapshot_registries()
    try:
        register_model_provider(
            "meta_stub_model",
            type(
                "M",
                (),
                {
                    "Options": EmptyOptions,
                    "exports_hf": False,
                    "base_model": None,
                    "tokenizer": None,
                    "__init__": lambda s, *a: None,
                },
            ),
        )
        cfg = job_config(out=tmp_path / "prep_meta", fmt="tt", lora=False)
        cfg["training_config"]["sft_config"]["model"] = {"provider": "meta_stub_model"}
        rows = [{"input_ids": [1, 2], "labels": [1, 2]}] * 2

        bad_ds = SimpleNamespace(
            train_examples=lambda: rows, validation_examples=lambda: None, metadata=lambda: {"bad": float("nan")}
        )
        refused_before_device(cfg, ValueError, "not finite", expect_error, dataset=bad_ds)

        non_callable_ds = SimpleNamespace(
            train_examples=lambda: rows, validation_examples=lambda: None, metadata={"dataset_loader": "SST2"}
        )
        refused_before_device(cfg, TypeError, "must be callable or None", expect_error, dataset=non_callable_ds)

        good_ds = SimpleNamespace(
            train_examples=lambda: rows, validation_examples=lambda: None, metadata=lambda: {"dataset_loader": "SST2"}
        )
        prep = get_strategy("sft").prepare(read_config(cfg, has_dataset=True), dataset=good_ds)
        assert prep.checkpoints is not None and prep.checkpoints.dataset is good_ds
    finally:
        restore_registries(saved_regs)


def test_the_shipped_recipe_is_a_valid_config():
    recipe = Path(__file__).resolve().parents[2] / "configs" / "training_configs" / "sft_llama_3_2_1b_sst2_lora.yaml"
    config = read_config(yaml.safe_load(recipe.read_text()))
    assert config.model.lora.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert (config.run.max_steps, config.run.eval_interval, config.checkpoint.every) == (30, 10, 10)
    assert (config.data.provider, config.checkpoint.format, config.model.max_sequence_length) == ("sst2", "peft", 64)
    check_dataset_options(config.data)


def test_cli_load_config_expands_env_applies_overrides_and_refuses_bad_inputs(tmp_path, monkeypatch, expect_error):
    from ttml.jobs.__main__ import load_config

    monkeypatch.delenv("TT_METAL_RUNTIME_ROOT", raising=False)
    monkeypatch.setenv("TEST_CLI_MODEL", "org/expanded")
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text("training_config:\n  model_source: ${TEST_CLI_MODEL}\n  num_epochs: 3\n", encoding="utf-8")
    loaded = load_config(str(cfg_p), max_steps=5, output_dir=str(tmp_path / "o"))
    assert loaded["training_config"]["model_source"] == "org/expanded"
    assert loaded["training_config"]["max_steps"] == 5 and "num_epochs" not in loaded["training_config"]
    assert loaded["training_config"]["checkpoint_dir"] == str(tmp_path / "o")

    null_p = tmp_path / "null.yaml"
    null_p.write_text("training_config: null\n", encoding="utf-8")
    assert load_config(str(null_p))["training_config"] == {}
    empty_p = tmp_path / "empty.yaml"
    empty_p.write_text("", encoding="utf-8")
    assert load_config(str(empty_p))["training_config"] == {}

    list_p = tmp_path / "list.yaml"
    list_p.write_text("- 1\n- 2\n", encoding="utf-8")
    with expect_error(ValueError, "must contain a YAML mapping"):
        load_config(str(list_p))
    bad_tc = tmp_path / "bad_tc.yaml"
    bad_tc.write_text("training_config: [1]\n", encoding="utf-8")
    with expect_error(ValueError, "training_config .* must be a mapping"):
        load_config(str(bad_tc))
    with expect_error(ValueError, "--max-steps must be positive"):
        load_config(str(cfg_p), max_steps=0)
    with expect_error(ValueError, "--output-dir must be a non-empty"):
        load_config(str(cfg_p), output_dir="   ")


def test_cli_progress_formats_step_eval_save_and_error_events(capsys):
    from ttml.jobs.__main__ import Progress

    prog = Progress("tiny")
    prog.on_train_begin(SimpleNamespace())
    prog.on_step_end(SimpleNamespace(), 1, loss=0.5, lr=1e-3)
    prog.on_eval_end(SimpleNamespace(), 1, None)
    prog.on_eval_end(SimpleNamespace(), 1, 0.25)
    prog.on_save(SimpleNamespace(), 1, "/tmp/ckpt")
    prog.on_setup_error(None, RuntimeError("bad setup"))
    prog.on_train_error(None, RuntimeError("bad train"))
    captured = capsys.readouterr()
    assert "training tiny" in captured.out
    assert "step 1  loss 0.5000  lr 1.00e-03" in captured.out
    assert "step 1  validation loss 0.2500" in captured.out
    assert "step 1  saved /tmp/ckpt" in captured.out
    assert "setup failed: bad setup" in captured.err and "training failed: bad train" in captured.err

    # Dict and metrics= payloads from specialized trainers.
    prog = Progress("demo")
    fake_tr = SimpleNamespace(config=SimpleNamespace(max_steps=4))
    prog.on_step_end(fake_tr, 1, {"train_loss": 0.9, "lr": 1e-4})
    prog.on_step_end(fake_tr, 2, metrics={"loss": 0.5})
    prog_out = capsys.readouterr().out
    assert "step 1/4  loss 0.9000  lr 1.00e-04" in prog_out
    assert "step 2/4  loss 0.5000" in prog_out


def test_cli_main_cleans_up_on_error_and_loads_plugins_first(tmp_path, monkeypatch, expect_error):
    from ttml.jobs.__main__ import main

    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text("training_config: {}\n", encoding="utf-8")
    cleaned: list[bool] = []

    class _FailSetupJob:
        def __init__(self, callbacks):
            self.callbacks = callbacks

        def setup(self, cfg):
            raise RuntimeError("setup boom")

        def train(self):
            raise AssertionError

        def cleanup(self):
            cleaned.append(True)

    monkeypatch.setattr("ttml.jobs.__main__.TrainingJob", _FailSetupJob)
    with expect_error(RuntimeError, "setup boom"):
        main([str(cfg_p)])
    assert cleaned == [True]

    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "broken_bringup.py").write_text("raise ImportError('not on this machine')\n", encoding="utf-8")
    importlib.invalidate_caches()
    try:
        with expect_error(PluginError, "not 'module:function'"):
            main([str(tmp_path / "unread.yaml"), "--plugin", "broken_bringup:register"])
        with expect_error(PluginError, "plug-in 'broken_bringup' .* failed to load: not on this machine"):
            main([str(tmp_path / "unread.yaml"), "--plugin", "broken_bringup"])
    finally:
        sys.modules.pop("broken_bringup", None)
        sys.path_importer_cache.pop(str(tmp_path), None)


def test_the_command_line_forwards_overrides_and_runs_training_job(tmp_path, monkeypatch, capsys):
    """CLI forwarding covering --plugin, --preset, --max-steps, --output-dir, and custom data."""
    from jobs_test_helpers import restore_registries, snapshot_registries
    from ttml.jobs.__main__ import main

    rows = [{"instruction": "add two numbers", "input": f"{i} 2", "output": "3"} for i in (1, 2, 3)]
    train = _jsonl(tmp_path / "train.jsonl", rows)
    preset_name = f"test/{uuid.uuid4().hex[:8]}"
    preset = {
        "preset": {"name": preset_name, "model": "org/base", "strategy": "sft", "method": "lora"},
        "device": {"type": "p150", "mesh_shape": [1, 1]},
        "limits": {
            "general": {"max_sequence_length": 64},
            "model": {"lora": {"max_rank": 4, "target_modules": ["q_proj"]}},
        },
        "components": {
            "model": {"provider": "hf"},
            "optimizer": {"type": "AdamW"},
            "loss": {"type": "cross_entropy"},
        },
    }
    preset_path = tmp_path / "preset.yaml"
    preset_path.write_text(yaml.safe_dump(preset), encoding="utf-8")
    plugin_name = f"bringup_{uuid.uuid4().hex[:8]}"
    (tmp_path / f"{plugin_name}.py").write_text(
        "from ttml.jobs import register_preset, register_trainable_model\n"
        "register_trainable_model({'id': 'org/base'})\n"
        f"register_preset({str(preset_path)!r})\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = {
        "training_config": {
            "model_source": "org/base",
            "batch_size": 2,
            "max_steps": 3,
            "checkpoint_dir": str(tmp_path / "unused"),
            "optimizer": {"lr": 1.0e-4},
            "sft_config": {
                "lora": {"r": 4, "alpha": 8, "target_modules": ["q_proj"]},
                "data": {"provider": "custom", "options": {"train_path": str(train), "validation_path": str(train)}},
                "checkpoint": {"format": "peft"},
            },
        },
        "transformer_config": {"max_sequence_length": 64},
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    seen: dict = {}

    class _StubJob:
        def __init__(self, callbacks):
            self.callbacks = callbacks

        def setup(self, cfg):
            seen["parsed"] = read_config(cfg)
            check_dataset_options(seen["parsed"].data)
            seen["provider"] = CustomProvider(seen["parsed"].data.options, word_tokenizer(), 64)

        def train(self):
            tr = SimpleNamespace(config=SimpleNamespace(max_steps=seen["parsed"].run.max_steps))
            for cb in self.callbacks:
                cb.on_train_begin(tr)
                cb.on_step_end(tr, 2, loss=0.4, lr=1e-4)
                cb.on_eval_end(tr, 2, 0.3)

        def cleanup(self):
            seen["cleaned"] = True

    monkeypatch.setattr("ttml.jobs.__main__.TrainingJob", _StubJob)
    saved = snapshot_registries()
    try:
        assert (
            main(
                [
                    str(path),
                    "--preset",
                    preset_name,
                    "--plugin",
                    plugin_name,
                    "--max-steps",
                    "2",
                    "--output-dir",
                    str(tmp_path / "out"),
                ]
            )
            == 0
        )
    finally:
        restore_registries(saved)
        sys.modules.pop(plugin_name, None)
        sys.path_importer_cache.pop(str(tmp_path), None)
    assert seen["parsed"].run.max_steps == 2
    assert seen["parsed"].checkpoint.output_dir == str(tmp_path / "out")
    assert seen["parsed"].optimizer["type"] == "AdamW"
    assert seen["provider"].metadata() == {"dataset_loader": "Alpaca"}
    assert len(seen["provider"].train_examples()) == 3
    assert seen["cleaned"] is True
    out = capsys.readouterr().out
    assert "step 2/2" in out and "validation loss 0.3000" in out
