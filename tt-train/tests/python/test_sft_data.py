# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The SFT data of ``ttml.jobs`` (templates, providers) and its command line, with an offline word-level
tokenizer."""

from __future__ import annotations

import importlib
import json
import logging
import math
import sys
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


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    """``TrainingJob`` opens and closes its own device: start and end the module with none open."""
    release_metal_env()
    yield
    release_metal_env()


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
    for bad_eos, pattern in [
        (None, "eos_token_id"),
        (True, "must be an integer"),
        ([1, 2], "must be an integer"),
        (-1, r"must be in \[0,"),
        (2**32, r"must be in \[0,"),
    ]:
        with expect_error(ValueError, pattern):
            tokenize_example(SimpleNamespace(eos_token_id=bad_eos), "add", "3")


def test_sst2_and_alpaca_providers_render_and_guard_rows(expect_error):
    tok = word_tokenizer()
    with expect_error(ValueError, "needs the model's tokenizer"):
        SST2Provider({}, None, 128)

    sst = SST2Provider({}, tok, 128)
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


def test_a_custom_file_is_read_through_its_column_mapping(tmp_path, expect_error):
    tok = word_tokenizer()
    rows = [{"q": "add two numbers", "ctx": "1 2", "a": "3"}, {"q": "sum of", "ctx": None, "a": "3"}]
    train = _jsonl(tmp_path / "train.jsonl", rows)
    options = {"train_path": str(train), "column_mapping": {"instruction": "q", "input": "ctx", "output": "a"}}
    provider = CustomProvider(options, tok, max_sequence_length=128)
    examples = provider.train_examples()
    assert len(examples) == 2 and provider.validation_examples() is None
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

    # Runtime file_type override + CSV file reading.
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("instruction,output\nadd two numbers,3\n", encoding="utf-8")
    assert len(CustomProvider({"train_path": str(csv_path)}, tok, 128).train_examples()) == 1
    aliased = _jsonl(tmp_path / "rows.data", [{"instruction": "add two numbers", "output": "3"}])
    assert len(CustomProvider({"train_path": str(aliased), "file_type": "JSONL"}, tok, 128).train_examples()) == 1

    # Column-mapping & null-row refusals.
    with expect_error(ValueError, "no dataset columns"):
        CustomProvider({**options, "column_mapping": {"instruction": "missing"}}, tok, 128).train_examples()
    with expect_error(ValueError, r"needs \['output'\]"):
        CustomProvider({**options, "column_mapping": {"instruction": "q"}}, tok, 128).train_examples()
    with expect_error(ValueError, "is not one of"):
        resolve_column_mapping("chatml", None, {"instruction", "output"})
    with expect_error(ValueError, r"reads no \['bogus'\]"):
        resolve_column_mapping("alpaca", {"bogus": "q"}, {"instruction", "output"})

    bad_val_cols = _jsonl(tmp_path / "bad_val.jsonl", [{"instruction": "add two numbers"}])
    with expect_error(ValueError, r"missing required columns \['output'\]"):
        CustomProvider({"train_path": str(tr_no_in), "validation_path": str(bad_val_cols)}, tok, 128).train_examples()
    for bad_row, field in [
        ({"instruction": None, "output": "3"}, "null instruction"),
        ({"instruction": "add two numbers", "output": None}, "null output"),
    ]:
        bad_p = _jsonl(tmp_path / f"{field.replace(' ', '_')}.jsonl", [bad_row])
        with expect_error(ValueError, field):
            CustomProvider({"train_path": str(bad_p)}, tok, 128).train_examples()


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
        (_data("sst2", max_train_examples=0), r"options\.max_train_examples: Input should be greater than 0"),
        (_data("sst2", max_train_examples=True), r"options\.max_train_examples"),
        (_data("alpaca", validation_ratio=1.5), r"options\.validation_ratio: Input should be less than 1"),
        (_data("custom"), r"options\.train_path: Field required"),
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
        "out_of_range",
        "bool_limit",
        "alpaca_ratio",
        "custom_without_its_file",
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


def test_dataset_metadata_written_validated_and_cleaned_on_overwrite(tmp_path, monkeypatch, expect_error):
    """dataset_metadata.json is validated before writing weights/state, written before trainer_state.json, and unlinked
    when overwritten by a run with no metadata."""
    from ttml.jobs.checkpoint import DATASET_METADATA, TRAINER_STATE, Checkpoints, CheckpointSettings

    fake_provider = SimpleNamespace(exports_hf=True, base_model="org/base", tokenizer=None)
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="tt"), {"ok": 1}, fake_provider)
    saved_calls: list[str] = []
    monkeypatch.setattr(ckpts, "_state_io", lambda *_: SimpleNamespace(save=lambda tr, p: saved_calls.append(str(p))))

    # Non-mapping (including falsy [], "", 0, False) and non-JSON metadata fail BEFORE _state_io().save() runs.
    for bad_meta, pat in [
        (["bad"], "must return a mapping"),
        ([], "must return a mapping"),
        ("", "must return a mapping"),
        (0, "must return a mapping"),
        (False, "must return a mapping"),
        ({"bad": float("nan")}, "not finite"),
        ({1: "a"}, "would turn into a string"),
    ]:
        ckpts.dataset = SimpleNamespace(metadata=lambda m=bad_meta: m)
        with expect_error(ValueError, pat):
            ckpts.save(SimpleNamespace(step=1, epoch=0))
        assert saved_calls == [], f"must not save weights/state on invalid metadata {bad_meta!r}"
        assert not (tmp_path / "ckpt-step-1" / TRAINER_STATE).exists()

    # Valid metadata writes dataset_metadata.json alongside trainer_state.json.
    ckpts.dataset = SimpleNamespace(metadata=lambda: {"dataset_loader": "SST2"})
    ckpts.save(SimpleNamespace(step=2, epoch=0))
    meta_path = tmp_path / "ckpt-step-2" / DATASET_METADATA
    assert json.loads(meta_path.read_text(encoding="utf-8")) == {"dataset_loader": "SST2"}

    # Overwriting step 2 with no metadata (or empty {}) unlinks stale dataset_metadata.json.
    ckpts.dataset = SimpleNamespace(metadata=lambda: None)
    ckpts.save(SimpleNamespace(step=2, epoch=0))
    assert not meta_path.exists()

    ckpts.dataset = SimpleNamespace(metadata=lambda: {"dataset_loader": "SST2"})
    ckpts.save(SimpleNamespace(step=2, epoch=0))
    ckpts.dataset = SimpleNamespace(metadata=lambda: {})
    ckpts.save(SimpleNamespace(step=2, epoch=0))
    assert not meta_path.exists()

    # Symlink at dataset_metadata.json is replaced atomically (never written through) and dangling symlinks unlinked.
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

    # SFTStrategy.prepare() rejects invalid dataset.metadata() pre-device before opening a mesh.
    from jobs_test_helpers import job_config, refused_before_device, restore_registries, snapshot_registries
    from ttml.jobs import EmptyOptions, register_model_provider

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
        bad_ds = SimpleNamespace(
            train_examples=lambda: [{"input_ids": [1, 2], "labels": [1, 2]}] * 2,
            validation_examples=lambda: None,
            metadata=lambda: {"bad": float("nan")},
        )
        bad_meta_cfg = job_config(out=tmp_path / "prep_meta", fmt="tt", lora=False)
        bad_meta_cfg["training_config"]["sft_config"]["model"] = {"provider": "meta_stub_model"}
        refused_before_device(bad_meta_cfg, ValueError, "not finite", expect_error, dataset=bad_ds)
        non_callable_ds = SimpleNamespace(
            train_examples=lambda: [{"input_ids": [1, 2], "labels": [1, 2]}] * 2,
            validation_examples=lambda: None,
            metadata={"dataset_loader": "SST2"},
        )
        refused_before_device(
            bad_meta_cfg, TypeError, "must be callable or None", expect_error, dataset=non_callable_ds
        )

        # Valid in-memory dataset= provider is attached to prepared.checkpoints.dataset so save() writes metadata.
        from ttml.jobs.strategies import get_strategy

        good_ds = SimpleNamespace(
            train_examples=lambda: [{"input_ids": [1, 2], "labels": [1, 2]}] * 2,
            validation_examples=lambda: None,
            metadata=lambda: {"dataset_loader": "SST2"},
        )
        prep_good = get_strategy("sft").prepare(read_config(bad_meta_cfg), dataset=good_ds)
        assert prep_good.checkpoints is not None and prep_good.checkpoints.dataset is good_ds
    finally:
        restore_registries(saved_regs)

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


def test_the_shipped_recipe_is_a_valid_config():
    recipe = Path(__file__).resolve().parents[2] / "configs" / "training_configs" / "sft_llama_3_2_1b_sst2_lora.yaml"
    config = read_config(yaml.safe_load(recipe.read_text()))
    assert config.model.lora.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert (config.run.max_steps, config.run.eval_interval, config.checkpoint.every) == (30, 10, 10)
    assert (config.data.provider, config.checkpoint.format, config.model.max_sequence_length) == ("sst2", "peft", 64)
    check_dataset_options(config.data)


def test_cli_load_config_progress_and_cleanup_on_error(tmp_path, monkeypatch, capsys, expect_error):
    from ttml.jobs.__main__ import Progress, load_config, main

    # Works without TT_METAL_RUNTIME_ROOT, expands ${VAR}, drops num_epochs on --max-steps, and handles null/empty YAML.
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

    # Progress hooks handle missing config.max_steps, keyword loss/lr, eval_loss=None, and stderr error hooks.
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

    # main() always runs job.cleanup() when setup() fails, and loads --plugin first.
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

    # CustomProvider expands `~` and handles literal paths containing glob metacharacters (`[`, `]`).
    bracket_dir = tmp_path / "dir[1]"
    bracket_dir.mkdir()
    bracket_file = _jsonl(
        bracket_dir / "train.jsonl", [{"instruction": "add two numbers", "input": "1 2", "output": "3"}]
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    tilde_prov = CustomProvider({"train_path": "~/dir[1]/train.jsonl"}, word_tokenizer(), max_sequence_length=64)
    assert len(tilde_prov.train_examples()) == 1 and bracket_file.is_file()

    # Progress.on_step_end handles specialized-trainer dict and metrics= payloads and formats loss/lr cleanly.
    from ttml.jobs.__main__ import Progress

    prog = Progress("demo")
    fake_tr = SimpleNamespace(config=SimpleNamespace(max_steps=4))
    capsys.readouterr()
    prog.on_step_end(fake_tr, 1, {"train_loss": 0.9, "lr": 1e-4})
    prog.on_step_end(fake_tr, 2, metrics={"loss": 0.5})
    prog_out = capsys.readouterr().out
    assert "step 1/4  loss 0.9000  lr 1.00e-04" in prog_out
    assert "step 2/4  loss 0.5000" in prog_out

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


@pytest.mark.requires_device
def test_the_command_line_runs_a_config(tmp_path, capsys):
    from llama_safetensors_helpers import hf_llama
    from ttml.jobs.__main__ import main

    model_dir = tmp_path / "model"
    hf_llama(model_dir, tied=False)
    word_tokenizer().save_pretrained(model_dir)
    rows = [{"instruction": "add two numbers", "input": f"{i} 2", "output": "3"} for i in (1, 2, 3)] * 4
    train = _jsonl(tmp_path / "train.jsonl", rows)
    config = {
        "training_config": {
            "model_source": str(model_dir),
            "batch_size": 2,
            "max_steps": 3,
            "checkpoint_dir": str(tmp_path / "unused"),
            "optimizer": {"type": "AdamW", "lr": 1.0e-4},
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
    assert main([str(path), "--max-steps", "2", "--output-dir", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "step 2/2" in out and "validation loss" in out
    assert not (tmp_path / "unused").exists(), "--output-dir must override checkpoint_dir"
    checkpoint = tmp_path / "out" / "ckpt-step-2"
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    assert math.isfinite(state["train_loss"]) and state["train_loss"] > 0
    assert math.isfinite(state["val_loss"]) and state["val_loss"] > 0
    assert json.loads((checkpoint / "dataset_metadata.json").read_text()) == {"dataset_loader": "Alpaca"}
    assert (checkpoint / "adapter_model.safetensors").is_file()
