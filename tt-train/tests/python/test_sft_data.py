# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The SFT data of ``ttml.jobs`` (templates, providers) and its command line, with an offline word-level
tokenizer."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import yaml

from ttml.jobs import DataSettings, PluginError, TrainingJob, dataset_provider_names, read_config
from ttml.jobs.data import check_dataset_options
from ttml.jobs.sft_data import (
    IGNORED_INDEX,
    CustomProvider,
    alpaca_prompt,
    SST2_LABELS,
    SST2_PROMPT_TEMPLATE,
    SST2_RESPONSE_TEMPLATE,
    tokenize_example,
)

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

WORDS = "Below is an instruction that describes a task . Write response appropriately completes the request ### : \
Instruction Input Response add two numbers 1 2 3 sum of"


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


def test_the_templates_are_the_inference_contract():
    assert SST2_PROMPT_TEMPLATE.substitute(input="a fine film") == "Review: a fine film\nOutput:"
    assert SST2_RESPONSE_TEMPLATE.substitute(label=SST2_LABELS[1]) == '{"label": "positive"}'
    assert alpaca_prompt("Add two numbers", "1 2").endswith("### Input:\n1 2\n\n### Response:\n")
    assert "### Input" not in alpaca_prompt("Add two numbers", "  ")


def test_each_position_is_labelled_with_the_next_response_token():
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


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_a_custom_file_is_read_through_its_column_mapping(tmp_path, expect_error):
    rows = [{"q": "add two numbers", "ctx": "1 2", "a": "3"}, {"q": "sum of", "ctx": None, "a": "3"}]
    train = _jsonl(tmp_path / "train.jsonl", rows)
    options = {"train_path": str(train), "column_mapping": {"instruction": "q", "input": "ctx", "output": "a"}}
    provider = CustomProvider(options, word_tokenizer(), max_sequence_length=128)
    examples = provider.train_examples()
    assert len(examples) == 2 and provider.validation_examples() is None
    assert provider.metadata() == {"dataset_loader": "Alpaca"}
    with expect_error(ValueError, "no dataset columns"):
        CustomProvider(
            {**options, "column_mapping": {"instruction": "missing"}}, word_tokenizer(), 128
        ).train_examples()
    with expect_error(ValueError, "needs \\['output'\\]"):
        CustomProvider({**options, "column_mapping": {"instruction": "q"}}, word_tokenizer(), 128).train_examples()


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


def _data(provider: str, **options) -> DataSettings:
    return DataSettings(provider, batch_size=1, validation_batch_size=1, options=options)


@pytest.mark.parametrize(
    "data, message",
    [
        (
            _data("sst2", max_validation_exmaples=64),
            r"options\.max_validation_exmaples: Extra inputs are not permitted \(it takes max_train_examples, "
            r"max_validation_examples\)",
        ),
        (_data("sst2", max_train_examples=0), r"options\.max_train_examples: Input should be greater than 0"),
        (_data("alpaca", validation_ratio=1.5), r"options\.validation_ratio: Input should be less than 1"),
        (_data("custom"), r"options\.train_path: Field required"),
        (_data("custom", train_path="t.jsonl", template="chatml"), r"options\.template: 'chatml' is not one of"),
        (_data("custom", train_path="t.xlsx"), r"options: the train file's extension is not a type the custom data"),
    ],
    ids=["unknown_key", "out_of_range", "alpaca_ratio", "custom_without_its_file", "unknown_template", "unknown_type"],
)
def test_the_data_options_are_checked(data, message, expect_error):
    with expect_error(ValueError, f"training_config.sft_config.data.{message}"):
        check_dataset_options(data)


def test_the_custom_data_takes_its_type_and_template_in_any_case():
    """As a request names them: tt-inference-server passes them on as given."""
    check_dataset_options(_data("custom", train_path="train.data", file_type="JSONL", template="Alpaca"))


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


def test_the_shipped_recipe_is_a_valid_config():
    recipe = Path(__file__).resolve().parents[2] / "configs" / "training_configs" / "sft_llama_3_2_1b_sst2_lora.yaml"
    config = read_config(yaml.safe_load(recipe.read_text()))
    assert config.model.lora.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert (config.run.max_steps, config.run.eval_interval, config.checkpoint.every) == (30, 10, 10)
    assert (config.data.provider, config.checkpoint.format, config.model.max_sequence_length) == ("sst2", "peft", 64)
    check_dataset_options(config.data)


def test_the_command_line_loads_the_plugins_it_is_given_first(tmp_path, monkeypatch, expect_error):
    from ttml.jobs.__main__ import main

    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "broken_bringup.py").write_text("raise ImportError('not on this machine')\n")
    with expect_error(PluginError, "plug-in 'broken_bringup' .* failed to load: not on this machine"):
        main([str(tmp_path / "unread.yaml"), "--plugin", "broken_bringup"])


def test_sft_data_and_cli_edge_cases(tmp_path, monkeypatch, capsys, expect_error):
    """Guards for tokenize_example, _carve, Alpaca/SST2/Custom providers, strict options, and CLI load_config."""
    from types import SimpleNamespace

    from ttml.jobs.__main__ import Progress, load_config
    from ttml.jobs.sft_data import AlpacaProvider, SST2Provider, _carve

    tok = word_tokenizer()
    # Empty prompt and missing eos_token_id are refused instead of misaligning labels or crashing.
    with expect_error(ValueError, "zero tokens"):
        tokenize_example(tok, "", "3")
    with expect_error(ValueError, "eos_token_id"):
        tokenize_example(SimpleNamespace(eos_token_id=None), "add", "3")

    # AlpacaProvider tolerates input=None; SST2Provider formats sentiment label.
    assert "### Input" not in alpaca_prompt("Add", None)
    alp = AlpacaProvider({}, tok, 128)
    p, r = alp.prompt_and_response({"instruction": "Add", "input": None, "output": "3"})
    assert "### Input" not in p and r == "3"
    sst = SST2Provider({}, tok, 128)
    assert sst.prompt_and_response({"sentence": "good", "label": 1}) == (
        "Review: good\nOutput:",
        '{"label": "positive"}',
    )
    with expect_error(ValueError, "needs the model's tokenizer"):
        SST2Provider({}, None, 128)

    # _carve refuses empty splits.
    class _FakeDS:
        def __init__(self, items):
            self._items = list(items)

        def __len__(self):
            return len(self._items)

        def shuffle(self, seed):
            return self

        def select(self, indices):
            return [self._items[i] for i in indices]

    tr_s, val_s = _carve(_FakeDS(range(10)), 0.2)
    assert len(tr_s) == 8 and len(val_s) == 2
    with expect_error(ValueError, "empty split"):
        _carve(_FakeDS(range(10)), 0.01)

    # CustomProvider handles validation_path omitting optional input and refuses null output / strict option types.
    train_p = _jsonl(tmp_path / "tr.jsonl", [{"instruction": "add two numbers", "input": "1 2", "output": "3"}])
    val_p = _jsonl(tmp_path / "va.jsonl", [{"instruction": "add two numbers", "output": "3"}])
    prov = CustomProvider({"train_path": str(train_p), "validation_path": str(val_p)}, tok, 128)
    assert len(prov.train_examples()) == 1 and len(prov.validation_examples()) == 1

    bad_null = _jsonl(tmp_path / "null_out.jsonl", [{"instruction": "add two numbers", "output": None}])
    with expect_error(ValueError, "null output"):
        CustomProvider({"train_path": str(bad_null)}, tok, 128).train_examples()

    for bad_data, pat in [
        (_data("sst2", max_train_examples=True), r"max_train_examples"),
        (_data("custom", train_path="json"), r"extension is not a type"),
        (_data("custom", train_path="t.jsonl", file_type="   "), r"file_type"),
        (_data("custom", train_path="t.jsonl", validation_path="   "), r"validation_path"),
    ]:
        with expect_error(ValueError, pat):
            check_dataset_options(bad_data)

    # CLI load_config works without TT_METAL_RUNTIME_ROOT, handles null training_config, and drops num_epochs.
    monkeypatch.delenv("TT_METAL_RUNTIME_ROOT", raising=False)
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text("training_config: null\n")
    loaded = load_config(str(cfg_p), max_steps=5, output_dir=str(tmp_path / "o"))
    assert loaded["training_config"]["max_steps"] == 5 and loaded["training_config"]["checkpoint_dir"] == str(
        tmp_path / "o"
    )
    bad_p = tmp_path / "list.yaml"
    bad_p.write_text("- 1\n- 2\n")
    with expect_error(ValueError, "must contain a YAML mapping"):
        load_config(str(bad_p))

    # Progress tolerates custom trainers without config.max_steps and keyword loss/lr.
    prog = Progress("tiny")
    prog.on_train_begin(SimpleNamespace())
    prog.on_step_end(SimpleNamespace(), 1, loss=0.5, lr=1e-3)
    assert "training tiny" in capsys.readouterr().out


@pytest.mark.requires_device
def test_the_command_line_runs_a_config(tmp_path, release_metal_env, capsys):
    from llama_safetensors_helpers import hf_llama

    from ttml.jobs.__main__ import main

    release_metal_env()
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
    path.write_text(yaml.safe_dump(config))
    assert main([str(path), "--max-steps", "2", "--output-dir", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "step 2/2" in out and "validation loss" in out
    checkpoint = tmp_path / "out" / "ckpt-step-2"
    assert json.loads((checkpoint / "dataset_metadata.json").read_text()) == {"dataset_loader": "Alpaca"}
    assert (checkpoint / "adapter_model.safetensors").is_file()
