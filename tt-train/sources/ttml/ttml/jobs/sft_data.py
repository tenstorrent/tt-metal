# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Supervised fine-tuning data: prompt/response examples, rendered with a template and tokenized.

Three providers are registered for ``training_config.sft_config.data.provider``:

- ``sst2``: GLUE SST-2 sentiment, answered as ``{"label": "positive"}``; its validation split is GLUE's.
- ``alpaca``: tatsu-lab/alpaca instruction following; validation is carved out of its one split.
- ``custom``: a local JSON / JSONL / CSV / Parquet file per split, rendered with the ``alpaca`` template, its columns
  named by ``column_mapping``.

Each example is ``input_ids`` (prompt, response and EOS) and ``labels``, the next-token target of each position with
the prompt's masked to ``-100``: only the response (and its EOS) is trained on. The prompt and the response are tokenized apart and joined,
so the label boundary never moves into a token the two share. Examples longer than the model's sequence length are
dropped. A provider also says which template it trained with (``metadata``), which ``TrainingJob`` writes next to each
checkpoint, so a server applies the same prompt at inference.

The templates are the inference contract: tt-inference-server sends these exact prompts.
"""

from __future__ import annotations

from string import Template
from typing import Any, Mapping, Optional, Sequence

from .data import Example, register_dataset_provider

IGNORED_INDEX = -100
# Orders the raw examples before a validation split is carved out of them: a resumed run must hold out what the run
# it resumes held out, whatever its seed.
SPLIT_SEED = 0

SST2_PROMPT_TEMPLATE = Template("""Review: $input\nOutput:""")
SST2_RESPONSE_TEMPLATE = Template('{"label": "$label"}')
SST2_LABELS = {0: "negative", 1: "positive"}

ALPACA_PROMPT_INTRO = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request."
)
ALPACA_PROMPT_INTRO_NO_INPUT = (
    "Below is an instruction that describes a task. Write a response that appropriately completes the request."
)


def alpaca_prompt(instruction: str, input_text: str = "") -> str:
    """The Alpaca prompt of *instruction*, with *input_text* as its input unless it is blank."""
    if input_text.strip():
        return (
            f"{ALPACA_PROMPT_INTRO}\n\n### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        )
    return f"{ALPACA_PROMPT_INTRO_NO_INPUT}\n\n### Instruction:\n{instruction}\n\n### Response:\n"


def tokenize_example(tokenizer: Any, prompt: str, response: str) -> Example:
    """One example: the prompt's tokens then the response's and EOS.

    ``labels[t]`` is the next-token target of position ``t``, as ``sft_collate_fn`` scores it: the response's tokens
    and its EOS, each at the position before it (the prompt's last position predicts the response's first token);
    ``-100`` where the target is a prompt token, and at the last position, which has no next token."""
    prompt_ids = tokenizer(prompt, truncation=False, padding=False)["input_ids"]
    # The response adds no special tokens: the prompt's stay only at the start.
    response_ids = tokenizer(response + tokenizer.eos_token, truncation=False, padding=False, add_special_tokens=False)[
        "input_ids"
    ]
    labels = [IGNORED_INDEX] * (len(prompt_ids) - 1) + response_ids + [IGNORED_INDEX]
    return {"input_ids": prompt_ids + response_ids, "labels": labels}


class PromptResponseProvider:
    """A dataset rendered as prompts and responses and tokenized. Subclasses load the raw splits and render one
    example; ``options["max_train_examples"]`` / ``["max_validation_examples"]`` keep only the first so many."""

    # The template a server applies at inference to an adapter trained on this data (dataset_metadata.json).
    dataset_loader: Optional[str] = None

    def __init__(self, options: Mapping[str, Any], tokenizer: Any, max_sequence_length: int) -> None:
        if tokenizer is None:
            raise ValueError(f"the {type(self).__name__} data needs the model's tokenizer, and the checkpoint has none")
        self.options = dict(options)
        self.tokenizer = tokenizer
        self.max_sequence_length = max_sequence_length
        self._train: Optional[list[Example]] = None
        self._validation: Optional[list[Example]] = None

    def raw_splits(self) -> tuple[Any, Any]:
        """The raw train split and validation split (None when there is none), as ``datasets.Dataset``s."""
        raise NotImplementedError

    def prompt_and_response(self, example: Mapping[str, Any]) -> tuple[str, str]:
        raise NotImplementedError

    def _examples(self, raw: Any, limit_key: str) -> list[Example]:
        limit = self.options.get(limit_key)
        examples = []
        for row in raw:
            example = tokenize_example(self.tokenizer, *self.prompt_and_response(row))
            if len(example["input_ids"]) <= self.max_sequence_length:
                examples.append(example)
                if limit is not None and len(examples) >= int(limit):
                    break
        return examples

    def _load(self) -> None:
        if self._train is None:
            train, validation = self.raw_splits()
            self._train = self._examples(train, "max_train_examples")
            self._validation = self._examples(validation, "max_validation_examples") if validation is not None else None

    def train_examples(self) -> Sequence[Example]:
        self._load()
        return self._train

    def validation_examples(self) -> Optional[Sequence[Example]]:
        self._load()
        return self._validation

    def metadata(self) -> Optional[dict]:
        return {"dataset_loader": self.dataset_loader} if self.dataset_loader else None


def _carve(dataset: Any, validation_ratio: float) -> tuple[Any, Any]:
    """A train and a validation split out of one, after a fixed shuffle."""
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError(f"validation_ratio must be in (0, 1), got {validation_ratio}")
    shuffled = dataset.shuffle(seed=SPLIT_SEED)
    end = int(round((1.0 - validation_ratio) * len(shuffled)))
    return shuffled.select(range(end)), shuffled.select(range(end, len(shuffled)))


class SST2Provider(PromptResponseProvider):
    """GLUE SST-2 sentiment classification, answered as ``{"label": "positive"}``."""

    dataset_loader = "SST2"

    def raw_splits(self):
        from datasets import load_dataset

        return load_dataset("nyu-mll/glue", "sst2", split="train"), load_dataset(
            "nyu-mll/glue", "sst2", split="validation"
        )

    def prompt_and_response(self, example):
        prompt = SST2_PROMPT_TEMPLATE.substitute(input=example["sentence"])
        return prompt, SST2_RESPONSE_TEMPLATE.substitute(label=SST2_LABELS[example["label"]])


class AlpacaProvider(PromptResponseProvider):
    """tatsu-lab/alpaca instruction following; ``validation_ratio`` (0.02) of it is held out."""

    dataset_loader = "Alpaca"

    def raw_splits(self):
        from datasets import load_dataset

        return _carve(
            load_dataset("tatsu-lab/alpaca", split="train"), float(self.options.get("validation_ratio", 0.02))
        )

    def prompt_and_response(self, example):
        return alpaca_prompt(example["instruction"], example.get("input", "")), example["output"]


# The example fields each custom template reads; a column mapping maps them to dataset columns.
CUSTOM_TEMPLATES = {"alpaca": {"required": {"instruction", "output"}, "optional": {"input"}}}


def resolve_column_mapping(template: str, column_mapping: Optional[Mapping[str, str]], columns: set[str]) -> dict:
    """*column_mapping* completed with the template's fields that are dataset columns of the same name. Refuses a
    mapping onto a column the dataset lacks, a field the template doesn't read, and a required field left unmapped."""
    if template not in CUSTOM_TEMPLATES:
        raise ValueError(
            f"training_config.sft_config.data.options.template: {template!r} is not one of {sorted(CUSTOM_TEMPLATES)}"
        )
    required, optional = CUSTOM_TEMPLATES[template]["required"], CUSTOM_TEMPLATES[template]["optional"]
    resolved = dict(column_mapping or {})
    if missing := set(resolved.values()) - columns:
        raise ValueError(
            f"training_config.sft_config.data.options.column_mapping: no dataset columns {sorted(missing)}; it has {sorted(columns)}"
        )
    if unsupported := set(resolved) - required - optional:
        raise ValueError(
            f"training_config.sft_config.data.options.column_mapping: template {template!r} reads no {sorted(unsupported)}; "
            f"it reads {sorted(required | optional)}"
        )
    for key in sorted(required | optional):
        if key in columns and key not in resolved:
            resolved[key] = key
    if unmapped := required - set(resolved):
        raise ValueError(
            f"training_config.sft_config.data.options.column_mapping: template {template!r} needs {sorted(unmapped)}"
        )
    return resolved


class CustomProvider(PromptResponseProvider):
    """Local files, one per split: options ``train_path``, ``validation_path`` (optional), ``file_type`` (json,
    jsonl, csv or parquet; by default the train file's extension), ``template`` (``alpaca``) and ``column_mapping``."""

    def __init__(self, options, tokenizer, max_sequence_length):
        super().__init__(options, tokenizer, max_sequence_length)
        if not self.options.get("train_path"):
            raise ValueError("the custom data needs training_config.sft_config.data.options.train_path")
        self.template = str(self.options.get("template", "alpaca")).strip().lower()
        self.column_mapping: dict = {}
        self.dataset_loader = {"alpaca": "Alpaca"}.get(self.template)

    def _read(self, path: str):
        from datasets import load_dataset

        file_type = self.options.get("file_type") or str(self.options["train_path"]).rsplit(".", 1)[-1]
        builder = "json" if file_type in ("json", "jsonl") else file_type
        return load_dataset(builder, data_files={"split": str(path)}, split="split")

    def raw_splits(self):
        train = self._read(self.options["train_path"])
        validation = self._read(self.options["validation_path"]) if self.options.get("validation_path") else None
        self.column_mapping = resolve_column_mapping(
            self.template, self.options.get("column_mapping"), set(train.column_names)
        )
        return train, validation

    def prompt_and_response(self, example):
        mapping = self.column_mapping
        input_column = mapping.get("input", "")
        # Rows without the optional input load as None once any row of the file has it.
        input_text = example[input_column] if input_column else ""
        return alpaca_prompt(example[mapping["instruction"]], "" if input_text is None else str(input_text)), str(
            example[mapping["output"]]
        )


register_dataset_provider("sst2", SST2Provider)
register_dataset_provider("alpaca", AlpacaProvider)
register_dataset_provider("custom", CustomProvider)
