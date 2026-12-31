# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Supervised fine-tuning data: prompt/response examples, rendered with a template and tokenized.

Three providers are registered for ``training_config.sft_config.data.provider``:

- ``sst2``: GLUE SST-2 sentiment, answered as ``{"label": "positive"}``; its validation split is GLUE's.
- ``alpaca``: tatsu-lab/alpaca instruction following; validation is carved out of its one split.
- ``custom``: a local JSON / JSONL / CSV / Parquet file per split, rendered with the ``alpaca`` template, its columns
  named by ``column_mapping``.

Each declares the options it takes (``Options``): ``sft_config.data.options`` with a key it doesn't take, or a value it
can't use, is refused before anything is downloaded.

Each example is ``input_ids`` (prompt, response and EOS) and ``labels``, the next-token target of each position with
the prompt's masked to ``-100``: only the response (and its EOS) is trained on. The prompt and the response are
tokenized apart and joined, so the label boundary never moves into a token the two share. Examples longer than the
model's sequence length are dropped, and the log says how many. A provider also says which template it trained with
(``metadata``), which ``TrainingJob`` writes next to each checkpoint, so a server applies the same prompt at inference.

The templates are the inference contract: tt-inference-server sends these exact prompts.
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path
from string import Template
from typing import Any, Mapping, Optional, Sequence

from pydantic import Field, field_validator, model_validator

from ._block import Block, FiniteFloat, NonEmptyStr, OptionalNonEmptyStr, StrictInt, read_block
from .data import DATA_OPTIONS, Example, register_dataset_provider

logger = logging.getLogger(__name__)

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


def alpaca_prompt(instruction: str, input_text: Optional[str] = "") -> str:
    """The Alpaca prompt of *instruction*, with *input_text* as its input unless it is blank."""
    text = "" if input_text is None else input_text
    if text.strip():
        return f"{ALPACA_PROMPT_INTRO}\n\n### Instruction:\n{instruction}\n\n### Input:\n{text}\n\n### Response:\n"
    return f"{ALPACA_PROMPT_INTRO_NO_INPUT}\n\n### Instruction:\n{instruction}\n\n### Response:\n"


def tokenize_example(tokenizer: Any, prompt: str, response: str) -> Example:
    """One example: the prompt's tokens then the response's and EOS.

    ``labels[t]`` is the next-token target of position ``t``, as ``sft_collate_fn`` scores it: the response's tokens
    and its EOS, each at the position before it (the prompt's last position predicts the response's first token);
    ``-100`` where the target is a prompt token, and at the last position, which has no next token."""
    from ttml.common.utils import UINT32_MAX, validate_int_arg

    eos_raw = getattr(tokenizer, "eos_token_id", None)
    if eos_raw is None:
        raise ValueError("tokenizer must define eos_token_id to tokenize prompt/response examples")
    try:
        eos_id = validate_int_arg(eos_raw, "eos_token_id")
    except TypeError:
        raise ValueError(f"tokenizer.eos_token_id must be an integer, got {eos_raw!r}") from None
    if eos_id < 0 or eos_id > UINT32_MAX:
        raise ValueError(f"tokenizer.eos_token_id must be in [0, {UINT32_MAX}], got {eos_id}")
    prompt_ids = list(tokenizer(prompt, truncation=False, padding=False)["input_ids"])
    # Strip trailing EOS when a tokenizer has add_eos_token=True so EOS never lands between prompt and response.
    if getattr(tokenizer, "add_eos_token", False) and prompt_ids and prompt_ids[-1] == eos_id:
        prompt_ids = prompt_ids[:-1]
    if not prompt_ids:
        raise ValueError("prompt tokenized to zero tokens; cannot align next-token response labels")
    # The response adds no special tokens: the prompt's stay only at the start; append EOS id directly.
    response_ids = list(tokenizer(response, truncation=False, padding=False, add_special_tokens=False)["input_ids"]) + [
        eos_id
    ]
    labels = [IGNORED_INDEX] * (len(prompt_ids) - 1) + response_ids + [IGNORED_INDEX]
    return {"input_ids": prompt_ids + response_ids, "labels": labels}


class PromptResponseOptions(Block):
    """The options every prompt/response provider takes: keep only the first so many examples of a split that fit the
    sequence length."""

    max_train_examples: Optional[StrictInt] = Field(default=None, gt=0)
    max_validation_examples: Optional[StrictInt] = Field(default=None, gt=0)


class PromptResponseProvider:
    """A dataset rendered as prompts and responses and tokenized. Subclasses load the raw splits and render one
    example, and declare the options they take (``Options``)."""

    name: Optional[str] = None  # as sft_config.data.provider names it, for messages
    Options: type[PromptResponseOptions] = PromptResponseOptions
    # The template a server applies at inference to an adapter trained on this data (dataset_metadata.json).
    dataset_loader: Optional[str] = None

    def __init__(self, options: Any, tokenizer: Any, max_sequence_length: int) -> None:
        self.settings = (
            options if isinstance(options, self.Options) else read_block(self.Options, options, DATA_OPTIONS)
        )
        if tokenizer is None:
            raise ValueError(f"the {type(self).__name__} data needs the model's tokenizer, and the checkpoint has none")
        self.tokenizer = tokenizer
        self.max_sequence_length = max_sequence_length
        self._train: Optional[list[Example]] = None
        self._validation: Optional[list[Example]] = None

    def raw_splits(self) -> tuple[Any, Any]:
        """The raw train split and validation split (None when there is none), as ``datasets.Dataset``s."""
        raise NotImplementedError

    def prompt_and_response(self, example: Mapping[str, Any]) -> tuple[str, str]:
        raise NotImplementedError

    def _examples(self, raw: Any, split: str) -> list[Example]:
        """The split's rows as examples, the first ``max_<split>_examples`` that fit the sequence length. A row longer
        than it is dropped, and the log says how many were."""
        limit = getattr(self.settings, f"max_{split}_examples")
        examples, dropped = [], 0
        for row in raw:
            example = tokenize_example(self.tokenizer, *self.prompt_and_response(row))
            if len(example["input_ids"]) > self.max_sequence_length:
                dropped += 1
                continue
            examples.append(example)
            if limit is not None and len(examples) >= limit:
                break
        if dropped:
            logger.warning(
                "%s data: dropped %d of the %d %s examples read, longer than transformer_config.max_sequence_length "
                "(%d tokens)",
                self.name or type(self).__name__,
                dropped,
                dropped + len(examples),
                split,
                self.max_sequence_length,
            )
        return examples

    def _load(self) -> None:
        if self._train is None:
            train, validation = self.raw_splits()
            train_ex = self._examples(train, "train")
            val_ex = self._examples(validation, "validation") if validation is not None else None
            self._train = train_ex
            self._validation = val_ex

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
    shuffled = dataset.shuffle(seed=SPLIT_SEED)
    end = int(round((1.0 - validation_ratio) * len(shuffled)))
    if end <= 0 or end >= len(shuffled):
        raise ValueError(
            f"validation_ratio {validation_ratio} produces an empty split for dataset of length {len(shuffled)}"
        )
    return shuffled.select(range(end)), shuffled.select(range(end, len(shuffled)))


class SST2Provider(PromptResponseProvider):
    """GLUE SST-2 sentiment classification, answered as ``{"label": "positive"}``."""

    name = "sst2"
    dataset_loader = "SST2"

    def raw_splits(self):
        from datasets import load_dataset

        return load_dataset("nyu-mll/glue", "sst2", split="train"), load_dataset(
            "nyu-mll/glue", "sst2", split="validation"
        )

    def prompt_and_response(self, example):
        sentence = example["sentence"]
        if sentence is None:
            raise ValueError("sst2 dataset row has null 'sentence'")
        label = example["label"]
        if isinstance(label, bool) or label not in SST2_LABELS:
            raise ValueError(f"sst2 dataset row has invalid 'label' {label!r}; expected one of {sorted(SST2_LABELS)}")
        prompt = SST2_PROMPT_TEMPLATE.substitute(input=str(sentence))
        return prompt, SST2_RESPONSE_TEMPLATE.substitute(label=SST2_LABELS[label])


class AlpacaOptions(PromptResponseOptions):
    """The ``alpaca`` data's options: also the share of it held out for validation."""

    validation_ratio: FiniteFloat = Field(default=0.02, gt=0.0, lt=1.0)


class AlpacaProvider(PromptResponseProvider):
    """tatsu-lab/alpaca instruction following; ``validation_ratio`` (0.02) of it is held out."""

    name = "alpaca"
    Options = AlpacaOptions
    dataset_loader = "Alpaca"

    def raw_splits(self):
        from datasets import load_dataset

        return _carve(load_dataset("tatsu-lab/alpaca", split="train"), self.settings.validation_ratio)

    def prompt_and_response(self, example):
        instruction = example["instruction"]
        output = example["output"]
        if instruction is None:
            raise ValueError("alpaca dataset row has null 'instruction'")
        if output is None:
            raise ValueError("alpaca dataset row has null 'output'")
        raw_input = example.get("input")
        input_text = "" if raw_input is None else str(raw_input)
        return alpaca_prompt(str(instruction), input_text), str(output)


# The example fields each custom template reads; a column mapping maps them to dataset columns.
CUSTOM_TEMPLATES = {"alpaca": {"required": {"instruction", "output"}, "optional": {"input"}}}
# The file types the custom data reads, and the datasets builder that reads each.
FILE_TYPES = {"json": "json", "jsonl": "json", "csv": "csv", "parquet": "parquet"}


def _check_template(template: str, *, prefix: str = "") -> str:
    normalized = template.strip().lower() if isinstance(template, str) else template
    if normalized not in CUSTOM_TEMPLATES:
        raise ValueError(f"{prefix}{normalized!r} is not one of {sorted(CUSTOM_TEMPLATES)}")
    return normalized


def _check_mapping_fields(template: str, mapping: Mapping[str, Any], *, prefix: str = "") -> None:
    allowed = CUSTOM_TEMPLATES[template]["required"] | CUSTOM_TEMPLATES[template]["optional"]
    if unsupported := sorted(set(mapping) - allowed, key=str):
        raise ValueError(f"{prefix}template {template!r} reads no {unsupported}; it reads {sorted(allowed)}")


def resolve_column_mapping(template: str, column_mapping: Optional[Mapping[str, str]], columns: set[str]) -> dict:
    """*column_mapping* completed with the template's fields that are dataset columns of the same name. Refuses a
    mapping onto a column the dataset lacks, a field the template doesn't read, and a required field left unmapped."""
    template = _check_template(template, prefix=f"{DATA_OPTIONS}.template: ")
    required, optional = CUSTOM_TEMPLATES[template]["required"], CUSTOM_TEMPLATES[template]["optional"]
    resolved = dict(column_mapping or {})
    _check_mapping_fields(template, resolved, prefix=f"{DATA_OPTIONS}.column_mapping: ")
    if missing := set(resolved.values()) - columns:
        raise ValueError(
            f"training_config.sft_config.data.options.column_mapping: no dataset columns "
            f"{sorted(missing, key=repr)}; it has {sorted(columns)}"
        )
    for key in sorted(required | optional):
        if key in columns and key not in resolved:
            resolved[key] = key
    if unmapped := required - set(resolved):
        raise ValueError(
            f"training_config.sft_config.data.options.column_mapping: template {template!r} needs {sorted(unmapped)}"
        )
    return resolved


class CustomOptions(PromptResponseOptions):
    """The ``custom`` data's options: a file per split (``validation_path`` optional), their type (json, jsonl, csv or
    parquet; by default each file's extension), the template the rows are rendered with (``alpaca``), and the
    column holding each of its fields, for columns not named like them. The type and the template may be in any
    case."""

    train_path: NonEmptyStr
    validation_path: OptionalNonEmptyStr = None
    file_type: OptionalNonEmptyStr = None
    template: NonEmptyStr = "alpaca"
    column_mapping: Optional[dict[NonEmptyStr, NonEmptyStr]] = None

    @field_validator("file_type", "template", mode="before")
    @classmethod
    def _any_case(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("template")
    @classmethod
    def _known_template(cls, value: str) -> str:
        return _check_template(value)

    def reader_for(self, path: str) -> Optional[str]:
        if self.file_type is not None:
            return FILE_TYPES.get(self.file_type)
        ext = Path(path).suffix.lstrip(".").lower()
        return FILE_TYPES.get(ext)

    @model_validator(mode="after")
    def _known_file_type_and_mapping(self) -> "CustomOptions":
        if self.reader_for(self.train_path) is None:
            which = f"file_type {self.file_type!r}" if self.file_type is not None else "the train file's extension"
            raise ValueError(f"{which} is not a type the custom data reads, one of {sorted(FILE_TYPES)}")
        if self.validation_path is not None and self.reader_for(self.validation_path) is None:
            raise ValueError(
                f"the validation file's extension is not a type the custom data reads, one of {sorted(FILE_TYPES)}"
            )
        if self.column_mapping is not None:
            _check_mapping_fields(self.template, self.column_mapping, prefix="column_mapping: ")
        return self


class CustomProvider(PromptResponseProvider):
    """Local files, one per split (``CustomOptions``), rendered with the template through the column mapping."""

    name = "custom"
    Options = CustomOptions

    def __init__(self, options, tokenizer, max_sequence_length):
        super().__init__(options, tokenizer, max_sequence_length)
        self.column_mapping: dict = {}
        self.dataset_loader = {"alpaca": "Alpaca"}.get(self.settings.template)

    def _read(self, path: str):
        from datasets import load_dataset

        expanded = Path(path).expanduser()
        target = glob.escape(str(expanded)) if glob.has_magic(str(expanded)) and expanded.exists() else str(expanded)
        return load_dataset(self.settings.reader_for(str(expanded)), data_files={"split": target}, split="split")

    def raw_splits(self):
        settings = self.settings
        train = self._read(settings.train_path)
        validation = self._read(settings.validation_path) if settings.validation_path else None
        self.column_mapping = resolve_column_mapping(
            settings.template, settings.column_mapping, set(train.column_names or ())
        )
        if validation is not None:
            val_cols = set(validation.column_names or ())
            required = CUSTOM_TEMPLATES[settings.template]["required"]
            missing = {self.column_mapping[k] for k in required if self.column_mapping[k] not in val_cols}
            if missing:
                raise ValueError(
                    f"validation file {settings.validation_path!r} is missing required columns {sorted(missing)}; "
                    f"it has {sorted(val_cols)}"
                )
            for key in sorted(CUSTOM_TEMPLATES[settings.template]["optional"]):
                if key in val_cols and key not in self.column_mapping:
                    self.column_mapping[key] = key
        return train, validation

    def prompt_and_response(self, example):
        mapping = self.column_mapping
        instruction = example[mapping["instruction"]]
        output = example[mapping["output"]]
        if instruction is None:
            raise ValueError(f"custom dataset row has null instruction in column {mapping['instruction']!r}")
        if output is None:
            raise ValueError(f"custom dataset row has null output in column {mapping['output']!r}")
        input_column = mapping.get("input", "")
        # Rows (or validation splits) without the optional input load as None / absent.
        input_text = example.get(input_column) if input_column else ""
        return alpaca_prompt(str(instruction), "" if input_text is None else str(input_text)), str(output)


register_dataset_provider("sst2", SST2Provider)
register_dataset_provider("alpaca", AlpacaProvider)
register_dataset_provider("custom", CustomProvider)
