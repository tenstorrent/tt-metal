# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Where a run's examples come from.

A dataset provider turns the data settings into tokenized examples: dicts with ``input_ids`` and ``labels``
(``-100`` where the loss is not taken), the format ``ttml.datasets.sft_collate_fn`` batches.
``training_config.sft_config.data.provider`` names one that ``register_dataset_provider`` registered; ``TrainingJob``
can also be handed a provider object (a test, or a service with its own data).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from ttml.common.utils import NON_SEQ_ITERABLES

from ._registry import Registry

Example = dict  # {"input_ids": [...], "labels": [...]}
DATA_OPTIONS = "training_config.sft_config.data.options"


@dataclass(frozen=True)
class DataSettings:
    """Where the examples come from (``sft_config.data``: the dataset provider registered as ``provider``, given
    ``options``, shuffled or not) and how they are batched (``training_config.batch_size``, global: data parallel
    splits it over the devices, and ``validation_batch_size``)."""

    provider: str
    batch_size: int
    validation_batch_size: int
    options: Mapping[str, Any] = field(default_factory=dict)
    shuffle: bool = True


class DatasetProvider(Protocol):
    """Tokenized training and validation examples for a run."""

    def train_examples(self) -> Sequence[Example]:
        ...

    def validation_examples(self) -> Optional[Sequence[Example]]:
        ...


_DATASET_PROVIDERS: Registry = Registry("dataset provider", "data.provider")


def register_dataset_provider(name: str, factory: Callable[..., DatasetProvider]) -> None:
    """Make ``sft_config.data.provider: <name>`` take its examples from ``factory(options, tokenizer,
    max_sequence_length)``."""
    _DATASET_PROVIDERS.register(name, factory)


def dataset_provider_names() -> list[str]:
    return _DATASET_PROVIDERS.names()


def check_dataset_options(settings: DataSettings, where: str = DATA_OPTIONS) -> None:
    """Before anything is downloaded: verify ``settings.provider`` is registered and check ``settings.options``
    against its ``Options`` Pydantic schema when declared."""
    _DATASET_PROVIDERS.validate_options(settings.provider, settings.options, where)


def build_dataset_provider(settings: DataSettings, tokenizer: Any, max_sequence_length: int) -> DatasetProvider:
    """The provider ``settings.provider`` names, given its options."""
    return _DATASET_PROVIDERS.get(settings.provider)(dict(settings.options), tokenizer, max_sequence_length)


class InMemoryProvider:
    """Examples already tokenized, in memory."""

    def __init__(self, train: Sequence[Example], validation: Optional[Sequence[Example]] = None) -> None:
        if isinstance(train, NON_SEQ_ITERABLES):
            raise TypeError(f"InMemoryProvider train must be a sequence of examples, not {type(train).__name__}")
        if validation is not None and isinstance(validation, NON_SEQ_ITERABLES):
            raise TypeError(
                f"InMemoryProvider validation must be a sequence of examples or None, not {type(validation).__name__}"
            )
        train_list = list(train)
        if not train_list:
            raise ValueError("InMemoryProvider needs at least one training example")
        self._train = train_list
        val_list = list(validation) if validation is not None else []
        self._validation = val_list or None

    def train_examples(self) -> Sequence[Example]:
        return self._train

    def validation_examples(self) -> Optional[Sequence[Example]]:
        return self._validation


@dataclass
class Examples:
    """A run's examples, and how many whole batches of training examples an epoch has."""

    train: Sequence[Example]
    validation: Optional[Sequence[Example]]
    batches_per_epoch: int


def _validate_example_split(examples: Any, split: str) -> Sequence[Example]:
    if isinstance(examples, NON_SEQ_ITERABLES) or not isinstance(examples, Sequence):
        raise TypeError(f"{split} examples must be a sequence of mappings, got {type(examples).__name__}")
    for i, ex in enumerate(examples):
        if not isinstance(ex, Mapping):
            raise TypeError(f"{split} example[{i}] must be a mapping, got {type(ex).__name__}")
        for key in ("input_ids", "labels"):
            if key not in ex:
                raise ValueError(f"{split} example[{i}] is missing required key {key!r}")
            seq = ex[key]
            if isinstance(seq, NON_SEQ_ITERABLES) or not isinstance(seq, Sequence):
                raise TypeError(f"{split} example[{i}].{key} must be a sequence of ints, got {type(seq).__name__}")
        ids, lbs = ex["input_ids"], ex["labels"]
        if not ids:
            raise ValueError(f"{split} example[{i}].input_ids must be non-empty")
        if len(ids) != len(lbs):
            raise ValueError(f"{split} example[{i}] has {len(ids)} input_ids and {len(lbs)} labels")
        for tok in ids:
            if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0:
                raise ValueError(f"{split} example[{i}].input_ids must contain non-negative ints, got {tok!r}")
        for lb in lbs:
            if isinstance(lb, bool) or not isinstance(lb, int) or (lb < 0 and lb != -100):
                raise ValueError(f"{split} example[{i}].labels must contain -100 or non-negative ints, got {lb!r}")
    return examples


def load_examples(provider: DatasetProvider, settings: DataSettings) -> Examples:
    """The provider's examples; validates structure and refuses training examples that don't fill one batch."""
    train = _validate_example_split(provider.train_examples(), "training")
    raw_val = provider.validation_examples()
    validation = _validate_example_split(raw_val, "validation") if raw_val is not None else None
    batches = len(train) // settings.batch_size
    if batches == 0:
        raise ValueError(
            f"{len(train)} training examples do not fill one batch of {settings.batch_size} (training_config.batch_size)"
        )
    return Examples(train, validation or None, batches)
