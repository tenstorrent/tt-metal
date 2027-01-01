# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Where a run's examples come from.

A dataset provider turns the data settings into tokenized examples: dicts with ``input_ids`` and ``labels``
(``-100`` where the loss is not taken), the format ``ttml.datasets.sft_collate_fn`` batches.
``training_config.sft_config.data.provider`` names one that ``register_dataset_provider`` registered; ``TrainingJob``
can also be handed a provider object (a test, or a service with its own data). Every registered provider declares a
strict ``Options`` schema (``Block`` or ``EmptyOptions``), checked against ``sft_config.data.options`` before anything
is downloaded: an unknown key is refused.
"""

from __future__ import annotations

import logging
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import numpy as np

from ttml.common.utils import NON_SEQ_ITERABLES, UINT32_MAX, validate_int_arg, validate_positive_int

from ._registry import Registry

logger = logging.getLogger(__name__)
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
    """Provisional (see #71312): make ``sft_config.data.provider: <name>`` take its examples from
    ``factory(options, tokenizer, max_sequence_length)``, where *options* is the parsed ``factory.Options`` block."""
    _DATASET_PROVIDERS.register(name, factory)


def dataset_provider_names() -> list[str]:
    return _DATASET_PROVIDERS.names()


def check_dataset_options(settings: DataSettings, where: str = DATA_OPTIONS) -> Any:
    """Before anything is downloaded: verify ``settings.provider`` is registered and parse ``settings.options``
    against its required ``Options`` Pydantic schema, returning the parsed block."""
    return _DATASET_PROVIDERS.validate_options(settings.provider, settings.options, where)


def build_dataset_provider(
    settings: DataSettings, tokenizer: Any, max_sequence_length: int, where: str = DATA_OPTIONS
) -> DatasetProvider:
    """The provider ``settings.provider`` names, given its parsed ``Options`` block."""
    parsed_options = _DATASET_PROVIDERS.validate_options(settings.provider, settings.options, where)
    return _DATASET_PROVIDERS.get(settings.provider)(parsed_options, tokenizer, max_sequence_length)


class InMemoryProvider:
    """Examples already tokenized, in memory."""

    def __init__(self, train: Sequence[Example], validation: Optional[Sequence[Example]] = None) -> None:
        if isinstance(train, (*NON_SEQ_ITERABLES, AbstractSet)):
            raise TypeError(f"InMemoryProvider train must be a sequence of examples, not {type(train).__name__}")
        if validation is not None and isinstance(validation, (*NON_SEQ_ITERABLES, AbstractSet)):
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


def _is_indexable(obj: Any) -> bool:
    if isinstance(obj, (*NON_SEQ_ITERABLES, type)):
        return False
    if isinstance(obj, np.ndarray) and obj.ndim != 1:
        return False
    return hasattr(obj, "__len__") and hasattr(obj, "__getitem__")


def _validate_token_seq(seq: Any, label: str, *, allow_ignore: bool, max_token_id: int = UINT32_MAX) -> int:
    if isinstance(seq, np.ndarray):
        if seq.ndim != 1 or not np.issubdtype(seq.dtype, np.integer):
            raise TypeError(
                f"{label} must be a 1-D integer sequence or array, got ndarray(ndim={seq.ndim}, dtype={seq.dtype})"
            )
        if seq.size == 0:
            raise ValueError(f"{label} must be non-empty")
        if allow_ignore and np.issubdtype(seq.dtype, np.signedinteger):
            valid = (seq <= max_token_id) & ((seq >= 0) | (seq == -100))
        else:
            valid = (seq >= 0) & (seq <= max_token_id)
        if not bool(valid.all()):
            bad = seq[~valid][0].item()
            if allow_ignore:
                raise ValueError(f"{label} must contain -100 or ints in [0, {max_token_id}], got {bad!r}")
            raise ValueError(f"{label} must contain ints in [0, {max_token_id}], got {bad!r}")
        return int(seq.size)
    if isinstance(seq, NON_SEQ_ITERABLES) or not isinstance(seq, Sequence):
        raise TypeError(f"{label} must be a sequence of ints, got {type(seq).__name__}")
    if len(seq) == 0:
        raise ValueError(f"{label} must be non-empty")
    for tok in seq:
        if type(tok) is int:
            num = tok
        else:
            try:
                num = validate_int_arg(tok, label)
            except TypeError:
                if allow_ignore:
                    raise ValueError(f"{label} must contain -100 or ints in [0, {max_token_id}], got {tok!r}") from None
                raise ValueError(f"{label} must contain ints in [0, {max_token_id}], got {tok!r}") from None
        if num > max_token_id or (num < 0 and not (allow_ignore and num == -100)):
            if allow_ignore:
                raise ValueError(f"{label} must contain -100 or ints in [0, {max_token_id}], got {tok!r}")
            raise ValueError(f"{label} must contain ints in [0, {max_token_id}], got {tok!r}")
    return len(seq)


def _validate_example_split(
    examples: Any,
    split: str,
    *,
    max_token_id: int = UINT32_MAX,
    max_sequence_length: Optional[int] = None,
) -> Sequence[Example]:
    if not _is_indexable(examples):
        raise TypeError(f"{split} examples must be a sequence of mappings, got {type(examples).__name__}")
    truncated = 0
    truncated_no_labels = 0
    untruncated_no_labels = 0
    for i in range(len(examples)):
        ex = examples[i]
        if not isinstance(ex, Mapping):
            raise TypeError(f"{split} example[{i}] must be a mapping, got {type(ex).__name__}")
        for key in ("input_ids", "labels"):
            if key not in ex:
                raise ValueError(f"{split} example[{i}] is missing required key {key!r}")
        n_ids = _validate_token_seq(
            ex["input_ids"], f"{split} example[{i}].input_ids", allow_ignore=False, max_token_id=max_token_id
        )
        n_lbs = _validate_token_seq(
            ex["labels"], f"{split} example[{i}].labels", allow_ignore=True, max_token_id=max_token_id
        )
        if n_ids != n_lbs:
            raise ValueError(f"{split} example[{i}] has {n_ids} input_ids and {n_lbs} labels")
        if max_sequence_length is not None:
            is_truncated = n_ids > max_sequence_length
            if is_truncated:
                truncated += 1
            kept = ex["labels"][:max_sequence_length]
            has_label = bool((kept != -100).any()) if isinstance(kept, np.ndarray) else any(x != -100 for x in kept)
            if not has_label:
                if is_truncated:
                    truncated_no_labels += 1
                else:
                    untruncated_no_labels += 1
    if max_sequence_length is not None:
        if truncated and truncated_no_labels:
            logger.warning(
                "%s split: %d of %d examples exceed transformer_config.max_sequence_length (%d) and will be truncated "
                "(%d keep no scored labels after truncation)",
                split,
                truncated,
                len(examples),
                max_sequence_length,
                truncated_no_labels,
            )
        elif truncated:
            logger.warning(
                "%s split: %d of %d examples exceed transformer_config.max_sequence_length (%d) and will be truncated",
                split,
                truncated,
                len(examples),
                max_sequence_length,
            )
        if untruncated_no_labels:
            logger.warning(
                "%s split: %d of %d examples have no scored labels (all labels are -100)",
                split,
                untruncated_no_labels,
                len(examples),
            )
    return examples


def load_examples(
    provider: DatasetProvider,
    settings: DataSettings,
    *,
    vocab_size: Optional[int] = None,
    max_sequence_length: Optional[int] = None,
) -> Examples:
    """The provider's examples; validates structure, token bounds (against *vocab_size* when known), batch count, and
    warns when examples exceed *max_sequence_length* or keep no scored labels."""
    batch_size = settings.batch_size
    max_token_id = UINT32_MAX
    if vocab_size is not None:
        max_token_id = min(UINT32_MAX, validate_positive_int(vocab_size, what="vocab_size") - 1)
    train = _validate_example_split(
        provider.train_examples(), "training", max_token_id=max_token_id, max_sequence_length=max_sequence_length
    )
    raw_val = provider.validation_examples()
    validation = (
        _validate_example_split(
            raw_val, "validation", max_token_id=max_token_id, max_sequence_length=max_sequence_length
        )
        if raw_val is not None
        else None
    )
    batches = len(train) // batch_size
    if batches == 0:
        raise ValueError(
            f"{len(train)} training examples do not fill one batch of {batch_size} (training_config.batch_size)"
        )
    val = validation if validation is not None and len(validation) > 0 else None
    return Examples(train, val, batches)
