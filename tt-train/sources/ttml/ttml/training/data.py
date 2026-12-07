# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Where a run's examples come from.

A dataset provider turns the data settings into tokenized examples: dicts with ``input_ids`` and ``labels``
(``-100`` where the loss is not taken), the format ``ttml.datasets.sft_collate_fn`` batches.
``training_config.sft_config.data.provider`` names one that ``register_dataset_provider`` registered; ``Training`` can
also be handed a provider object (a test, or a service with its own data). A provider that declares the options it
takes has ``sft_config.data.options`` checked before anything is downloaded: an unknown key is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from ._block import read_block
from .registry import Registry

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
    """Tokenized training and validation examples for a run. A provider may also have ``metadata()``: what a
    checkpoint records about the data (``dataset_metadata.json``)."""

    def train_examples(self) -> Sequence[Example]:
        ...

    def validation_examples(self) -> Optional[Sequence[Example]]:
        ...


_DATASET_PROVIDERS: Registry = Registry("dataset provider", "training_config.sft_config.data.provider")


def register_dataset_provider(name: str, factory: Callable[..., DatasetProvider]) -> None:
    """Make ``sft_config.data.provider: <name>`` take its examples from ``factory(options, tokenizer,
    max_sequence_length)``. A factory whose ``Options`` is a pydantic model of the options it takes (refusing unknown
    keys, as ttml's own do) has ``sft_config.data.options`` checked against it before anything is downloaded; a
    factory without one gets them unchecked."""
    _DATASET_PROVIDERS.register(name, factory)


def dataset_provider_names() -> list[str]:
    return _DATASET_PROVIDERS.names()


def check_dataset_options(settings: DataSettings) -> None:
    """Before anything is downloaded: the provider ``settings.provider`` names is registered, and takes
    ``settings.options``, checked against its ``Options`` when it declares them."""
    options = getattr(_DATASET_PROVIDERS.get(settings.provider), "Options", None)
    if options is not None:
        read_block(options, settings.options, DATA_OPTIONS)


def build_dataset_provider(settings: DataSettings, tokenizer: Any, max_sequence_length: int) -> DatasetProvider:
    """The provider ``settings.provider`` names, given its options."""
    return _DATASET_PROVIDERS.get(settings.provider)(dict(settings.options), tokenizer, max_sequence_length)


class InMemoryProvider:
    """Examples already tokenized, in memory."""

    def __init__(self, train: Sequence[Example], validation: Optional[Sequence[Example]] = None) -> None:
        if not train:
            raise ValueError("InMemoryProvider needs at least one training example")
        self._train, self._validation = list(train), (list(validation) if validation else None)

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


def load_examples(provider: DatasetProvider, settings: DataSettings) -> Examples:
    """The provider's examples; refuses training examples that don't fill one batch."""
    train, validation = provider.train_examples(), provider.validation_examples()
    batches = len(train) // settings.batch_size
    if batches == 0:
        raise ValueError(
            f"{len(train)} training examples do not fill one batch of {settings.batch_size} (training_config.batch_size)"
        )
    return Examples(train, validation or None, batches)
