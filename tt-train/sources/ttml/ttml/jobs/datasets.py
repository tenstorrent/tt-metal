# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Where a job's examples come from.

A provider turns a data config into tokenized examples: dicts with ``input_ids`` and ``labels`` (``-100`` where the
loss is not taken), the format ``ttml.datasets.sft_collate_fn`` batches. Providers are registered by name, and a job's
``data.provider`` picks one; a caller can also hand the job a provider object directly (a test, or a service with its
own data).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Protocol, Sequence

Example = dict  # {"input_ids": [...], "labels": [...]}


class DatasetProvider(Protocol):
    """Tokenized training and validation examples for a job."""

    def train_examples(self) -> Sequence[Example]:
        ...

    def validation_examples(self) -> Optional[Sequence[Example]]:
        ...


# name -> factory(options, tokenizer, max_sequence_length) -> DatasetProvider
_PROVIDERS: dict[str, Callable[..., DatasetProvider]] = {}


def register_provider(name: str, factory: Callable[..., DatasetProvider]) -> None:
    """Make ``data.provider: <name>`` build its examples with *factory*(options, tokenizer, max_sequence_length)."""
    if name in _PROVIDERS:
        raise ValueError(f"a dataset provider named {name!r} is already registered")
    _PROVIDERS[name] = factory


def provider_names() -> list[str]:
    return sorted(_PROVIDERS)


def build_provider(name: str, options: dict, tokenizer: Any, max_sequence_length: int) -> DatasetProvider:
    try:
        factory = _PROVIDERS[name]
    except KeyError:
        raise ValueError(f"no dataset provider named {name!r}; registered: {provider_names()}") from None
    return factory(options, tokenizer, max_sequence_length)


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
