# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A view of a model that holds only some of its parameters, for ``save`` and ``load``.

A LoRA run trains a few adapter weights on top of a frozen base that it loads from elsewhere (a HuggingFace
checkpoint, say). Saving the whole model every time rewrites the base; saving ``trainable(model)`` writes only the
adapters, and the optimizer state with them, since an optimizer keeps state only for the parameters it trains. A load
into the same view restores just those parameters and leaves the rest of the model as it is.

``save`` and ``load`` use three methods of a model: ``parameters()``, ``named_modules()`` (to find layout declarations
and FSDP modules) and ``named_buffers()``. The view filters the first, passes the second through, and has no buffers.
"""

from __future__ import annotations

from typing import Iterable

import ttml

from ._errors import MissingKeyError


class ModelSubset:
    """``model`` with only the parameters named in ``names`` (as ``model.parameters()`` names them)."""

    def __init__(self, model, names: Iterable[str]) -> None:
        self._model = model
        self._names = tuple(dict.fromkeys(names))
        params = model.parameters()
        missing = [name for name in self._names if name not in params]
        if missing:
            raise MissingKeyError(f"the model has no parameters named {missing}")
        if not self._names:
            raise ValueError("a model subset needs at least one parameter")
        if getattr(model, "named_modules", None) is None:
            # A C++-bound model has no module tree; save then warns that it cannot declare layouts, as it does for the
            # model itself.
            self.named_modules = None

    @property
    def model(self):
        """The model this view filters."""
        return self._model

    @property
    def names(self) -> tuple[str, ...]:
        """The parameters the view holds, in the order they were given."""
        return self._names

    def parameters(self):
        params = self._model.parameters()
        subset = ttml.NamedParameters()
        for name in self._names:
            subset[name] = params[name]
        return subset

    def named_modules(self):
        walk = getattr(self._model, "named_modules", None)
        return walk() if walk is not None else ()

    def named_buffers(self):
        return ()


def trainable(model) -> ModelSubset:
    """The parameters of ``model`` that require a gradient: what a LoRA run trains and needs to save."""
    names = [name for name, tensor in model.parameters().items() if tensor.get_requires_grad()]
    if not names:
        raise ValueError("the model has no parameters that require a gradient")
    return ModelSubset(model, names)
