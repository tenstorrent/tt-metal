# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable

from ttml.autograd import Tensor

from .communication import PipelineLinks
from .runtime import backward_step, forward_step


def run_sequential(
    stage,
    links: PipelineLinks,
    tokens: Tensor | None,
    *args,
    loss_fn: Callable[[Tensor], Tensor] | None = None,
    **kwargs,
) -> Tensor | None:
    """Complete one micro-batch before starting the next, with one chunk per rank.

    Pass tokens on the first rank and a scalar loss function on the last.
    Additional arguments (e.g. the attention mask) are local to each stage.
    Returns the loss on the last rank and None elsewhere. The caller owns
    gradient zeroing, loss scaling, the optimizer step and graph reset.
    """
    if stage.num_chunks != 1:
        raise ValueError("The sequential schedule requires one chunk per rank")
    if stage.is_first_chunk() != (links.upstream is None) or stage.is_last_chunk() != (links.downstream is None):
        raise ValueError("Stage endpoints do not match the pipeline rank")
    if links.upstream is None and tokens is None:
        raise ValueError("The first rank needs tokens")
    if links.downstream is None and loss_fn is None:
        raise ValueError("The last rank needs a loss function")

    state = forward_step(stage, links, tokens, *args, loss_fn=loss_fn, **kwargs)
    backward_step(links, state)
    return state.loss
