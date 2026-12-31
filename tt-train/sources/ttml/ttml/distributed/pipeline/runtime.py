# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

from ttml.autograd import Tensor, create_tensor

from .communication import PipelineLinks


@dataclass
class ForwardState:
    stage_input: Tensor
    output: Tensor
    loss: Tensor | None


def forward_step(stage, links: PipelineLinks, tokens, *args, loss_fn, **kwargs) -> ForwardState:
    if links.upstream is None:
        stage_input = tokens
    else:
        stage_input = create_tensor(links.upstream.recv(), requires_grad=True)

    output = stage(stage_input, *args, **kwargs)
    loss = None
    if links.downstream is None:
        loss = loss_fn(output)
    else:
        links.downstream.send(output.get_value())
    return ForwardState(stage_input, output, loss)


def backward_step(links: PipelineLinks, state: ForwardState) -> None:
    if links.downstream is None:
        state.loss.backward(False)
    else:
        state.output.set_grad(links.downstream.recv())
        state.output.backward(False)

    if links.upstream is not None:
        links.upstream.send(state.stage_input.get_grad())
