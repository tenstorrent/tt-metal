# SPDX-License-Identifier: Apache-2.0
"""Host N-gram lookup overlap with Galaxy decoder execution."""

import ttnn


def forward_with_ngram_overlap(
    layer0,
    ple_layer,
    hidden_states,
    input_ids,
    *,
    layer0_kwargs=None,
    ple_kwargs=None,
    mode="prefill",
):
    """Start host lookup before layer 0 and consume it at the PLE layer.

    The caller owns the input hidden-state tensor. The returned tensor
    follows the decoder layer's existing ownership conventions.
    """
    if layer0_kwargs is None:
        layer0_kwargs = {}
    if ple_kwargs is None:
        ple_kwargs = {}

    if ple_layer.ple is None or ple_layer.ngram is None:
        raise ValueError("Second layer must have both PLE and N-gram enabled")

    pending = ple_layer.ngram.start_lookup(
        input_ids,
        previous_context=ple_layer.ple_state.token_context,
    )

    # CPU lookup executes in its worker thread while layer 0 runs.
    intermediate = layer0.forward(
        hidden_states,
        mode=mode,
        **layer0_kwargs,
    )

    # The PLE layer waits only if the host lookup is unfinished.
    try:
        return ple_layer.forward(
            intermediate,
            mode=mode,
            ple_input_ids=input_ids,
            pending_ngram=pending,
            **ple_kwargs,
        )
    finally:
        if intermediate is not hidden_states:
            if isinstance(intermediate, ttnn.Tensor):
                ttnn.deallocate(intermediate)
