# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Inspect the TTNN matmul reduce-scatter plan during a single eager call."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import ttnn


@contextmanager
def selected_rows(attention, *, expected=1):
    """Keep the eager global IDs until the overlap manager has joined. No hooks during timing."""
    outputs = []
    if attention is None:
        yield outputs
        return
    finalize = attention.indexer.finalize_distribution

    def observe(*args, **kwargs):
        ids = finalize(*args, **kwargs)
        outputs.append(ids)
        return ids

    with patch.object(attention.indexer, "finalize_distribution", observe):
        yield outputs
    assert len(outputs) == expected


@contextmanager
def projection_plans():
    plans = []

    def record(fn):
        def call(x, w, *args, **kwargs):
            y = fn(x, w, *args, **kwargs)
            # Query immediately. The next projection on this thread replaces
            # the planner's diagnostic even when the program cache hits.
            plan = dict(ttnn._ttnn.operations.experimental.ccl_experimental._matmul_reduce_scatter_prefill_last_plan())
            requested = getattr(kwargs.get("compute_kernel_config"), "math_fidelity", None)
            plan.update(
                m=x.shape[-2],
                k=w.shape[-2],
                n=w.shape[-1],
                scatter_dim=kwargs["scatter_dim"],
                num_links=kwargs["num_links"],
                cluster_axis=kwargs["cluster_axis"],
                source=str(x.memory_config().buffer_type),
                weight_source=str(w.memory_config().buffer_type),
                dtype=str(x.dtype),
                weight=str(w.dtype),
                outputs=[str(t.dtype) for t in (y if isinstance(y, (list, tuple)) else [y])],
                requested_fidelity=requested.name if requested is not None else None,
                fidelity=plan.pop("math_fidelity"),
            )
            plans.append(plan)
            return y

        return call

    with ExitStack() as stack:
        for name in ("matmul_reduce_scatter_prefill", "matmul_reduce_scatter_prefill_split"):
            stack.enter_context(patch.object(ttnn.experimental, name, record(getattr(ttnn.experimental, name))))
        yield plans
