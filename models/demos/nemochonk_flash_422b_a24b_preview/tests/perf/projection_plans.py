# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check Flash projection schedules against the block cost model."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import ttnn


def check_flash_plan(plan, layout, width):
    """Check both packing widths against the same Flash weight and compute model."""
    from ...scripts.operation_cost import operation_costs
    from ..moe_reference import check_routed_traffic

    check_routed_traffic(layout)
    assert (layout["row_tiles_per_sub_block"], layout["down_h_buffers"]) == (4, 4)
    assert layout["down_k_tiles"] == 28 and layout["down_columns_per_core"] == [8] * 48
    starts = layout["down_k_first"]
    assert sorted(zip(starts, layout["down_first_columns"], strict=True)) == [
        (k, c) for k in range(0, 224, 28) for c in range(0, 48, 8)
    ]
    writers = [c for k, c in zip(starts, layout["down_out_first"], strict=True) if k < 112]
    assert sorted(writers) == list(range(0, 48, 2))
    if width == 1:
        engine = plan.layout
        assert (engine.engine_columns, engine.engine_rows, engine.row_tiles_per_core, engine.k_step_tiles) == (
            11,
            10,
            2,
            11,
        )
        head = next(c for c in operation_costs(1.35) if c["region"] == "head")
        assert head["input_bytes"] == 640 * (5632 + 1408) * 2
        for phase, count in head["peak_tile_products"].items():
            assert count == plan.parts[phase + "_tile_products"]
        assert head["weight_bytes"] == plan.parts["engine_weight_bytes"] + (5632 // 4) * 512 * 2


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
