# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check Flash projection schedules against the block cost model."""

import math
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.scripts.mistral_5_flash.operation_cost import operation_costs


def check_flash_plan(plan, layout, width):
    """Check both packing widths against the same Flash weight and compute model."""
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


def check_projections(plans, layers, width):
    """Match the F1 and packed eager controls to the roofline without a second model or trace."""
    cases = {c["reduce_scatter"]: c for c in operation_costs(1.35) if "reduce_scatter" in c}
    counts = {
        "ffn": sum(layer.ffn == "dense" for layer in layers),
        "gdp": sum(not layer.dsa for layer in layers),
        "dsa": sum(layer.dsa for layer in layers),
    }
    for shape, case in cases.items():
        matches = [p for p in plans if (p["k"], p["n"]) == shape]
        assert len(matches) == width * counts[case["block"]], (case, len(matches))
        p = matches[0]
        assert all(plan == p for plan in matches)
        indexer = case["region"].startswith("index_")
        assert p["weight"] == str(ttnn.bfloat16 if indexer else ttnn.bfloat8_b)
        assert p["requested_fidelity"] == (None if indexer else case["fidelity"])
        tile_bytes = 2048 if indexer else 1088
        assert p["m"] == 640 and p["cluster_axis"] == 1 and p["num_links"] == 2
        assert p["schedule"] == "ring_balanced"
        assert p["source"] == p["weight_source"] == str(ttnn.BufferType.DRAM)
        assert p["dtype"] == str(ttnn.bfloat16)
        assert p["outputs"] and set(p["outputs"]) == {str(ttnn.bfloat16)}
        if case["region"] == "index_key":
            assert p["scatter_dim"] == -2 and tuple(p["grid"]) == (5, 4)
        assert case["tp_bytes"] == 3 * p["m"] * p["n"] * 2 // 4
        assert case["workers"] == math.prod(p["grid"])
        assert case["fidelity"] == p["fidelity"]
        assert tuple(p["chunks"]) == (1, 1) and p["waves"] == 1
        # TTNN chunk_cost_us with a single chunk and TP=4.
        passes = 4 if p["scatter_dim"] == -2 and p["xblock"] == "stream" else 1
        assert case["weight_reads"] == passes
        assert case["weight_bytes"] == passes * (p["k"] // 32) * (p["n"] // 32) * tile_bytes
        assert case["input_bytes"] == p["m"] * p["k"] * 2
        assert case["dram_bytes"] == case["input_bytes"] + case["weight_bytes"]
        # Per-worker critical path, including an uneven last column.
        tile_products = 4 * p["P"] * (p["k"] // 32)
        cycles = tile_products * {"HiFi2": 32, "HiFi3": 48, "HiFi4": 64}[p["fidelity"]]
        assert case["compute_us"] == pytest.approx(cycles / 1350)
