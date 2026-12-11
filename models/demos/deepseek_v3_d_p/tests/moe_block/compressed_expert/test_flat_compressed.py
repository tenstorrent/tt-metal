# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ttnn.experimental.moe_block.flat_routed_expert with compressed weights (weight_tables) on one Blackhole chip.

The production flat routed expert - its weight streaming, rings, schedule and x / h paths - with each weight tile
bfp4, bfp2 or zero, packed tightly in DRAM (compressed_flat_weights.py), its matmuls compressed_custom_mm. Checked
against a torch reference of the weights as the device holds them (each tile dequantized from its format), as the
bfp4 op's test does, then timed against the bfp4 op on the same routing.
"""

import importlib.util
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_block import compressed_flat_weights as cfw
from tt_py_test_utils_common.utility_functions import comp_pcc

REPO = Path(__file__).resolve().parents[6]
FLAT_TESTS = REPO / "tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cases = _load("flat_cases", FLAT_TESTS / "flat_cases.py")
weights_py = _load(
    "flat_routed_expert_weights",
    REPO / "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/flat_routed_expert_weights.py",
)

# Per-tile format shares (bfp4, bfp2, zero): glm the GLM-5.3 routed-expert BSPM archive (no bfp8), bfp4 all bfp4
SHARES = {"glm": (0.695, 0.249, 0.056), "bfp4": (1.0, 0.0, 0.0)}


def _codes_fn(shares):
    """Formats at random with these shares, the same for every expert of one weight set (the sets repeat)."""

    def codes_fn(name, expert, kt, nt):
        seed = ("wg", "wu", "wd").index(name) * 100 + expert % cases.N_W
        return cfw.random_codes(shares, seed)(name, expert, kt, nt)

    return codes_fn


def _rm(t, dt, device):
    return ttnn.from_torch(
        t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _skip_unless_supported(device):
    if ttnn.get_arch_name() != "blackhole":
        pytest.skip("Blackhole only")
    if device.compute_with_storage_grid_size().y < 10:
        pytest.skip("laid out for a 10-row Blackhole grid")


def _compressed_plan(device, op, md, E):
    """(layout, plan as_dict) of the op's plan with compressed weights: the same weight layout, each core's table
    in its arena."""
    layout = weights_py.flat_layout(op.layout, compressed_weights=True)
    lay = ttnn._ttnn.operations.experimental.moe_block.flat_routed_expert_plan(
        device, md["H"], md["I"], E, md["E"], op.m, weights_bf8=False, pin=op.pin, layout=layout
    ).as_dict()
    assert weights_py.same_packing(op.lay, lay), "compressed weights must keep the bfp4 weight layout"
    return layout, lay


def _setup(device, model, chunk, formats):
    """(op with bfp4 weights, compressed (w_gu, w_d, tables, layout), the packing)."""
    md, E = cases.MODELS[model], cases.per_chip(model, "8x4", chunk)["epc"]
    wsets = cases.weight_sets(md["H"], md["I"])
    W_l = [wsets[e % cases.N_W] for e in range(E)]
    gids = [(md["E"] // E) * e + 1 for e in range(E)]
    op = weights_py.FlatRoutedExpert(
        device, [W_l], m=chunk, H=md["H"], I=md["I"], gids=[gids], n_global=md["E"], act=md["act"], pin=1
    )
    layout, lay = _compressed_plan(device, op, md, E)
    packed = cfw.pack_compressed_flat_weights(W_l, lay, _codes_fn(SHARES[formats]))
    got, bfp4 = cfw.compressed_bytes(packed)
    logger.info(f"{model} {formats}: {packed.tile_counts}, {got / bfp4:.3f} of the bfp4 bytes")
    return op, (*cfw.upload_compressed_flat_weights(packed, device), layout), packed


def _compressed_call(op, compressed, x, c_, r_, device):
    w_gu, w_d, tables, layout = compressed
    return ttnn.experimental.moe_block.flat_routed_expert(
        _rm(x, ttnn.bfloat16, device),
        _rm(c_, ttnn.uint32, device),
        _rm(r_, ttnn.uint32, device),
        op.gidx,
        w_gu,
        w_d,
        op.done,
        op.I,
        op.m,
        activation=op.act,
        pin=op.pin,
        layout=layout,
        weight_tables=tables,
    )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("formats", list(SHARES))
@pytest.mark.parametrize("model,chunk", [("glm53_flash", 5120), ("glm53", 5120)])
@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
def test_flat_compressed_pcc(device, model, chunk, formats):
    """Two calls (the second after an L1 allocation moves the arena: the cache hit must patch every address, the
    tables' included), every active expert's rows against torch with the device's weights."""
    _skip_unless_supported(device)
    md = cases.MODELS[model]
    op, compressed, packed = _setup(device, model, chunk, formats)
    calls = [cases.case_inputs(model, chunk, seed) for seed in (1, 2)]
    rows = max(c[0].shape[0] for c in calls)
    pinned, entries = [], None
    for call, (x, c_, r_, _, spans) in enumerate(calls):
        x = torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))
        y = ttnn.to_torch(_compressed_call(op, compressed, x, c_, r_, device)).float()
        worst = 1.0
        for e, (o, c) in enumerate(spans):
            if not c:
                continue
            sel = list(range(0, c, max(1, c // 48)))[:48] + [c - 1]
            xe = x[o : o + c][sel].to(torch.bfloat16).float()
            wg, wu, wd = packed.dequantized[e]
            ref = weights_py.act_ref(xe @ wg, xe @ wu, md["act"]) @ wd
            ok, pcc = comp_pcc(ref, y[o : o + c][sel], 0.99)
            worst = min(worst, float(pcc))
            assert ok, (call, e, c, pcc)
        logger.info(f"{model} {formats} call {call}: worst expert pcc {worst:.6f}")
        if entries is None:
            entries = device.num_program_cache_entries()
        else:
            assert device.num_program_cache_entries() == entries, "the second call missed the program cache"
        pinned.append(
            ttnn.from_torch(
                torch.zeros(32 * 110 // 16, 32),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        )
    op.close()


checks = _load("flat_checks", FLAT_TESTS / "test_flat_routed_expert_checks.py")
from tt_py_test_utils_common.moe_block_op_checks import PERF_RUNS, median_us, op_device_times  # noqa: E402

PERF_CASES = [
    c
    for c in checks.CASES
    if c.model in ("glm53", "glm53_flash") and c.routing in checks.PERF_ROUTINGS and c.chunk <= 7680
]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("case", PERF_CASES, ids=[c.id for c in PERF_CASES])
@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
def test_flat_compressed_perf(device, case):
    """Device time (median of PERF_RUNS calls) of the bfp4 op and of the compressed op (glm formats, all bfp4) on one
    routing."""
    _skip_unless_supported(device)
    md = cases.MODELS[case.model]
    x, c_, r_, gids, spans = checks._inputs(case)
    wsets = cases.weight_sets(md["H"], md["I"])
    W_l = [wsets[e % cases.N_W] for e in range(len(gids))]
    op = weights_py.FlatRoutedExpert(
        device, [W_l], m=case.chunk, H=md["H"], I=md["I"], gids=[gids], n_global=md["E"], act=md["act"], pin=1
    )
    args = (_rm(x, ttnn.bfloat16, device), _rm(c_, ttnn.uint32, device), _rm(r_, ttnn.uint32, device))
    runs = {"bfp4": lambda: op(*args)}
    ratio = {"bfp4": 1.0}
    layout, lay = _compressed_plan(device, op, md, len(gids))
    for formats in SHARES:
        packed = cfw.pack_compressed_flat_weights(W_l, lay, _codes_fn(SHARES[formats]), dequantize=False)
        got, bfp4 = cfw.compressed_bytes(packed)
        ratio[f"compressed_{formats}"] = got / bfp4
        w_gu, w_d, tables = cfw.upload_compressed_flat_weights(packed, device)
        runs[
            f"compressed_{formats}"
        ] = lambda w_gu=w_gu, w_d=w_d, tables=tables: ttnn.experimental.moe_block.flat_routed_expert(
            *args,
            op.gidx,
            w_gu,
            w_d,
            op.done,
            op.I,
            op.m,
            activation=op.act,
            pin=op.pin,
            layout=layout,
            weight_tables=tables,
        )
    us = {}
    for name, call in runs.items():
        ttnn.deallocate(call())  # (warm: program build)

        def run(call=call):
            for _ in range(PERF_RUNS):
                ttnn.deallocate(call())

        t = op_device_times(device, run, checks.FLAT_OPS)["flat_routed_expert"][-PERF_RUNS:]
        assert len(t) == PERF_RUNS, (name, len(t))
        us[name] = median_us(t)
    base = us["bfp4"]
    logger.info(
        f"PERF {case.id} (rows {sum(c for _, c in spans)}): "
        + ", ".join(f"{n} {v:.1f} us ({v / base - 1:+.1%}, {ratio[n]:.3f} of bfp4 bytes)" for n, v in us.items())
    )
    op.close()
