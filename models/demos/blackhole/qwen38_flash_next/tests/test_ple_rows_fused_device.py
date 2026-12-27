# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The verify rows' PLE on the fused lane programs (QWEN38_PLE_ROWS_FUSED) against the chain on checkpoint PLE layer
1 for R = 1..6 rows over several passes with nonzero histories. Bitwise on every device: the R-row host tilize and the conv
window with its delta add. To rounding, as the chain rounds the norm to bf16 before its weight and the kernel does not: a
group norm, the end-to-end delta and the rows state's normalized rows (the commit's input), and the injected residual. The
opt-in forms (DRAM-sharded linears, pair norms) are compared and reported without failing the test. Then forward_prepared_rows traced, chain vs fused variants.
Env: QWEN38_FUSED_DEVICE_TEST=1; QWEN38_PLR_ROWS (default 1,2,3,4,5,6); QWEN38_PLR_TIMING=0 skips the timing."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import HIDDEN_SIZE, RESIDUAL_BRANCHES, upload
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _PARAMS, _compare, _free, _host
from models.demos.blackhole.qwen38_flash_next.tests.test_verify_mixer_timing_device import _timed
from models.demos.blackhole.qwen38_flash_next.ttnn import ple as ple_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

ROWS = [int(r) for r in os.environ.get("QWEN38_PLR_ROWS", "1,2,3,4,5,6").split(",") if r]
TIMING = os.environ.get("QWEN38_PLR_TIMING", "1") != "0"
TIMED_ROWS = (4, 2)
VARIANTS = (fused_ple.ROWS_DRAM_SHARDED_ENV, fused_ple.ROWS_PAIR_ENV)  # opt-in forms: bitwise reported, timed
PASSES = 3
CLOSE = 0.005


def _padded(tensor):
    return [shard.cpu().to_torch_with_padded_shape() for shard in ttnn.get_device_tensors(tensor)]


def _random_rows(harness, generator, shape, scale=1.0):
    return harness.upload_sharded((torch.randn(shape, generator=generator) * scale).to(torch.bfloat16))


def _prepared(mesh, generator, rows):
    host = torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    embedding = upload(mesh, host, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, shard_dim=3)
    return ple_module.Qwen38TTNNPLERowsPreparedInput(embedding, tuple(range(rows)), (None,) * (rows + 1))


def _seed_history(harness, generator, states):
    host = _random_rows(harness, generator, (1, ple_module.CONV_STATE_LENGTH, RESIDUAL_BRANCHES, HIDDEN_SIZE))
    for state in states:
        ple_module._copy_inplace(host, state.history, label="plr history")
    _free(host)


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_ple_rows_fused(tp_harness, monkeypatch):
    harness = tp_harness
    mesh = harness.mesh_device
    module = harness.build_builder()._build_ple()
    assert module._fused_forward_prepared_rows is not None, "the ple fused kernel is off"
    generator = torch.Generator().manual_seed(1116)
    failures = []

    def check(label, got, expected):
        if not _compare(label, got, expected):
            failures.append(label)

    def check_close(label, got, expected):
        pairs = [(g.double(), e.double()) for g, e in zip(got, expected, strict=True)]
        worst = max(float((g - e).norm() / e.norm()) for g, e in pairs)
        print(f"RESULT plr {label}: largest relative difference of a device {worst:.2e}")
        if not worst < CLOSE:
            failures.append(label)

    for rows in ROWS:
        chain_state = module.allocate_rows_state(rows)
        fused_state = module.allocate_rows_state(rows)
        token_shape = (1, rows, RESIDUAL_BRANCHES, HIDDEN_SIZE)

        prepared = _prepared(mesh, generator, rows)
        tiles = fused_ple.row_tiles(prepared.embedding_rows)
        expected = ttnn.to_layout(prepared.embedding_rows, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        check(f"R={rows} row_tiles", _padded(tiles), _padded(expected))
        _free(tiles, expected)

        x = _random_rows(harness, generator, token_shape, 3.0)
        chain_norm = module._distributed_group_norm_rows(x, module.weights.norm_key, rows)
        fused_norm = fused_ple._group_norm_lanes(module, x, module.weights.norm_key, rows)
        check_close(f"R={rows} group norm", _host(fused_norm), _host(chain_norm))
        _free(x, chain_norm, fused_norm)

        for index in range(PASSES):
            _seed_history(harness, generator, (chain_state, fused_state))
            normalized = _random_rows(harness, generator, token_shape)
            ple_module._copy_inplace(normalized, chain_state.normalized, label="plr normalized")
            gated = _random_rows(harness, generator, token_shape, 0.5)
            conv = module._convolve_rows(chain_state)
            chain_delta = ttnn.add(gated, conv, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            taps = module.weights.conv_taps
            fused_delta = fused_ple.conv_window(chain_state.history, chain_state.normalized, taps, gated)
            check(f"R={rows} pass {index} conv window", _host(fused_delta), _host(chain_delta))
            _free(normalized, gated, conv, chain_delta, fused_delta)

            _seed_history(harness, generator, (chain_state, fused_state))
            residual = _random_rows(harness, generator, token_shape, 4.0)
            results = {}
            for name, state, flag in (("chain", chain_state, "0"), ("fused", fused_state, "1")):
                monkeypatch.setenv(fused_ple.ROWS_FUSED_ENV, flag)
                result = module.forward_prepared_rows(residual, prepared, state)
                results[name] = (_host(result.residual_delta), _host(state.normalized))
                _free(result.residual_delta)
            check_close(f"R={rows} pass {index} delta", results["fused"][0], results["chain"][0])
            check_close(f"R={rows} pass {index} normalized", results["fused"][1], results["chain"][1])
            monkeypatch.setenv(fused_ple.ROWS_FUSED_ENV, "1")
            for variant in VARIANTS:
                if variant == fused_ple.ROWS_DRAM_SHARDED_ENV and module.decode_activation_memory_config is None:
                    continue
                monkeypatch.setenv(variant, "1")
                label = f"R={rows} pass {index} {variant}=1 delta (opt-in, reported)"
                try:
                    result = module.forward_prepared_rows(residual, prepared, fused_state)
                except Exception as error:  # an opt-in form must not hide the default form's verdict
                    print(f"RESULT plr {label} FAILED {type(error).__name__}: {str(error)[:300]}")
                else:
                    _compare(label, _host(result.residual_delta), results["chain"][0])
                    _free(result.residual_delta)
                monkeypatch.setenv(variant, "0")
            _free(residual)

            branch_shape = (1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE)
            branch_host = (torch.randn(branch_shape, generator=generator) * 4.0).to(torch.bfloat16)
            injected = {}
            for name, state, flag in (("chain", chain_state, "0"), ("fused", fused_state, "1")):
                monkeypatch.setenv(fused_ple.ROWS_FUSED_ENV, flag)
                out = module.inject_rows(harness.upload_sharded(branch_host), prepared, state)
                injected[name] = _host(out)
                _free(out)
            check_close(f"R={rows} pass {index} injected", injected["fused"], injected["chain"])
            prepared.release()
            prepared = _prepared(mesh, generator, rows)

        if TIMING and rows in TIMED_ROWS:
            residual = _random_rows(harness, generator, token_shape, 4.0)

            def forward(state, flag, row_tiles="1", dram_sharded="0", pair="0"):
                def step():
                    os.environ[fused_ple.ROWS_FUSED_ENV] = flag
                    os.environ[fused_ple.ROW_TILES_ENV] = row_tiles
                    os.environ[fused_ple.ROWS_DRAM_SHARDED_ENV] = dram_sharded
                    os.environ[fused_ple.ROWS_PAIR_ENV] = pair
                    result = module.forward_prepared_rows(residual, prepared, state)
                    _free(result.residual_delta)

                return step

            for _ in range(2):
                _timed(mesh, f"plr R={rows} chain", forward(chain_state, "0"))
                _timed(mesh, f"plr R={rows} fused", forward(fused_state, "1"))
                _timed(mesh, f"plr R={rows} fused row_tiles=0", forward(fused_state, "1", "0"))
                _timed(mesh, f"plr R={rows} fused pair=1", forward(fused_state, "1", pair="1"))
                if module.decode_activation_memory_config is not None:
                    _timed(mesh, f"plr R={rows} fused dram_sharded=1", forward(fused_state, "1", dram_sharded="1"))
                    _timed(mesh, f"plr R={rows} fused pair+dram", forward(fused_state, "1", "1", "1", "1"))
            for name in (fused_ple.ROW_TILES_ENV, *VARIANTS):
                os.environ.pop(name, None)
            _free(residual)
        monkeypatch.delenv(fused_ple.ROWS_FUSED_ENV, raising=False)
        prepared.release()
        chain_state.deallocate()
        fused_state.deallocate()
    print(f"RESULT plr failures={failures}")
    assert not failures, failures


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_ple_lane_rows_fused(tp_harness, monkeypatch):
    """Two users of four rows on the same programs against their chain, each user with its own conv history; then both
    traced. The chain sums the gate's products in another order, so the values agree to rounding."""

    harness, lanes, rows = tp_harness, 2, 4
    mesh, total = harness.mesh_device, lanes * rows
    module = harness.build_builder()._build_ple()
    generator = torch.Generator().manual_seed(77)
    state = module.allocate_lane_rows_state(lanes, rows)
    injected_shape = (1, RESIDUAL_BRANCHES, total, HIDDEN_SIZE)
    times = {}
    for index in range(PASSES):
        host = torch.randn((lanes, ple_module.CONV_STATE_LENGTH, RESIDUAL_BRANCHES, HIDDEN_SIZE), generator=generator)
        history = upload(mesh, host.to(torch.bfloat16), ttnn.bfloat16, shard_dim=3)
        ple_module._copy_inplace(history, state.history, label="lane history")
        _free(history)
        prepared = _prepared(mesh, generator, total)
        # Small against the injection: BF16 rounding of a large residual would hide the injection's own error.
        residual = (torch.randn(injected_shape, generator=generator) * 0.1).to(torch.bfloat16)
        results = {}
        for name, flag in (("chain", "0"), ("fused", "1")):
            monkeypatch.setenv(fused_ple.ROWS_FUSED_ENV, flag)
            out = module.inject_rows_lanes(harness.upload_sharded(residual), prepared, state)
            results[name] = [torch.cat([t.double() for t in _host(x)], dim=3) for x in (out, state.normalized)]
            _free(out)
        for label, chain, fused in zip(("injected", "normalized"), results["chain"], results["fused"]):
            delta = chain - residual.double() if label == "injected" else chain
            worst = max(
                float((f - c).norm() / d.norm()) for f, c, d in zip(fused.unbind(2), chain.unbind(2), delta.unbind(2))
            )
            print(f"RESULT lanes pass {index} {label}: largest difference by row {worst:.2e} of the injection")
            assert worst < 0.01
    for name, flag in (("chain", "0"), ("fused", "1")):
        monkeypatch.setenv(fused_ple.ROWS_FUSED_ENV, flag)
        token_rows = _random_rows(harness, generator, (1, total, RESIDUAL_BRANCHES, HIDDEN_SIZE))
        times[name] = _timed(
            mesh, f"lanes {name}", lambda: _free(module.forward_prepared_rows_lanes(token_rows, prepared, state))
        )
        _free(token_rows)
    print(f"RESULT lanes delta timings {times}")
