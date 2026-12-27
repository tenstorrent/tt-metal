# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The commit-free GDN verify form (QWEN38_GDN_COMMIT_FREE) against the pick form on checkpoint GDN layer 0: two rows
states driven through the same passes (rows, then a commit of a random accept count), bitwise on every pass's output
rows and prefix states, and on the committed state and FIR history once the commit-free form is materialized; then
the traced half + commit of both forms. Env: QWEN38_FUSED_DEVICE_TEST=1; QWEN38_GCF_ROWS (default 4,2)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import HIDDEN_SIZE, RESIDUAL_BRANCHES
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _PARAMS, _compare, _free, _host
from models.demos.blackhole.qwen38_flash_next.tests.test_verify_mixer_timing_device import _timed
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan, row_ccl

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

GDN_LAYER = 0
ROWS = [int(r) for r in os.environ.get("QWEN38_GCF_ROWS", "4,2").split(",") if r]
PASSES = 6


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_gdn_rows_commit_free(tp_harness, monkeypatch):
    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)
    row_ccl.prepare(mesh)
    layer = harness.build_builder().build_backbone_layer(GDN_LAYER)
    gdn = layer.attention
    contract = gdn.mesh_contract
    generator = torch.Generator().manual_seed(1116)
    failures = []
    for rows in ROWS:
        constants = gdn.allocate_rows_constants(rows)
        monkeypatch.setenv(gdn_rows_scan.COMMIT_FREE_ENV, "0")
        pick_rows = gdn.allocate_rows_state(constants)
        monkeypatch.setenv(gdn_rows_scan.COMMIT_FREE_ENV, "1")
        free_rows = gdn.allocate_rows_state(constants)
        monkeypatch.setenv(gdn_rows_scan.COMMIT_FREE_ENV, "0")
        assert gdn_rows_scan.buffers_of(free_rows).cand is not None, "the commit-free rows state has no candidates"
        pick_state = layer.allocate_generic_state().attention
        free_state = layer.allocate_generic_state().attention
        accepted = mtp_v2._upload_replicated(
            mesh, contract, torch.full((1, 1, 1, 1), float(rows - 1)), ttnn.float32, ttnn.TILE_LAYOUT, label="gcf a"
        )

        def write_accepted(value):
            host = ttnn.from_torch(
                torch.full((1, 1, 1, 1), float(value)),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
            )
            ttnn.copy_host_to_device_tensor(host, accepted)

        def block_rows():
            host = (torch.randn((1, RESIDUAL_BRANCHES, 32, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
            residual = harness.upload_sharded(host)
            block, gr_state = layer.attention_gr.read_rows(residual, flat_views=True)
            _free(residual, gr_state.injection)
            return block

        # a non-zero committed state: one pick-form pass, its last row committed
        block = block_rows()
        warm = gdn.forward_rows(block, pick_state, pick_rows, full_tile=True)
        _free(warm.hidden_rows, warm.final_state)
        write_accepted(rows - 1)
        selectors = gdn_module.build_rows_selectors(accepted, constants)
        gdn.commit_rows(pick_state, pick_rows, selectors)
        selectors.deallocate()
        gdn_module._copy_inplace(pick_state.recurrent, free_state.recurrent, label="gcf state")
        gdn_module._copy_inplace(pick_rows.history, free_rows.history, label="gcf history")
        write_accepted(rows - 1)
        gdn.seed_rows_commit_free(free_state, free_rows, accepted)
        accepts = [int(torch.randint(0, rows, (1,), generator=generator)) for _ in range(PASSES)]
        accepts[0], accepts[-1] = 0, rows - 1
        for index, accept in enumerate(accepts):
            block = block_rows()
            results = {}
            for name, state, rows_state in (("pick", pick_state, pick_rows), ("free", free_state, free_rows)):
                result = gdn.forward_rows(block, state, rows_state, full_tile=True)
                results[name] = (_host(result.hidden_rows), _host(gdn_rows_scan.buffers_of(rows_state).prefix))
                _free(result.hidden_rows, result.final_state)
            _free(block)
            for part, label in ((0, "output"), (1, "prefix")):
                if not _compare(f"R={rows} pass {index} {label}", results["free"][part], results["pick"][part]):
                    failures.append(f"R={rows} pass {index} {label}")
            write_accepted(accept)
            selectors = gdn_module.build_rows_selectors(accepted, constants)
            gdn.commit_rows(pick_state, pick_rows, selectors)
            gdn.commit_rows(free_state, free_rows, selectors)
            selectors.deallocate()
        gdn.materialize_rows_commit_free(free_state, free_rows)
        for label, got, expected in (
            ("state", free_state.recurrent, pick_state.recurrent),
            ("history", free_rows.history, pick_rows.history),
        ):
            if not _compare(f"R={rows} materialized {label}", _host(got), _host(expected)):
                failures.append(f"R={rows} materialized {label}")

        # traced: the half with its commit, both forms (the commit-free one keeps reading slot `accepted`)
        residual = [
            harness.upload_sharded(
                (torch.randn((1, RESIDUAL_BRANCHES, 32, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
            )
        ]
        selectors = gdn_module.build_rows_selectors(accepted, constants)

        def half(state, rows_state):
            def step():
                block, gr_state = layer.attention_gr.read_rows(residual[0], flat_views=True)
                gdn.commit_rows(state, rows_state, selectors)
                result = gdn.forward_rows(block, state, rows_state, full_tile=True)
                _free(result.final_state, block)
                out = layer.attention_gr.write_rows(result.hidden_rows, gr_state)
                _free(result.hidden_rows, residual[0], gr_state.injection)
                residual[0] = out

            return step

        _timed(mesh, f"gcf R={rows} half+commit pick", half(pick_state, pick_rows))
        _timed(mesh, f"gcf R={rows} half+commit free", half(free_state, free_rows))
        selectors.deallocate()
        _free(residual[0], accepted)
        pick_rows.deallocate()
        free_rows.deallocate()
    print(f"RESULT gcf failures={failures}")
    assert not failures, failures


LIFE_ROWS = [int(r) for r in os.environ.get("QWEN38_GCF_LIFE_ROWS", "4").split(",") if r]
LIFE_CYCLES = int(os.environ.get("QWEN38_GCF_LIFE_CYCLES", "4"))
LIFE_DECODE_STEPS = 2


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_gdn_rows_commit_free_lifecycle(tp_harness, monkeypatch):
    """Verify mode entered and left as mtp_v2's enter_verify_mode / leave_verify_mode do (history sync, accept write,
    seed; final accept write, commit, materialize, conv phase, state sync), with 1-row decode steps between the
    cycles, at short and long positions: the commit-free form bitwise against the pick form on every pass's output
    rows and prefix states, the materialized state and history, and every decode step's output and state."""

    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)
    row_ccl.prepare(mesh)
    layer = harness.build_builder().build_backbone_layer(GDN_LAYER)
    gdn = layer.attention
    contract = gdn.mesh_contract
    generator = torch.Generator().manual_seed(1117)
    failures = []

    def residual_of(rows):
        host = (torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
        return harness.upload_sharded(host)

    def check(label, got, expected):
        if not _compare(label, got, expected):
            failures.append(label)

    for rows in LIFE_ROWS:
        constants = gdn.allocate_rows_constants(rows)
        monkeypatch.setenv(gdn_rows_scan.COMMIT_FREE_ENV, "0")
        pick_rows = gdn.allocate_rows_state(constants)
        monkeypatch.setenv(gdn_rows_scan.COMMIT_FREE_ENV, "1")
        free_rows = gdn.allocate_rows_state(constants)
        monkeypatch.setenv(gdn_rows_scan.COMMIT_FREE_ENV, "0")
        assert gdn_rows_scan.buffers_of(free_rows).cand is not None, "the commit-free rows state has no candidates"
        forms = {
            "pick": (layer.allocate_generic_state().attention, pick_rows),
            "free": (layer.allocate_generic_state().attention, free_rows),
        }
        accepted = mtp_v2._upload_replicated(
            mesh, contract, torch.full((1, 1, 1, 1), float(rows - 1)), ttnn.float32, ttnn.TILE_LAYOUT, label="gcl a"
        )
        gdn.bind_rows_accept(free_rows, accepted)

        def write_accepted(value):
            host = ttnn.from_torch(
                torch.full((1, 1, 1, 1), float(value)),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
            )
            ttnn.copy_host_to_device_tensor(host, accepted)

        def decode_step(label):
            residual = residual_of(1)
            outputs = {}
            for name, (state, _) in forms.items():
                block, gr_state = layer.attention_gr.read(residual, prefetch=gdn.decode_prefetch())
                result = gdn.forward_decode(block, state)
                outputs[name] = (_host(result.hidden_sharded), _host(state.recurrent))
                _free(block, result.hidden_sharded, gr_state.injection)
            _free(residual)
            check(f"R={rows} {label} output", outputs["free"][0], outputs["pick"][0])
            check(f"R={rows} {label} state", outputs["free"][1], outputs["pick"][1])

        # a non-zero 1-row state: decode steps from zero on both
        position = 200
        for step in range(3):
            decode_step(f"warm decode {step}")
            position += 1
        for cycle in range(LIFE_CYCLES):
            if cycle == LIFE_CYCLES // 2:
                position += 16000  # the long-context half of the cycles (the conv phase moves with it)
            # enter_verify_mode: history from the 1-row state, accept = rows - 1, then the seed
            for name, (state, rows_state) in forms.items():
                gdn.sync_rows_history_from_state(state, rows_state)
            write_accepted(rows - 1)
            for name, (state, rows_state) in forms.items():
                gdn.seed_rows_commit_free(state, rows_state, accepted)
            passes = int(torch.randint(1, 4, (1,), generator=generator))
            for index in range(passes):
                if index > 0:
                    # the previous pass's commit (the pick program; a no-op for the commit-free form)
                    accept = int(torch.randint(0, rows, (1,), generator=generator))
                    write_accepted(accept)
                    selectors = gdn_module.build_rows_selectors(accepted, constants)
                    for name, (state, rows_state) in forms.items():
                        gdn.commit_rows(state, rows_state, selectors)
                    selectors.deallocate()
                    position += accept + 1
                residual = residual_of(32)
                results = {}
                for name, (state, rows_state) in forms.items():
                    block, gr_state = layer.attention_gr.read_rows(residual, flat_views=True)
                    result = gdn.forward_rows(block, state, rows_state, full_tile=True)
                    results[name] = (_host(result.hidden_rows), _host(gdn_rows_scan.buffers_of(rows_state).prefix))
                    _free(block, gr_state.injection, result.hidden_rows, result.final_state)
                _free(residual)
                check(f"R={rows} cycle {cycle} pass {index} output", results["free"][0], results["pick"][0])
                check(f"R={rows} cycle {cycle} pass {index} prefix", results["free"][1], results["pick"][1])
            # leave_verify_mode: committed rows (any of 1..rows), its commit, the materialize, the 1-row state
            committed = int(torch.randint(1, rows + 1, (1,), generator=generator))
            write_accepted(committed - 1)
            selectors = gdn_module.build_rows_selectors(accepted, constants)
            for name, (state, rows_state) in forms.items():
                gdn.commit_rows(state, rows_state, selectors)
            selectors.deallocate()
            for name, (state, rows_state) in forms.items():
                gdn.materialize_rows_commit_free(state, rows_state)
            position += committed
            check(
                f"R={rows} cycle {cycle} materialized state",
                _host(forms["free"][0].recurrent),
                _host(forms["pick"][0].recurrent),
            )
            check(f"R={rows} cycle {cycle} materialized history", _host(free_rows.history), _host(pick_rows.history))
            for name, (state, rows_state) in forms.items():
                state.conv_phase = position % gdn_module.CONV_KERNEL_SIZE
                gdn.sync_state_from_rows_history(rows_state, state)
            print(f"RESULT gcl R={rows} cycle {cycle} passes={passes} committed={committed} position={position}")
            for step in range(LIFE_DECODE_STEPS):
                decode_step(f"cycle {cycle} decode {step}")
                position += 1
        _free(accepted)
        pick_rows.deallocate()
        free_rows.deallocate()
    print(f"RESULT gcl failures={failures}")
    assert not failures, failures
