# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Serving contract, "Attention and cache writes" (gates assemble): the chunk starts tt-d-gen sends, on a stack whose
GDP layers carry a state that stands at one position only (the end of the last chunk the slot ran).

The framework's chunk-start tests (L.starts) stop at the first layer with fixed state, and layer 0 is GDP, so they
check nothing here; these do, on the device model of every brought-up layer, against the goldens (any prefix of a
golden's tokens has the golden's DSA rows; the GDP state only at the golden's snapshots). Plans come from tt-d-gen's
rules (bringup_fw.testing.server_rules: prefill_writer.cpp, backend_runtime.cpp, prefix_indexer.hpp).

  short_last_chunk      the contract rung's one-chunk prompt ending seq - 32: pad rows never enter conv_state or
                        gdp_state (GDP state vs the golden's snapshot there), DSA rows vs golden, the pad record zero
  cold_mid_record       a cold prompt over two chunks ending mid-record (DSA rows vs golden, the pad rows of its last
                        record zero), then a new request at 0 on the same state over two full chunks: start 0 resets
                        every GDP state (GDP state vs the golden's final state, DSA rows vs golden)
  resume_pulled_back    (prefix reuse on, or a max_seq the chunk does not divide; else the server never sends it) a
                        short request ending on a 64-aligned position inside a chunk, a follow-up that starts there (the
                        state continues from where it stands), its last chunk pulled back to max_seq - chunk over rows
                        the state already holds: those rows are not fed again (DSA rows there unchanged, the final GDP
                        state vs the golden)

Metrics: contract_failed_<test>, the PCCs per case, name and layer.
"""

from __future__ import annotations

import pytest
import torch
from bringup_fw.testing import server_rules as R
from bringup_fw.testing.contract import contract_rung
from bringup_fw.testing.harness import device_timeout, mesh_parametrize, spec

from models.demos.nemochonk_flash_422b_a24b_preview.tests.bringup.contract import _common as C

s = spec()
G = C.Geometry(s)


def skip_without_mesh(mesh_device):
    if mesh_device is None:
        pytest.skip("CPU proof mode: no mesh, nothing on the device to check")


def setup(mesh_device, max_seq: int):
    model = C.device_model(s, mesh_device, G.layers)
    return model, C.new_state(model, max_seq)


@mesh_parametrize
@device_timeout(s)
def test_short_last_chunk_state(mesh_device):
    skip_without_mesh(mesh_device)
    name = contract_rung(s)
    g = C.golden(s, name)
    n = g.seq - G.tail
    plan = R.chunk_plan(n, 0, g.chunk, g.seq)
    print(f"short_last_chunk: rung {name}, prompt {n}, plan {plan}", flush=True)
    model, state = setup(mesh_device, g.seq)
    tokens = g.tokens()
    C.run_plan(model, state, G.layers, tokens, plan, g.chunk)
    fails = []
    C.check_fixed_vs_golden(fails, "short_last_chunk", state, g, G.gdp, n, n, G.state_thr)
    C.check_kv_vs_golden(fails, "short_last_chunk", state, g, G.dsa, 0, n, G.kv_thr)
    C.check_pad_zero(fails, "short_last_chunk", state, G.dsa, n, g.seq)
    C.report("short_last_chunk", fails)


@mesh_parametrize
@device_timeout(s)
def test_cold_mid_record_then_restart(mesh_device):
    skip_without_mesh(mesh_device)
    name = C.rung_with(s, G.chunk, 2)
    g = C.golden(s, name)
    n = g.seq - g.chunk // 2 + 17
    n = n - 1 if n % C.RECORD == 0 else n
    first = R.chunk_plan(n, 0, g.chunk, g.seq)
    assert len(first) == 2 and n % C.RECORD, first
    second = R.chunk_plan(g.seq, 0, g.chunk, g.seq)
    print(f"cold_mid_record: rung {name}, prompt {n} {first}, then a new request {g.seq} {second}", flush=True)
    model, state = setup(mesh_device, g.seq)
    tokens = g.tokens()
    fails = []
    C.run_plan(model, state, G.layers, tokens, first, g.chunk)
    C.check_kv_vs_golden(fails, "cold_mid_record", state, g, G.dsa, 0, n, G.kv_thr)
    C.check_pad_zero(fails, "cold_mid_record", state, G.dsa, n, g.seq)
    # a new request on the same slot: start 0 resets the GDP state, which stands at n
    C.run_plan(model, state, G.layers, tokens, second, g.chunk)
    C.check_fixed_vs_golden(fails, "restart", state, g, G.gdp, None, g.seq, G.state_thr)
    C.check_kv_vs_golden(fails, "restart", state, g, G.dsa, 0, g.seq, G.kv_thr)
    C.report("cold_mid_record", fails)


@mesh_parametrize
@device_timeout(s)
def test_resume_pulled_back(mesh_device):
    skip_without_mesh(mesh_device)
    if not C.flag(s, "prefix_reuse") and G.max_seq % G.chunk == 0:
        pytest.skip(
            "prefix reuse off and max_seq a multiple of the chunk: every request starts at 0 on chunk boundaries, so "
            "the server never resumes inside a chunk nor pulls a last chunk back"
        )
    name = C.rung_with(s, G.chunk, 2)
    g = C.golden(s, name)
    res = R.KV_BLOCK * max(1, round(g.chunk * 0.575 / R.KV_BLOCK))  # 64-aligned, inside the first chunk
    res = res if res % g.chunk else res - R.KV_BLOCK
    plan = R.chunk_plan(g.seq, res, g.chunk, g.seq)
    assert R.pulled_back(plan) and plan[0][0] == res, plan
    lo, hi = plan[-1][0], plan[-2][1]  # the overlap the pulled-back chunk recomputes
    print(f"resume_pulled_back: rung {name}, short request {res}, follow-up {g.seq} {plan}, overlap [{lo}, {hi})")
    model, state = setup(mesh_device, g.seq)
    tokens = g.tokens()
    fails = []
    C.run_plan(model, state, G.layers, tokens, [(0, res)], g.chunk)
    C.run_plan(model, state, G.layers, tokens, plan[:-1], g.chunk)
    held = {i: C.kv_rows(state, i, hi) for i in G.dsa}
    C.run_plan(model, state, G.layers, tokens, plan[-1:], g.chunk)
    for i in G.dsa:
        now = C.kv_rows(state, i, hi)
        for k in C.KV_NAMES:
            if not torch.equal(now[k][lo:hi], held[i][k][lo:hi]):
                fails.append(
                    f"resume_pulled_back: layer {i} {k}: rows [{lo}, {hi}) changed when the pulled-back chunk ran "
                    "over them (they lie below the slot's state position: not fed again)"
                )
    C.check_fixed_vs_golden(fails, "resume_pulled_back", state, g, G.gdp, None, g.seq, G.state_thr)
    C.check_kv_vs_golden(fails, "resume_pulled_back", state, g, G.dsa, 0, g.seq, G.kv_thr)
    C.report("resume_pulled_back", fails)
