# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP.1 (FABRIC_PROGRAMS=mesh): run a ds41 fabric op's byte test with the per-chip programs merged into mesh programs.

The op tests (test_gather_engine_op, test_owned_send_ops, test_glued_derive_ops, test_glued_ops,
test_sn1_snapshot_once) check every chip's bytes against the host; the per-chip programs passed them (their recorded
runs), so a pass with FABRIC_PROGRAMS=mesh is the merged program byte-equal to the per-chip programs on every chip.
``mesh_programs`` (a fixture body) sets the switch for the test and then checks, from the op's build statistics
(ttnn.bringup.ds41.mesh_program_stats), that its builds did merge: every merged build of ``names`` in fewer programs
than chips, the kinds of ``one`` (chips alike on a torus) in one program for the mesh."""

from __future__ import annotations

import os

TORUS_ONE = ("gather_engine", "chunk_program OWNED_SEND", "chunk_program DERIVE", "layer_send SNAP_ONCE")


def mesh_programs(monkeypatch, names: tuple, one: tuple = TORUS_ONE):
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    monkeypatch.setenv(settings.env_name("FABRIC_PROGRAMS"), "mesh")
    if settings.snap is not None:
        monkeypatch.setitem(settings.snap, "FABRIC_PROGRAMS", "mesh")
    before = dict(ttnn.bringup.ds41.mesh_program_stats())
    yield
    after = dict(ttnn.bringup.ds41.mesh_program_stats())
    seen = {}
    for name in names:
        a = after.get(name, [0, 0, 0, 0])
        b = before.get(name, [0, 0, 0, 0])
        d = [x - y for x, y in zip(a, b)]
        seen[name] = d
        print(f"[OP.1] {name}: builds {d[0]} (merged {d[3]}), chips {d[1]}, programs {d[2]}", flush=True)
    for name, (builds, chips, programs, merged) in seen.items():
        if builds == 0:
            continue  # (no new geometry: its programs were built by an earlier test of the process)
        assert merged == builds, f"{name}: {builds - merged} builds without mesh_program"
        assert programs < chips, f"{name}: {builds} builds, {chips} chips in {programs} programs: nothing merged"
        if name in one and os.environ.get("OP1_TORUS", "1") == "1":
            assert programs == builds, f"{name}: {programs} programs for {builds} builds (expected one a build)"
