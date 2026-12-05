# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""DT.1: the gather engine's table derived on the device (ttnn.bringup.ds41.gather_engine DERIVE, GATHER_TABLE_SOURCE=
device) vs the host-built table (tt/gather_engine.Engine.piece / write_table), on the model's mesh, mesh only (no
model).

Random plan shapes (pieces 1..MAXP, entries 1..NS, destination maps, ready bits, slots, quanta, pages, oob / mcast) and
random chunk headers (tt/glued_derive.header_words' layout: n, (slot, actual_start, actual_end, gws) x segments) in the
engine input's place (the header after W id words of one page: a byte offset) or alone (offset 0), and single requests
(no header: the start a launch value). Starts cover 0, below one chunk (empty entries: cleared), exact chunk multiples
and ~1M. Every entry's range is computed on the host as the model computes it today (gather_hide._e_init: H
(start // chunk) M, K index_keys._span's rows // 32 x band, T [h, ceil((start + chunk) / chunk) M); single_gather: h),
and the derived table read back from EVERY chip must equal ``write_table``'s bytes (pieces, zero rows, zero progress
pages). Templates are reused across starts (one a shape); no program is built after each kind's first launch.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh \\
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_gather_table_derive.py"
"""

import os
import random

import pytest
import torch

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_LAYERS = "executed"
CASES = int(os.environ.get("DT1_CASES", "24"))
CHUNK = 8192


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


@mesh_parametrize(timeout_s=1200)
def test_gather_table_derive(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import cores, gather_engine
    from models.demos.deepseek_v41_flash_d_p.tt.gather_engine import D_RANGE, D_TAIL, MAXP, NS, SEG_VALUE, Engine
    from models.demos.deepseek_v41_flash_d_p.tt.glued_derive import GLUED_SEGS, HDR_WORDS
    from models.demos.deepseek_v41_flash_d_p.tt.owned_gather import links

    mesh = mesh_device
    cores.init_caps(mesh)
    eng = Engine(mesh, links(), "col11")
    n = eng.n
    rng = random.Random(20261204)
    bufs = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 64, 80]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(12)
    ]
    W = 256  # (the engine input's id words before the header in its page)

    def header(starts: list, inline: bool):
        w = [len(starts)]
        for k, st in enumerate(starts):
            w += [k, st, st + 2048, st]
        w += [0] * (HDR_WORDS - len(w))
        row = ([rng.randrange(1 << 31) for _ in range(W)] if inline else []) + w
        t = torch.tensor(row, dtype=torch.int64).to(torch.int32).view(1, 1, 1, len(row))
        dev = ttnn.from_torch(
            t,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        return dev, (4 * W if inline else 0)

    def a_start() -> int:
        return rng.choice(
            [0, 64 * rng.randrange(1, CHUNK // 64), CHUNK * rng.randrange(1, 128), 64 * rng.randrange(1, 16256)]
        )

    def shape(single: bool):
        """[(piece kind, R, axis, page, [(buf, kind, seg, C, M, sh, mul)], dest, ready, slot, q_us, oob, mcast)]."""
        out = []
        for i in range(1 if single else rng.randrange(1, MAXP + 1)):
            kind = "H" if single else rng.choice("HKT")
            ne = 1 if single else rng.randrange(1, NS + 1)
            axis = 0 if single else rng.randrange(2)
            page = 320 if kind != "K" else 1088
            if single:
                dest = [0] * n
            else:
                dest = [rng.choice([None] + list(range(ne))) for _ in range(n)]
            ents = []
            for j in range(ne):
                seg = SEG_VALUE if single else rng.randrange(GLUED_SEGS)
                M = rng.choice([16, 64, 128, 2048])
                if kind == "K":
                    ents.append((rng.choice(bufs), D_RANGE, seg, CHUNK, M, 5, 4))
                else:
                    ents.append((rng.choice(bufs), D_TAIL if kind == "T" else D_RANGE, seg, CHUNK, M, 0, 1))
            mc = single and eng.mcast_ok(0, dest) and rng.random() < 0.5
            out.append(
                (
                    kind,
                    1 << 22,
                    axis,
                    page,
                    ents,
                    dest,
                    rng.randrange(32),
                    rng.randrange(gather_engine.NSLOT),
                    rng.choice([30.0, 60.0]),
                    kind == "T",
                    mc,
                )
            )
        return out

    def host_range(e, st: int):
        _, kind, _, C, M, sh, mul = e
        c = st // C
        if kind == D_TAIL:  # (gather_hide._e_init's tails: [h, nb stripe // ratio))
            return c * M, _ceil(st + C, C) * M
        if sh:  # (the keys: index_keys._span's c wr rows, // 32 x 32, then // 32 x band pages)
            return 0, (c * M) // 32 * 32 // 32 * mul
        return 0, c * M  # (a history: (start // chunk) (stripe // ratio))

    builds0 = None
    results = []
    gather_engine.CHECK = []
    try:
        shapes = [(shape(True), True) for _ in range(3)] + [(shape(False), False) for _ in range(5)]
        for case in range(CASES):
            sh_, single = shapes[case % len(shapes)]
            starts = [a_start() for _ in range(GLUED_SEGS)]
            start = max(CHUNK, a_start())
            pieces, dps = [], []
            for kind, R, axis, page, ents, dest, ready, slot, q_us, oob, mc in sh_:
                he = []
                for e in ents:
                    st = start if e[2] == SEG_VALUE else starts[e[2]]
                    lo, hi = host_range(e, st)
                    he.append((e[0], lo, hi))
                pieces.append(eng.piece(bufs[0], R, axis, page, he, dest, ready, slot, q_us, oob, mc))
                dps.append(eng.dpiece(bufs[0], R, axis, page, ents, dest, ready, slot, q_us, oob, mc))
            hdr = None if single else header(starts, inline=case % 2 == 0)
            eng.write_table_derived(dps, hdr, start if single else 0, check=pieces, kind=f"case{case}")
            rec = gather_engine.CHECK[-1]
            results.append(rec)
            print(
                f"[DT.1] case {case} {'single' if single else 'header'} pieces {len(pieces)} "
                f"equal {rec['equal']} bad chips {rec['bad_chips']}",
                flush=True,
            )
            if hdr is not None:
                ttnn.deallocate(hdr[0])
            if case == 5:  # (every kind launched once: single, inline header, header alone)
                builds0 = mesh.num_program_cache_entries()
        builds = mesh.num_program_cache_entries() - builds0
    finally:
        gather_engine.CHECK = None
        for b in bufs:
            ttnn.deallocate(b)
    bad = [r for r in results if not r["equal"]]
    print(
        f"[DT.1] {len(results)} tables, {len(bad)} differ, templates {len(eng._tpl)}, builds after warm-up {builds}",
        flush=True,
    )
    assert not bad, bad
    assert builds == 0, f"{builds} programs built after every kind ran once (runtime args only)"
