# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Audit T3 (k1_pack_audit_1): the pack kernel's scratch CB (90 KB at T=8192, cores 0..63) against persistent L1 buffers, EAGER launches.

Allocation-level check, written for the ttsim simulator (``bin/sim.sh run <task> -- python <this file> --T 8192``), also valid on a chip: the launch-time
validator (``ProgramImpl::validate_circular_buffer_region``) is host code and runs on EVERY eager launch, program-cache hits included.  The persistent stack
of the real model is emulated by SIZE (interleaved L1 tensors, 1 KB pages, equal bytes on every bank): 197,632 B/bank (QWEN4_GDN_RING_DRAM=1) and 689,152 B/bank
(default L1 GDN aux), the measured numbers of b5-ringlite S3.  Steps: launch on an empty L1 (miss, hit), with each stack, then with a wall that must clash
(the error text gives the exact CB region end), then back on the 689,152 B/bank stack (no corruption).  Every successful launch is bit-exact vs golden.
Limits: a trace replay has no per-replay check (the sim has no trace); the sim grid is 12x10, a harvested chip has fewer cores (the pack uses n <= 64).
"""

import argparse
import json
import re
import sys

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.prefill.k1_routing import E_LOC, E, K, check_pack, make_routing
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_pack

H, PAGE = 2048, 1024
STACKS = (("dram_aux_stack", 197632), ("l1_aux_stack", 689152))  # B per bank, b5-ringlite S3

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--routing", default="random")
ap.add_argument("--chip", type=int, default=2)
a = ap.parse_args()
T, LO = a.T, E_LOC * a.chip


def rec(**k):
    print(json.dumps({"T": T, "sim": 1, **k}), flush=True)


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=4096)
rc = 0
try:
    dram, rm, l1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG
    g = mesh.compute_with_storage_grid_size()
    nb = int(g.x) * int(g.y)
    pk = moe_pack.LocalRoutedGather(T, E, E_LOC, K, H)
    n_cores, _, unit_counts = pk.plan_units(T, nb)
    gen = torch.Generator().manual_seed(7)
    x_host = torch.randn(T, H, generator=gen).to(torch.bfloat16)
    hidden = ttnn.from_torch(
        x_host.reshape(1, 1, T, H), dtype=ttnn.bfloat16, layout=rm, device=mesh, memory_config=dram
    )
    idx_t = ttnn.from_torch(torch.arange(LO, LO + E_LOC, dtype=torch.int32), dtype=ttnn.uint32, layout=rm, device=mesh)
    ids, scores = make_routing(a.routing, T, LO)
    ids_t = ttnn.from_torch(
        ids.reshape(1, 1, T, K).to(torch.int32),
        dtype=ttnn.uint16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=dram,
    )
    vals_t = ttnn.from_torch(
        scores.reshape(1, 1, T, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=dram
    )
    gold = pk.golden(ids, scores, list(range(LO, LO + E_LOC)), E)
    lowest = mesh.lowest_occupied_compute_l1_address
    walls = []
    rec(ev="start", pack_cores=n_cores, units_max=max(unit_counts), grid_cores=nb, lowest_empty=lowest())

    def wall(per_bank):
        t = ttnn.from_torch(
            torch.zeros(per_bank // PAGE * nb, PAGE // 2, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=rm,
            device=mesh,
            memory_config=l1,
        )
        walls.append(t)
        return lowest()

    def launch(tag):
        """-> (ok, cb_end or None); a launch-time clash is the validator's TT_THROW (host exception, nothing runs)."""
        try:
            outs = pk.op(hidden, ids_t, vals_t, idx_t)
            ttnn.synchronize_device(mesh)
        except Exception as e:  # noqa: BLE001
            m = re.search(r"L1 buffer allocated at (\d+) and static circular buffer region ends at (\d+)", str(e))
            rec(ev="launch", tag=tag, ok=False, clash=bool(m), l1_buffer=m and int(m[1]), cb_end=m and int(m[2]), lowest=lowest(),
                error=None if m else str(e).strip().splitlines()[0][:300])  # fmt: skip
            return False, m and int(m[2])
        res = check_pack(
            h_counts=ttnn.to_torch(outs[1]).reshape(1, E),
            h_offsets=ttnn.to_torch(outs[2]).reshape(1, E),
            h_ri=ttnn.to_torch(outs[3]).reshape(T, K).to(torch.int64),
            h_w=ttnn.to_torch(outs[4]).reshape(T, K),
            h_buf=ttnn.to_torch(outs[0]).reshape(pk.M, H),
            gold=gold,
            x_host=x_host,
        )
        for t_ in outs:
            ttnn.deallocate(t_)
        rec(ev="launch", tag=tag, ok=res["ok"], bit_exact=res["ok"], lowest=lowest(), local_pairs=res["local_pairs"])
        return res["ok"], None

    ok1, _ = launch("empty_miss")
    ok2, _ = launch("empty_hit")
    rc = 0 if ok1 and ok2 else 3
    have = 0
    low = {}
    for name, per_bank in STACKS:
        if rc:
            break
        low[name] = wall(per_bank - have)
        have = per_bank
        ok, _ = launch(name)
        rc = 0 if ok else 3
    if (
        not rc
    ):  # a wall that must clash: leave 8 KB/bank above the allocator's floor, found by shrinking until the allocation fits
        extra = (low["l1_aux_stack"] - 120_000) // PAGE * PAGE
        probe = None
        while probe is None and extra > 0:
            try:
                probe = wall(extra)
            except Exception:  # noqa: BLE001
                extra -= 16 * PAGE
        ok, cb_end = launch("clash_wall")
        if ok or not cb_end:
            rec(ev="FAIL", why="no clash raised by the validator with lowest=%s" % lowest())
            rc = 3
        else:
            ttnn.deallocate(walls.pop())
            ok, _ = launch("clash_wall_freed")
            rc = 0 if ok else 3
            rec(
                ev="SUMMARY",
                gate="T3 eager",
                T=T,
                cb_region_end=cb_end,
                persistent_start_dram_aux=low["dram_aux_stack"],
                persistent_start_l1_aux=low["l1_aux_stack"],
                margin_dram_aux=low["dram_aux_stack"] - cb_end,
                margin_l1_aux=low["l1_aux_stack"] - cb_end,
                validator_caught_clash=True,
                ok=bool(ok),
            )
except Exception as e:  # noqa: BLE001
    rec(ev="EXC", error=repr(e)[:400])
    rc = 4
finally:
    ttnn.close_mesh_device(mesh)
sys.exit(rc)
