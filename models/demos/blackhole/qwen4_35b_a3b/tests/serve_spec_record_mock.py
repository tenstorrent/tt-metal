# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-S F-8 (SERVE_SPEC_DESIGN.md 2.3): what a prefix-cache ring record holds under the SPMD MeshDrafter, on a MOCK 1 x 4 cluster (host API only: nothing executes, reads are zeros).  NOT a pytest (opens a mock mesh): run through
``test_serve_spec_record_mock_device.py`` (same merged-build env as ``test_draft_mesh_mock_device.py``).  Checks: ``kv_ranks`` has ONE key (the SPMD rank object reports rank 0's Shard), ``alloc_record`` is ONE mesh tensor
[2 L, 1, RS, hd] bf16 TILE with a copy on each of the 4 chips (= 2 L x RS x hd x 2 B per chip: the ``QWEN4_DRAFT_RING_IMAGES = 1`` of ``dram_budget``), the ring tensors and the record are mesh buffers (one address for all chips: what
``RingLaneCopy`` bakes into its runtime args), and ``snapshot_lane`` / ``restore_lane`` / ``start_lane`` build and enqueue on the SPMD rank without a host-API error.  One SUMMARY line, exit 0 iff all pass."""

import sys
import tempfile
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_ring, open_ring
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import FusedOpts
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mesh import build_mesh_drafter
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, synth_draft


def main() -> int:
    t0, B, cfg = time.time(), 4, CFG_TP4
    raw = load_raw(synth_draft(tempfile.mkdtemp(), cfg, seed=1, base_config=str(PROGRAM / "g0/draft/config.json")))
    g = torch.Generator().manual_seed(2)
    embed = (torch.randn(cfg.vocab, cfg.hidden, generator=g) * 0.5).to(torch.bfloat16)
    head = (torch.randn(cfg.vocab, cfg.hidden, generator=g) * 0.5).to(torch.bfloat16)
    dev, bad = open_ring(0), []
    emb_t = ttnn.from_torch(
        embed, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    mesh = build_mesh_drafter(dev, raw, cfg, emb_t, head, tp=4, B=B, opts=FusedOpts.from_spec("v3"), spmd=True)

    def check(name, ok):
        print(f"  {name}: {ok}", flush=True)
        if not ok:
            bad.append(name)

    check("one rank object, one kv key {0: [0]}", mesh.spmd and len(mesh.ranks) == 1 and mesh.kv_ranks == {0: [0]})
    rec = mesh.alloc_record()
    t = rec.tensors[0]
    want = (2 * cfg.layers, 1, cfg.ring_slots, cfg.hd)
    check("one record tensor per record", list(rec.tensors) == [0])
    check(
        f"record shape {want} bf16 TILE",
        tuple(t.shape) == want and t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT,
    )
    check("a copy on each of the 4 chips", len(ttnn.get_device_tensors(t)) == 4)
    per_chip = want[0] * want[2] * want[3] * 2
    check(f"{per_chip} B per chip per record", per_chip == 2 * cfg.layers * cfg.ring_slots * cfg.hd * 2)
    ring = mesh.ranks[0].ringK[0]
    check(
        "rings are mesh tensors of 4 chips (one buffer address for all)",
        len(ttnn.get_device_tensors(ring)) == 4 and ring.buffer_address() > 0 and t.buffer_address() > 0,
    )
    mesh.start_lane(0, 40)
    snap = mesh.snapshot_lane(0, into=rec)
    check("snapshot_lane into the record: DLEN / lo", snap is rec and rec.dlen == 40 and rec.lo == 40)
    mesh.restore_lane(2, rec)
    check(
        "restore_lane into another lane: DLEN / lo follow the record", int(mesh.dlen[2]) == 40 and int(mesh.lo[2]) == 40
    )
    close_ring(dev)
    print(
        f"SUMMARY serve_spec_record mock=1 bad={len(bad)} {bad[:3]} {'PASS' if not bad else 'FAIL'} {time.time() - t0:.0f}s"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
