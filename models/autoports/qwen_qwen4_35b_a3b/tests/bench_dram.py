# SPDX-License-Identifier: Apache-2.0
"""DRAM read microbenchmark for the MoE routed stream (kernels/bench_dram.cpp).

Each scenario places reader cores per DRAM bank (the MoE expert cells, tt/fused/moe_layer.roles), streams a fixed
number of bytes per RISC from that bank and reports per-bank and total GB/s (chip 0, from the first start to the
bank's last end). Env: SCEN=comma list of scenario names (default: all), NREP (default 3).
"""
import os
import sys

import numpy as np
import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tt.fused.common import CBAlloc, core, crs, open_q4_mesh, ts_read, ts_tensor  # noqa: E402
from tt.fused.moe_layer import roles  # noqa: E402

from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (  # noqa: E402
    PerCoreRuntimeArgsDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/bench_dram.cpp"
GU_BLK, GU_PKT, DN = 32 * 1088, 8 * 1088, 64 * 1088
RING = 8 * GU_BLK
BANK_BYTES = 18 << 20
GHZ = 1.35


def S(R, br, nc=None, place="moe"):
    """R cores per bank; br: BRISC stream dict; nc: optional NCRISC stream dict."""
    return dict(R=R, br=br, nc=nc, place=place)


def st(nbytes, blk=GU_BLK, pkt=GU_PKT, depth=1, noc=1, mode=0):
    return dict(nbytes=nbytes, blk=blk, pkt=pkt, depth=depth, noc=noc, mode=mode)


MB2 = 2 * 1024 * 1024 // GU_BLK * GU_BLK
B1_GU, B1_DN = 3 * 128 * 1088, 3 * DN  # B=1: 9 items over 3 cores per bank
SCEN = {
    "r1_d1": S(1, st(MB2)),
    "r1_d4": S(1, st(MB2, depth=4)),
    "r1_d8": S(1, st(MB2, depth=8)),
    "r2_d1": S(2, st(MB2)),
    "r3_d1": S(3, st(MB2)),
    "r3_d2": S(3, st(MB2, depth=2)),
    "r3_d4": S(3, st(MB2, depth=4)),
    "r4_d1": S(4, st(MB2)),
    "r4_d2": S(4, st(MB2, depth=2)),
    "r3_noc0": S(3, st(MB2, noc=0)),
    "r3_alt": S(3, st(MB2, noc=2)),
    "r3_alt_d2": S(3, st(MB2, noc=2, depth=2)),
    "r3_p16k": S(3, st(MB2 // 32768 * 32768, blk=32768, pkt=16384)),
    "r3_p4k": S(3, st(MB2 // 32768 * 32768, blk=32768, pkt=4096)),
    "r3_p2k": S(3, st(MB2 // 32768 * 32768, blk=32768, pkt=2048)),
    "r3_m1": S(3, st(MB2, mode=1)),
    "r3_dn": S(3, st(MB2), st(MB2 // DN * DN, blk=DN, noc=0, mode=1)),
    "r1_dn": S(1, st(MB2, depth=2), st(MB2 // DN * DN, blk=DN, noc=0, mode=1)),
    "b1_like": S(3, st(B1_GU), st(B1_DN, blk=DN, noc=0, mode=1)),
    "b1_gu_only": S(3, st(B1_GU)),
    "b1_r1_d4": S(1, st(3 * B1_GU, depth=4)),
    "r1_noc0_d4": S(1, st(MB2, depth=4, noc=0)),
    "r1_big_d4": S(1, st(MB2 // 65536 * 65536, blk=65536, pkt=16384, depth=4)),
    "r1_big_d2": S(1, st(MB2 // 65536 * 65536, blk=65536, pkt=16384, depth=2)),
    "r1_m1_big": S(1, st(MB2 // 65536 * 65536, blk=65536, pkt=65536, mode=1)),
    "r1_both_d4": S(1, st(MB2, depth=4, noc=1), st(MB2, depth=4, noc=0)),
}


def main():
    names = os.environ.get("SCEN", ",".join(SCEN)).split(",")
    nrep = int(os.environ.get("NREP", "3"))
    md = open_q4_mesh()
    try:
        w = ttnn.from_torch(
            torch.zeros(8 * BANK_BYTES // 2048, 1024, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        w = ttnn.to_device(w, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        t_ts = ts_tensor(md)
        cores_all = [core(i) for i in range(110)]
        for name in names:
            sc = SCEN[name]
            exp, _ = roles(md, sc["R"])
            cells = {k: ttnn.CoreCoord(*v) for k, v in exp.items()}
            used = list(cells.values())
            cr = crs(used)
            cb = CBAlloc(cr)
            cb.add("ts", "bf16", 2)
            cb.add("buf", "bf16", 2 * RING // 2048 + 1)
            named = cb.named_args()
            per_bank = np.zeros(8)
            nargs, bargs = [], []
            for (b, r), c in cells.items():
                cidx = c.y * 11 + c.x
                for risc, lst, ring_off in (("br", bargs, 0), ("nc", nargs, RING)):
                    s = sc[risc]
                    if s is None:
                        lst.append((c, [cidx, 0] + [0] * 10))
                        continue
                    slot = 2 * r + (risc == "nc")
                    off = slot * s["nbytes"]
                    assert off + s["nbytes"] <= BANK_BYTES and s["nbytes"] % s["blk"] == 0
                    assert s["blk"] % s["pkt"] == 0 and s["depth"] <= 15 and s["depth"] * s["blk"] <= RING
                    lst.append(
                        (
                            c,
                            [
                                cidx,
                                1,
                                b,
                                off,
                                s["nbytes"],
                                s["blk"],
                                s["pkt"],
                                s["depth"],
                                s["noc"],
                                ring_off,
                                RING,
                                s["mode"],
                            ],
                        )
                    )
                    per_bank[b] += s["nbytes"]
            common = [w.buffer_address(), t_ts.buffer_address()]
            ukd = UnifiedKernelDescriptor(
                kernel_source=KSRC,
                core_ranges=cr,
                ncrisc_named_compile_time_args=named,
                brisc_named_compile_time_args=named,
                trisc_named_compile_time_args=named,
                ncrisc_common_runtime_args=common,
                brisc_common_runtime_args=common,
                trisc_common_runtime_args=[],
                per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(ncrisc_args=nargs, brisc_args=bargs),
                noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC,
            )
            kr = ukd.get_kernel_descriptors()
            prog = ttnn.ProgramDescriptor(kernels=kr.kernels, cbs=cb.descs, semaphores=[])
            mpd = ttnn.MeshProgramDescriptor()
            for col in range(2):
                coord = ttnn.MeshCoordinate(0, col)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
            res = []
            for _ in range(nrep):
                ttnn.generic_op([w, t_ts], mpd)
                ttnn.synchronize_device(md)
                ts = ts_read(t_ts, md)[0]  # chip 0
                st0, en, bank_end = None, None, np.zeros(8)
                starts = []
                for (b, r), c in cells.items():
                    cidx = c.y * 11 + c.x
                    for k, risc in ((1, "br"), (0, "nc")):
                        if sc[risc] is None:
                            continue
                        starts.append(ts[cidx, k, 0])
                        bank_end[b] = max(bank_end[b], ts[cidx, k, 1])
                t0 = min(starts)
                us = (bank_end - t0) / GHZ / 1e3
                res.append(us)
            us = res[-1]
            gbs = per_bank / (us * 1e3)
            tot = per_bank.sum() / (us.max() * 1e3)
            print(
                f"SCEN {name:12s} R={sc['R']} bytes/bank {per_bank[0]/1e6:.2f} MB: per-bank GB/s "
                + " ".join(f"{g:5.1f}" for g in gbs)
                + f" | min {gbs.min():.1f} total {tot:.1f} GB/s, end {us.max():.1f} us (reps: "
                + " ".join(f"{r.max():.1f}" for r in res)
                + ")",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
