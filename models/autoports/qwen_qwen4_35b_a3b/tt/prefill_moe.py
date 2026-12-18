# SPDX-License-Identifier: Apache-2.0
"""Prefill routed experts as one program per layer (kernels/prefill_moe.cpp).

Host side (from the routing already read back): token rows grouped by expert, each expert's rows starting on a row
tile; items of <= 4 row tiles of one expert, spread over the 110 cores longest-first (cost = one expert weight read
+ compute per row tile). Device: gate/up + silu*up + down per item on one core, reading the decode-format expert
weights in place (Wegu [E, 2048, 512], Wed [E, 256, 2048] bfp8).
"""

from __future__ import annotations

import heapq
import os

import numpy as np

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_moe.cpp"
GX, GY = 11, 10
NCORES = GX * GY
MAXI = 24  # items per core (fixed runtime-arg length)
MT = 4  # row tiles per item
W_COST, ROW_COST = 1.0, 0.3  # relative cost of one expert weight read and of one row tile of compute


def _core(i):
    return ttnn.CoreCoord(i % GX, i // GX)


def route_layout(ids, E):
    """ids [T, K] expert ids -> (gidx [R] token per row, pos_of [T*K] row of each (token, slot) pair, items
    [(rt0, e, mt)], R). Pad rows read token 0 and are never consumed."""
    T, K = ids.shape
    flat = ids.reshape(-1)
    order = np.argsort(flat, kind="stable")
    counts = np.bincount(flat, minlength=E)
    ntile = (counts + 31) // 32
    R = int(ntile.sum()) * 32
    gidx = np.zeros(R, dtype=np.int64)
    pos_of = np.zeros(flat.shape[0], dtype=np.int64)
    items = []
    r = 0
    o = 0
    for e in np.nonzero(counts)[0]:
        n = int(counts[e])
        sel = order[o : o + n]
        gidx[r : r + n] = sel // K
        pos_of[sel] = np.arange(r, r + n)
        rt = r // 32
        nt = int(ntile[e])
        for a in range(0, nt, MT):
            items.append((rt + a, int(e), min(MT, nt - a)))
        o += n
        r += nt * 32
    return gidx, pos_of, items, R


def assign(items, ncores=NCORES):
    """Longest-processing-time-first assignment -> per-core lists of items."""
    order = sorted(items, key=lambda it: -(W_COST + ROW_COST * it[2]))
    heap = [(0.0, i) for i in range(ncores)]
    per = [[] for _ in range(ncores)]
    for it in order:
        load, i = heapq.heappop(heap)
        per[i].append(it)
        heapq.heappush(heap, (load + W_COST + ROW_COST * it[2], i))
    return per


class PrefillMoE:
    def __init__(self, mesh):
        self.mesh = mesh
        self._kern = None
        fid = os.environ.get("QWEN4_PF_FIDELITY", "HiFi3")
        self.fidelity = getattr(ttnn.MathFidelity, fid)
        self.ablate = int(os.environ.get("QWEN4_PF_MOE_ABLATE", "0"))  # profiling only

    def _cbs(self, crs):
        spec = [
            ("x", ttnn.bfloat16, 2048, 4 * 64),
            ("w", ttnn.bfloat8_b, 1088, 2 * 2 * 16),
            ("act", ttnn.bfloat16, 2048, 4 * 8),
            ("wd", ttnn.bfloat8_b, 1088, 2 * 2 * 8),
            ("out", ttnn.bfloat16, 2048, 2 * 8),
            ("xrm", ttnn.bfloat16, 2048, 2 * 64),
            ("gi", ttnn.float32, 4096, 1),
            ("it", ttnn.uint32, 512, 1),
            ("itb", ttnn.uint32, 512, 1),
        ]
        cbs, ids = [], {}
        for i, (n, dt, page, nt) in enumerate(spec):
            ids[n] = i
            f = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
            cbs.append(ttnn.CBDescriptor(total_size=page * nt, core_ranges=crs, format_descriptors=[f]))
        return cbs, ids

    def run(self, xs, wegu, wed, items, R, gidx=None, items_dev=None):
        """xs [1, 1, R, 2048] bf16 TILE -> dn [1, 1, R, 2048] bf16 TILE; or (gidx given: [R/32, 32] uint32 RM)
        xs = x_rm [Tp, 2048] bf16 ROW_MAJOR, row r of the expert-grouped layout = x_rm[gidx[r]]."""
        cores = [_core(i) for i in range(NCORES)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, GY - 1))])
        cbs, ids = self._cbs(crs)
        rta = []
        if items_dev is not None:  # item table on the device (tt/prefill_route.py): per-core arg = its row
            rta = [(cores[i], [i]) for i in range(NCORES)]
        else:
            per = assign(items)
            assert max(len(p) for p in per) <= MAXI, "too many items per core"
            for i, p in enumerate(per):
                a = [len(p)]
                for it in p:
                    a += list(it)
                a += [0] * (1 + 3 * MAXI - len(a))
                rta.append((cores[i], a))
        dn = ttnn.empty(
            [1, 1, R, 2048],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        named = (
            [(f"cb_{n}", i) for n, i in ids.items()]
            + [("ablate", self.ablate), ("gather", int(gidx is not None))]
            + [("devitems", int(items_dev is not None))]
        )
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fidelity, fp32_dest_acc_en=True, math_approx_mode=False)
        ccfg.dst_full_sync_en = True
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=[
                xs.buffer_address(),
                wegu.buffer_address(),
                wed.buffer_address(),
                gidx.buffer_address() if gidx is not None else 0,
                items_dev.buffer_address() if items_dev is not None else 0,
            ],
            brisc_common_runtime_args=[dn.buffer_address()],
            trisc_common_runtime_args=[],
            trisc_compute_config=ccfg,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rta, brisc_args=rta, trisc_args=rta
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=ukd.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])
        extra = ([gidx] if gidx is not None else []) + ([items_dev] if items_dev is not None else [])
        ttnn.generic_op([xs, wegu, wed] + extra + [dn], prog)
        return dn
