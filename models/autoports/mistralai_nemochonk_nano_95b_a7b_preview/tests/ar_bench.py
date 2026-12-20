"""Whole-model prefill time with common.all_reduce on caller-owned semaphores (common.AR_SEMS) vs the current path,
alternated in one process on the same model (bench_prefill's setup: served 8192-token chunks, decode L1 reservation).
Per length: both compiled, then off / on x 3 timed; prints each run, the medians and on vs off in %, and the spread of
the off runs (noise).
Run (snapjob, lane all): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.ar_bench 128,4096,32768
"""
import os
import statistics
import sys

import torch

from ..tt import common
from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.model import NemoChonk
from .bench_prefill import run

MODES = (False, True, "rs")  # current, both CCLs on fixed semaphores, reduce_scatter only


def main():
    lens = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "128,4096,32768").split(",")]
    mesh = open_mesh()
    try:
        with heartbeat("weights"):
            m = NemoChonk(mesh, max_slots=1)
        nb = (max(lens) + 127) // 128 + 1
        m.allocate_caches(num_kv_blocks=nb, block_size=128)
        if os.environ.get("NEMO_RESERVE", "1") == "1":
            from ..tt.gdp.chunked import reserve_decode_l1

            _resv = reserve_decode_l1(mesh)  # noqa: F841
        pt = torch.arange(nb, dtype=torch.int32)
        g = torch.Generator().manual_seed(0)
        for L in lens:
            ids = torch.randint(1000, 200000, (L,), generator=g)
            for mode in MODES:
                common.AR_SEMS = mode
                with heartbeat(f"prefill {L} warm-up sems={mode}"):
                    run(m, mesh, ids, pt)
            t = {mode: [] for mode in MODES}
            for _ in range(3):
                for mode in MODES:
                    common.AR_SEMS = mode
                    with heartbeat(f"prefill {L} sems={mode}"):
                        t[mode].append(sum(run(m, mesh, ids, pt)))
            off = statistics.median(t[False])
            for mode in MODES[1:]:
                on = statistics.median(t[mode])
                print(f"RES prefill L={L} sems={mode}: off {[round(v, 4) for v in t[False]]} on "
                      f"{[round(v, 4) for v in t[mode]]}; median off {off:.4f} s on {on:.4f} s "
                      f"({(on / off - 1) * 100:+.2f} %); off spread {(max(t[False]) - min(t[False])) / off * 100:.2f} %",
                      flush=True)
            m.prof.clear()
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
