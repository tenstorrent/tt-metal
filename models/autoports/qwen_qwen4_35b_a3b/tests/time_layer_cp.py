# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Layer critical path: test_mk_layer (same CLI; needs --time-like probe marks, i.e. the default layer test run) with,
per stage of the program (chip 0, us from the first kernel start): the readers' BRISC end (weight stream issued),
the readers' NCRISC end (outputs written), the other cores' end, the stage's DRAM bytes and the cumulative DRAM floor
at 512 GB/s. A reader stage whose stream ends well after its cumulative floor marks a streaming stall before it.
  python -m models.autoports.qwen_qwen4_35b_a3b.tests.time_layer_cp --layer 2 --B 1 --steps 2 --tiny
"""

from models.autoports.qwen_qwen4_35b_a3b.tests import test_mk_layer as L

_orig = L.stage_times
_done = set()


def _cp(h):
    out = _orig(h)
    key = (id(h.prog), h.b.batch)
    if key in _done:
        return out
    _done.add(key)
    m = h.prog.marks()[0]
    b = h.b
    rd = set(tuple(c) for c in b.readers.cores)
    t0 = min(int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0)
    us = lambda t: (t - t0) / L.AICLK  # noqa: E731
    print(f"CP B={b.batch} rings {getattr(b, 'ring_fit', {})} (bytes per reader)", flush=True)
    print("CP stage                  rd_br_end  rd_nc_end  other_end   MB/chip  cum_floor", flush=True)
    cum = 0.0
    for s in b.stages:
        if s.index not in h.mark_slot:
            continue
        k = h.mark_slot[s.index]

        def mx(cores, words):
            v = [int(m[c][w]) for c in cores for w in words if c in m and int(m[c][w]) > t0]
            return f"{us(max(v)):9.1f}" if v else "        -"

        others = [c for c in m if tuple(c) not in rd]
        db = getattr(s, "dram_bytes", None)
        if callable(db):
            n = getattr(s, "n_union", None) or getattr(s, "union", None)
            try:
                db = db(n if isinstance(n, int) else len(n)) if n is not None else None
            except Exception:
                db = None
        mb = f"{db / 1e6:8.2f}" if isinstance(db, int) and db else "       -"
        if isinstance(db, int):
            cum += db / 512e3
        print(f"CP {s.name:22s} {mx(rd, [k])}  {mx(rd, [32 + k])}  {mx(others, [k, 32 + k])}  {mb}  {cum:9.1f}",
              flush=True)  # fmt: skip
    return out


L.stage_times = _cp

if __name__ == "__main__":
    L.main()
