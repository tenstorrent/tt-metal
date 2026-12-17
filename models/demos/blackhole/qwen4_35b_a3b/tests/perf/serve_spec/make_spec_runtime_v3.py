#!/usr/bin/env python3
"""make_spec_runtime_v3.py (D-796, KV_TWOTILE_K7.md): v2 + the multi-tile geometries, SPEC FILE ONLY (nothing here boots a server; v2 stays frozen).
  python make_spec_runtime_v3.py gen --B 8 --k 7 --T <tree> --out SPEC [--rows128]        B = 8: K 7 (64 rows, QWEN4_WIDE_ROWS64=1) | B = 16: K 7 (128 rows, QWEN4_WIDE_ROWS128=1)
Adds to the v2 spec: the row flag, QWEN4_QSA_SCORE_ROWS=1 (the rows scorer stays ON, KV s2), and the multi-tile GDN round state in ``dram_budget`` (``gdn_round``, charged to ``other``: pages shrink by it).
The gen.json records ``gdn_round_bytes`` and the dense-slab alternative, and ``kernel_blockers`` (what the device kernels still refuse at this geometry; read from their guards in T)."""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec_ = importlib.util.spec_from_file_location("make_spec_runtime_v2", f"{HERE}/make_spec_runtime_v2.py")
v2 = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(v2)

FLAG = {8: "QWEN4_WIDE_ROWS64", 16: "QWEN4_WIDE_ROWS128"}
# k7-int (D-796): what the wired B = 8 K = 7 build REQUIRES besides the row flag (``mtp_wide.WideMixers.check_tiles`` refuses the build without them): the half-tile chunked GDN (4 lanes per 32-row tile), the K-M row-group MoE per tile
TILE_ENV = {"QWEN4_K7_ROWS": "1", "QWEN4_GDN_TILE_LANES": "4", "QWEN4_MOE_STREAM": "1", "QWEN4_MOE32": "1"}
MOE32_COPY_BYTES = (
    64 * 40 * 1_769_472
)  # KC_MOE_FLOOR s3: the stream-layout expert copy, 4.22 GiB / chip, not resident at B = 8 (STREAM_ONLY is impossible: prefill reads the stock copy); charged to ``other`` (pages shrink)
v2.KS[8] = (3, 7)
v2.KS[16] = (1, 7)


def build(T, B, k, **kw):
    flag = FLAG.get(B) if B * (k + 1) > 32 else None
    if flag:
        v2.SPEC_ENV.update({flag: "1", "QWEN4_QSA_SCORE_ROWS": "1", **(TILE_ENV if B == 8 else {})})
        if B == 8:
            other = v2._other_bytes
            v2._other_bytes = lambda T_: other(T_) + MOE32_COPY_BYTES
    spec, gen = v2.build(T, B, k, **kw)
    if flag:
        sys.path.insert(0, os.path.realpath(T))
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import dram_budget as dram
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import spec_build as sb

        os.environ[flag] = "1"
        gen.update(
            rows_flag=flag,
            moe32_copy_bytes=MOE32_COPY_BYTES if B == 8 else 0,
            gdn_round_bytes=dram.gdn_round_bytes(B, k + 1),
            gdn_dense_slab_bytes=dram.gdn_round_bytes(B, k + 1, "dense"),
            kernel_blockers=sb.kernel_blockers(B, k),
            variant=f"D-796 multi-tile {B}x{k + 1} rows ({flag}=1, QWEN4_QSA_SCORE_ROWS=1); SPEC FILE ONLY, not served",
        )
    return spec, gen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen"])
    ap.add_argument("--T", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--trace-mb", type=int, default=1280)
    ap.add_argument("--frac", type=float, default=0.97)
    ap.add_argument("--credit-stream-bytes", type=int, default=0)
    ap.add_argument("--l1-small", type=int, default=v2.L1_SMALL)
    ap.add_argument("--ksplit", choices=["keep", "0", "1"], default="keep")
    a = ap.parse_args()
    spec, gen = build(
        a.T,
        a.B,
        a.k,
        trace_mb=a.trace_mb,
        frac=a.frac,
        credit_stream=a.credit_stream_bytes,
        ksplit=a.ksplit,
        l1_small=a.l1_small,
    )
    gen["tool"] = os.path.abspath(__file__)
    v2.write(spec, gen, a.out)
    print(
        f"wrote {a.out}: B {a.B}, K {a.k}, pages {gen['pages']} (nominal {gen['nominal_pages']}), {len(gen['changed_env'])} env keys differ from the AR entry"
    )
