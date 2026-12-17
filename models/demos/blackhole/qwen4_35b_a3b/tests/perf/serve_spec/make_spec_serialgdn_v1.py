"""B=16 K=1 spec with the SERIAL wide GDN (QWEN4_WIDE_GDN unset) + the rows scorer: the chunk kernel at CHUNK_ITEMS=2 overflows L1 by 8,448 B (boot14).
Wraps make_spec_runtime_v2 (unchanged): drops the chunk-only keys from SPEC_ENV, adds QWEN4_QSA_SCORE_ROWS=1.   python_env, CPU only:
  python make_spec_serialgdn_v1.py --B 16 --out <..._qsarows_serialgdn.spec.json>"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_spec_runtime_v2 as M

for k in ("QWEN4_WIDE_GDN", "QWEN4_GDN_COMMIT_WIDE", "QWEN4_GDN_DEPTH_OUT", "QWEN4_GDN_CHUNK_OPT"):
    M.SPEC_ENV.pop(k)
ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=16)
ap.add_argument("--out", required=True)
a = ap.parse_args()
spec, gen = M.build(M.TREE, a.B, M.KS[a.B][-1], 1280, 0.97)
spec["device_model_spec"]["env_vars"]["QWEN4_QSA_SCORE_ROWS"] = "1"
gen[
    "variant"
] = "serial wide GDN (no chunk keys) + QWEN4_QSA_SCORE_ROWS=1; boot14 chunk items=2 overflowed L1 by 8448 B"
M.write(spec, gen, a.out)
print("wrote", a.out, "pages", gen["pages"])
