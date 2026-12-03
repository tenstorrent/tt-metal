"""an earlier build: staged 4x4 vs source 4x4_sp1: every source tensorbin except the obsolete uncentred gate bias has a staged
file of the same name and size, and the staged dir holds nothing else. usage: verify_names_sizes.py SRC STAGED"""
import os, sys, time
src, dst = sys.argv[1:3]
OBS = ".gate.e_score_correction_bias_dtype_"
s = {e.name: e.stat().st_size for e in os.scandir(src) if e.name.endswith(".tensorbin") and OBS not in e.name}
d = {e.name: e.stat().st_size for e in os.scandir(dst)}
missing = sorted(set(s) - set(d)); extra = sorted(set(d) - set(s))
size = sorted(n for n in set(s) & set(d) if s[n] != d[n])
print(time.strftime("%FT%T"), f"VERIFY src={len(s)} staged={len(d)} missing={len(missing)} extra={len(extra)} size_mismatch={len(size)} "
      f"bytes={sum(d.values())}")
for n in (missing + extra + size)[:10]: print("  BAD", n)
sys.exit(0 if not (missing or extra or size) else 1)
