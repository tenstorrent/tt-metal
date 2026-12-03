"""an earlier build: re-hash every file in DIR and compare to the derive manifest (name, size, sha256). usage: verify_sha.py DIR MANIFEST"""
import hashlib, os, sys, time
from concurrent.futures import ThreadPoolExecutor
d, mf = sys.argv[1:3]
want = {l.split("\t")[0]: (int(l.split("\t")[1]), l.split("\t")[2]) for l in open(mf)}
names = sorted(os.listdir(d))
def h(n):
    s = hashlib.sha256()
    with open(os.path.join(d, n), "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""): s.update(b)
    return n, os.path.getsize(os.path.join(d, n)), s.hexdigest()
print(time.strftime("%FT%T"), "START", d, len(names), "manifest", len(want), flush=True)
bad = []
with ThreadPoolExecutor(16) as ex:
    for i, (n, sz, sh) in enumerate(ex.map(h, names)):
        if want.get(n) != (sz, sh): bad.append(n)
        if i % 500 == 0: print(time.strftime("%FT%T"), "PROGRESS", i, flush=True)
extra = set(names) ^ set(want)
print(time.strftime("%FT%T"), f"END files={len(names)} mismatched={len(bad)} name_set_diff={len(extra)}", flush=True)
sys.exit(1 if bad or extra else 0)
