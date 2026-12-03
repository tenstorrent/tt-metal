"""Header-only dry plan of every 4x4_sp1 tensorbin: class per file (flip.plan), or UNRECOGNIZED with the reason.
usage: plan_all.py SRC_DIR  (an earlier build; adapted from an earlier build plan_all.py, GLM names carry no axis token)"""
import collections, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ThreadPoolExecutor
from flip import UnrecognizedFile, plan, read_prefix
src = sys.argv[1]
names = sorted(n for n in os.listdir(src) if n.endswith(".tensorbin"))
print(time.strftime("%FT%T"), "START", src, len(names), flush=True)
def one(n):
    try:
        pre, sz = read_prefix(os.path.join(src, n)); p = plan(pre, sz, n)
        return n, p.kind, ""
    except UnrecognizedFile as e:
        return n, "UNRECOGNIZED", str(e)
with ThreadPoolExecutor(32) as ex:
    res = list(ex.map(one, names))
c = collections.Counter(k for _, k, _ in res)
print(time.strftime("%FT%T"), "END", dict(c), flush=True)
reasons = collections.Counter(r.split(": ", 1)[-1] for _, k, r in res if k == "UNRECOGNIZED")
for r, v in reasons.most_common(20): print("REASON", v, r)
kinds = collections.Counter((k, n.split(".", 1)[1] if n.startswith("layer_") else n) for n, k, _ in res)
for (k, n), v in sorted(kinds.items()): print("KIND", k, v, n)
