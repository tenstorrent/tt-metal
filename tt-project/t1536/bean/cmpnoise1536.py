import sys, torch
S, F = sys.argv[1], sys.argv[2]
ok = True
def flat(x):
    if torch.is_tensor(x): return [x]
    if isinstance(x, dict): return [t for k in sorted(x) for t in flat(x[k])]
    if isinstance(x, (list, tuple)): return [t for v in x for t in flat(v)]
    return []
for n in ("condition", "video", "audio"):
    a = torch.load(f"{S}/{n}.pt", map_location="cpu", weights_only=True); b = torch.load(f"{F}/noise-{n}.pt", map_location="cpu", weights_only=True)
    fa, fb = flat(a), flat(b)
    same = len(fa) == len(fb) and len(fa) > 0 and all(x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y) for x, y in zip(fa, fb))
    print(n, "same" if same else "DIFFER", [(tuple(x.shape), str(x.dtype)) for x in fa][:2], [(tuple(x.shape), str(x.dtype)) for x in fb][:2])
    ok = ok and same
sys.exit(0 if ok else 1)
