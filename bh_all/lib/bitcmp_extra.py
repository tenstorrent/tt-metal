# bitcmp_extra.py lls <main.pt> <branch.pt>    : bits_shift_lls.py outputs (logical_left_shift words per dtype)
# bitcmp_extra.py bf8 <main.json> <branch.json>: bits_cmp_bf8.py outputs (sha256 of each output's bits)
# Exit 0 only if every output is identical on both sides.
import json
import sys

mode, fa, fb = sys.argv[1:4]
if mode == "lls":
    import torch

    a, b = torch.load(fa), torch.load(fb)
    ok = set(a) == set(b) and len(a) > 0
    for k in a:
        diff = int((a[k] != b[k]).sum()) if k in b and a[k].shape == b[k].shape else -1
        ok &= diff == 0
        print(f"logical_left_shift {k:7} words={a[k].numel()} differing={diff}")
else:
    m = [json.loads(line) for line in open(fa)]
    b = [json.loads(line) for line in open(fb)]
    ok = len(m) == len(b) and len(m) > 0
    same = 0
    for x, y in zip(m, b):
        hit = x["sha"] == y["sha"] and (x["op"], x["a"], x["b"]) == (y["op"], y["a"], y["b"])
        same += hit
        ok &= hit
        if not hit:
            print(f"DIFFERS: {x['op']} {x['a']} {x['b']}")
    print(f"eq..le on block-float inputs: outputs={len(m)} identical={same} words={sum(x['n'] for x in m)}")
print("BIT-EXACT" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
