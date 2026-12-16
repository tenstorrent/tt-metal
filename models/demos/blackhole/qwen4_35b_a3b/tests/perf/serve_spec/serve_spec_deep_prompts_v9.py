# K-H e2e (D-784 follow-up): deep-history prompt file.  Per lane: FILL filler tokens (token ids of OTHER e2e prompts, a different slice per lane) + the lane's real GSM8K prompt of the repro quartet (529 ids each).  Host only.
# usage: python -I serve_spec_deep_prompts_v9.py <e2e prompts dir (e2e_prompts_v1.json + meta + repro_prompts_v1.json)> <out dir> <FILL> [new_tokens]
import json
import sys

src, out, fill = sys.argv[1], sys.argv[2], int(sys.argv[3])
new = int(sys.argv[4]) if len(sys.argv) > 4 else 256
P = json.load(open(f"{src}/e2e_prompts_v1.json"))
real = json.load(open(f"{src}/repro_prompts_v1.json"))
M = json.load(open(f"{src}/repro_prompts_v1_meta.json"))
used = {tuple(p) for p in real}
pool = [t for p in P if tuple(p) not in used for t in p]
assert len(pool) >= 4 * fill, (len(pool), fill)
deep = [pool[u * fill : (u + 1) * fill] + real[u] for u in range(4)]
assert len({len(d) for d in deep}) == 1
m = dict(M["quartets"][0], new=new, length=len(deep[0]), filler=fill)
json.dump(deep, open(f"{out}/deep_prompts_v9.json", "w"))
json.dump(dict(M, quartets=[m]), open(f"{out}/deep_prompts_v9_meta.json", "w"))
print("deep prompt length", len(deep[0]), "filler", fill, "new", new)
