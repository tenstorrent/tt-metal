# serve-spec corruption repro (D-770): 4 fixed GSM8K prompts (the first stage-1 gsm8k quartet of e2e_prompts.py) -> a one-quartet prompt file, 272 new tokens.  Host only.
# usage: python -I serve_spec_repro_prompts_v1.py <e2e prompts dir> <out dir> [new_tokens]
import json
import sys

src, out = sys.argv[1], sys.argv[2]
new = int(sys.argv[3]) if len(sys.argv) > 3 else 272
P = json.load(open(f"{src}/e2e_prompts_v1.json"))
M = json.load(open(f"{src}/e2e_prompts_v1_meta.json"))
q = next(i for i, m in enumerate(M["quartets"]) if m["kind"] == "gsm8k" and m.get("stage") == 1)
m = dict(M["quartets"][q], new=new)
json.dump(P[4 * q : 4 * q + 4], open(f"{out}/repro_prompts_v1.json", "w"))
json.dump(dict(M, quartets=[m]), open(f"{out}/repro_prompts_v1_meta.json", "w"))
print("quartet", q, "length", m["length"], "ids", m.get("ids"), "new", new)
