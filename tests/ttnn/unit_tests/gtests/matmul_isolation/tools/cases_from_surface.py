import json
import sys

surface, out = sys.argv[1], sys.argv[2]
n = 0
with open(out, "w") as f:
    for line in open(surface):
        r = json.loads(line)
        if r["status"] != "built":
            continue
        case = {k: r[k] for k in ("shape_idx", "knob_idx", "candidate")}
        case["hand_written"] = r.get("hand_written", False)
        f.write(json.dumps(case) + "\n")
        n += 1
print(n, "cases")
