"""CPU proof for the landing job: policy.refine_color of the landing tree on the driver's own requests (the
request_env of job 994's records), with the key unset, off and const. usage: <tree> <record.json>..."""
import json, sys

sys.path.insert(0, sys.argv[1])
from models.tt_dit.pipelines.minimax_h3 import policy

for path in sys.argv[2:]:
    r = json.load(open(path))
    env = {k: str(v) for k, v in r["request_env"].items() if k != policy.REFINE_COLOR_ENV}
    steps = int(env.get("MINIMAX_H3_LOWRES_STEPS", 0))
    two = "f8" in r["name"]
    forwards = 3 if two else steps  # the refine stage's forwards for 2p; the fast clip's small forwards
    anchors = ("first", "last") if "fl-" in r["name"] else ("first",)
    out = {}
    for label, e in (
        ("unset", env),
        ("off", {**env, policy.REFINE_COLOR_ENV: "off"}),
        ("const", {**env, policy.REFINE_COLOR_ENV: "const"}),
    ):
        job = (e, policy.EROS_MAX_V1_TURBO, anchors, (steps, forwards, policy.refine_steps(e)), (1344, 768), 72)
        out[label] = policy.refine_color(*job)
    print(r["name"], {k: env[k] for k in sorted(env) if "MINIMAX" in k or "H3_" in k}, out)
