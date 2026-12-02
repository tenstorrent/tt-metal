"""t1138 coefficient check: how much of each step adapter's own change sits inside a 10Eros-Max weight change?

For a weight change X (D = Turbo - non-Turbo, E = non-Turbo - base H3, F = Turbo - base H3) and an adapter's own
change on the same weight, delta = B x A x alpha/rank, the least-squares coefficient is <X, delta> / <delta, delta>:
1.0 means the adapter is in X at full strength, 0 that it is not there. The same number with the adapter's change of
two OTHER blocks (same module) is the null: what an unrelated change of the same kind gives by chance.
Reads single tensors only. Usage: coef.py OUT.jsonl
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import wcheck as w  # noqa: E402

BLOCKS = (2, 7, 12, 18, 25, 31, 37, 43, 47)
MODULES = ("attn.to_q", "attn.to_out.0", "ff.net.2")
NULL_SHIFTS = (3, 11)


def dot(x, y):
    return float((x * y).sum(dtype=torch.float64))


def main():
    out = sys.argv[1]
    for module in MODULES:
        for block in BLOCKS:
            t0 = time.time()
            base = w.base_tensor(f"transformer_blocks.{block}.{module}.weight")
            n = w.comfy_weight(w.V1N, block, module)
            t = w.comfy_weight(w.V1T, block, module)
            xs = {"D": t - n, "E": n - base, "F": t - base}
            del base, n, t
            rec = {"target": f"transformer_blocks.{block}.{module}", "norm": {k: w.fro(v) for k, v in xs.items()},
                   "adapters": {}}
            for name in w.ADAPTERS:
                row = {}
                for label, b in (("same", block),) + tuple((f"null+{s}", (block + s) % 50) for s in NULL_SHIFTS):
                    got = w.adapter_delta(name, f"transformer_blocks.{b}.{module}")
                    if got is None:
                        continue
                    delta = got[0]
                    dd = dot(delta, delta)
                    row[label] = {"norm": dd ** 0.5, **{k: dot(v, delta) / dd for k, v in xs.items()}}
                    del delta, got
                rec["adapters"][name] = row
            rec["seconds"] = round(time.time() - t0, 1)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    with open(out, "a") as f:
        f.write(json.dumps({"done": True}) + "\n")


if __name__ == "__main__":
    main()
