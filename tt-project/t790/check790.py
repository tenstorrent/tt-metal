"""t790 CPU check: every delta the loader yields for a FastH3 bundle adapter lands on a base H3 transformer
parameter of the same shape. Run with python -I (the adapter is downloaded data); argv: worktree, build tree,
adapter file, base transformer dir."""
import collections
import json
import pathlib
import re
import sys

W, B, ADAPTER, BASE = sys.argv[1:5]
sys.path[:0] = [W, f"{B}/ttnn", f"{B}/tools"]
from safetensors import safe_open

from models.tt_dit.experimental.lora.h3_adapter_loader import iter_h3_host_deltas
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import bundle_base_timesteps, bundle_sigmas

base = {}
for shard in sorted(pathlib.Path(BASE).glob("*.safetensors")):
    with safe_open(str(shard), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            base[key] = tuple(handle.get_slice(key).get_shape())
with safe_open(ADAPTER, framework="pt", device="cpu") as handle:
    suffixes = collections.Counter(re.sub(r"^.*\.(lora_[AB]\.weight|[a-z_]+)$", r"\1", key) for key in handle.keys())
    gates = [key for key in handle.keys() if key.endswith(".set_weight")]
print("adapter", ADAPTER, "key kinds", dict(suffixes), "base keys", len(base))
if gates:
    print("gate keys", len(gates), gates[0], "in base:", sum(g[: -len(".set_weight")] + ".weight" in base for g in gates))
rungs = bundle_base_timesteps(pathlib.Path(ADAPTER))
print("rungs", rungs, "video sigmas", bundle_sigmas(rungs, 12.0).tolist(), "audio", bundle_sigmas(rungs, 3.0).tolist())
try:
    merged, missing, wrong, norm = 0, [], [], collections.Counter()
    for key, delta in iter_h3_host_deltas(ADAPTER, ("",)):
        merged += 1
        if key not in base:
            missing.append(key)
        elif base[key] != tuple(delta.shape):
            wrong.append((key, base[key], tuple(delta.shape)))
        norm[re.sub(r"\.\d+\.", ".N.", key, count=1)] += float(delta.norm())
    print(json.dumps({"merged": merged, "missing": missing[:5], "wrong_shape": wrong[:5], "untouched_base": len(base) - merged}))
    for kind, total in sorted(norm.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  delta norm sum {total:10.2f}  {kind}")
except RuntimeError as error:
    print("loader refused:", str(error)[:300])
