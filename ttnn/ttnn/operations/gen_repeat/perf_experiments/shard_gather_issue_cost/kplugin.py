"""pytest plugin (-p ...shard_gather_issue_cost.kplugin): SG_KDIR=<dir> swaps the op's KERNEL_DIR; SG_KNOBS=NAME=int,...
sets descriptor knobs; SG_LOG=<file> appends one line per shard-gather plan built (the cases routed there)."""
import os
from pathlib import Path

from ttnn.operations.gen_repeat import gen_repeat_program_descriptor as d

if os.environ.get("SG_KDIR"):
    d.KERNEL_DIR = Path(os.environ["SG_KDIR"]).resolve()
for item in filter(None, os.environ.get("SG_KNOBS", "").split(",")):
    name, value = item.split("=")
    setattr(d, name, type(getattr(d, name))(int(value)))

_orig = d._build_shard_gather_descriptor


def _logged(plan, x, out):
    if os.environ.get("SG_LOG"):
        with open(os.environ["SG_LOG"], "a") as f:
            f.write(
                f"SG x={list(x.shape)} {x.dtype} {x.layout} {x.memory_config()} -> out={list(out.shape)} "
                f"{out.memory_config()} dims={plan.dims} rep_w={plan.rep_w} stick={plan.stick_bytes} "
                f"cores={plan.num_cores} kdir={d.KERNEL_DIR}\n"
            )
    return _orig(plan, x, out)


d._build_shard_gather_descriptor = _logged
d._BUILDERS[d.REGIME_SHARD_GATHER] = _logged
