"""Host-only smoke: the K3.1 runner's cache resolution and completeness check for every SC4 stage, flipped SP axis.

Run with the #66690 worktree's python_env, PYTHONPATH=<worktree>, PYTHONDONTWRITEBYTECODE=1 (no writes there).
Imports ttnn modules but creates no device; at the end asserts the process holds no /dev/tenstorrent descriptor.
usage: smoke.py CACHE_ROOT CHECKPOINT SP_AXIS
"""

import os
import sys
from pathlib import Path

root, checkpoint, sp_axis = sys.argv[1], sys.argv[2], int(sys.argv[3])
# Record the device guard in the log: it prints only when it blocks, so its absence must be visible.
_preload = os.environ.get("LD_PRELOAD", "")
_maps = open("/proc/self/maps").read()
print(f"LD_PRELOAD={_preload!r} guard_loaded={'nodev.so' in _maps}")

from models.demos.common.prefill.adapter import get_adapter  # noqa: E402
from models.demos.common.prefill.runners.runner_utils import compute_layer_split  # noqa: E402
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer  # noqa: E402

os.environ["PREFILL_HF_MODEL"] = checkpoint
adapter = get_adapter("kimi_k3_1")
mesh = (4, 4)
# The runner's path: $PREFILL_TTNN_CACHE / {name}_bh_16dev / adapter.weight_cache_key(mesh, sp_axis)
# (MLAAdapter.weight_cache_path minus its ttnn.get_num_devices() and mkdir, which would touch the device / disk).
key = adapter.weight_cache_key(mesh, sp_axis)
path = Path(root) / f"{adapter.name}_bh_16dev" / key
print(f"sp_axis={sp_axis} key={key} path={path} exists={path.is_dir()}")
stages = compute_layer_split(KimiK31Config.NUM_LAYERS, 8, adapter.layer_split_boundaries(KimiK31Config.NUM_LAYERS))
print("SC4 stages (first, count):", stages)
epc = KimiK31Config.NUM_ROUTED_EXPERTS // 16
ok_all = True
for i, (first, count) in enumerate(stages):
    ok = TtKimiK3Transformer.check_cache_complete(
        path,
        count,
        epc,
        first_k_dense=KimiK31Config.NUM_DENSE_LAYERS,
        first_layer_idx=first,
        is_first_rank=i == 0,
        is_last_rank=i == len(stages) - 1,
        model_cfg=KimiK31Config,
    )
    print(f"stage {i}: layers {first}..{first + count - 1} complete={ok}")
    ok_all &= ok
fds = [os.readlink(f"/proc/self/fd/{f}") for f in os.listdir("/proc/self/fd") if os.path.exists(f"/proc/self/fd/{f}")]
dev = [f for f in fds if "tenstorrent" in f]
print("open /dev/tenstorrent fds:", dev)
assert not dev
print("ALL_STAGES_COMPLETE" if ok_all else "SOME_STAGE_INCOMPLETE")
sys.exit(0 if ok_all else 1)
