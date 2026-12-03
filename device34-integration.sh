#!/usr/bin/env bash
# Run only after recording the host-34 claim; this script never resets a device.
set -euo pipefail
[[ $(hostname -s) = *-34 ]]
base=$HOME/sdawle/tt-metal-dnij
work=$HOME/sdawle/tt-metal-prefix-integration-34
cd "$work"
export PYTHONPATH="$work:$work/ttnn:$work/tools"
export TT_METAL_HOME="$base" TT_METAL_RUNTIME_ROOT="$base" TT_METAL_CACHE="$HOME/sdawle/tt-metal-cache-dnij/jit"
export BRINGUP_SPEC="$work/models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-1017/spec.yaml"
export DS41_SKIP_TAIL_START=end DS41_KV_BLOCK_SIZE=128 DS41_DECODER_SKIP=exact
# Both paths operate on the checkpoint (resident_bfp8 uses anonymous process memory, not the ring's SHM tables).
export DS41_ENGRAM_TABLE=resident DS41_POS_DYNAMIC=on DNIJ_HOST_PREFIX_MIB=256 DNIJ_TEST_HOST_PREFIX_DEVICE=1
export DNIJ_EXPORT_WINDOWS=every DNIJ_EXPORT=on V41_EXPORT_CP2=1 V41_EXPORT_IDX_SHARD=64 V41_EXPORT_CP2_POSITIONS=20480
export OMP_NUM_THREADS=16 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export DNIJ_TEST_PREFIX_PAIRS=1
last34=$(awk '/\.34([^0-9]|$)/ && /CLAIM|RELEASE/{last=$0} END{print last}' /mnt/tt-data/pod_lock/claim)
[[ $last34 = *"sdawle/Cursor: CLAIM host .34 only for isolated prefix-integration"* ]]
if sudo -n fuser /dev/tenstorrent/*; then echo 'device busy' >&2; exit 1; else [[ $? = 1 ]]; fi
exec "$base/python_env/bin/python" - <<'PY'
import importlib, pathlib, sys
root = pathlib.Path.cwd()
for name in ("ttnn", "models.demos.common.prefill.prefix_reuse", "models.demos.deepseek_v3_d_p.tt.v41.dnij.runtime",
             "models.demos.deepseek_v3_d_p.tt.v41.dnij.host_prefix", "models.demos.deepseek_v41_flash_d_p.tt.runners.adapter",
             "models.demos.deepseek_v41_flash_d_p.tt.model"):
    path = pathlib.Path(importlib.import_module(name).__file__).resolve()
    print("SOURCE", name, path)
    assert path.is_relative_to(root), path
import pytest
sys.exit(pytest.main(["-xs", "--timeout=7200", "-p", "no:cacheprovider",
    "models/demos/deepseek_v3_d_p/tests/v41_dnij/test_dnij_host_prefix_device.py"]))
PY
