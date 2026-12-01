#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
# Run only on an authorized reserved worker, after Git fetch/checkout.
set -euo pipefail
: "${GLM_PROFILE_PREP_OUT:?unique output directory required}"
: "${GLM_PROFILE_SOURCE_COMMIT:?approved exact commit required}"
: "${GLM_PROFILE_PREP_CHECKOUT:?explicit preparation checkout required}"
: "${GLM_PROFILE_PREP_CACHE_ROOT:?explicit writable cache root required}"
: "${HF_HOME:?explicit approved weight location required}"
[[ $PWD == "$GLM_PROFILE_PREP_CHECKOUT" ]]
for path in "$GLM_PROFILE_PREP_OUT" "$GLM_PROFILE_PREP_CACHE_ROOT" "$PWD"; do
  [[ $path == /* && $path != "$HOME" && $path != "$HOME/"* ]]
done
[[ $(git rev-parse HEAD) == "$GLM_PROFILE_SOURCE_COMMIT" ]]
[[ -z $(git status --porcelain) ]]
git merge-base --is-ancestor bcf0552f551444fb8d2a2ebbff5e1c9653362f4b HEAD
mkdir -p "$GLM_PROFILE_PREP_OUT"
[[ ! -e $GLM_PROFILE_PREP_OUT/WEDGED ]]
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
export UV_CACHE_DIR=$GLM_PROFILE_PREP_CACHE_ROOT/uv
export UV_PYTHON_INSTALL_DIR=$PWD/.python
export XDG_CACHE_HOME=$GLM_PROFILE_PREP_CACHE_ROOT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TT_METAL_CACHE=$GLM_PROFILE_PREP_CACHE_ROOT/tt-metal
export TTNN_CONFIG_OVERRIDES
TTNN_CONFIG_OVERRIDES=$(python3 -c 'import json,os; print(json.dumps({"cache_path":os.environ["GLM_PROFILE_PREP_CACHE_ROOT"]+"/ttnn"}))')
export CMAKE_BUILD_PARALLEL_LEVEL=16 PYTHONDONTWRITEBYTECODE=1
export TRACY_NO_WEB_SERVER=1
unset DS_PERF_IGNORE_POWER PREFILL_PERF_IGNORE_POWER
ulimit -Su "$(ulimit -Hu)"
ulimit -St unlimited
timeout --kill-after=30s 60m ./build_metal.sh --build-tests > "$GLM_PROFILE_PREP_OUT/build.log" 2>&1
source python_env/bin/activate
python -c 'import ttnn; print(ttnn.__file__); assert hasattr(ttnn._ttnn.profiler,"glm_profile_drain_audit"); assert hasattr(ttnn._ttnn.profiler,"glm_profile_clock_sample"); assert hasattr(ttnn._ttnn.profiler,"GlmRealtimeSink")' \
  > "$GLM_PROFILE_PREP_OUT/import.log" 2>&1
python models/demos/deepseek_v3_d_p/utils/test_glm_profile.py > "$GLM_PROFILE_PREP_OUT/evidence-tests.log" 2>&1
timeout --kill-after=10s 2m c++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread \
  -Itt_metal/api -Ittnn/cpp/ttnn-nanobind models/demos/deepseek_v3_d_p/utils/test_glm_native_sink.cpp \
  -o "$GLM_PROFILE_PREP_OUT/native-sink-test" > "$GLM_PROFILE_PREP_OUT/native-sink-build.log" 2>&1
timeout --kill-after=10s 2m "$GLM_PROFILE_PREP_OUT/native-sink-test" \
  "$GLM_PROFILE_PREP_OUT/native-sink-cpu" 70000 > "$GLM_PROFILE_PREP_OUT/native-sink-cpu.log" 2>&1
python - "$GLM_PROFILE_PREP_OUT/native-sink-cpu/burst.jsonl" <<'PY' > "$GLM_PROFILE_PREP_OUT/native-sink-decode.log" 2>&1
import sys
from collections import Counter
from models.demos.deepseek_v3_d_p.utils.glm_profile import read_realtime_records
counts = Counter()
for row in read_realtime_records(sys.argv[1]):
    assert row['kernel_sources'] == ['a/quote"slash\\line\n.cpp', 'm/kernel.cpp', 'z/kernel.cpp']
    counts[row['chip_id']] += 1
assert counts == Counter({chip:70000 for chip in range(32)})
print('PASS: 2240000 native records decoded with exact chip counts and escaped kernel identities')
PY
export TT_METAL_MOCK_CLUSTER_DESC_PATH=$PWD/tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_galaxy_xyz_cluster_desc/bh_galaxy_xyz_cluster_desc.yaml
GLM_PROFILE_MOCK_COLLECTION=1 GLM_PROFILE_OUT="$GLM_PROFILE_PREP_OUT/mock-collection" \
  timeout --kill-after=30s 15m python -m models.demos.deepseek_v3_d_p.utils.glm_profile_collect_nodes \
  > "$GLM_PROFILE_PREP_OUT/mock-collection.log" 2>&1
for yaml in glm_profile_s0 glm_profile_m3_links1 glm_profile_m3_links2; do
  timeout --kill-after=10s 2m ./build/test/tt_metal/tt_fabric/test_infra/test_tt_fabric \
    --test_config "tests/tt_metal/tt_fabric/test_infra/test_yamls/$yaml.yaml" \
    --glm-profile-validate-yaml-only > "$GLM_PROFILE_PREP_OUT/$yaml-parser.log" 2>&1
done
unset TT_METAL_MOCK_CLUSTER_DESC_PATH GLM_PROFILE_MOCK_COLLECTION
timeout --kill-after=10s 30s tt-smi -s --snapshot_no_tty > "$GLM_PROFILE_PREP_OUT/tt-smi-before.json" 2>&1
plugin=models.demos.deepseek_v3_d_p.utils.glm_profile_plugin
trace='models/demos/deepseek_v3_d_p/tests/perf/test_glm_profile_calibration.py::test_glm_ird_trace_smoke[wormhole_b0-ird-1chip]'
read='models/demos/deepseek_v3_d_p/tests/perf/test_glm_random_row_read.py::test_glm_random_row_read[wormhole_b0-smoke-1chip-1core]'
for mode in baseline rt read; do
  export GLM_PROFILE_OUT=$GLM_PROFILE_PREP_OUT/$mode
  mkdir "$GLM_PROFILE_OUT"
  if [[ -d generated/profiler ]]; then
    mv generated/profiler "$GLM_PROFILE_OUT/prior-profiler"
  fi
  node=$trace
  unset GLM_PROFILE_DISABLE_RT GLM_PROFILE_AUDIT GLM_PROFILE_ZONES TT_METAL_PROFILER_SUM
  export GLM_PROFILE_RT=0 GLM_PROFILE_EXPECTED_CHIPS=1
  if [[ $mode == rt ]]; then
    export GLM_PROFILE_RT=1 GLM_PROFILE_AUDIT=1
  else
    export GLM_PROFILE_DISABLE_RT=1
  fi
  if [[ $mode == read ]]; then
    node=$read
    export GLM_PROFILE_ZONES=1 TT_METAL_PROFILER_SUM=1
  fi
  timeout --kill-after=10s 2m python -m pytest -o addopts=--import-mode=importlib --collect-only -q "$node" \
    > "$GLM_PROFILE_OUT/collection.log" 2>&1
  grep -Fx -- "$node" "$GLM_PROFILE_OUT/collection.log"
  command=(python -m pytest -o addopts=--import-mode=importlib --timeout=0 \
    --junitxml "$GLM_PROFILE_OUT/pytest.xml" -s -vv -p "$plugin" "$node")
  if [[ $mode == read ]]; then
    command=(python -m tracy -r -p -v --op-support-count 1000 --sync-host-device -m "${command[@]:2}")
  fi
  printf '%q ' "${command[@]}" > "$GLM_PROFILE_OUT/command.sh"
  printf '\n' >> "$GLM_PROFILE_OUT/command.sh"
  set +e
  timeout --kill-after=30s 5m "${command[@]}" > "$GLM_PROFILE_OUT/run.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$GLM_PROFILE_OUT/exit_code"
  if [[ -d generated/profiler ]]; then
    mv generated/profiler "$GLM_PROFILE_OUT/profiler"
  else
    mkdir "$GLM_PROFILE_OUT/profiler"
  fi
  if [[ $rc != 0 ]]; then
    # Do not retry device work or recover hardware in this script.
    echo "$mode failed with $rc; preserve diagnostics and review before any further device run" > "$GLM_PROFILE_PREP_OUT/STOPPED"
    if [[ $rc == 124 || $rc == 137 ]]; then
      echo "$mode timed out; human hardware review required" > "$GLM_PROFILE_PREP_OUT/WEDGED"
    fi
    exit "$rc"
  fi
  grep -Eq '\b1 passed\b' "$GLM_PROFILE_OUT/run.log"
done
git status --porcelain > "$GLM_PROFILE_PREP_OUT/final-git-status.txt"
[[ ! -s $GLM_PROFILE_PREP_OUT/final-git-status.txt ]]
echo 'PREPARATION PASS: Linux build, mock collection, parser validation and one-chip WH smoke only'
