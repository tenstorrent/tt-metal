#!/bin/bash
# Usage: [BUILD_SP_AXIS=0|1] run_cache_build.sh <layers> <cache_dir> <label>
# an earlier build copy (worktree glm-4x4-spaxis0; layers=globals runs build_glm_cache_globals_mock.py, layers=mtp build_glm_mtp_cache_mock.py). an earlier build: CPU-only GLM-5.3 4x4 cache build on a mock Galaxy (adapted from an earlier build's run_sp0_cache_build.sh;
# no device lock: the mock opens no chips, verified via /proc/<pid>/fd in the heartbeat). Timestamped lines;
# RSS/free-memory heartbeat every 60 s.
set -u
A=${LOG_DIR:-$PWD/logs}; mkdir -p "$A"
W=${TT_METAL_HOME:?set TT_METAL_HOME to a built tt-metal checkout}
layers=$1; OUT=$2; label=$3; TOOL=build_glm_cache_layers_mock.py; ARGS="$layers $OUT"; [ "$layers" = globals ] && { TOOL=build_glm_cache_globals_mock.py; ARGS="$OUT"; }
[ "$layers" = mtp ] && { TOOL=build_glm_mtp_cache_mock.py; ARGS="$OUT"; }
# Write to a scratch dir first and move it into place after the checks.
L=$A/cache-build-$label-$(date -u +%Y%m%dT%H%M%S).log
cd "$W"; source python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$W BUILD_SP_AXIS=${BUILD_SP_AXIS:-0}
export TT_METAL_MOCK_CLUSTER_DESC_PATH=$W/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_galaxy.yaml
export TT_MESH_GRAPH_DESC_PATH=$W/models/demos/common/prefill/runners/topology_configuration/single_4x4_sp1_mgd.textproto
export TT_METAL_CACHE=${TT_METAL_CACHE:-$HOME/.cache/tt-metal-mock}
export GLM53_HF_MODEL=${GLM53_HF_MODEL:-/mnt/weka/model-weights/llm/zai-org/GLM-5.3-fp8-aca966e4}
{
  echo "$(date -u +%FT%TZ) START cache build layers=$layers sp_axis=$BUILD_SP_AXIS out=$OUT rev=$(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) mem_avail=$(free -g | awk '/Mem:/{print $7}')G files_before=$(ls "$OUT" 2>/dev/null | wc -l)"
  /usr/bin/time -v python3 $(dirname "$(readlink -f "$0")")/$TOOL $ARGS 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do
    sleep 60
    py=$(pgrep -P $P -f build_glm_cache_ | head -1)
    echo "$(date -u +%FT%TZ) HEARTBEAT rss=$( [ -n "$py" ] && awk '/VmRSS/{print int($2/1048576)"G"}' /proc/$py/status) mem_avail=$(free -g | awk '/Mem:/{print $7}')G tenstorrent_fds=$( [ -n "$py" ] && ls -l /proc/$py/fd 2>/dev/null | grep -c tenstorrent) files=$(ls "$OUT" 2>/dev/null | wc -l)"
  done
  wait $P; rc=$?
  echo "$(date -u +%FT%TZ) END rc=$rc files=$(ls "$OUT" | wc -l) bytes=$(du -sb "$OUT" | cut -f1)"
} > "$L" 2>&1
echo "$L"; tail -1 "$L"; exit $rc
