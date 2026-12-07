#!/bin/bash
# oqie.22: run a plan file of device jobs and variant switches in order, unattended.
#
# Usage: oqie22/driver.sh <plan-file>
# Plan lines (blank lines and # comments skipped):
#   VARIANT <worktree> <label> [<patch> ...]  reset the variant-owned files of <worktree> to HEAD, apply the patches
#                                             (paths relative to oqie22/patches), rebuild the host incrementally,
#                                             check that ttnn imports from <worktree>. <label> names later RUN lines.
#   RUN <worktree> <label> <item-suffix> ...  one device job (oqie22/run_case.sh)
# The plan-log patches are not variant-owned (the factory file is never reset here). The main worktree's
# l1_small test hunk is: give main-l1small-perf-test.patch on every VARIANT step of the main worktree.
# Stops at the first failed VARIANT step; a failed RUN is logged and the plan continues.
set -uo pipefail
PLAN=$1
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOG_DIR=${OQIE22_LOG_DIR:-/home/mvasilijevic/repos/sparse-sdpa-orch/logs/oqie.22}
DLOG="$LOG_DIR/driver-$(date -u +%Y%m%dT%H%M%SZ)-$(basename "$PLAN" .txt).log"
VARIANT_FILES=(
  ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_tuning.hpp
  models/demos/deepseek_v3_d_p/tt/mla/mla.py
  models/demos/deepseek_v3_d_p/tests/sparse_mla/perf_cases.py
)
say() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$DLOG"; }
say "driver start plan=$PLAN"
n=0
while read -r kind wt label rest; do
  [[ -z "${kind:-}" || "$kind" == \#* ]] && continue
  n=$((n + 1))
  case "$kind" in
    VARIANT)
      say "step $n VARIANT $label in $wt patches: ${rest:-none}"
      (
        set -e
        cd "$wt"
        git checkout HEAD -- "${VARIANT_FILES[@]}"
        for p in $rest; do git apply "$HERE/patches/$p"; done
        git diff HEAD -- "${VARIANT_FILES[@]}" > "$LOG_DIR/variant-$label.diff"
        source python_env/bin/activate
        blog="$LOG_DIR/build-$label-$(date -u +%Y%m%dT%H%M%SZ).log"
        t0=$(date +%s)
        CMAKE_BUILD_PARALLEL_LEVEL=24 ./build_metal.sh > "$blog" 2>&1
        echo "build ok in $(( $(date +%s) - t0 )) s, log $blog"
        python -c "import ttnn; assert ttnn.__file__.startswith('$wt'), ttnn.__file__; print('ttnn from', ttnn.__file__)"
      ) >> "$DLOG" 2>&1 < /dev/null || { say "step $n VARIANT $label FAILED; stopping"; exit 1; }
      say "step $n VARIANT $label ready (diff: $LOG_DIR/variant-$label.diff)"
      ;;
    RUN)
      say "step $n RUN $label $rest"
      # shellcheck disable=SC2086
      out=$("$HERE/run_case.sh" "$wt" "$label" $rest 2>&1 < /dev/null)
      rc=$?
      echo "$out" | sed 's/^/    /' >> "$DLOG"
      say "step $n RUN $label rc=$rc"
      ;;
    *) say "step $n unknown line kind $kind; stopping"; exit 1 ;;
  esac
done < "$PLAN"
say "driver done"
