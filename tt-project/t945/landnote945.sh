#!/bin/bash
# landnote945.sh MARKER: when this review's detached push ends, post the `landed:` note and the note to sulphur
# at once (model-free; from t946/landnote946.sh).
M=$1; T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; rc=1
for i in $(seq 1 240); do
  rc=0; $T push --result "$M" --pushed > /dev/null 2>&1 || rc=$?
  [ $rc = 1 ] || break
  sleep 30
done
if [ $rc = 0 ]; then
  sha=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get("sha", ""))' "$M")
  $T note "landed: $sha on ltx-rt: the last 3 commits of #821 (Sol pre-pass binds only the shared route constants, one dead route-kernel argument gone, test cuts). No default, cell or setting changes; blx04 broker jobs 049 and 051 passed the 12 Sol pre-pass device tests"
  $T note --to sulphur "No action beyond the usual deploy: FastH3 landed $sha on ltx-rt, a clean-up of the Sol pre-pass (3 commits). It changes no default, cell or setting: Sol stays on by default only for 10Eros-Max up to 6 s, and H3_SOL_ATTN=0 is still the off switch. The three Sol route kernels changed their compile-time arguments, so they build again once at the first warm-up after the deploy. Device test on this code: blx04 broker jobs 049 and 051, 12 Sol pre-pass tests passed on the 4x8 mesh. [Authored by AI]"
else
  $T note "push of #821's last 3 commits ended without landing (rc $rc): the next wake of #945 reads $M"
fi
