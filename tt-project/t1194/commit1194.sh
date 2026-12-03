#!/bin/bash
# commit1194.sh: commits the twin chains' state files in tt-project/t1194/ as they change (no model), so that no
# tracked file of the task stays modified in the project root while the task waits. It ends once both chains have
# ended (their rc files exist in the run folder) and their last state is committed, or after 8 hours.
# Launch: ttp detach commit1194 --idle-ok "waits on the blx04 broker" -- tt-project/t1194/commit1194.sh
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=tt-project/t1194; RUN=$ROOT/tt-project/state/runs/4375
cd "$ROOT" || exit 2
end=$(( $(date +%s) + 28800 ))
while :; do
  files=(); changed=0
  for f in "$T"/twin1194hf.* "$T"/twin1194lx.* "$T"/spec-twin1194*.txt; do
    [ -f "$f" ] || continue
    files+=("$f")
    if ! git ls-files --error-unmatch "$f" > /dev/null 2>&1 || ! git diff --quiet HEAD -- "$f"; then changed=1; fi
  done
  both=0; [ -f "$RUN/twin1194hf.rc" ] && [ -f "$RUN/twin1194lx.rc" ] && both=1
  if [ $changed = 1 ]; then
    tt-project/harness/bin/tp-commit "tt-project: t1194 the twin chains' state as it changed (no model)

Co-Authored-By: Claude <noreply@anthropic.com>" "${files[@]}" || true
  elif [ $both = 1 ]; then
    exit 0
  fi
  [ "$(date +%s)" -lt "$end" ] || exit 0
  sleep 120
done
