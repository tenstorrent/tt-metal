#!/bin/bash
# watch778.sh <run>: model-free companion of an exabox run started by tt-project/exabox/submit.sh.
# While the run is alive it reports each Slurm job of the run that ended as one result (ttp progress report) and
# records order o93's progress (the run's last status lines) every 100 min, and once when the run ends; then it
# exits. Read-only on exabox (submit.sh status, every 10 min). Ends by itself after 9 h.
ROOT=/home/smarton/fasth3/tt-metal; RUN=${1:?run name}; TTP=$ROOT/tt-project/harness/bin/ttp
end=$(( $(date +%s) + 9 * 3600 )); last=$(date +%s); seen=" "
now_pst() { TZ=America/Los_Angeles date '+%H:%M %Z'; }
while [ "$(date +%s)" -lt $end ]; do
  out=$($ROOT/tt-project/exabox/submit.sh status "$RUN" 2>&1); rc=$?
  while read -r _ key _ id st ex; do  # "chain: <key> end <job id> <status> <exit>"
    case $seen in *" $key-$id "*) continue;; esac; seen="$seen$key-$id "
    $TTP progress report result --key "exabox-$RUN-$key-$id" "exabox run $RUN: $key job $id ended $st exit $ex ($(now_pst))"
  done < <(grep -E '^chain: [A-Za-z0-9]+ end ' <<<"$out")
  line=$(grep -E 'fh-run|RUN_RC|JOB_RC' <<<"$out" | tail -3 | tr '\n' ' ' | cut -c1-320)
  [ -n "$line" ] || line=$(grep -v 'still running' <<<"$out" | tail -3 | tr '\n' ' ' | cut -c1-320)
  echo "[watch778 $(now_pst)] status rc=$rc: $line"
  if [ $rc = 0 ]; then $TTP obligation progress o93 "exabox run $RUN ended ($(now_pst)): $line" --task 778; exit 0; fi
  if [ $(( $(date +%s) - last )) -ge 6000 ]; then
    [ $rc != 255 ] || line="the shared connection to exabox-login is down (cause: fasth3-exabox-conn diagnose); the run continues on the cluster by itself"
    $TTP obligation progress o93 "exabox run $RUN (build + 6 s dense smoke) at $(now_pst): $line" --task 778 && last=$(date +%s)
  fi
  sleep 600
done
echo "[watch778] 9 h over; run $RUN not ended"; exit 1
