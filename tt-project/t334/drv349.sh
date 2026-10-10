#!/bin/bash
# t349 driver on blx01 (no device work itself). (1) waits until #343 (t343/drv343.done) and #345 (t345/drv345.done)
# have finished, so only one project job is on the broker; (2) submits ONE broker job (-t 600, unmeasured) run349.sh
# when the broker shows no upgrade/hold/health/reset/fabric-check job and no other smarton job; no T349_EXIT line =
# drop, rerun once; (3) off-device: tracy --process-logs-only, conv_table.py, gzip csv; (4) deletes prof, jit, b.
# Logs: t349/drv349.log, t349/run_job<id>.log. Marker: t349/drv349.done. Results: t349/res/.
set -o pipefail
F=/var/tmp/fasth3; D=$F/t349; B=$D/b; M=$D/drv349.done; L=$D/drv349.log; R=$D/res
trap 'rc=$?; echo "exit=$rc $(date -u +%T)" >> $L; [ -e $M ] || echo "DRIVER_EXIT rc=$rc" > $M' EXIT
log() { echo "$(date -u '+%F %T') $*" >> $L; }
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp
log "start df / $(df --output=pcent / | tail -1 | tr -dc 0-9)%"
for i in $(seq 1 960); do [ -e $F/t343/drv343.done ] && [ -e $F/t345/drv345.done ] && break; sleep 30; done
[ -e $F/t343/drv343.done ] && [ -e $F/t345/drv345.done ] || { echo "PREREQ_TIMEOUT" > $M; exit 1; }
log "t343: $(cat $F/t343/drv343.done) t345: $(cat $F/t345/drv345.done)"
st() { tt-device-mcp status -j $1 2>&1 | awk '/^Status:/{print $2}'; }
waitjob() { for i in $(seq 1 120); do s=$(st $1); case $s in running|queued|pending|"") sleep 30;; *) echo $s; return;; esac; done; echo stillrunning; }
submit() {
  for i in $(seq 1 720); do
    out=$(tt-device-mcp status 2>&1)
    run=$(echo "$out" | sed -n '/^RUNNING/,/^QUEUED/p'); q=$(echo "$out" | sed -n '/^QUEUED/,/^RECENT/p')
    if echo "$out" | grep -qi upgrade || echo "$run$q" | grep -qiE 'hold|health|reset|fabric-check|smarton'; then sleep 30; continue; fi
    bash $D/lint.sh --device --env $D/env349.yaml --timeout 600 t349 bash $D/run349.sh >> $L 2>&1 || { log "lint refused"; return; }
    sub=$(tt-device-mcp run-bg "bash $D/run349.sh" -w $D -e $D/env349.yaml -t 600 2>&1)
    echo "$sub" >> $L; echo "$sub" | grep -oE 'Job [0-9]+' | head -1 | grep -oE '[0-9]+'; return
  done
}
OUT=""; ok=0
for att in 1 2; do
  rm -f $D/run.log
  J=$(submit); [ -n "$J" ] || { OUT="$OUT notsubmitted"; break; }
  log "attempt=$att job=$J"
  s=$(waitjob $J); log "job=$J status=$s"
  cp $D/run.log $D/run_job$J.log 2>/dev/null
  sleep 10; log "job=$J leftover: $(ps -u $(id -u) -o pid=,pgid=,args= | grep -E 'pytest|run349|tracy-capture' | grep -v grep | tr '\n' ';')"
  OUT="$OUT job=$J:$s"
  if grep -q '^T349_EXIT=0' $D/run.log 2>/dev/null; then ok=1; break; fi
  grep -q '^T349_EXIT=' $D/run.log 2>/dev/null && break
  log "job=$J DROP? status=$s (no exit line); waiting for the broker, then rerun"; sleep 240
done
if [ $ok = 1 ]; then
  mkdir -p $R
  source $F/t48/python_env/bin/activate
  export TT_METAL_HOME=$B PYTHONPATH=$B:$B/ttnn:$B/tools
  ( cd $B && timeout 900 python -m tracy --process-logs-only -o $D/prof ) > $D/report.log 2>&1; log "report rc=$?"
  CSV=$(ls -t $D/prof/reports/*/ops_perf_results_*.csv 2>/dev/null | head -1)
  if [ -n "$CSV" ]; then
    gzip -c "$CSV" > $R/ops_perf_4x8_job$J.csv.gz
    timeout 600 python $D/conv_table.py "$CSV" $R/t349_4x8 > $R/t349_4x8_table.txt 2>&1; log "conv_table rc=$?"
  else log "no ops_perf_results csv"; OUT="$OUT nocsv"; fi
  tail -50 $D/report.log > $R/report_tail.log
fi
cp $D/run_job*.log $R/ 2>/dev/null
rm -rf $D/prof $D/jit $B; log "cleaned prof jit b; df / $(df --output=pcent / | tail -1 | tr -dc 0-9)%"
echo "DONE$OUT ok=$ok" > $M
