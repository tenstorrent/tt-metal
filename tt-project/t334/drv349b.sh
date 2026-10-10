#!/bin/bash
# t349 driver on blx01, second try (no device work itself). Job 448 had no host op data (tracy -r missing) and the
# first driver deleted the build, so: (1) b = reflink copy of t48 checked out at ba3636df5ee, fresh build_metal.sh
# (Tracy on); (2) ONE broker job run349.sh (-t 240: job 448 took 127.5 s cold, op logging now on), rerun once on a
# drop; (3) off-device report, conv_table; (4) deletes prof, jit, b. Marker t349/drv349b.done (first failing step).
set -o pipefail
F=/var/tmp/fasth3; D=$F/t349; B=$D/b; M=$D/drv349b.done; L=$D/drv349b.log; R=$D/res2
REV=ba3636df5ee
trap 'rc=$?; echo "exit=$rc $(date -u +%T)" >> $L; [ -e $M ] || echo "DRIVER_EXIT rc=$rc" > $M' EXIT
log() { echo "$(date -u '+%F %T') $*" >> $L; }
fail() { log "FAIL $*"; rm -rf $D/prof $D/jit $B; echo "FAIL $*" > $M; exit 1; }
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp
mkdir -p $TMPDIR $R
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); log "start df / $use%"; [ "$use" -le 70 ] || fail "df / $use%"

# (1) build
rm -rf $B
cp -a --reflink=always $F/t48 $B || fail "copy rc=$?"
rm -rf $B/build $B/build_Release $B/python_env $B/tmp
( cd $B && git checkout -q -f $REV && git submodule update --init --recursive -q && git clean -fdq ) >> $L 2>&1 || fail "checkout rc=$?"
cp $D/test_vae_ltx_prof_4x8.py $B/models/tt_dit/tests/models/ltx/ || fail "test copy"
log "checkout $(git -C $B log -1 --format='%h %s' | cut -c1-80) dirty=$(git -C $B status --porcelain | wc -l)"
( cd $B && timeout 5400 ./build_metal.sh --build-type Release ) > $D/build.log 2>&1; rc=$?
log "build rc=$rc"; [ $rc = 0 ] || { tail -40 $D/build.log > $R/build_tail.log; fail "build rc=$rc"; }
for f in $B/ttnn/ttnn/_ttnn.so $B/build/bin/tracy-capture; do [ -r $f ] || fail "missing $f"; done
grep -q '^ENABLE_TRACY:BOOL=ON' $B/build/CMakeCache.txt || fail "tracy off"

# (2) device job
st() { tt-device-mcp status -j $1 2>&1 | awk '/^Status:/{print $2}'; }
waitjob() { for i in $(seq 1 120); do s=$(st $1); case $s in running|queued|pending|"") sleep 30;; *) echo $s; return;; esac; done; echo stillrunning; }
submit() {
  for i in $(seq 1 720); do
    out=$(tt-device-mcp status 2>&1)
    run=$(echo "$out" | sed -n '/^RUNNING/,/^QUEUED/p'); q=$(echo "$out" | sed -n '/^QUEUED/,/^RECENT/p')
    if echo "$out" | grep -qi upgrade || echo "$run$q" | grep -qiE 'hold|health|reset|fabric-check|smarton'; then sleep 30; continue; fi
    bash $D/lint.sh --device --env $D/env349.yaml --timeout 240 t349 bash $D/run349.sh >> $L 2>&1 || { log "lint refused"; return; }
    sub=$(tt-device-mcp run-bg "bash $D/run349.sh" -w $D -e $D/env349.yaml -t 240 2>&1)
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

# (3) report
if [ $ok = 1 ]; then
  source $F/t48/python_env/bin/activate
  export TT_METAL_HOME=$B PYTHONPATH=$B:$B/ttnn:$B/tools
  ( cd $B && timeout 1500 python -m tracy --process-logs-only -o $D/prof ) > $D/report.log 2>&1; log "report rc=$?"
  grep -q "Device only OPs csv" $D/report.log && { log "report is device-only again"; OUT="$OUT deviceonly"; }
  for c in $(ls $D/prof/reports/*/ops_perf_results_*.csv 2>/dev/null); do gzip -c $c > $R/$(basename $c .csv)_job$J.csv.gz; done
  CSV=$(ls -S $D/prof/reports/*/ops_perf_results_*.csv 2>/dev/null | head -1)
  if [ -n "$CSV" ]; then
    timeout 600 python $D/conv_table.py "$CSV" $R/t349_4x8 > $R/t349_4x8_table.txt 2>&1; log "conv_table rc=$?"
  else log "no ops_perf_results csv"; OUT="$OUT nocsv"; fi
  grep -v "Importing Data" $D/report.log | tail -40 > $R/report_tail.log
fi
cp $D/run_job*.log $R/ 2>/dev/null; cp $D/build.log $R/ 2>/dev/null && gzip -f $R/build.log

# (4) cleanup
rm -rf $D/prof $D/jit $B; log "cleaned prof jit b; df / $(df --output=pcent / | tail -1 | tr -dc 0-9)%"
echo "DONE$OUT ok=$ok" > $M
