#!/bin/bash
# final1895c.sh: final1895a.sh with the rows box moved to yyz2-c21u08 (lane fasth3-c21u08) after the first rows box was lost (message id 6290, 2026-12-15); nothing else changed.
# final1895c.sh: task 1895, the last model-free step of the author rows (run 7653, 2026-12-15).
#   wait   (project host, detached) waits until all six D-R controls are calibrated here (rows/<case>/eps.json, all
#          values identical, nothing pending), then does `run`. A control with other values ends it with rc 6:
#          the task's next run reads that control first.
#   run    (project host) starts `box` on yyz2-c21u08, waits for it, pulls the records to rows/final/, writes FINAL.txt.
#   box    (yyz2-c21u08) the freeze of RULE-v2-author.json over the six controls (once, never written over), then the
#          six case records (D-R, A-R and A-D rows and each gate by the frozen rule) with the pinned tool.
# Host CPUs only, nice 19, 4 threads. No chip access, no token. It gives rows and the tool's pass or miss per line, no
# verdict on the arm. It posts nothing: the task's next run reads FINAL.txt and sends the rows.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1895/author; D=/home/smarton/fasth3/data/t1895-author
KB=/mnt/raid/smarton/fasth3-c21u08; K=$KB/t1895; ROWS=yyz2-c21u08; F=$K/author/final; L=$D/rows/final
TOOL=bd95271404477394c30982e3c2c4214f96e708b070a0c1dbdb67cda4a48d42f8
CASES="ex4-s45 ex4-s46 ex2-s45 ex2-s46 ex5-s45 ex5-s46"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"; TTP=$R/tt-project/harness/bin/ttp
say() { echo "[final1895c $(date -u +%FT%TZ)] $*"; }
clean() {  # clean EPS.json: three runs, all values identical, nothing pending
  grep -q '"runs": 3,' "$1" && grep -q '"all_values_identical": true' "$1" && grep -q '"pending": \[\]' "$1"
}

box() {
  case $(hostname -s) in *c21u08*) ;; *) say "STOP: this is $(hostname -s), not $ROWS"; exit 3 ;; esac
  local PY="$KB/venv/bin/python -I" C sc s O d eps=""
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
  mkdir -p $F && cd $K/author || exit 6
  exec 9> "$F/box.lock"; flock -n 9 || { say "another final run holds box.lock"; exit 0; }
  [ -e $F/DONE ] && { say "done already"; exit 0; }
  rm -f $F/BOXFAILED
  fail() { say "FAILED: $*"; echo "$*" > $F/BOXFAILED; exit 6; }
  [ "$(sha256sum < $K/acc1895author.py | cut -d' ' -f1)" = $TOOL ] || fail "acc1895author.py on the box is not the pinned tool"
  for C in $CASES; do
    clean $C/eps.json || fail "$C/eps.json is absent or not three identical runs with nothing pending"
    eps="$eps $C/eps.json"
  done
  if [ ! -e $K/RULE-v2-author.json ]; then
    say "freeze over the six controls (load $(cut -d' ' -f1 /proc/loadavg))"
    nice -n 19 $PY $K/acc1895author.py freeze $eps $K/RULE-v2-author.json > $F/freeze.txt 2>&1 ||
      fail "freeze: $(tail -n 2 $F/freeze.txt | tr '\n' ' ' | cut -c1-400)"
  fi
  for C in $CASES; do
    [ -e $F/$C.json ] && continue
    sc=${C%-s*}; s=${C#*-s}; O=$K/out/t1895$sc-served; d=t1895$sc-served-${sc}s-n243-f6-e-s$s
    say "$C: case rows (load $(cut -d' ' -f1 /proc/loadavg))"
    nice -n 19 $PY $K/acc1895author.py case $C $O/frames/$d-d5.yuv $O/frames/$d-d0.yuv $O/$d-d5.mp4 $O/$d-d0.mp4 \
      $K/author/$C/R/frames $K/author/$C/R/authors-export.mp4 $F/$C.json $K/RULE-v2-author.json > $F/$C.txt 2>&1 ||
      fail "$C: $(tail -n 2 $F/$C.txt | tr '\n' ' ' | cut -c1-400)"
  done
  cp -n $K/RULE-v2-author.json $F/RULE-v2-author.json
  (cd $F && sha256sum RULE-v2-author.json ex?-s??.json > SHA256) && touch $F/DONE
  say "done"
}

run() {
  local C st i=0 start
  [ -e $L/FINAL.txt ] && { say "rows/final/FINAL.txt is here already"; return 0; }
  for C in $CASES; do
    [ -e $D/rows/$C/eps.json ] || { say "$C: no eps.json here yet: nothing done"; return 75; }
    clean $D/rows/$C/eps.json || { say "STOP: $C: the three control runs are not identical or a line is pending: read it first"; return 6; }
  done
  mkdir -p $L
  $SSH $ROWS "mkdir -p $F && cat > $K/.final1895c.tmp && mv $K/.final1895c.tmp $K/final1895c.sh" < $X/final1895c.sh || return 75
  st=$($SSH $ROWS "if [ -e $F/DONE ]; then echo done; elif [ -e $F/box.lock ] && ! flock -n $F/box.lock true; then echo running; else echo none; fi" < /dev/null) || return 75
  if [ "$st" = none ]; then
    start="cd $K/author && { nohup setsid nice -n 19 bash $K/final1895c.sh box >> $F/box.log 2>&1 < /dev/null & } ; echo started"
    if timeout 300 $TTP lock --cpu $ROWS -- $SSH $ROWS "$start" < /dev/null > $L/start.txt 2>&1 && grep -q started $L/start.txt; then
      say "the box run was started under the cpu lock of $ROWS"
    else
      say "the cpu lock of $ROWS was not had within 5 min: the box run starts without it, at nice 19"
      $SSH $ROWS "$start" < /dev/null >> $L/start.txt 2>&1 || return 75
    fi
    sleep 20
  fi
  while :; do
    st=$($SSH $ROWS "if [ -e $F/DONE ]; then echo done; elif [ -e $F/BOXFAILED ]; then echo failed; else echo running; fi" < /dev/null) || st=running
    [ "$st" = done ] && break
    [ "$st" = failed ] && { say "STOP: the box run failed: $($SSH $ROWS "cat $F/BOXFAILED" < /dev/null | cut -c1-500)"; return 6; }
    i=$((i + 1)); [ $i -gt 60 ] && { say "STOP: the box run is not through after 60 min"; return 6; }
    sleep 60
  done
  mkdir -p $L/.pull && rm -f $L/.pull/* &&
    $SSH $ROWS "cd $F && tar -cf - SHA256 RULE-v2-author.json freeze.txt box.log ex?-s??.json ex?-s??.txt" < /dev/null | tar -C $L/.pull -xf - || return 75
  (cd $L/.pull && sha256sum -c --quiet SHA256) || { say "STOP: the pulled records do not match SHA256"; return 6; }
  for i in $(ls $L/.pull); do mv -n $L/.pull/$i $L/$i; done
  {
    echo "t1895 author rows by RULE-v2 and its author addendum (RULE-v2-author.json sha256 $(sha256sum < $L/RULE-v2-author.json | cut -c1-16)); the tool's result per case, no verdict on the arm:"
    for C in $CASES; do grep -h "^$C: " $L/$C.txt; done
    echo "rows (mean and minimum over 243 frames):"
    for C in $CASES; do grep -h "^$C \(lossless\|delivered\) \(D-R\|A-R\) " $L/$C.txt; done
    echo "gates that are not a pass:"
    for C in $CASES; do grep -h "^$C .* gate " $L/$C.txt | grep -v '"result": "pass"' | cut -c1-400; done
  } > $L/.FINAL.tmp && mv -n $L/.FINAL.tmp $L/FINAL.txt
  say "rows/final/FINAL.txt written: $(grep -c . $L/FINAL.txt) lines"
}

case ${1:-} in
  box) box ;;
  run) run ;;
  wait)
    n=0
    while :; do
      run; rc=$?
      [ $rc = 75 ] || exit $rc
      n=$((n + 1)); [ $n -gt 400 ] && { say "STOP: after 33 h the six controls are not here"; exit 6; }
      sleep 300
    done ;;
  *) echo "usage: $0 wait | run | box"; exit 2 ;;
esac
