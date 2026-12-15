#!/bin/bash
# calib1895c.sh: calib1895a.sh with the rows box moved to yyz2-c21u08 (lane fasth3-c21u08) after the first rows box was lost (message id 6290, 2026-12-15); nothing else changed.
# calib1895c.sh (run 7653, 2026-12-15): the D-R calibration of one case of the arm A cohort, once the authors' fp32
# render R of that case has ended: three runs of `acc1895author.py calib` (dense clip D against R, never an arm clip)
# and the `eps` record of the three. No A-R figure, no freeze, no verdict: `freeze` and `case` stay with a model run.
#   calib1895c.sh watch "CASE:HOST ..."   project host, light (ssh looks, one tar stream a case): loops until each
#                                         case has its eps record here or a FAILED file; one look every 5 min, 30 h
#   calib1895c.sh one CASE HOST           project host: one case, once. rc 0 done, 75 not yet, 6 failed
#   calib1895c.sh status "CASE:HOST ..."  project host: one line on the renders that still run (read only)
#   calib1895c.sh box CASE                on yyz2-c21u08 (the rows box: D's clips, the pair records, the kit's venv)
# R stays where it was rendered (HOST:$T/ref-<scene>-s<seed>) and is copied, with its sha256 list, to
# yyz2-c21u08:$K/author/<case>/R, the path `calib` records and `case` reads later. Nothing is ever written over.
# Host CPUs only, nice 19, 4 threads; no chip access, no token; only this task's folders.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1895/author; D=/home/smarton/fasth3/data/t1895-author
T=/mnt/raid/smarton/fasth3-t1895; KB=/mnt/raid/smarton/fasth3-c21u08; K=$KB/t1895; ROWS=yyz2-c21u08
TOOL=bd95271404477394c30982e3c2c4214f96e708b070a0c1dbdb67cda4a48d42f8
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"; TTP=$R/tt-project/harness/bin/ttp
say() { echo "[calib1895c $(date -u +%FT%TZ)] $*"; }

box() {
  local C=$1 sc s DST RD O d i
  sc=${C%-s*}; s=${C#*-s}; DST=$K/author/$C; RD=$DST/R; O=$K/out/t1895$sc-served; d=t1895$sc-served-${sc}s-n243-f6-e-s$s-d5
  local PY="$KB/venv/bin/python -I"
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
  case $(hostname -s) in *c21u08*) ;; *) say "STOP: this is $(hostname -s), not $ROWS"; exit 3 ;; esac
  cd "$DST" || exit 6   # under fasth3-c21u08: the box's quiet kit pauses this run during a timed device job
  exec 9> "$DST/box.lock"; flock -n 9 || { say "another run of $C holds box.lock"; exit 0; }
  [ -e eps.json ] && { say "$C: eps.json is here"; exit 0; }
  fail() { say "FAILED: $*"; echo "$*" > "$DST/BOXFAILED"; exit 6; }
  rm -f "$DST/BOXFAILED"
  [ "$(sha256sum < $K/acc1895author.py | cut -d' ' -f1)" = $TOOL ] || fail "acc1895author.py is not the pinned tool"
  [ "$(ls $RD/frames/*.png 2>/dev/null | wc -l)" = 243 ] || fail "R has not 243 frames"
  for i in $O/frames/$d.yuv $O/$d.mp4 $RD/authors-export.mp4 $K/rows-v2/$C.json; do [ -s $i ] || fail "missing $i"; done
  for i in 1 2 3; do
    [ -e calib$i.json ] && { say "$C: calib$i.json is here, kept"; continue; }
    say "$C: calibration run $i (load $(cut -d' ' -f1 /proc/loadavg))"
    nice -n 19 $PY $K/acc1895author.py calib $C $O/frames/$d.yuv $O/$d.mp4 $RD/frames $RD/authors-export.mp4 \
      $DST/calib$i.json $K/rows-v2/$C.json > calib$i.txt 2>&1 || fail "calib run $i: $(tail -n 3 calib$i.txt | tr '\n' ' ' | cut -c1-400)"
  done
  nice -n 19 $PY $K/acc1895author.py eps calib1.json calib2.json calib3.json eps.json > eps.txt 2>&1 ||
    fail "eps: $(tail -n 3 eps.txt | tr '\n' ' ' | cut -c1-400)"
  sha256sum calib1.json calib2.json calib3.json eps.json > SHA256
  say "$C: eps.json written"
}

one() {
  local C=$1 H=$2 sc s SRC DST L st n i when sum facts start
  sc=${C%-s*}; s=${C#*-s}; SRC=$T/ref-$sc-s$s; DST=$K/author/$C; L=$D/rows/$C
  [ -e $L/eps.json ] && return 0
  [ -e $L/FAILED ] && return 6
  mkdir -p $L
  # the lane's dense clip of this scene counts only once its hash check says the four re-made clips equal the frozen ones
  grep -q "^CHECK1895C $sc: all four clips equal" /home/smarton/fasth3/data/flash-sol/a-fl-acceptance/remake/$sc.check 2>/dev/null || { say "$C: waits, remake/$sc.check does not say all four clips equal"; return 75; }
  bad() { say "$C FAILED: $*"; echo "$(date -u +%FT%TZ) $*" > $L/FAILED; return 6; }
  st=$($SSH $ROWS "if [ -e $DST/eps.json ]; then echo eps; elif [ -e $DST/BOXFAILED ]; then echo failed; elif [ -e $DST/box.lock ] && ! flock -n $DST/box.lock true; then echo running; else echo none; fi" < /dev/null) || return 75
  if [ "$st" = none ] || [ "$st" = failed ]; then
    [ "$st" = failed ] && { bad "the box run failed: $($SSH $ROWS "cat $DST/BOXFAILED" < /dev/null | cut -c1-500)"; return 6; }
    st=$($SSH $H "p=\$(cat $SRC/pid 2>/dev/null); if [ -e $SRC/DONE ] && [ -s $SRC/authors-export.mp4 ] && [ \"\$(ls $SRC/frames/*.png 2>/dev/null | wc -l)\" = 243 ]; then echo done \$(stat -c %Y $SRC/DONE); elif [ -n \"\$p\" ] && tr '\\0' ' ' < /proc/\$p/cmdline 2>/dev/null | grep -q \"ref1517.py flash .*--out $SRC \"; then echo run; else echo idle rc=\$(cat $T/chain-$sc-s$s.rc 2>/dev/null); fi" < /dev/null) || return 75
    case $st in
      done*) rm -f $L/.idle ;;
      run) rm -f $L/.idle; return 75 ;;
      *) n=$(( $(cat $L/.idle 2>/dev/null || echo 0) + 1 )); echo $n > $L/.idle
         [ $n -ge 8 ] && { bad "the render on $H does not run and has no DONE for $n looks ($st)"; return 6; }
         return 75 ;;
    esac
    when=$(TZ=America/Los_Angeles date -d @${st#done } '+%H:%M PST %m-%d')
    say "$C: R ended on $H at $when: copying it to $ROWS:$DST/R"
    $SSH $H "cd $SRC && { [ -s R.sha256 ] || { sha256sum frames/*.png authors-export.mp4 record.json > R.sha256.tmp && mv R.sha256.tmp R.sha256; }; }" < /dev/null || return 75
    if ! $SSH $ROWS "[ -e $DST/R/COPIED ]" < /dev/null; then
      if [ $H = $ROWS ]; then
        $SSH $ROWS "mkdir -p $DST/R && tar -C $SRC -cf - R.sha256 record.json authors-export.mp4 frames | tar -C $DST/R -xf -" < /dev/null || return 75
      else
        $SSH $H "tar -C $SRC -cf - R.sha256 record.json authors-export.mp4 frames" < /dev/null | $SSH $ROWS "mkdir -p $DST/R && tar -C $DST/R -xf -" || return 75
      fi
      $SSH $ROWS "cd $DST/R && sha256sum -c --quiet R.sha256 && [ \"\$(ls frames/*.png | wc -l)\" = 243 ] && touch COPIED" < /dev/null ||
        { bad "the copy of R on $ROWS does not match R.sha256"; return 6; }
    fi
    [ "$(sha256sum < $R/tt-project/t1895/acc1895author.py | cut -d' ' -f1)" = $TOOL ] || { bad "the local acc1895author.py is not the pinned tool"; return 6; }
    $SSH $ROWS "[ -e $K/acc1895author.py ] || { cat > $K/.acc1895author.tmp && mv $K/.acc1895author.tmp $K/acc1895author.py; }" < $R/tt-project/t1895/acc1895author.py || return 75
    $SSH $ROWS "cat > $K/.calib1895c.tmp && mv $K/.calib1895c.tmp $K/calib1895c.sh" < $X/calib1895c.sh || return 75
    start="cd $DST && { nohup setsid nice -n 19 bash $K/calib1895c.sh box $C >> $DST/box.log 2>&1 < /dev/null & } ; echo started"
    if timeout 300 $TTP lock --cpu $ROWS -- $SSH $ROWS "$start" < /dev/null > $L/start.txt 2>&1 && grep -q started $L/start.txt; then
      say "$C: the box run was started under the cpu lock of $ROWS"
    else
      say "$C: the cpu lock of $ROWS was not had within 5 min ($(tail -n 1 $L/start.txt | cut -c1-200)): the box run starts without it, at nice 19"
      $SSH $ROWS "$start" < /dev/null >> $L/start.txt 2>&1 || return 75
    fi
  fi
  i=0
  while :; do
    st=$($SSH $ROWS "if [ -e $DST/eps.json ] && [ -e $DST/SHA256 ]; then echo eps; elif [ -e $DST/BOXFAILED ]; then echo failed; else echo running; fi" < /dev/null) || st=running
    [ "$st" = eps ] && break
    [ "$st" = failed ] && { bad "the box run failed: $($SSH $ROWS "cat $DST/BOXFAILED" < /dev/null | cut -c1-500)"; return 6; }
    i=$((i + 1)); [ $i -gt 45 ] && { say "$C: the box run is not through after 45 min: next look"; return 75; }
    sleep 60
  done
  mkdir -p $L/.pull && rm -f $L/.pull/* &&
    $SSH $ROWS "tar -C $DST -cf - calib1.json calib2.json calib3.json calib1.txt calib2.txt calib3.txt eps.txt SHA256 box.log eps.json" < /dev/null | tar -C $L/.pull -xf - || return 75
  $SSH $ROWS "cat $DST/R/R.sha256" < /dev/null > $L/.pull/R.sha256 || return 75
  (cd $L/.pull && sha256sum -c --quiet SHA256) || { bad "the pulled records do not match SHA256"; return 6; }
  sum=$(grep ' authors-export.mp4$' $L/.pull/R.sha256 | cut -c1-16)
  facts=$(python3 -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print("all values identical over the three runs: %s; pending: %d" % (str(r["all_values_identical"]).lower(), len(r["pending"])))' $L/.pull/eps.json) || facts="eps.json not read"
  for i in calib1.json calib2.json calib3.json calib1.txt calib2.txt calib3.txt eps.txt SHA256 box.log R.sha256 eps.json; do
    mv -n $L/.pull/$i $L/$i || { bad "the pulled record $i could not be put in place"; return 6; }
  done
  rmdir $L/.pull
  [ -n "${when:-}" ] || when="earlier"
  facts="t1895 author control $C: the authors' fp32 clip R is done on $H ($when; 243 frames, export sha256 $sum); D-R calibration on $ROWS: $facts. No A-R figure before the freeze over all six; no verdict of ours."
  echo "$facts" > $L/FACTS.txt; say "$facts"
  timeout 90 $TTP note "$facts" > /dev/null 2>&1 || say "$C: the note was not posted"
  timeout 90 $TTP obligation progress o937 "$facts" > /dev/null 2>&1 || say "$C: the o937 progress line was not recorded"
  return 0
}

status() {  # status "CASE:HOST ...": one line of evidence on the renders that still run (read only), from their run.log
  local e C H sc s SRC r f t1 f1 b1 a1 t2 f2 b2 a2 spb left end out=""
  for e in $1; do
    C=${e%%:*}; H=${e##*:}; sc=${C%-s*}; s=${C#*-s}; SRC=$T/ref-$sc-s$s
    r=$($SSH $H "if [ -e $SRC/DONE ]; then echo done; else echo \$(ls $SRC/forward??.pt 2>/dev/null | wc -l) \$(grep -a 'block [0-9]*/50' $SRC/run.log | tail -n 2 | sed -n 's/^\[\([0-9:]*\) .*forward \([0-9]*\): block \([0-9]*\)\/50.* at \([0-9]*\)s.*/\1 \2 \3 \4/p' | tr '\n' ' '); fi" < /dev/null) || r=""
    read -r f t1 f1 b1 a1 t2 f2 b2 a2 <<< "$r"
    if [ "$f" = done ]; then out="$out $C: clip done, calibration next;"; continue; fi
    case "$f$f1$b1$a1$f2$b2$a2" in ''|*[!0-9]*) out="$out $C: no read;"; continue ;; esac
    if [ "$f1" = "$f2" ] && [ "$b2" -gt "$b1" ]; then
      spb=$(( (a2 - a1) / (b2 - b1) )); left=$(( (50 - b2) + (6 - f2) * 50 ))
      end=$(date -u -d "$t2" +%s); [ "$end" -gt "$(date +%s)" ] && end=$((end - 86400)); end=$((end + left * spb))
      out="$out $C: $f of 6 forwards saved, forward $f2 at block $b2/50, $spb s a block, forwards end about $(TZ=America/Los_Angeles date -d @$end '+%H:%M PST %m-%d');"
    else
      out="$out $C: $f of 6 forwards saved, forward $f2 at block $b2/50;"
    fi
  done
  echo "t1895 author fp32 renders at $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') (read from each run.log):$out each clip then decodes (69 min on ex4 s45) and gets its D-R calibration. No A-R figure, no verdict of ours."
}

watch() {
  local open="$1" next e rc n=0 failed=0 last line
  last=$(date +%s)
  say "watch: $open"
  while [ -n "$open" ] && [ $n -lt 360 ]; do
    next=""
    for e in $open; do
      one ${e%%:*} ${e##*:}; rc=$?
      case $rc in 0) say "${e%%:*}: done" ;; 6) failed=$((failed + 1)) ;; *) next="$next $e" ;; esac
    done
    open=${next# }; n=$((n + 1)); [ -n "$open" ] || break
    if [ $(( $(date +%s) - last )) -ge 6600 ]; then   # a line of evidence about every 2 h
      last=$(date +%s); line=$(status "$open"); say "$line"
      timeout 90 $TTP obligation progress o937 "$line" > /dev/null 2>&1 || say "the o937 progress line was not recorded"
    fi
    sleep 300
  done
  say "watch ends: open '$open', failed $failed"
  [ -z "$open" ] && [ $failed = 0 ]
}

case ${1:-} in
  box) box "$2" ;;
  one) one "$2" "$3" ;;
  watch) watch "$2" ;;
  status) status "$2" ;;
  *) echo "usage: calib1895c.sh watch \"CASE:HOST ...\" | one CASE HOST | box CASE" >&2; exit 2 ;;
esac
