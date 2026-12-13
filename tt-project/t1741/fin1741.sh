#!/bin/bash
# fin1741.sh [<step>...]    FastH3 task 1741: the mechanical rest after the device jobs, as one detached run.
# Steps, in this order when none is named (a rerun skips what is done):
#   pack     the 18 timed clips' lossless frames packed on the lane under its lock (zstd -3 -T4 at nice 19, no device:
#            task 1712's way, tt-project/t1712/chain1712.sh). RULE.txt measures one encode of these frames, never the
#            tree's own mp4.
#   fetch    the packs copied here in calls of at most 240 s under the lane's shared lock (--partial: a later call goes on)
#   unpack   into out/<label>/frames/<clip>.yuv (fasth3-cpu); a pack is deleted here once its frames have the full size
#   measure  measure1741.sh for the three labels on the frames kind (lines A, B1, B2, B3, C, stills, pairs, TABLE.md)
#   score    fasth3-score --list over the three labels' encodes (line D), then measure1741.sh --foldD
# Log and state: /home/smarton/fasth3/data/t1741/fin/ (fin.log, <step>.done). Exit 0 all done; 75 the lane's lock or the
# scoring route said not now; 1 a step failed (the log names it).
P=/home/smarton/fasth3/tt-metal/tt-project
D=/home/smarton/fasth3/data/t1741
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
LABELS="em-b1741 em-a1741 mys1741"
YUV_BYTES=376233984   # 241 frames of 1344x768 yuv420p
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; TTP=$P/harness/bin/ttp; CPU=$P/harness/bin/fasth3-cpu
F=$D/fin; mkdir -p $F $D/pack
say() { echo "[fin1741] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*" | tee -a $F/fin.log; }
label_of() { case $1 in em-ex4fl-*) echo em-b1741 ;; em-ex4s-*) echo em-a1741 ;; mys-*) echo mys1741 ;; *) return 1 ;; esac; }
have_all_frames() {
  local l n=0 f
  for l in $LABELS; do for f in $D/out/$l/frames/*.yuv; do [ -e "$f" ] && [ "$(stat -c %s "$f")" = $YUV_BYTES ] && n=$((n + 1)); done; done
  [ $n = 18 ]
}

s_pack() {
  local k rc=75
  for k in 1 2 3; do
    $TTP lock --timeout 600 $BOX -- $SSH $BOX "cd $T/t1741/out && mkdir -p ../pack && for l in $LABELS; do for f in \$l/frames/*.yuv; do
      [ -s \$f ] || continue; n=\$(basename \$f .yuv); case \$n in *-w) continue ;; esac
      [ -s ../pack/\$n.yuv.zst ] || { nice -n 19 ionice -c3 timeout 120 zstd -3 -T4 -q -f \$f -o ../pack/\$n.tmp && mv ../pack/\$n.tmp ../pack/\$n.yuv.zst; }
      done; done; echo PACKED \$(ls ../pack | grep -c 'zst\$') \$(du -sm ../pack | cut -f1) MB; cat /proc/loadavg" > $F/pack.out 2>&1; rc=$?
    say "pack try $k rc=$rc: $(grep PACKED $F/pack.out | tail -n 1)"
    grep -q '^PACKED 18 ' $F/pack.out && return 0
    [ $rc = 75 ] || [ $rc = 255 ] || break
  done
  [ $rc = 0 ] && rc=1
  return $rc
}

s_fetch() {
  local k rc=1 t0=$(date +%s) b
  for k in $(seq 40); do
    $TTP lock --cpu --timeout 600 $BOX -- nice -n 19 timeout 240 rsync -a --partial --timeout=120 \
      --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" --include='*.yuv.zst' --exclude='*' $BOX:$T/t1741/pack/ $D/pack/ >> $F/fetch.out 2>&1; rc=$?
    b=$(du -sm $D/pack | cut -f1)
    say "fetch call $k rc=$rc: $b MB here after $(( $(date +%s) - t0 )) s"
    [ $rc = 0 ] && return 0
    [ $(( $(date +%s) - t0 )) -gt 6000 ] && break
  done
  case $rc in 75|255) return 75 ;; esac
  return 1
}

s_unpack() {
  local z n l y bad=0
  for z in $D/pack/*.yuv.zst; do
    [ -s "$z" ] || continue
    n=$(basename $z .yuv.zst); l=$(label_of $n) || { say "unpack: $n belongs to no label"; bad=1; continue; }
    y=$D/out/$l/frames/$n.yuv; mkdir -p $D/out/$l/frames
    if [ ! -e $y ] || [ "$(stat -c %s $y)" != $YUV_BYTES ]; then
      $CPU zstd -d -q -f $z -o $y.tmp >> $F/unpack.out 2>&1 && mv $y.tmp $y || { say "unpack of $n failed"; bad=1; continue; }
    fi
    [ "$(stat -c %s $y)" = $YUV_BYTES ] && rm -f $z || { say "unpack: $y has $(stat -c %s $y) bytes, not $YUV_BYTES"; bad=1; }
  done
  have_all_frames || { say "unpack: not all 18 frame files are here"; return 1; }
  return $bad
}

s_measure() {
  M1741_SRC=frames bash $P/t1741/measure1741.sh $LABELS >> $F/measure.out 2>&1; local rc=$?
  say "measure rc=$rc: $(grep -c 'done \[' $F/measure.out) label(s) done; $(tail -n 1 $F/measure.out | cut -c1-200)"
  for l in $LABELS; do [ -s $D/measures/$l/TABLE.md ] || { say "measure: no TABLE.md of $l"; rc=1; }; done
  return $rc
}

s_score() {
  local rc
  [ -s $D/measures/vbench.all.list ] || { say "score: no $D/measures/vbench.all.list"; return 1; }
  $P/harness/bin/fasth3-score --list $D/measures/vbench.all.list >> $F/score.out 2>&1; rc=$?
  say "score rc=$rc: $(tail -n 1 $F/score.out | cut -c1-240)"
  [ $rc = 0 ] || return $rc
  bash $P/t1741/measure1741.sh --foldD $LABELS >> $F/fold.out 2>&1; rc=$?
  say "foldD rc=$rc: $(tail -n 1 $F/fold.out | cut -c1-200)"
  return $rc
}

STEPS=${*:-pack fetch unpack measure score}
for s in $STEPS; do
  case $s in pack|fetch|unpack|measure|score) ;; *) echo "fin1741: step pack, fetch, unpack, measure or score"; exit 2 ;; esac
  [ -e $F/$s.done ] && { say "$s: done before"; continue; }
  case $s in pack|fetch) have_all_frames && { say "$s: all 18 frame files are here already"; continue; } ;; esac
  say "$s: start"
  s_$s; rc=$?
  [ $rc = 0 ] || { say "FIN_END rc=$rc at step $s"; exit $rc; }
  TZ=America/Los_Angeles date '+%F %H:%M:%S PST' > $F/$s.done
  say "$s: done"
done
say "FIN_END rc=0"
