#!/bin/bash
# fin1741.sh [<step>...]    FastH3 task 1741: the mechanical rest after the device jobs, as one detached run.
# Steps, in this order when none is named (a rerun skips what is done):
#   reuse    the 9 as-served clips equal task 1712's by bytes (frames_sha256 of the records; checked again here with
#            sha256 of the yuv on the lane against task 1712's yuv here): their frames, task 1712's one encode of them
#            and its VBench log are copied from /home/smarton/fasth3/data/t1712 (reflink; nothing is changed there), so
#            only the 9 arm packs cross the slow route. A clip that fails the check is fetched like an arm clip.
#   pack     the 18 timed clips' lossless frames packed on the lane under its lock (zstd -3 -T4 at nice 19, no device:
#            task 1712's way, tt-project/t1712/chain1712.sh). RULE.txt measures one encode of these frames, never the
#            tree's own mp4.
#   fetch    the packs still needed copied here in calls of at most 120 s under the lane's shared lock (--append: a later
#            call goes on at the byte the last one stopped at; each pack checked against the lane's sha256)
#   unpack   into out/<label>/frames/<clip>.yuv (fasth3-cpu); a pack is deleted here once its frames have the full size
#   measure  measure1741.sh for the three labels on the frames kind (lines A, B1, B2, B3, C, stills, pairs, TABLE.md)
#   score    fasth3-score --list over the three labels' encodes (line D), then measure1741.sh --foldD
# Log and state: /home/smarton/fasth3/data/t1741/fin/ (fin.log, <step>.done). Exit 0 all done; 75 the lane's lock or the
# scoring route said not now; 1 a step failed (the log names it).
P=/home/smarton/fasth3/tt-metal/tt-project
D=/home/smarton/fasth3/data/t1741
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
LABELS="em-b1741 em-a1741 mys1741"
AS="em-ex4fl-10-f4-eu em-ex4s-10-f8r3-2p mys-ex4s-10-f8-eu"; ARM="em-ex4fl-10-f4r2-2p em-ex4s-10-f8r3-2p-xrd02 mys-ex4s-10-f8r3-2p"
SEEDS="42 43 44"; T12=/home/smarton/fasth3/data/t1712
YUV_BYTES=376233984   # 243 frames of 1344x768 yuv420p
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; TTP=$P/harness/bin/ttp; CPU=$P/harness/bin/fasth3-cpu
F=$D/fin; mkdir -p $F $D/pack
say() { echo "[fin1741] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*" | tee -a $F/fin.log; }
label_of() { case $1 in em-ex4fl-*) echo em-b1741 ;; em-ex4s-*) echo em-a1741 ;; mys-*) echo mys1741 ;; *) return 1 ;; esac; }
have_all_frames() {
  local l n=0 f
  for l in $LABELS; do for f in $D/out/$l/frames/*.yuv; do [ -e "$f" ] && [ "$(stat -c %s "$f")" = $YUV_BYTES ] && n=$((n + 1)); done; done
  [ $n = 18 ]
}

full() { [ -e "$1" ] && [ "$(stat -c %s "$1")" = $YUV_BYTES ]; }

s_reuse() {
  local c s n l y12 h12 hb rc k=0 e v w files=""
  for c in $AS; do for s in $SEEDS; do files="$files $(label_of $c-s$s)/frames/$c-s$s.yuv"; done; done
  $TTP lock --cpu --timeout 600 $BOX -- $SSH $BOX "cd $T/t1741/out && nice -n 19 ionice -c3 timeout 100 sha256sum $files" > $F/box.sha 2> $F/box.sha.err; rc=$?
  [ $rc = 0 ] || { say "reuse: sha256 on the lane rc=$rc: $(tail -n 1 $F/box.sha.err | cut -c1-160)"; case $rc in 75|255) return 75 ;; esac; return 1; }
  : > $F/reuse.rows
  for c in $AS; do for s in $SEEDS; do
    n=$c-s$s; l=$(label_of $n); y12=$(ls $T12/outA/*/frames/$n.yuv 2> /dev/null | head -n 1)
    hb=$(awk -v f="$l/frames/$n.yuv" '$2 == f {print $1}' $F/box.sha)
    [ -n "$y12" ] && [ -n "$hb" ] || { say "reuse: $n: no frames of task 1712 here or no sha256 from the lane: it is fetched"; continue; }
    $CPU sha256sum $y12 > $F/h12.tmp 2>> $F/reuse.out; h12=$(grep -E '^[0-9a-f]{64} ' $F/h12.tmp | awk '{print $1}' | head -n 1)
    [ "$h12" = "$hb" ] || { say "reuse: $n: frames differ from task 1712's (${h12:0:16} against ${hb:0:16}): it is fetched"; continue; }
    w=$D/measures/$l/frames; mkdir -p $D/out/$l/frames $w/enc $w/vb
    full $D/out/$l/frames/$n.yuv || { cp --reflink=auto $y12 $D/out/$l/frames/$n.yuv.tmp && mv $D/out/$l/frames/$n.yuv.tmp $D/out/$l/frames/$n.yuv; } || { say "reuse: copy of $n failed"; return 1; }
    # task 1712's one encode of these frames (made after them), and its VBench log of that file (same three dimensions)
    e=$T12/enc/$n.mp4; v=
    if [ -s $e ] && [ $e -nt $y12 ]; then
      [ -s $w/enc/$n.mp4 ] || { cp --reflink=auto $e $w/enc/$n.mp4.tmp && mv $w/enc/$n.mp4.tmp $w/enc/$n.mp4; }
      if cmp -s $e $w/enc/$n.mp4; then
        v=$(grep -h -F "$e " $T12/measures/vb-*.list 2> /dev/null | grep -F ' subject_consistency,background_consistency,imaging_quality ' | awk '{print $4}' | head -n 1)
        if [ -n "$v" ] && grep -qs '^VB ' $v; then grep -qs '^VB ' $w/vb/vb-as-s$s.log || { { echo "# task 1712's VBench log of $e (the same file by bytes): $v"; cat $v; } > $w/vb/vb-as-s$s.log; }; else v=; fi
      fi
    fi
    k=$((k + 1)); echo "$n yuv_sha256=$hb enc=$([ -s $w/enc/$n.mp4 ] && sha256sum $w/enc/$n.mp4 | cut -c1-16) vb=${v:-none}" >> $F/reuse.rows
  done; done
  say "reuse: $k of 9 as-served clips take task 1712's frames (sha256 of the yuv equal on the lane and here); $(grep -c 'vb=/' $F/reuse.rows) with its encode and VBench log"
  return 0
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

# whole <pack name>: the pack is here with the lane's size and sha256 ($F/pack.sha). A pack of the full size with another
# sha256 is removed, so the next call fetches it again from its first byte.
whole() {
  local z=$D/pack/$1 ws wh have
  [ -e $z ] || return 1
  [ -e $F/ok.$1 ] && return 0
  ws=$(awk -v n=$1 '$1 == "SIZE" && $3 == n {print $2}' $F/pack.sha); wh=$(awk -v n=$1 '$1 != "SIZE" && $2 == n {print $1}' $F/pack.sha)
  [ -n "$ws" ] && [ -n "$wh" ] || return 1
  have=$(stat -c %s $z)
  [ "$have" -lt "$ws" ] && return 1
  if [ "$have" = "$ws" ] && [ "$(sha256sum < $z | cut -c1-64)" = "$wh" ]; then : > $F/ok.$1; return 0; fi
  say "fetch: $1 here has $have bytes and not the lane's sha256: removed, fetched again"; rm -f $z
  return 1
}

# The copy appends (rsync --append: the sender goes on at the byte the file here ends at, written in place), so a call
# cut at 120 s or by the lock never loses bytes. With --partial alone (run 6927) a cut call's temp file replaced a
# longer partial: 512 MB fell to 382 MB at 05:09 PST of 12-13 and 2 of 9 packs were whole after 76 min. Each pack is
# checked against the lane's sha256 before it counts.
s_fetch() {
  local k rc=1 t0=$(date +%s) b c s l n
  rm -f $D/pack/.*.yuv.zst.* 2> /dev/null
  if [ ! -s $F/pack.sha ]; then
    $TTP lock --cpu --timeout 600 $BOX -- $SSH $BOX "cd $T/t1741/pack && nice -n 19 sha256sum *.yuv.zst && stat -c 'SIZE %s %n' *.yuv.zst" > $F/pack.sha.tmp 2>> $F/fetch.out; rc=$?
    if [ $rc = 0 ] && [ "$(grep -cE '^[0-9a-f]{64}  .*\.yuv\.zst$' $F/pack.sha.tmp)" = 18 ] && [ "$(grep -cE '^SIZE [0-9]+ .*\.yuv\.zst$' $F/pack.sha.tmp)" = 18 ]; then
      grep -E '^[0-9a-f]{64}  .*\.yuv\.zst$|^SIZE [0-9]+ .*\.yuv\.zst$' $F/pack.sha.tmp > $F/pack.sha; rm -f $F/pack.sha.tmp
    else
      say "fetch: no sha256 and size list of the 18 packs on the lane (rc=$rc)"
      case $rc in 75|255) return 75 ;; esac
      return 1
    fi
  fi
  for k in $(seq 150); do
    : > $F/need.list
    for c in $AS $ARM; do for s in $SEEDS; do n=$c-s$s; l=$(label_of $n); full $D/out/$l/frames/$n.yuv || whole $n.yuv.zst || echo $n.yuv.zst >> $F/need.list; done; done
    [ -s $F/need.list ] || { say "fetch: every pack needed is here with the lane's sha256"; return 0; }
    [ $k = 1 ] && say "fetch: $(wc -l < $F/need.list) pack(s) needed"
    $TTP lock --cpu --timeout 600 $BOX -- nice -n 19 timeout 120 rsync -a --append --timeout=90 \
      --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" --files-from=$F/need.list $BOX:$T/t1741/pack/ $D/pack/ >> $F/fetch.out 2>&1; rc=$?
    b=$(du -sm $D/pack | cut -f1)
    say "fetch call $k rc=$rc: $b MB here after $(( $(date +%s) - t0 )) s, $(wc -l < $F/need.list) pack(s) were on the list"
    [ $(( $(date +%s) - t0 )) -gt 10800 ] && break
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

STEPS=${*:-pack reuse fetch unpack measure score}
for s in $STEPS; do
  case $s in pack|reuse|fetch|unpack|measure|score) ;; *) echo "fin1741: step pack, reuse, fetch, unpack, measure or score"; exit 2 ;; esac
  [ -e $F/$s.done ] && { say "$s: done before"; continue; }
  case $s in pack|reuse|fetch) have_all_frames && { say "$s: all 18 frame files are here already"; continue; } ;; esac
  say "$s: start"
  s_$s; rc=$?
  [ $rc = 0 ] || { say "FIN_END rc=$rc at step $s"; exit $rc; }
  TZ=America/Los_Angeles date '+%F %H:%M:%S PST' > $F/$s.done
  say "$s: done"
done
say "FIN_END rc=0"
