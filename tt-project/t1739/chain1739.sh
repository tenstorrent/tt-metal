#!/bin/bash
# chain1739.sh <rows>: task 1739's as-served clips on seeds 45, 46, 47 (and the seed-44 clip of task 1712 again as each
# model's first timed clip) on the lane of yyz2-c21u08 (/mnt/raid/smarton/fasth3-c21u08), on task 1712's staged tree
# 2714361fe8e8 (build a29b7b89691c) through task 1712's job1712.sh. Measure only.
# <rows>: which of the four rows are rendered: hf (HyperFlow 8 text), fl (Flash text), lxt (LightX2V text),
#   lxe (LightX2V first+last). fl and lxt need HyperFlow's text clips of the same seeds as their reference, so they bring hf.
# - every lane step runs under `ttp lock yyz2-c21u08` (CPU-only steps under `--cpu`); a device job is at most 570 s; the
#   lock is released between jobs; a lock wait asks for at most 900 s at a time.
# - the first timed clip of a model is task 1712's seed-44 clip again: its latent and frames sha256 must be the ones on
#   record (twins.txt). Not equal on the first model: the chain stops and says so. On a later model: that model is left.
# - a job that ends 7 (stopped on time) is sent again with the same line: finished clips and caches stay.
# - per model: frames packed on the lane (zstd, no device), fetched into outB/<hf|fl|lx> with a BOX file; then
#   finish1739.sh (the one encode, lines A and C, the scoring list).
# No reset, no kill by name; a failed open or fewer than 32 chips: one urgent note to Quad, then the chain stops.
# Started by: ttp detach chain1739 --idle-ok "waits on the yyz2-c21u08 lock" -- bash tt-project/t1739/chain1739.sh <rows>
set -u
ROWS=" ${*:-hf fl lxt lxe} "
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; D=/home/smarton/fasth3/data/t1739; C=$D/chain
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08
SERVED=served-2714361fe8e8-a29b7b89691c.env; SERVEDB=servedbuild-2714361fe8e8-a29b7b89691c.env
LOG=$C/chain.log
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
CPU=$P/harness/bin/fasth3-cpu
cd $R || exit 2
mkdir -p $C $D/joblogs $D/outC $D/outB $D/packC $D/measures || exit 2
DEADLINE=$(( $(date +%s) + 6 * 3600 ))
FIRST_MODEL=1

has(){ case "$ROWS" in *" $1 "*) return 0 ;; esac; return 1; }
now(){ TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say(){ echo "$(now) $*" | tee -a $LOG; }
stopped(){ echo "$1" >> $C/FAILED; echo "$(now) $1" > $C/STOPPED; say "chain stops: $1"; ttp note "task 1739 chain on $BOX stopped: $1" >> $C/note.log 2>&1; exit 1; }
quad_first(){ # the one line to Quad at this task's first device job on the box
  [ -e $C/QUAD-FIRST ] && return 0
  ttp note --to Quad "FastH3 task 1739 starts device jobs on yyz2-c21u08 now, in our lane folder $T (task 1712's staged tree 2714361fe8e8, as-served clips on three more seeds): up to five jobs, one at a time under the box's lock, each at most 570 s, the lock released between jobs. We reset nothing; a failed open, a hang or an unreadable chip is reported to you. [Authored by AI]" >> $C/note.log 2>&1
  now > $C/QUAD-FIRST
}
job(){ # job <tag> <what ran> <remote command>: one device job on the lane under its lock; returns the remote exit code
  local tag=$1 what=$2; shift 2; local rc n=0 t0 t1 s
  while :; do   # a live stream on the box: stay off
    ttp occupancy $BOX --step test >> $LOG 2>&1; rc=$?
    [ $rc -ne 75 ] && break
    n=$((n+1)); [ $n -ge 30 ] && { say "$tag: box held by a stream for 30 min, step skipped"; return 75; }
    sleep 60
  done
  quad_first
  n=0
  while :; do
    say "$tag start"; t0=$(date +%s)
    ttp lock --timeout 900 $BOX -- $SSH $BOX "$*" >> $D/joblogs/$tag.log 2>&1; rc=$?; t1=$(date +%s)
    if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then
      n=$((n+1)); { [ $n -ge 40 ] || [ $t1 -ge $DEADLINE ]; } && break
      say "$tag: rc $rc (lock busy, lane closed or ssh), try $n"; [ $rc -eq 255 ] && sleep 90; sleep 30; continue
    fi
    break
  done
  s=$(grep -aoE 'end [^ ]+ after [0-9]+ s' $D/joblogs/$tag.log 2>/dev/null | tail -n 1 | grep -oE '[0-9]+ s$' | grep -oE '[0-9]+')
  [ -n "$s" ] || { if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then s=0; else s=$((t1 - t0)); fi; }
  [ "$s" -gt 0 ] && $P/harness/bin/fasth3-box-hours add $BOX 1739 $s "$what ($tag, rc $rc)" >> $C/note.log 2>&1
  say "$tag rc=$rc ($s s on the device)"; return $rc
}
cpujob(){ # cpujob <tag> <remote command>: a CPU-only lane step under the shared lock
  local tag=$1; shift; local rc n=0
  while :; do
    ttp lock --cpu --timeout 900 $BOX -- $SSH $BOX "$*" >> $D/joblogs/$tag.log 2>&1; rc=$?
    if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then n=$((n+1)); [ $n -ge 24 ] && break; say "$tag: rc $rc (lock busy or ssh), try $n"; sleep 30; continue; fi
    break
  done
  say "$tag rc=$rc"; return $rc
}
fetch(){ # fetch <label> [mp4]: the small records of a label into outC; with mp4 also the clips as exported
  local label=$1 n=0; local inc=(--include='*/' --include='results.jsonl' --include='*.json' --include='run.log' --include='ROWS-FAILED' --include='done')
  [ "${2:-}" = mp4 ] && inc+=(--include='*.mp4')
  while [ $n -lt 3 ]; do
    nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH" "${inc[@]}" --exclude='*' \
      $BOX:$T/t1712/out/$label/ $D/outC/$label/ >> $LOG 2>&1 && return 0
    n=$((n+1)); sleep 20
  done
  say "fetch $label failed"; return 1
}
calm(){ # before a timed job: the lane host's 1-minute load under 16 (20 min at most, then the job runs and its rows carry the load)
  local n=0 l
  while [ $n -lt 20 ]; do
    l=$($SSH $BOX "cut -d' ' -f1 /proc/loadavg" 2>/dev/null); l=${l%%.*}
    case $l in ''|*[!0-9]*) return 0 ;; esac
    [ $l -lt 16 ] && return 0
    [ $n -eq 0 ] && say "host load $l on $BOX: waiting for under 16"
    n=$((n+1)); sleep 60
  done
  say "host load still $l after 20 min: the job runs, its rows carry the load"
}
tclips(){ # the timed clips a label has rows for
  python3 -I $P/t1739/tclips.py "$D/outC/$1/results.jsonl"
}
timed(){ tclips $1 | wc -w; }
twins(){ # twins <label>: 0 every seed-44 twin of the label that has a row equals task 1712's record; 1 one is not equal
  local rc
  python3 -I $P/t1739/twin.py "$D/outC/$1/results.jsonl" $1 $P/t1739/twins.txt > $C/TWIN-$1.tmp; rc=$?
  mv $C/TWIN-$1.tmp $C/TWIN-$1; while read -r l; do say "twin: $l"; done < $C/TWIN-$1
  return $rc
}
devfail(){ # devfail <tag>: 0 when the job's log reads like a device that did not open or answer
  grep -aqiE 'fewer than 32|failed to open|could not open|open_mesh|unreadable|ARC (core|timeout)|Timed out waiting|device hang|Device .* not found' $D/joblogs/$1.log 2>/dev/null
}
run_model(){ # run_model <short> <model> <env file> <label> <plan> <most jobs> <model name>
  local sh=$1 first=$2 envf=$3 label=$4 pl=$5 max=$6 name=$7 i=0 rc gate=0 fail=0 tag was_first=$FIRST_MODEL
  FIRST_MODEL=0
  [ -e $D/outC/$label/done ] && { say "$label: done before"; twins $label; return 0; }
  while [ $i -lt $max ]; do
    [ "$(date +%s)" -lt $DEADLINE ] || { say "$label: the chain's time is over"; return 7; }
    calm; i=$((i+1)); tag=c1739$sh$i-$(date +%H%M%S)
    job $tag "$name: $label" "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; $T/t1712/job1712.sh flash $tag 570 $label $pl $envf $first"; rc=$?
    echo "$tag $label $rc" >> $C/RCS
    fetch $label
    if [ $rc -eq 4 ] || { [ $rc -ne 0 ] && [ $rc -ne 7 ] && [ $rc -ne 76 ] && [ $rc -ne 75 ] && [ $rc -ne 255 ] && devfail $tag; }; then
      ttp note --to Quad --urgent "FastH3 task 1739 on yyz2-c21u08: job $tag ended $rc and its log reads like a device that did not open or answer ($(grep -aiE 'fewer than 32|open|unreadable|ARC|Timed out|hang' $D/joblogs/$tag.log | head -n 1 | cut -c1-200)). We stopped our chain there and reset nothing; the log is on the project host at $D/joblogs/$tag.log. [Authored by AI]" >> $C/note.log 2>&1
      stopped "$label job $tag ended $rc with a device that did not open or answer (Quad told, nothing reset)"
    fi
    if ! twins $label; then
      [ $was_first -eq 1 ] && stopped "$label: the seed-44 clip is not equal by bytes with task 1712's record ($(grep -a 'NOT EQUAL' $C/TWIN-$label | head -n 1 | cut -c1-300)); no clip of the new seeds is read"
      echo $label >> $C/TWIN-NOT-EQUAL; say "$label: its seed-44 clip is not equal with task 1712's record: model left, its clips are not read"; return 9
    fi
    case $rc in
      0) say "$label: done after $i jobs"; return 0 ;;
      7) continue ;;
      76) gate=$((gate+1)); [ $gate -gt 3 ] && { say "$label: a live soak did not hand the box over"; return 76; }
          job g$tag "soak gate step" "$T/t1712/job1712.sh soak g$tag"; i=$((i-1)); continue ;;
      6) fail=$((fail+1)); [ $fail -ge 2 ] && { say "$label: failed twice"; return 6; }; continue ;;
      *) say "$label: rc $rc, model left"; return $rc ;;
    esac
  done
  say "$label: $max jobs and not done"; return 7
}
collect(){ # collect <short>: the label's lossless frames packed on the lane, fetched and unpacked into outB/<short> for finish1739.sh
  local sh=$1 label=t1739$1-served O=$D/outB/$1 c z miss=0 n=0 k
  [ -e $O/done ] && return 0
  grep -qx $label $C/TWIN-NOT-EQUAL 2>/dev/null && { say "collect $sh: left (twin not equal)"; return 1; }
  [ "$(timed $label)" -ge 1 ] || { say "$label: no timed clip, nothing to collect"; return 1; }
  mkdir -p $O/frames $D/packC/$label
  cpujob p1739$sh "cd $T/t1712/out/$label && mkdir -p ../../pack/$label && for f in frames/*.yuv; do [ -s \$f ] || continue; n=\$(basename \$f .yuv); [ -s ../../pack/$label/\$n.yuv.zst ] || { nice -n 19 ionice -c3 zstd -3 -T4 -q -f \$f -o ../../pack/$label/\$n.tmp && mv ../../pack/$label/\$n.tmp ../../pack/$label/\$n.yuv.zst; }; done; ls ../../pack/$label | grep -c 'zst\$'"
  fetch $label mp4
  while [ $n -lt 4 ]; do
    nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH" --include='*.yuv.zst' --exclude='*' \
      $BOX:$T/t1712/pack/$label/ $D/packC/$label/ >> $LOG 2>&1 && break
    n=$((n+1)); sleep 20
  done
  nice -n 19 rsync -a --exclude=done --exclude=frames $D/outC/$label/ $O/ >> $LOG 2>&1
  echo $BOX > $O/BOX
  for c in $(tclips $label); do
    [ -s $O/frames/$c.yuv ] && continue
    z=$D/packC/$label/$c.yuv.zst; k=0
    while [ $k -lt 2 ]; do
      [ -s $z ] && $CPU zstd -d -q -f $z -o $O/frames/$c.yuv.tmp >> $LOG 2>&1 && mv $O/frames/$c.yuv.tmp $O/frames/$c.yuv && break
      k=$((k+1)); say "collect $sh: unpack of $c failed (try $k), its pack is fetched again by checksum"
      nice -n 19 rsync -a --checksum -e "$RSH" $BOX:$T/t1712/pack/$label/$c.yuv.zst $D/packC/$label/ >> $LOG 2>&1
    done
    [ -s $O/frames/$c.yuv ] || { miss=$((miss+1)); say "collect $sh: no frames for $c"; }
  done
  [ $miss -eq 0 ] || { echo "collect $sh: $miss clips without frames" >> $C/FAILED; return 1; }
  touch $O/done; say "collect $sh: $(timed $label) timed clips with frames in $O"
}

say "chain1739 starts (pid $$), rows:$ROWS"
[ -e $C/DONE ] && { say "done before"; exit 0; }
rm -f $C/STOPPED
has hf || has fl || has lxt || has lxe || stopped "no row named (hf, fl, lxt, lxe)"

# lane check, read only, under the shared CPU lock
cpujob lanecheck "[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ -x $T/t1712/job1712.sh ] && [ -d $T/t1712/tree-2714361fe8e8 ] && [ -s $T/t1712/tasks/$SERVED ] && [ -s $T/t1712/tasks/$SERVEDB ] && echo LANE-OK; ls $T; df -h $T | tail -n 1; cut -d' ' -f1 /proc/loadavg"
grep -aq LANE-OK $D/joblogs/lanecheck.log || stopped "lane check failed: READY, no HOLD, job1712.sh, tree-2714361fe8e8 and the env files are not all there (see $D/joblogs/lanecheck.log)"
say "lane check passed"

S="s45 s46 s47"
plan(){ # plan <token stem>: warm-up clip, the seed-44 twin, then seeds 45, 46, 47
  local p="w$1-s44,$1-s44" s; for s in $S; do p="$p,$1-$s"; done; echo $p
}
if has hf || has fl || has lxt; then
  run_model hf hyperflow $SERVED t1739hf-served "$(plan hmos-n243-f8-t)" 3 "HyperFlow 8 text, seed 44 again and seeds 45 46 47"; echo "hf $?" >> $C/MODELS
fi
if has fl; then
  run_model fl flash $SERVED t1739fl-served "$(plan mos-n243-f6-t)" 3 "Flash text, seed 44 again and seeds 45 46 47"; echo "fl $?" >> $C/MODELS
fi
if has lxt || has lxe; then
  pl=""
  has lxt && pl="$(plan lmos-n243-f4-t)"
  has lxe && pl="${pl:+$pl,}$(plan lex4s-n243-f4-e)"
  run_model lx lightx2v $SERVEDB t1739lx-served "$pl" 4 "LightX2V text and first+last, seed 44 again and seeds 45 46 47"; echo "lx $?" >> $C/MODELS
fi
for m in hf fl lx; do
  [ -d $D/outC/t1739$m-served ] && collect $m
done
say "clips collected: finish1739.sh"
bash $P/t1739/finish1739.sh "$C" >> $C/finish.log 2>&1; say "finish1739.sh rc=$?"
now > $C/DONE
say "chain1739 done"
