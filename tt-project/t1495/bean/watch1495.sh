#!/usr/bin/env bash
# Task 1495, blx04: the watcher of one arm's CPU render on a Beanfield box. Run by go1495.sh:
#   watch1495.sh ARM BOX JOB
# Read-only on the box, but for two sha256 lists it writes beside the outputs. One ssh every 5 min
# (boxstat1495.sh); a box that does not answer is waited for (the render goes on by itself).
# Files in /home/smarton/fasth3/data/t1495/<ARM>/:
#   progress   one line, written again at each look: box, forwards done p1 n/8 p2 n/3, seconds of the last forward
#   FWD1       line 1: the seconds of forward 1 of pass 1, from the job log (a RATE note goes with it)
#   P1-FRAMES  after frames-p1/0000.png..0024.png and frames-p1.json are in <ARM>/frames-p1/ and <ARM>/
#   CLIP       after the out folder (243 frames/*.png, frames.json, every *-fwd-*.json and .npy, the latents, the
#              logs) is in <ARM>/out/, equal by sha256 to the box's list, and the frame count is checked
#   FAILED     one line: why, with the first error line of the job log
# Exit 0 CLIP | 1 the render failed, or the clip's fetch or check failed (the files stay on the box; a relaunch of
# go1495.sh fetches again) | 2 the render left on its stop file (job rc 75, or 76 when stopped at once).
# At exit 1 and 2 the saved forwards (p1-fwd-*, p2-fwd-*, checked by sha256) are fetched to <ARM>/state when the
# box answers; fetched.<job> in go.state says so, and only then may a resume go to another box.
set -uo pipefail
ARM=${1:?arm}; b=${2:?box}; JOB=${3:?job}
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t1495/$ARM; T=${T1495:-/mnt/raid/smarton/fasth3-t1495}; O=$T/out-$ARM; ST=$D/go.state
NF=${NF:-243}; EVERY=${EVERY:-300}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
pst() { TZ=America/Los_Angeles date +'%m-%d %H:%M PST'; }
say() { echo "[watch1495 $ARM $(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*" | tee -a "$D/watch.log"; }
rsh() { timeout "${RT:-90}" $SSH "$b" "$1" < /dev/null; }
# a whole token of the sig: line
field() { echo "$1" | grep -m1 '^sig:' | tr ' ' '\n' | grep -m1 "^$2=" | cut -d= -f2; }
has() { grep -q "^$1=" "$ST" 2> /dev/null; }
put() { echo "$1=$2" >> "$ST"; }
note() { "$TTP" note "$1" > /dev/null 2>&1; say "note: $1"; }
quad() { "$TTP" note --to Quad "$1 [Authored by AI]" > "$D/quad-end-$JOB.txt" 2>&1; put "quadend.$JOB" "rc $? $(pst)"; say "note to Quad: $1"; }
failed() { say "FAILED: $1"; echo "$(pst): $(echo "$1" | tr '\n' ' ' | cut -c1-700)" > "$D/FAILED"; note "task 1495 arm $ARM FAILED: $(echo "$1" | cut -c1-700)"; exit 1; }
fetch() {  # rsync arguments; FT tries (default 4) 60 s apart; 1 when all failed
  local i n=${FT:-4}
  for i in $(seq 1 "$n"); do
    timeout 3000 rsync -a -z --partial -e "$SSH" "$@" < /dev/null && return 0
    say "fetch try $i of $n failed: $*"; [ "$i" = "$n" ] || sleep 60
  done
  return 1
}
save_state() {  # the saved forwards and the logs to blx04; puts fetched.<job> when they are here and equal by sha256
  local n=$((p1 + p2))
  mkdir -p "$D/state" "$D/logs/$JOB"
  FT=2 fetch "$b:$T/detach/" "$D/logs/$JOB/" && FT=2 fetch --include run.log --include watchdog.log --exclude '*' "$b:$O/" "$D/logs/$JOB/"
  if [ "$n" = 0 ]; then put "fetched.$JOB" "nothing to fetch: no forward was saved ($(pst))"; return 0; fi
  RT=1800 rsh "cd $O && nice -n 19 sha256sum p[12]-fwd-*.npy p[12]-fwd-*.json > fwd.sha256" \
    && fetch --include 'p[12]-fwd-*.npy' --include 'p[12]-fwd-*.json' --include fwd.sha256 --include spent --exclude '*' "$b:$O/" "$D/state/" \
    && (cd "$D/state" && sha256sum -c --quiet fwd.sha256) > "$D/state-check.txt" 2>&1 \
    && { put "fetched.$JOB" "$n forwards (p1 $p1, p2 $p2) in $D/state, sha256 equal to the box's ($(pst))"; return 0; }
  say "the saved forwards of $JOB could not be fetched or checked: they stay on $b in $O"; return 1
}
leave() {  # the job ended on its stop file
  local why sv
  has "ended.$JOB" || put "ended.$JOB" "rc $job $(pst)"
  why=$(echo "$st" | sed -n 's/^stopwhy: //p' | head -n 1 | cut -c1-150)
  sv="fetched to $D/state"; save_state || sv="NOT fetched (they stay on the box)"
  quad "FastH3 task 1495 (arm $ARM) has left $b at $(pst): its CPU render stopped (${why:-stop file}) and nothing of task 1495 runs there now. Its folder $T stays, idle, so the render can go on from its saved forwards when your row gives the box again; tell FastH3 if you want the folder gone sooner."
  put left "$(pst) $b $JOB rc $job"
  note "task 1495 arm $ARM: the render left $b (job $JOB rc $job; ${why:-stop file}) with p1 $p1/8 and p2 $p2/3 forwards saved, $sv. The chain exits 2; a launch of go1495.sh $ARM with RESUME=1 goes on from them."
  exit 2
}
died() {  # $1 what was seen
  local err
  has "ended.$JOB" || put "ended.$JOB" "rc $job $(pst)"
  err=$(echo "$st" | sed -n 's/^err: //p' | head -n 1 | cut -c1-300)
  [ -n "$err" ] || err="$(echo "$st" | sed -n 's/^log: //p' | cut -c1-200) | $(echo "$st" | sed -n 's/^run: //p' | cut -c1-200)"
  [ "$job" != 77 ] || err="over the time limit of 32 h of driver time; $err"
  save_state
  quad "FastH3 task 1495 (arm $ARM): the CPU render on $b ended at $(pst) (it failed) and nothing of task 1495 runs there now. Its folder $T stays, idle, until its files are read; then we remove it and tell you."
  failed "the render on $b ended ($1) with p1 $p1/8 and p2 $p2/3 forwards saved; first error line: $err (logs: $D/logs/$JOB)"
}

[ ! -e "$D/FAILED" ] || mv "$D/FAILED" "$D/FAILED.$(date +%s)"
say "watcher start: $b, job $JOB"
dead=0; silent=; w=${FIRST:-60}
while :; do
  sleep "$w"; w=$EVERY
  st=$(rsh "T1495=$T bash $T/bin/boxstat1495.sh $ARM $JOB" 2> /dev/null); rc=$?
  if [ $rc != 0 ] || ! echo "$st" | grep -q '^sig:'; then
    [ -n "$silent" ] || { silent=$(pst); say "$b does not answer (ssh rc $rc); the render goes on by itself"; }
    old=$(head -n 1 "$D/progress" 2> /dev/null | sed 's/; no answer since .*//; s/; read [^;]*$//')
    echo "${old:-$b arm $ARM: no look yet; job $JOB}; no answer since $silent; read $(pst)" > "$D/progress.tmp" && mv "$D/progress.tmp" "$D/progress"
    continue
  fi
  silent=; echo "$st" > "$D/watch.last"
  p1=$(field "$st" p1); p2=$(field "$st" p2); last=$(field "$st" last); job=$(field "$st" job); alive=$(field "$st" alive)
  p1=${p1:-0}; p2=${p2:-0}; job=${job:--}
  case "$job:$alive:$(field "$st" stop)" in
    -:1:0) state="running" ;;
    -:1:*) state="running, stop asked ($(echo "$st" | sed -n 's/^stopwhy: //p' | head -n 1 | cut -c1-80))" ;;
    -:*) state="no job process seen" ;;
    *) state="job ended rc $job" ;;
  esac
  echo "$b arm $ARM: forwards done p1 $p1/8 p2 $p2/3, last forward ${last:--} s; $state; $(echo "$st" | sed -n 's/^log: //p' | head -n 1 | cut -c1-110 | tr ';' ','); job $JOB; read $(pst)" > "$D/progress.tmp" && mv "$D/progress.tmp" "$D/progress"
  # one result report a kept forward (keeps the task's obligation on time; each key is reported once)
  mkdir -p "$D/reported"
  for k in $(seq -f 'p1-%g' 1 "$p1" 2> /dev/null) $(seq -f 'p2-%g' 1 "$p2" 2> /dev/null); do
    [ -e "$D/reported/$k" ] && continue
    "$TTP" progress report result --key "t1495-$ARM-$k" "arm $ARM on $b: forward $k kept (p1 $p1/8, p2 $p2/3; last forward ${last:--} s)" > /dev/null 2>&1
    : > "$D/reported/$k"
  done
  if [ ! -e "$D/FWD1" ]; then
    s=$(echo "$st" | sed -n 's/^fwd: p1 1\/8: \([0-9.]*\) s.*/\1/p' | head -n 1)
    if [ -n "$s" ]; then
      printf '%s\nseconds of forward 1 of pass 1 on %s (job %s), from the job log; read %s\n' "$s" "$b" "$JOB" "$(pst)" > "$D/FWD1"
      h=$(awk -v s="$s" 'BEGIN { printf "%.1f", (7 * s + 3 * 3.85 * s + 7200) / 3600 }')
      note "RATE: task 1495 arm $ARM on $b ($(sed -n "s/^facts.$b=//p" "$ST" | tail -n 1 | grep -o 'cpu=[^ ;]*' | tr '_' ' '), $(c=$(sed -n "s/^cores.$JOB=//p" "$ST" | tail -n 1); echo "${c:-28 threads on cores 4-31}"), the authors' ComfyUI code): forward 1 of pass 1 took $s s. Estimates, not promises: about $h h are left (7 more forwards of pass 1 at that rate, 3 forwards of pass 2 at an estimated 3.85 times that, never run so far, and about 2 h of decodes and the upscale)."
    fi
  fi
  if [ ! -e "$D/P1-FRAMES" ] && [ "$(field "$st" p1dec)" = 1 ]; then
    FT=1 fetch --include 'frames-p1/' --include 'frames-p1/00[01][0-9].png' --include 'frames-p1/002[0-4].png' --include frames-p1.json --exclude '*' "$b:$O/" "$D/"
    n=$(ls "$D/frames-p1" 2> /dev/null | grep -c '^00[0-2][0-9]\.png$')
    if [ "$n" = 25 ]; then
      echo "$(pst): frames 0000..0024 of pass 1 (896x512, decoded as they are) from $b, job $JOB, are in $D/frames-p1" > "$D/P1-FRAMES"
      note "task 1495 arm $ARM: the first 25 frames of pass 1 (the small decode, before the upscale and pass 2) are on blx04: $D/frames-p1/0000.png to 0024.png"
    fi
  fi
  if [ "$job" = 0 ] && [ "$alive" = 0 ]; then break; fi
  if [ "$job" = 75 ] || [ "$job" = 76 ]; then leave; fi
  if [ "$job" != - ] && [ "$alive" = 0 ]; then died "job rc $job"; fi
  if [ "$job" = - ] && [ "$alive" = 0 ]; then
    dead=$((dead + 1)); [ $dead -lt 2 ] || died "no job process and no exit code at two looks"
  else
    dead=0
  fi
done

# ---- the finished clip: a sha256 list made on the box, the frames first, then the rest, then the checks here
has "ended.$JOB" || put "ended.$JOB" "rc 0 $(pst)"
say "job $JOB ended with rc 0: fetching the clip from $b"
n=0
until RT=3000 rsh "cd $O && find . -type f ! -name '*-blk.*' ! -name pid ! -name py.pid ! -name watchdog.log ! -name 'out.sha256*' -print0 | sort -z | xargs -0 nice -n 19 sha256sum > out.sha256.tmp && mv out.sha256.tmp out.sha256 && wc -l < out.sha256" > "$D/out-list.txt" 2>&1; do
  n=$((n + 1)); [ $n -lt 24 ] || failed "the sha256 list of the clip could not be made on $b in 2 h ($(tail -n 1 "$D/out-list.txt" | cut -c1-200)); the files stay on the box in $O; a relaunch of go1495.sh $ARM fetches again"
  sleep 300
done
mkdir -p "$D/out/logs/setup"
fetch --include 'frames/' --include 'frames/*.png' --include '*.json' --include '*.log' --include out.sha256 --exclude '*' "$b:$O/" "$D/out/" \
  && fetch --exclude '*-blk.*' --exclude pid --exclude py.pid --exclude 'out.sha256.tmp' "$b:$O/" "$D/out/" \
  && fetch "$b:$T/detach/" "$D/out/logs/" \
  || failed "a fetch of the clip from $b failed 4 times; the files stay on the box in $O; a relaunch of go1495.sh $ARM fetches again"
FT=1 fetch --include 'log.*' --include 'rc.*' --exclude '*' "$b:$T/setup/" "$D/out/logs/setup/" || say "the set-up logs were not fetched"
(cd "$D/out" && sha256sum -c --quiet out.sha256) > "$D/out-check.txt" 2>&1 \
  || failed "the fetched files in $D/out differ from the box's sha256 list: $(head -n 2 "$D/out-check.txt" | tr '\n' ' ' | cut -c1-300)"
nf=$(ls "$D/out/frames" 2> /dev/null | grep -c '^[0-9][0-9]*\.png$')
nj=$(grep -o '"frames": *[0-9]*' "$D/out/frames.json" 2> /dev/null | head -n 1 | sed 's/.*: *//')
fj=$(ls "$D/out" | grep -c -- '-fwd-[0-9]*\.json$'); fn=$(ls "$D/out" | grep -c -- '-fwd-[0-9]*\.npy$')
[ "$nf" = "$NF" ] && [ "$nj" = "$NF" ] || failed "frame count: $nf png files in $D/out/frames and frames.json says '${nj:-nothing}', $NF expected"
[ "$fj" -ge 11 ] && [ "$fj" = "$fn" ] || failed "forward files in $D/out: $fj json and $fn npy, 11 of each expected"
echo "$(pst): $nf frames, frames.json, $fj forward json and npy files, the latents and the logs of job $JOB from $b are in $D/out, equal by sha256 to the box's list of $(wc -l < "$D/out/out.sha256") files" > "$D/CLIP"
if [ ! -e "$D/P1-FRAMES" ] && [ -e "$D/out/frames-p1/0024.png" ]; then  # the pass-1 frames were not fetched on the way
  mkdir -p "$D/frames-p1" && cp "$D"/out/frames-p1/00[01][0-9].png "$D"/out/frames-p1/002[0-4].png "$D/frames-p1/" \
    && echo "$(pst): frames 0000..0024 of pass 1 from $b, job $JOB, are in $D/frames-p1 (copied from $D/out/frames-p1)" > "$D/P1-FRAMES"
fi
quad "FastH3 task 1495 (arm $ARM): the CPU render on $b ended at $(pst) and nothing of task 1495 runs there now. Its folder $T stays, idle, until its files are checked on blx04; then we remove it and tell you. No answer needed."
note "task 1495 arm $ARM: CLIP: $(cat "$D/CLIP"). The folder on $b stays until tt-project/t1495/bean/clean1495.sh $ARM is run by hand."
exit 0
