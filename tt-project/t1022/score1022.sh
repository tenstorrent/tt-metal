#!/bin/bash
# t1022 scoring (CPU only). Started detached while the device chain still runs: it waits for the chain's rc file, so
# no scoring loads the host while the device job times its decodes (#866). Then, per pair D (dense) and S (the arm):
#   VBench through one fasth3-score --list: the quick rows (subject, background, imaging) of the first 5 pairs, of
#     the rest, then motion_smoothness of all (more than 4 clips go to the exabox nodes' CPUs by the tool itself);
#   sharpness and audio level per clip (measure1022.py) and the background rows (t990/bgstab.py), one process at a
#     time through fasth3-cpu;
#   before any of it: what every clip of the two arms ran, from the job log and the clips' records (report1022.py
#     --proof, user msg 1656). Arm D not dense at full resolution on every clip: exit 5, nothing scored or reported
#     (D is rendered again first); the arm off the path its switches name: exit 6;
#   after the first 5 pairs: their rows by `ttp progress report`, labelled not a verdict yet;
#   at the end: the tables, the timing split and the sheet with the worst, median and best pair by imaging delta.
# Nothing is judged here: the worker reads the tables and looks at the three pairs.
#   ttp detach score1022 --idle-ok "waits on the device chain and on scoring places" -- \
#     bash <this folder>/score1022.sh <the chain's rc file> <out folder> [<arm> [<base out folder> [<sheet folder>]]]
set -o pipefail
RC=${1:?the chain rc file}; O=${2:?the out folder}; ARM=${3:-def}; BO=${4:-$O}
S=${5:-/home/smarton/fasth3/private/lowres-first2-v1t-10s/sol}
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
FAST=subject_consistency,background_consistency,imaging_quality
VIZ=$S/bgstab
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }

until [ -e "$RC" ]; do sleep 30; done
say "the device chain ended rc=$(cat "$RC")"
seeds=$(for f in "$O"/${ARM}_s*.mp4; do s=${f##*_s}; s=${s%.mp4}; [ -r "$BO/dense_s$s.mp4" ] && echo "$s"; done | sort -n)
[ -n "$seeds" ] || { say "no pair of clips in $O: nothing scored"; exit 3; }
first=$(echo "$seeds" | head -5); rest=$(echo "$seeds" | tail -n +6)
say "pairs: $(echo $seeds)"
mkdir -p "$O/vb" "$BO/vb" "$VIZ"

list() {  # list <part> <dims> <seed>...: the score rows of these seeds' clips that have no VB line in that part yet
  local part=$1 dims=$2 s fa f a; shift 2
  for s in "$@"; do
    for fa in "$BO:dense" "$O:$ARM"; do
      f=${fa%%:*}; a=${fa##*:}
      grep -qs '^VB ' "$f/vb/${a}_s$s.$part.log" || echo "$f/${a}_s$s.mp4 t1022_${a}_s$s $dims $f/vb/${a}_s$s.$part.log"
    done
  done
}
lists() {  # T1022_MS=0: no motion rows (the cause arms: the rule does not use them)
  { list fast $FAST $first; list fast $FAST $rest; [ "${T1022_MS:-1}" = 0 ] || list ms motion_smoothness $seeds; } > "$O/vb.$ARM.list"; }
have5() { [ -z "$(list fast $FAST $first)" ]; }
measure() { "$P/harness/bin/fasth3-cpu" $PY -I "$D/measure1022.py" $(printf '%s\n' "$BO" "$O" | sort -u) 2>&1 | grep -v '^$' || true; }
bgrows() {  # bgrows <seed>...: the background rows of these pairs, D's mask and the arm's own
  local s; : > "$O/bg.$ARM.pairs"
  for s in "$@"; do
    grep -qs "\"label\": \"s$s\"" "$O/bg.$ARM.jsonl" || echo "s$s $BO/dense_s$s.mp4 $O/${ARM}_s$s.mp4" >> "$O/bg.$ARM.pairs"
  done
  [ -s "$O/bg.$ARM.pairs" ] || return 0
  "$P/harness/bin/fasth3-cpu" $PY "$P/t990/bgstab.py" --pairs "$O/bg.$ARM.pairs" --cell "t1022-$ARM" \
    --out "$O/bg.$ARM.jsonl" --viz "$VIZ" >> "$O/bg.$ARM.log" 2>&1 || say "bgstab rc=$?"
  while read -r b _; do   # a pair that gave no row is not tried again
    grep -qs "\"label\": \"$b\"" "$O/bg.$ARM.jsonl" \
      || echo "{\"label\": \"$b\", \"valid\": false, \"error\": \"no row, see bg.$ARM.log\"}" >> "$O/bg.$ARM.jsonl"
  done < "$O/bg.$ARM.pairs"
  say "background rows: $(wc -l < "$O/bg.$ARM.jsonl")"
}
report() { $PY -I "$D/report1022.py" "$O" --arms dense,$ARM --base-out "$BO" "$@"; }

report --proof > "$O/proof.$ARM.txt" 2>&1; prc=$?
say "path proof rc=$prc: $(cut -c1-260 "$O/proof.$ARM.txt" | tr '\n' ' ')"
case $prc in
  0) ;;
  5) say "arm D was not dense at full resolution on every clip: nothing scored or reported, D is rendered again first"; exit 5 ;;
  6) say "arm $ARM did not run the path its switches name: nothing scored or reported"; exit 6 ;;
  *) say "the path proof did not run: nothing scored or reported"; exit 4 ;;
esac
lists
say "VBench: $(wc -l < "$O/vb.$ARM.list") score rows"
sp=
[ -s "$O/vb.$ARM.list" ] && { "$P/harness/bin/fasth3-score" --list "$O/vb.$ARM.list" >> "$O/vb.$ARM.out" 2>&1 & sp=$!; }
measure
bgrows $first
if [ ! -e "$O/first5.$ARM.sent" ]; then
  while [ -n "$sp" ] && [ -e /proc/$sp ] && ! have5; do sleep 20; done
  if have5; then
    report --note 5 > "$O/first5.$ARM.txt"
    "$P/harness/bin/ttp" progress report result --key t1022-first5-$ARM "$(cat "$O/first5.$ARM.txt")" > /dev/null 2>&1 \
      && date > "$O/first5.$ARM.sent" || say "the first-pairs report was not taken (text in $O/first5.$ARM.txt)"
    say "first 5 pairs reported"
  fi
fi
bgrows $rest
[ -n "$sp" ] && { wait $sp; say "fasth3-score rc=$?"; }
for round in 1 2 3; do   # rows a round left unscored (a lost exabox job, a busy place) are tried again
  lists; [ -s "$O/vb.$ARM.list" ] || break
  say "VBench round $((round + 1)): $(wc -l < "$O/vb.$ARM.list") rows left"; sleep 60
  "$P/harness/bin/fasth3-score" --list "$O/vb.$ARM.list" >> "$O/vb.$ARM.out" 2>&1 || say "fasth3-score rc=$?"
done
lists; left=$(wc -l < "$O/vb.$ARM.list")
measure
if [ "$BO" = "$O" ]; then
  $PY "$D/fasth3_ab.py" table "$O/results.jsonl" > "$O/timing.txt" 2>&1
  { $PY "$D/fasth3_ab.py" table "$O/results.jsonl" --reconcile dense $ARM forwards,set-up \
      | "$P/harness/bin/fasth3-reconcile"; echo "reconcile rc=$?"; } > "$O/reconcile.txt" 2>&1
fi
report > "$O/rows.$ARM.txt" 2>&1 || say "report rc=$?"
"$P/harness/bin/fasth3-cpu" $PY -I "$D/report1022.py" "$O" --arms dense,$ARM --base-out "$BO" --sheet "$S" \
  > "$O/sheet.$ARM.log" 2>&1; sh=$?
say "scoring done: $(grep -c '^[0-9]' "$O/rows.$ARM.txt") rows, $left score rows left, sheet rc=$sh"
[ "$left" = 0 ] && [ $sh = 0 ]
