#!/bin/bash
# t1039 table chain: RULES.txt applied as the clips of chain1039 arrive, mechanical steps only (judge1039.py), so the
# 8-forward table goes out the minute it exists. CPU only, no device.
#   table1039.sh [chain name, default chain1039]    launched with:
#   ttp detach table1039 --idle-ok "waits on the blx04 broker and exabox Slurm jobs" -- bash table1039.sh
# Per cell (v1t 8 forwards first, then v1t 6, mystic 8, mystic 6): wait for its pairs in floor.jsonl; stills, the logo
# crop with the fixed box, the rule -> `ttp note "result: ..."`; then VBench through fasth3-score --list (in the
# background; more than 4 clips go to exabox by themselves), the audio numbers and the background tool in short
# fasth3-cpu calls (the chain's own post step waits behind a call), the rule again and index.html.
# Not done here (the AI's part at the next wake): the check of the logo box on the stills (logo/boxes.json), the look
# at the pair sheets (RULES.txt C1), the Sol cells' verdicts, LCM.txt.
# Files: table1039.results (one line a step, PST), table1039.done (exit code) beside this script.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; N=${1:-chain1039}
DEST=/home/smarton/fasth3/private/lcm-sampler; POST=/home/smarton/fasth3/data/t1039/post
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
J="$P/harness/bin/fasth3-cpu $PY $D/judge1039.py"
M=$D/table1039.done; rm -f "$M"; LOG=$D/table1039.log
trap 'echo $? > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/table1039.results; }
pairs() {  # complete Euler-LCM pairs of <model> <forwards> in floor.jsonl
  $PY - "$1" "$2" <<'PYEOF' 2>/dev/null || echo 0
import json, sys
from pathlib import Path
f = Path("/home/smarton/fasth3/private/lcm-sampler/floor.jsonl")
c = {json.loads(x)["clip"] for x in f.read_text().splitlines() if x.strip()} if f.exists() else set()
pre = f"{sys.argv[1]}-euler-{sys.argv[2]}f_"
print(sum(k.replace("-euler-", "-lcm-", 1) in c for k in c if k.startswith(pre)))
PYEOF
}
label_done() { grep -qs "^$1 " $D/$N.labels || [ -e $D/$N.done ]; }
loop() {  # a stage in short calls until it no longer prints MORE
  local n=0 out
  while [ $n -lt 40 ]; do
    n=$((n + 1)); out=$(T1039_MAX=$1 $J "${@:2}" 2>> $LOG | tee -a $LOG | tail -1)
    [ "$out" = MORE ] || return 0
    sleep 5  # lets the chain's own CPU step in between two calls
  done
}
SCORES=
cell() {  # <model> <forwards> <pairs needed> <label whose end closes the wait>
  local m=$1 fw=$2 need=$3 label=$4 n=0 have table
  while :; do
    have=$(pairs $m $fw)
    [ "$have" -ge "$need" ] && break
    if label_done $label; then
      have=$(pairs $m $fw); [ "$have" -ge "$need" ] && break
      say "$m ${fw}f: label $label ended with $have of $need pairs: cell not judged"; return 1
    fi
    n=$((n + 1)); [ $n -le 1440 ] || { say "$m ${fw}f: no $need pairs after 12 h"; return 1; }
    sleep 30
  done
  say "$m ${fw}f: $have pairs in floor.jsonl"
  $J stills $m $fw >> $LOG 2>&1 || say "$m ${fw}f: stills failed (see table1039.log)"
  $J logo $m $fw >> $LOG 2>&1 || say "$m ${fw}f: logo crop failed (see table1039.log)"
  table=$($J rule $m $fw 2>> $LOG | tee -a $LOG | sed -n 's/^TABLE: //p' | tail -1)
  say "$m ${fw}f table: ${table:-none (rule failed: see table1039.log)}"
  ttp note "result: LCM against Euler, $m file at $fw forwards, table at $(now) (rule: tt-project/t1039/RULES.txt, written first): ${table:-the rule step failed, see $LOG}. Still open: the AI's check of the logo box on stills, VBench, audio, the background tool, the look at the pairs. Clips and sheets: $DEST" >> $LOG 2>&1 || true
  ttp obligation progress o302 "t1039: $m ${fw}f table at $(now): $DEST/verdict_$m-${fw}f.txt" >> $LOG 2>&1 || true
  # VBench: the list in the background (fasth3-score's own 4 places and exabox route), the rest in short CPU calls
  list=$($J vblist $m $fw 2>> $LOG | tail -1)
  if [ -s "$list" ]; then $P/harness/bin/fasth3-score --list "$list" >> $LOG.vb-$m-$fw 2>&1 & SCORES="$SCORES $!"; fi
  loop 2 audio $m $fw
  loop 1 bg $m $fw
  $J rule $m $fw >> $LOG 2>&1; $J page >> $LOG 2>&1
  say "$m ${fw}f: audio and background tool done: $(sed -n '6,7p' $DEST/verdict_$m-${fw}f.txt | tr '\n' ' ' | cut -c1-900)"
}
sol() {  # <model> <forwards> <label>: LCM with Sol against LCM dense on the background tool, once the label ended
  local n=0
  until label_done $3; do n=$((n + 1)); [ $n -le 1440 ] || return 1; sleep 30; done
  [ -n "$(ls $DEST/$1-lcm-sol-${2}f_ex*.mp4 2>/dev/null)" ] || { say "$1 ${2}f Sol: no clips"; return 1; }
  loop 1 bg $1 $2 sol
  say "$1 ${2}f Sol against dense (LCM both): $(tail -1 $LOG | cut -c1-700)"
}
cell v1t 8 12 v1t
cell v1t 6 4 v1t
until label_done mystic; do sleep 30; done   # Mystic's S and L need its Euler seeds 43-44, the last clips of the label
cell mystic 8 4 mystic
cell mystic 6 4 mystic
sol v1t 8 v1tsol; sol v1t 6 v1tsol; sol mystic 6 mysticsol
for p in $SCORES; do wait $p; done
for c in "v1t 8" "v1t 6" "mystic 8" "mystic 6"; do $J rule $c >> $LOG 2>&1; done
$J page >> $LOG 2>&1
say "table chain done: $(for c in v1t-8f v1t-6f mystic-8f mystic-6f; do printf '%s: %s ' $c "$(sed -n '4,5p' $DEST/verdict_$c.txt 2>/dev/null | tr '\n' ' ' | cut -c1-400)"; done)"
ttp note "result: LCM against Euler, VBench, audio and background-tool rows in for every cell at $(now): $(for c in v1t-8f v1t-6f mystic-8f mystic-6f; do printf '%s: %s ' $c "$(sed -n '4,7p' $DEST/verdict_$c.txt 2>/dev/null | tr '\n' ' ' | cut -c1-800)"; done)" >> $LOG 2>&1 || true
exit 0
