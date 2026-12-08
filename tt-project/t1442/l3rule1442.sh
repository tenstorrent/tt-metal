#!/bin/bash
# l3rule1442.sh (task 1442): RULE.txt's own measures for arm L3's three raw exports, which post1442.sh does not cover:
# first.py (R1), perframe.py on the fur box (R3, R4), bgkept.py (R5), crisp.py v2 band c (R3). Every CPU step runs
# through fasth3-cpu, one at a time; a rerun adds only what is missing. Then l3rule1442.py writes ROWS-L3-rule.txt.
set -u
A3=${ARM3:-L3}   # Ls3 (order of 16:55 PST 12-07): the same rows for L3 with the attention matmul at hifi2
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/eros-adapters
CHAT=/home/smarton/chat-run                     # read only
PIC=$CHAT/chili/ex4-first.jpg
SC=/home/smarton/fasth3/private/sharp-chili
BOX=100,330,320,240
exec 8>&-
mkdir -p "$R"/{log,pf-fur,first,bgkept}
exec 9>> "$R/log/post.lock"; flock 9    # one post run at a time (post1442.sh, postb1442.sh and postc1442.sh take it too)
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/l3rule.log"; }
tool() {  # tool <folder> <env> <script in chat-run> <clip>
    local o="$R/$1/$(basename "$4" .mp4).txt" pic="$PIC"
    [ -s "$o" ] && return 0
    case "$3" in first.py) pic= ;; esac
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $1 $4"; rm -f "$o.tmp"; }
}
bg() {
    local o="$R/bgkept/$(basename "$1" .mp4).json" r
    [ -s "$o" ] && return 0
    r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$1" </dev/null 2>> "$R/log/bgkept.err" | tail -1)
    case "$r" in \{*) echo "$r" > "$o" ;; *) log "FAILED bgkept $1" ;; esac
}
log "start"
ca=()
for seed in 44 42 43; do
    n=$A3-ex4fl-10-f3-eu-s$seed; c=$R/clips/$n-raw.mp4
    [ -s "$c" ] || { log "missing $c"; continue; }
    tool first "T1442=1" first.py "$c"
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"
    bg "$c"
    grep -qs "\"label\": \"$n\"" "$R/crisp.jsonl" || ca+=("$n=$c")
    log "seed $seed: first, perframe and bgkept done"
done
[ ${#ca[@]} -eq 0 ] || env OMP_NUM_THREADS=4 "$CPU" "$PY" -I "$SC/crisp.py" "$PIC" "$R/crisp.jsonl" "${ca[@]}" >> "$R/log/crisp.log" 2>&1 </dev/null || log "FAILED crisp $A3"
ARM3=$A3 "$PY" -I "$T/t1442/l3rule1442.py" > "$R/ROWS-$A3-rule.txt.tmp" 2>> "$R/log/l3rule.log" && mv "$R/ROWS-$A3-rule.txt.tmp" "$R/ROWS-$A3-rule.txt" || log "FAILED table"
log "done"
touch "$R/log/$( [ "$A3" = L3 ] && echo l3rule || echo rule-$A3 ).done"
