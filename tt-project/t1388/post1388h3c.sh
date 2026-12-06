#!/usr/bin/env bash
# Task 1388: CPU post step of the h3c 10-seed job (chain c1388h3c, one blx04 job: h3c on seeds 45-51, then h3co, h3c
# with the 32 px decode tile overlap, on seeds 45-51 if the job still held it; coordinator's word of 03:20 PST 12-06,
# RULE-H3C10.txt). Waits for the chain's end marker, then:
#  1. keeps h3c's 3-seed tables and look (job 245) under -3seeds names, once;
#  2. post1388.sh pass for h3c over seeds 42 43 44 (job 245's clips, same noise and weights by hash) and every seed
#     of 45-51 with both served (job 245's svr, linked under served's name) and h3c rendered; h3c's seconds are read
#     from this job's timed clips (T1388_SEC_SEEDS), served's from job 245's svr (T1388_SVR_SEEDS);
#  3. post1388.sh pass for h3co over its rendered seeds of 45-51, the seam row of h3co against h3c (seam1388.py)
#     and the background rows of that pair (t990/bgstab.py).
# No scoring (POST_NO_SCORES=1). No device, no kill. Writes only under the task's result folder and data folder.
# Ends with log/post-h3c.done. Usage: post1388h3c.sh [nowait]
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1388
G=/home/smarton/fasth3/private/blur-olderos/twopass
O=/home/smarton/fasth3/data/t1388/out/q7a
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
N=c1388h3c
MARK=$D/$N.done
say() { echo "post1388h3c $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
have() { [ -f "$O/q7a-ex4fl-10-$1-s$2.json" ] && [ -f "$O/q7a-ex4fl-10-$1-s$2.yuv" ] && [ -f "$O/q7a-ex4fl-10-$1-s$2.aud.npy" ]; }

if [ "${1:-}" != nowait ]; then
    n=0
    while [ ! -e "$MARK" ]; do
        n=$((n + 1)); [ $n -le 720 ] || { say "chain $N has not ended after 6 hours: stop"; exit 3; }
        sleep 30
    done
fi
JOB="blx04 job $(awk '$2 == "job" {print $3}' "$D/$N.state" 2> /dev/null | tail -1)"
say "chain ended (marker $(cat "$MARK" 2> /dev/null)); $JOB; $(tail -1 "$D/$N.results" 2> /dev/null)"

for f in TABLE-h3c.txt verdict-h3c.json CHEST-h3c.txt look-h3c.json; do
    k=${f%.*}-3seeds.${f##*.}
    [ -e "$G/$k" ] || cp -p "$G/$f" "$G/$k"
done
[ -e "$G/rows/bgstab-h3c-3seeds.jsonl" ] || cp -p "$G/rows/bgstab-h3c.jsonl" "$G/rows/bgstab-h3c-3seeds.jsonl"

svr=; ten=; co=
for s in 45 46 47 48 49 50 51; do
    have svr $s && have sv $s || continue
    svr="$svr $s"
    have h3c $s && ten="$ten $s"
    have h3c $s && have h3co $s && co="$co $s"
done
svr=${svr# }; ten=${ten# }; co=${co# }
say "served (job 245's svr) on seeds: ${svr:-none}; h3c on: ${ten:-none}; h3co and h3c both on: ${co:-none}"

if [ -n "$ten" ]; then
    POST_NO_SCORES=1 POST_ARMS="h3c" POST_SEEDS="42 43 44 $ten" T1388_SEC_SEEDS="$ten" T1388_SVR_SEEDS="$svr" T1388_JOB="$JOB (h3c on seeds $ten; its seeds 42 43 44 and served's clips of 45-51 are blx04 job 245's)" \
        bash "$D/post1388.sh" pass
else
    say "no seed of 45-51 has h3c rendered: h3c's tables stay the 3-seed ones"
fi

if [ -n "$co" ]; then
    POST_NO_SCORES=1 POST_ARMS="h3co" POST_SEEDS="$co" T1388_SEC_SEEDS="$co" T1388_SVR_SEEDS="$svr" T1388_JOB="$JOB (served's clips are blx04 job 245's)" \
        bash "$D/post1388.sh" pass
    SEAM_A=h3c SEAM_B=h3co SEAM_VA=verdict-h3c.json SEAM_VB=verdict-h3co.json "$CPU" "$PY" -I "$D/seam1388.py" $co > "$G/SEAM-h3co.txt.tmp" 2> "$G/log/seam-h3co.log" \
        && mv "$G/SEAM-h3co.txt.tmp" "$G/SEAM-h3co.txt" || say "seam row of h3co failed (log/seam-h3co.log)"
    for s in $co; do echo "s$s $G/clips/q7a-ex4fl-10-h3c-s$s-raw.mp4 $G/clips/q7a-ex4fl-10-h3co-s$s-raw.mp4"; done > "$G/bg/pairs-h3co-h3c.txt"
    "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$G/bg/pairs-h3co-h3c.txt" --out "$G/bg/.bgstab-h3co-h3c.jsonl" --viz "$G/bg/h3co-h3c" --cell "old Eros h3co against h3c" > "$G/log/bgstab-h3co-h3c.log" 2>&1 \
        && mv "$G/bg/.bgstab-h3co-h3c.jsonl" "$G/rows/bgstab-h3co-h3c.jsonl" || say "background rows of h3co against h3c failed (log/bgstab-h3co-h3c.log)"
else
    say "h3co: no seed rendered beside h3c"
fi
ls -la "$G" | grep -E 'TABLE-h3c|SEAM-h3co|verdict-h3c' | awk '{print $5, $6, $7, $8, $9}'
date > "$G/log/post-h3c.done"
say "done"
