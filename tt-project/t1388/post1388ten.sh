#!/usr/bin/env bash
# Task 1388: CPU post step of the 10-seed job (chain c1388ten, one blx04 job: svr and h3t on seeds 45-51, h3c and
# h3o on seeds 42 43 44, h3tt on 42 43 44 if the job still held it). Waits for the chain's end marker, then:
#  1. keeps h3t's 3-seed tables (job 227, the ones the note to sulphur cites) under -3seeds names, once;
#  2. gives served's name to this job's svr clips of seeds 45-51 (links; served there is the job's own svr, seeds
#     42 43 44 keep job 179's served clips), only where svr's three files exist;
#  3. post1388.sh pass for h3t over seeds 42 43 44 and every seed of 45-51 with both svr and h3t rendered; the
#     seconds are read from this job's timed clips only (T1388_SEC_SEEDS, T1388_SVR_SEEDS);
#  4. post1388.sh pass for each of h3c, h3o, h3tt over its rendered seeds of 42 43 44;
#  5. the seam row of h3o against h3t (seam1388.py) and the background rows of that pair (t990/bgstab.py).
# No scoring (POST_NO_SCORES=1). No device, no kill. Writes only under the task's result folder and data folder.
# Ends with log/post-ten.done. Usage: post1388ten.sh [nowait]
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1388
G=/home/smarton/fasth3/private/blur-olderos/twopass
O=/home/smarton/fasth3/data/t1388/out/q7a
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
MARK=$D/c1388ten.done
say() { echo "post1388ten $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
have() { [ -f "$O/q7a-ex4fl-10-$1-s$2.json" ] && [ -f "$O/q7a-ex4fl-10-$1-s$2.yuv" ] && [ -f "$O/q7a-ex4fl-10-$1-s$2.aud.npy" ]; }

if [ "${1:-}" != nowait ]; then
    n=0
    while [ ! -e "$MARK" ]; do
        n=$((n + 1)); [ $n -le 360 ] || { say "chain c1388ten has not ended after 3 hours: stop"; exit 3; }
        sleep 30
    done
fi
JOB="blx04 job $(awk '$2 == "job" {print $3}' "$D/c1388ten.state" 2> /dev/null | tail -1)"
say "chain ended (marker $(cat "$MARK" 2> /dev/null)); $JOB; $(tail -1 "$D/c1388ten.results" 2> /dev/null)"

for f in TABLE-h3t.txt verdict-h3t.json CHEST-h3t.txt; do
    k=${f%.*}-3seeds.${f##*.}
    [ -e "$G/$k" ] || cp -p "$G/$f" "$G/$k"
done
[ -e "$G/rows/bgstab-h3t-3seeds.jsonl" ] || cp -p "$G/rows/bgstab-h3t.jsonl" "$G/rows/bgstab-h3t-3seeds.jsonl"

svr=; ten=
for s in 45 46 47 48 49 50 51; do
    have svr $s || continue
    svr="$svr $s"
    for e in json yuv aud.npy; do
        [ -e "$O/q7a-ex4fl-10-sv-s$s.$e" ] || ln -s "q7a-ex4fl-10-svr-s$s.$e" "$O/q7a-ex4fl-10-sv-s$s.$e"
    done
    have h3t $s && ten="$ten $s"
done
svr=${svr# }; ten=${ten# }
say "svr rendered on seeds: ${svr:-none}; h3t and svr both on: ${ten:-none}"

if [ -n "$ten" ]; then
    POST_NO_SCORES=1 POST_ARMS="h3t" POST_SEEDS="42 43 44 $ten" T1388_SEC_SEEDS="$ten" T1388_SVR_SEEDS="$svr" T1388_JOB="$JOB" \
        bash "$D/post1388.sh" pass
else
    say "no seed of 45-51 has both svr and h3t: h3t's tables stay the 3-seed ones"
fi

for a in h3c h3o h3tt; do
    three=
    for s in 42 43 44; do have $a $s && three="$three $s"; done
    three=${three# }
    [ -n "$three" ] || { say "$a: no clip rendered"; continue; }
    POST_NO_SCORES=1 POST_ARMS="$a" POST_SEEDS="$three" T1388_SEC_SEEDS="$three" T1388_SVR_SEEDS="${svr:-$three}" T1388_JOB="$JOB" \
        bash "$D/post1388.sh" pass
    if [ $a = h3o ]; then
        "$CPU" "$PY" -I "$D/seam1388.py" $three > "$G/SEAM-h3o.txt.tmp" 2> "$G/log/seam-h3o.log" && mv "$G/SEAM-h3o.txt.tmp" "$G/SEAM-h3o.txt" \
            || say "seam row of h3o failed (log/seam-h3o.log)"
        for s in $three; do echo "s$s $G/clips/q7a-ex4fl-10-h3t-s$s-raw.mp4 $G/clips/q7a-ex4fl-10-h3o-s$s-raw.mp4"; done > "$G/bg/pairs-h3o-h3t.txt"
        "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$G/bg/pairs-h3o-h3t.txt" --out "$G/bg/.bgstab-h3o-h3t.jsonl" --viz "$G/bg/h3o-h3t" --cell "old Eros h3o against h3t" > "$G/log/bgstab-h3o-h3t.log" 2>&1 \
            && mv "$G/bg/.bgstab-h3o-h3t.jsonl" "$G/rows/bgstab-h3o-h3t.jsonl" || say "background rows of h3o against h3t failed (log/bgstab-h3o-h3t.log)"
    fi
done
ls -la "$G" | grep -E 'TABLE-h3|SEAM|verdict-h3' | awk '{print $5, $6, $7, $8, $9}'
date > "$G/log/post-ten.done"
say "done"
