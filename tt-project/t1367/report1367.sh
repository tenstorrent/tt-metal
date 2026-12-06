#!/usr/bin/env bash
# Task 1367: reports each new scoring row of rescore1367.sh as a counted result (obligation o496 stays on time while
# the lists run), with the expected finish of g16's 10 dynamic_degree rows from the measured rate. Read only apart
# from that report; ends with the rescore job (`ttp detach --check` of its .rc no longer 1) or at log/post.done.
T=/home/smarton/fasth3/tt-metal/tt-project
G=/home/smarton/fasth3/private/blur-olderos/grid10b
RC=${1:?the .rc path of the rescore job}
export TZ=America/Los_Angeles
vb() { cat "$G"/vb/q7a-ex4fl-10-"$1"-s*-raw."$2".log 2> /dev/null | grep -c '^VB '; }
t0=$(date +%s); last=-1; d0=$(vb g16 dd)
while [ ! -e "$G/log/post.done" ]; do
    "$T/harness/bin/ttp" detach --check "$RC" > /dev/null 2>&1; [ $? = 1 ] || break
    d=$(vb g16 dd); all=$(cat "$G"/vb/q7a-ex4fl-10-g[12][64]-s*-raw.*.log 2> /dev/null | grep -c '^VB ')
    if [ "$last" != -1 ] && [ "$all" != "$last" ]; then
        text="scores: g16 dynamic_degree $d of 10; rows of g16 and g24 $all of 60"
        now=$(date +%s)
        if [ "$d" -gt "$d0" ] && [ "$d" -lt 10 ]; then
            "$T/harness/bin/ttp" progress report result --key t1367-scores --eta $((now + (10 - d) * (now - t0) / (d - d0))) \
                --eta-basis "g16 dynamic_degree row $d of 10 after $(((now - t0) / 60)) min" "$text"
        else
            "$T/harness/bin/ttp" progress report result --key t1367-scores "$text"
        fi
    fi
    last=$all
    sleep 300
done
echo "report1367 $(date '+%H:%M:%S PST'): ended"
