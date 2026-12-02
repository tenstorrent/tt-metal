#!/bin/bash
# Task #1150: waits for the three split sequences (q1, q2, q3, detached from run 4183) to end, then builds the split's
# pairs, method.py numbers, index, TABLE.txt and page. Opens no device. Stops waiting after AFTER1150_MAX_S (6 h) and
# builds from what exists. Reports each split clip once, when its export exists (`ttp progress report result`).
RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4183
T=/home/smarton/fasth3/tt-metal/tt-project/t1150
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CLIPS=/home/smarton/fasth3/private/four-defaults/clips
end=$(( $(date +%s) + ${AFTER1150_MAX_S:-21600} ))
told=" "
report() {
    for label in v1t v1t.b v1t.ox v1t.og v1t.of v1t.oq; do
        clip=$CLIPS/$label-ex4s-10-f8-a-s44.mp4
        case "$told" in *" $label "*) continue ;; esac
        [ -s "$clip" ] || continue
        told="$told$label "
        "$TTP" progress report result --key "split-$label" "task 1150 split arm $label: clip exported, $clip (record /home/smarton/fasth3/data/t1150/out/$label/v1t-ex4s-10-f8-a-s44.json)"
    done
}
while [ "$(date +%s)" -lt "$end" ]; do
    report
    [ -e "$RUN/q1.rc" ] && [ -e "$RUN/q2.rc" ] && [ -e "$RUN/q3.rc" ] && break
    sleep 60
done
report
for q in q1 q2 q3; do echo "after1150: $q rc $(cat "$RUN/$q.rc" 2>/dev/null || echo 'not ended')"; done
exec "$T/page1150.sh" pairs method index table
