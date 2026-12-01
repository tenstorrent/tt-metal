#!/bin/bash
# t1101: queue report 2l (the first learned second-pass numbers) for the user from a live worker run. ttp notify writes to
# the run's own folder and the daemon sends it when that run ends, so the host worker's own send, made after run 3989
# ended, is not relied on (a text already sent in the last day is not sent twice). Run it once, from a run of task 1101.
D=/home/smarton/fasth3/tt-metal/tt-project/t1101; T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
[ -n "$TTP_RUN_DIR" ] || { echo "no TTP_RUN_DIR: run this from a worker run of task 1101"; exit 2; }
[ ! -e $D/report2l.sent ] || { echo "report 2l was already queued from a live run at $(cat $D/report2l.sent)"; exit 0; }
f=$D/report2l.txt; [ -s $f ] || f=$D/report2l.draft.txt
[ -s $f ] || { echo "no report 2l text yet (report2l.txt and report2l.draft.txt are missing): nothing sent"; exit 1; }
n=$(wc -m < $f); [ "$n" -lt 800 ] || { echo "$f is $n characters: trim it under 800, then run this again"; exit 3; }
$T notify --severity normal "$(cat $f)" || { echo "ttp notify failed (rc $?): nothing recorded"; exit 4; }
now > $D/report2l.sent
$T note "task #1101 two-pass short recipe: report 2l (the first learned second-pass numbers, $n characters) is queued for the user $(now); it is sent when this run ends" || true
echo "report 2l queued $(cat $D/report2l.sent) from $TTP_RUN_DIR"
