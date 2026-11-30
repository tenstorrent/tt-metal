#!/bin/bash
# t1030: the mechanical CPU part after the exact and served labels, in the order of the 21:50 PST update (exact first,
# then the shift table, then the ladder). Every stage goes through fasth3-cpu (one at a time for this task) and
# skips what is on disk, so a rerun resumes.
#   ttp detach post1030b --idle-ok "waits on the blx04 broker jobs of labels exact and served" -- bash tt-project/t1030/post1030b.sh
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; BOX4=ex4=832:272:264:222
run() { echo "[post1030b] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; $P/harness/bin/fasth3-cpu $PY "$D/$1" "${@:2}"; }
wait_for() { local n=0; until "$@" 2> /dev/null; do n=$((n + 1)); [ $n -le 1440 ] || { echo "gave up after 12 h: $*"; exit 3; }; sleep 20; done; }
have() { grep -q "^$1 " $D/chain1030.labels || [ -e $D/chain1030.done ]; }
wait_for test -s /home/smarton/fasth3/data/t1030/out/4dd5215c522c-exact/results.jsonl
run post_exact.py exact || exit 21             # arm D against the exact clip (needs only exact_s6_f4.mp4)
run post_shift.py numbers || exit 22           # resumes; a no-op when post1030.sh has finished it
run post_shift.py crops $BOX4 || exit 23
wait_for have exact
wait_for have served
run post_exact.py clips || exit 24
run post_exact.py exact || exit 25             # adds the served-settings PSNR lines
run post_exact.py sheets $BOX4 || exit 26
echo "[post1030b] done $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
