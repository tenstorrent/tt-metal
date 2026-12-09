#!/bin/bash
# Task 1540: the background row (bgkept.py kept share) of the two 15 s first + last arms, one clip at a time on the CPU.
T=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/data/t1540/post/flashon112_15-vs-flashx0_15
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
fail=0
for a in flashon112_15 flashx0_15; do
    for s in 44 42 43; do
        n=$a-ex4s-n362-f6-e-s$s
        [ -s "$R/bgkept/$n-raw.json" ] && continue
        "$T/harness/bin/fasth3-cpu" "$PY" -I /home/smarton/chat-run/bgkept.py "$R/clips/$n-raw.mp4" > "$R/tmp/bgkept.$n.json" 2>> "$R/log/bgkept.err" </dev/null \
            && [ -s "$R/tmp/bgkept.$n.json" ] && mv "$R/tmp/bgkept.$n.json" "$R/bgkept/$n-raw.json" || fail=1
    done
done
echo "BGKEPT1540 DONE fail=$fail"
exit $fail
