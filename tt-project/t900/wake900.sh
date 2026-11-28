#!/bin/bash
# wake900.sh: the retry_when of run 3278's hand-off (read-only, seconds; run from anywhere). Exit 0 once
#   chain900 has ended (image cell, replay, #904's gate and e2e pair),
#   chain900s's device jobs have ended (seeds 2-4 of the text cell; its second post pass is not waited for), and
#   the fast VBench lines of the scored seeds (vb/seeds.txt, default 0 1) are in, or post900 has ended;
# or once the deadline has passed (2026-11-28 04:18 PST: judge what is there). Else 1. Motion lines keep scoring in post900.
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t900; RUN=$G/tt-project/state/runs/3278
c=0; [ -e $RUN/chain900.rc ] && c=1
s=0; { grep -q "chain done" $D/chain900s.results 2>/dev/null || [ -e $RUN/chain900s.rc ]; } && s=1
read -r clips miss fast all <<< "$($G/python_env/bin/python -I $D/vblist900.py --stage 2>/dev/null)"
v=0; { [ "$fast" = 0 ] || [ -e $RUN/post900.rc ]; } && v=1
late=0; [ "$(date +%s)" -ge 1795868298 ] && late=1
echo "t900 waits on blx04 broker jobs and VBench places: chain900 ended=$c, chain900s device jobs ended=$s, fast VBench lines left=${fast:-?} (all ${all:-?}), deadline passed=$late"
[ $late = 1 ] || { [ $c = 1 ] && [ $s = 1 ] && [ $v = 1 ]; }
