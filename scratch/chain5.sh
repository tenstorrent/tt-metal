#!/bin/bash
# t1809: job 5, head tree: voice and sheet with floor + pins (driver override), and the voice job with the 4-step key.
# The box is FastH3's until 20:40 PST 12-13: nothing is sent after 20:20 PST.
export T1809_CLOSE=1797222000
S=/home/smarton/fasth3/tt-metal/tt-project/t1809/send1809.sh
bash $S send t1809-j5 tree-01eb7c1234e5 d2 d2s ck4; echo "j5 rc=$?"
