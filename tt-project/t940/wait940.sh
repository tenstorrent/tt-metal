#!/bin/bash
# t940 wake probe (read-only): exit 0 once a length is scored and not yet judged (out/f<fr>/post.done without
# VERDICT.txt beside its sheets), or once post940 ended; else 1 and a line naming the wait.
R=/home/smarton/fasth3/data/t940/out; P=/home/smarton/fasth3/private/t940-stepcache-mystic-full
RC=${T940_POST_RC:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/3513/post940.rc}
for fr in 158 243; do
  [ -e $R/f$fr/post.done ] && [ ! -e $P/f$fr/VERDICT.txt ] && { echo "t940: f$fr is scored, not judged yet"; exit 0; }
done
[ -e "$RC" ] && { echo "t940: post940 ended rc=$(cat $RC)"; exit 0; }
for fr in 158 243; do
  echo "t940 f$fr: $({ ls $R/f$fr/gen_*_s[0-9]_*.json 2>/dev/null || true; } | wc -l) of 20 clips, $({ grep -ls '^VB ' $R/f$fr/vb/*.log 2>/dev/null || true; } | wc -l) scored"
done
exit 1
