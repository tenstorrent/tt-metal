#!/bin/bash
# t808: partial VBench (the three fast dimensions) of every arm's 6 s clips, one clip at a time through
# harness/bin/fasth3-score. The full-size and trilinear clips first, the learned ones once chain b has made
# them (or not at all if it failed). A rerun resumes: fasth3-score --list skips clips already scored.
D=/home/smarton/fasth3/tt-metal/tt-project/t808; R=/home/smarton/fasth3/data/t808
OUT=$R/out/f158_fw8; O=$R/cmp/f158_fw8/vb3; S=$D/../harness/bin/fasth3-score
DIMS=subject_consistency,background_consistency,imaging_quality
END=$(date -d '2026-11-27 19:15 UTC' +%s)  # 11:15 PST: the report is due 12:00 PST
mkdir -p $O; rm -f $D/vb3.done
list() { for s in 0 1 2 3 4; do for k in "$@"; do echo "$OUT/k$k/t2v_fox_s$s.mp4 k${k}_s$s $DIMS $O/k${k}_s$s.log"; done; done; }
list 0 2t 5t > $O/a.list; $S --list $O/a.list; echo "a rc=$? scored=$(grep -ls '^VB ' $O/k0_*.log $O/k2t_*.log $O/k5t_*.log | wc -l)" > $D/vb3.steps
while [ ! -s $D/b.done ] && [ ! -s $D/pipe808.done ] && [ "$(date +%s)" -lt $END ]; do sleep 60; done
if [ "$(cat $D/b.done 2>/dev/null)" = 0 ]; then
  list 2u 5u > $O/b.list; $S --list $O/b.list; echo "b rc=$? scored=$(grep -ls '^VB ' $O/k2u_*.log $O/k5u_*.log | wc -l)" >> $D/vb3.steps
fi
ttp progress report result --key t808-vb3 "partial VBench: $(tr '\n' ' ' < $D/vb3.steps)" || true
echo 0 > $D/vb3.done
