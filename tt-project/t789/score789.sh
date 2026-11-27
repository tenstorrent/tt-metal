#!/bin/bash
# t789: VBench's three fast dimensions for run A's clips, one seed's clips per list, one clip at a
# time through fasth3-score (the 4 shared scoring places). 8 forwards first (k0 and the arms that
# pass the look, k6 for the record), then 4 forwards. A rerun skips the clips already scored.
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t789; O=$R/cmp/vb/fast
A=/home/smarton/fasth3/data/exabox/t789-a158-1127T112415/out/f158_dense
DIMS=subject_consistency,background_consistency,imaging_quality
mkdir -p $O
for f in 8 4; do
  arms="0 2s23 6s23 2 6"; [ $f = 4 ] && arms="0 2s23 2 1"
  for s in 0 1 2 3 4; do
    : > $O/f${f}_s$s.list
    for k in $arms; do
      c=$R/out/eros8_f158_dense_k$k/t2v_fox_s$s.mp4; [ $f = 4 ] && c=$A/t2v_fox_f4_k${k}_s$s.mp4
      [ -s $c ] && echo "$c f${f}_k${k}_s$s $DIMS $O/f${f}_k${k}_s$s.log" >> $O/f${f}_s$s.list
    done
    $P/tt-project/harness/bin/fasth3-score --list $O/f${f}_s$s.list
    n=$(grep -l '^VB ' $O/f${f}_k*_s$s.log 2>/dev/null | wc -l)
    $P/tt-project/harness/bin/ttp progress report result --key vb-f$f-s$s "t789 VBench fast dims: $n clips of seed $s at $f forwards scored ($O)" || true
  done
done
echo "done: $(grep -l '^VB ' $O/*.log 2>/dev/null | wc -l) clips scored"
