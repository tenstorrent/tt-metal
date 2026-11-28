#!/bin/bash
# t915 wait probe, stage 1: exit 0 once both 6 s cells are decoded and scored (ours and Sol-H3-VAE), 1 before.
O=/home/smarton/fasth3/data/t915/out/full/vb
n=0
for f in c14_s0_6s_ours c14_s0_6s_sol c14_s1_6s_ours c14_s1_6s_sol; do
  grep -q '^VB ' "$O/$f.vb.log" 2>/dev/null && n=$((n + 1))
done
if [ "$n" = 4 ]; then echo "t915: both 6 s cells decoded and scored"; exit 0; fi
echo "t915: waiting on the Sol-H3-VAE CPU decodes ($n of 4 six-second clips scored; $(ls /home/smarton/fasth3/data/t915/out/full/*.ck*.pt 2>/dev/null | tr '\n' ' '))"
exit 1
