#!/bin/bash
# t849 step 4: blx04's dynamic_degree for the one comparison clip. Starts at 12:00 PST 11-27 (epoch 1795809600) so it
# takes no scoring place from #807's round (cut 11:30 PST); then one fasth3-score place (a fifth waits by itself).
while [ "$(date +%s)" -lt 1795809600 ]; do sleep 60; done
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-score '/home/smarton/fasth3/data/t807/out/v1/eros8_f158/c@1.68/t2v_s0.mp4' t849_blx04_dd dynamic_degree
