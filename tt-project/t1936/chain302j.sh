#!/bin/bash
# Task 1936, order of 15:22 PST 12-15 (message id 6373): speed-off split into its three parts on om-f3-gbh02, each
# alone with everything else as served: the VAE tile overlap 64 (step v, t1936sov.env), the hifi4 math (step h,
# t1936soh.env), accurate (step x, t1936soa.env). The keys of h and x are read when the model is built, so each part
# (order x, h, v since the 15:45 PST update: the reverse of yyz2-c21u08)
# is a job of plan base in a folder of its own (t1936sov, t1936soh, t1936soa); it is read against the base clips of
# the box (folder t1936: same tree, same noise). Back to back behind the chain t1936-f302i (noise-lo, noise-hi,
# upscale-plain): this waits for that chain's rc file, then runs chain302.sh with these steps. Start:
#   ttp detach t1936-f302j --idle-ok "waits on the om-f3-gbh02 broker" --step none -- bash tt-project/t1936/chain302j.sh
cd /home/smarton/fasth3/tt-metal || exit 2
RC=${PREV_RC:-tt-project/state/runs/7694/t1936-f302i.rc}
while [ ! -e $RC ]; do sleep 30; done
echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') chain302j: the earlier chain ended rc $(head -c 8 $RC | tr -d '\n'); the three parts go on"
export T1936_GEN=j T1936_STEPS='x|base|t1936soa.env|t1936soa|6
h|base|t1936soh.env|t1936soh|6
v|base|t1936sov.env|t1936sov|6'
exec bash tt-project/t1936/chain302.sh
