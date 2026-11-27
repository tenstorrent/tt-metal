#!/bin/bash
# t792 wake probe (read-only, model-free): exit 0 once the blx04 chain s4 ended (s4.done, or its detach rc file), 0 too
# past the cap (08:00 PST 11-27); 1 while it runs. The exabox run is not waited for: its id is only named in the line
# (from exabox.run, else from the submit driver's log, which has it from the moment Slurm took the job).
P=/home/smarton/fasth3/tt-metal/tt-project
RUN=$(cat $P/t792/exabox.run 2>/dev/null)
[ -n "$RUN" ] || RUN=$(grep -ho 't792-vae-[0-9T]*' $P/state/runs/3030/sub792d.log 2>/dev/null | tail -1)
X="exabox run ${RUN:-none} left queued, not waited for"
[ "$(date +%s)" -ge ${T792_CAP:-1795795200} ] && { echo "past the cap (08:00 PST 11-27): blx04 chain s4 $([ -e $P/t792/s4.done ] && echo ended || echo not ended); $X"; exit 0; }
[ -e $P/t792/s4.done ] && { echo "blx04 chain s4 ended (rc $(cat $P/t792/s4.done)); $X"; exit 0; }
[ -e $P/state/runs/3047/chain792s4.rc ] && { echo "blx04 chain s4 driver ended without s4.done (rc $(cat $P/state/runs/3047/chain792s4.rc)); $X"; exit 0; }
echo "waiting: blx04 chain s4 ($(tail -1 $P/t792/s4.results 2>/dev/null || echo no unit ended yet)); $X"; exit 1
