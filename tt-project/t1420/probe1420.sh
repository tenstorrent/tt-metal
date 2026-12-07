#!/bin/bash
# task 1420 wait probe (read-only, model-free, under a minute; run from the project root as
#   /home/smarton/fasth3/tt-metal/tt-project/t1420/probe1420.sh || exit 1 ).
# Exit 0, with the reason on one line, once one of these holds: the blx04 render of seed 44 is done; it ended without DONE
# (its chain wrote an rc file, or its process is gone); a node of exabox/nodes-allowed is idle and usable (pick1420.sh
# --dry, one ssh over the shared connection). Exit 1 with one constant line until then; exabox not reached counts as not yet.
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1420; O=$D/ref-s44
[ -e $O/DONE ] && { echo "t1420 probe: wake: the blx04 render of seed 44 is done (read the rows)"; exit 0; }
rc=$R/tt-project/state/runs/5119/chain1420c.rc
[ -e $rc ] && { echo "t1420 probe: wake: the blx04 chain chain1420c ended (rc $(head -c 20 $rc | tr -d '\n')) without DONE"; exit 0; }
pid=$(head -1 $O/pid 2> /dev/null)
[ -n "$pid" ] && [ ! -d /proc/$pid ] && { echo "t1420 probe: wake: the blx04 render process $pid is gone without DONE"; exit 0; }
if [ ! -e $D/exabox-state/chain.state ]; then  # the exabox arm has not started: is there a node for it?
  got=$(timeout 50 $R/tt-project/t1420/exabox/pick1420.sh --dry 2> /dev/null | head -1)
  case "$got" in picked*) echo "t1420 probe: wake: exabox node free: $got (run tt-project/t1420/start1420.sh 44)"; exit 0 ;; esac
fi
echo "t1420 probe: waiting: blx04 seed 44 still renders, no listed exabox node is idle and undrained"; exit 1
