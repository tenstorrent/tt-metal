#!/bin/bash
# task 1417 wake probe (read-only, run from the project root): exit 0 when a new whole CPU clip exists, a chain ended, or one of
# the two allowed exabox nodes is back in service; exit 1 with one constant line while none of these holds.
R=/home/smarton/fasth3/tt-metal; H=$R/tt-project/t1417; D=/home/smarton/fasth3/data/t1417; RUN=$R/tt-project/state/runs/5116
n=$(ls $D/ref/*/done.json $D/ref-exabox/*/done.json 2> /dev/null | wc -l); seen=$(cat $H/probe.seen 2> /dev/null || echo 0)
[ "$n" -gt "$seen" ] && { echo "t1417: $n whole CPU clips (seen $seen)"; exit 0; }
[ -e $RUN/refchain1417a.rc ] && [ ! -e $D/ref/ex4-s44-f107-card-olderos/done.json ] && { echo "t1417: the blx04 seed-44 chain ended without a whole clip"; exit 0; }
[ "$(grep -c Traceback $D/ref/ex4-s44-f107-card-olderos/run.log 2> /dev/null)" -gt "$(cat $H/probe.tb 2> /dev/null || echo 0)" ] && { echo "t1417: the blx04 render log shows a new Traceback"; exit 0; }
[ -e $RUN/queue1417b.rc ] && { echo "t1417: the blx04 queue ended"; exit 0; }
[ -e $RUN/exa1417.rc ] && { echo "t1417: the exabox driver ended"; exit 0; }
if [ ! -e $H/exabox/chain.state ]; then
  st=$(timeout 40 $R/tt-project/harness/bin/fasth3-exabox-conn ssh "sinfo -h -N -n bh-glx-120-a07u02,bh-glx-120-a07u08 -o %T" 2> /dev/null < /dev/null | sort -u | tr '\n' ' ')
  case " $st" in *" idle "* | *" mixed "* | *" allocated "*) echo "t1417: an allowed exabox node is in service ($st)"; exit 0 ;; esac
fi
echo "t1417: no new whole CPU clip, and no allowed exabox node in service"; exit 1
