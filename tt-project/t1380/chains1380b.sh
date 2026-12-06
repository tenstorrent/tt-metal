#!/bin/bash
# chains1380b.sh: task #1380's further shapes (coordinator's additions of 19:05 and 19:20 PST 12-05), one device job
# at a time on blx04's broker, one model load a job, tree request against text-only prompt on seeds 42, 43, 44:
#   mys  served Mystic (v1tm025), start picture, 8 small + 3 full LCM          (6 clips)
#   ero  the low-step ErosMax file (v1t): stream 3 small + 1 full Euler, stream as served (one pass, 4 Euler),
#        start picture 4 small + 3 full LCM, in that order                     (18 clips; the chain resumes a cut job)
# The ero chain starts only when the mys chain kept a clip (the driver is then proven). After each chain the shape's
# post step runs if post1380b.sh exists by then. allb.done is written last.
D=$(cd "$(dirname "$0")" && pwd); O=/home/smarton/fasth3/data/t1380/out
plan() { local p= s a; for s in 42 43 44; do for a in tree text; do p="$p,$1-$a-s$s"; done; done; echo "${p#,}"; }
post() { [ ! -f $D/post1380b.sh ] || bash $D/post1380b.sh "$@" >> $D/postb.log 2>&1 || echo "post $* failed rc $?" >> $D/postb.log; }
rm -f $D/allb.done
bash $D/chain1380.sh mys mys "$(plan ex4s-10-f8r3l)" - 2 || true
post mys8
if ls $O/mys/mys-ex4s-10-*.json > /dev/null 2>&1; then
  bash $D/chain1380.sh ero ero "$(plan ex4fl-10-f3r1e),$(plan ex4fl-10-f4e),$(plan ex4s-10-f4r3l)" - 3 || true
  post st31; post st4; post ero4
else
  echo "mys kept no clip: the ero chain is not started" >> $D/mys.log
fi
echo "mys=$(cat $D/mys.done 2>/dev/null) ero=$(cat $D/ero.done 2>/dev/null)" > $D/allb.done
