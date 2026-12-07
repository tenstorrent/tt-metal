#!/bin/bash
# startb1419.sh: the base full-steps chain (chain b, label h3.d) starts once chains p and m each hold a broker job,
# so the trees the user asked for first (main, Parshwa's branch) are ahead of it in the queue.
cd /home/smarton/fasth3/tt-metal || exit 3
D=tt-project/t1419
until grep -q "submitted job" $D/p.log 2>/dev/null && grep -q "submitted job" $D/m.log 2>/dev/null; do sleep 30; done
exec bash $D/chain1419.sh b h3.d ex4s-10-f49-d-s44,ex4s-10-f49-d-s42,ex4s-10-f49-d-s43 - 4
