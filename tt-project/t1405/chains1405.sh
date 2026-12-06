#!/bin/bash
# chains1405.sh: task #1405's device jobs, one at a time on blx04's broker, one model load a job:
#   h2  part A's head test: the tip's measured ErosMax (v1t) clips on the head in h2.head, compared by hash (land-a.sh)
#   e2  part B, ErosMax (v1t) 8 + 3 LCM start picture at 15, 4, 8 and 6 s, seeds 42 and 43, key 0 against key 1
#   m3  part B, Mystic (v1tm025), the same 16 clips
#   c3  part C, served Mystic at 4 steps (only if plan-c3.txt exists when m3 has ended)
# A chain that fails does not stop the next one. After each chain its post step runs if post1405.sh exists by then.
#   ttp detach chains1405 --idle-ok "waits on the blx04 broker" -- bash chains1405.sh
D=$(cd "$(dirname "$0")" && pwd)
post() { [ ! -f $D/post1405.sh ] || bash $D/post1405.sh "$@" >> $D/post.log 2>&1 || echo "post $* failed rc $?" >> $D/post.log; }
rm -f $D/all.done
bash $D/chain1405.sh h2 h2 "$(cat $D/plan-h2.txt)" "$(cat $D/opt-h2.txt)" 2 || true
bash $D/chain1405.sh e2 e2 "$(cat $D/plan-len.txt)" - 3 || true
post e2
bash $D/chain1405.sh m3 m3 "$(cat $D/plan-len.txt)" ex4-10-unset-s43 3 || true
post m3
if [ -s $D/plan-c3.txt ]; then
  bash $D/chain1405.sh c3 c3 "$(cat $D/plan-c3.txt)" - 3 || true
  post c3
fi
echo "h2=$(cat $D/h2.done 2>/dev/null) e2=$(cat $D/e2.done 2>/dev/null) m3=$(cat $D/m3.done 2>/dev/null) c3=$(cat $D/c3.done 2>/dev/null)" > $D/all.done
