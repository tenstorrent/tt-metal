#!/bin/bash
# t1115: the Turbo chain, then the LightX2V chain (one broker job at a time; each stops on a job that keeps no clip).
# Launch: ttp detach --idle-ok "waits on the blx04 broker" chain1115tl -- bash chain1115-tl.sh
D=$(cd "$(dirname "$0")" && pwd); rc=0
bash $D/chain1115.sh t 2 || rc=$?
[ "$(cat $D/chain1115.done 2>/dev/null)" = 0 ] || rc=1
[ ! -e $D/chain1115.safety_stop ] || exit 99
bash $D/chain1115.sh lx 2 || rc=$?
[ "$(cat $D/chain1115.done 2>/dev/null)" = 0 ] || rc=1
exit $rc
