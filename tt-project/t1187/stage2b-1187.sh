#!/bin/bash
# stage2b-1187.sh: what stage2-1187.sh had left when the user's urgent order (message id 2698) stopped it:
# chains c1187bf and c1187bx (c1187bf takes up its job 364, cancelled in the queue, and submits again), the measure
# over the four matmul-fidelity arms and the score. Submits nothing until that order is answered.
# Launch: ttp detach stage2b-1187 --idle-ok "waits on the blx04 broker" -- bash stage2b-1187.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
test -e /home/smarton/fasth3/private/urgent-2698-answered || { echo "STAGE2B order 2698 not answered yet: nothing submitted $(now)"; exit 3; }
mkdir -p /home/smarton/fasth3/data/t1187/tmp && cd /home/smarton/fasth3/data/t1187/tmp || exit 3
CH="c1187bh c1187bq"
for x in bf bx; do
  bash $D/chain1187.sh c1187$x s3.$x ex4s-10-f49-$x-s44 - 1 || echo "STAGE2B chain c1187$x rc $? $(now)"
  CH="$CH c1187$x"
done
bash $D/after1187.sh measure $CH || echo "STAGE2B measure rc $? $(now)"
bash $D/after1187.sh score $CH || echo "STAGE2B score rc $? $(now)"
echo "STAGE2 done: $CH $(now)"
