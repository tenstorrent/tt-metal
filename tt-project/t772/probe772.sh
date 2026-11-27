#!/bin/bash
# t772 wake probe (read-only): exit 0 once the chain of plan $1 has ended or $2 of its units are done, else 1.
D=$(cd "$(dirname "$0")" && pwd); N=${1:?plan name}; WANT=${2:-9999}
k=$(grep -c ' done=1$\|already done$' "$D/$N.results" 2>/dev/null); k=${k:-0}
if [ -e "$D/$N.done" ]; then echo "t772 chain $N ended (rc $(cat "$D/$N.done")), $k units done"; exit 0; fi
if [ "$k" -ge "$WANT" ]; then echo "t772 chain $N: $k units done (wanted $WANT)"; exit 0; fi
echo "t772 chain $N: $k units done, waiting for $WANT or the end (blx04 broker)"; exit 1
