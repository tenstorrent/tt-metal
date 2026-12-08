#!/bin/bash
# drive1489.sh <wait file> <name> <commit> <label> [<test key>]: waits for an earlier chain of this task to end (its
# .done file), then runs chain1489.sh with the rest: one job of this task in blx04's line at a time.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); F=${1:?wait file}; shift
until [ -e "$F" ]; do sleep 20; done
exec bash $D/chain1489.sh "$@"
