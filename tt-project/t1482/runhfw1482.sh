#!/bin/bash
# runhfw1482.sh <label hffm*> <budget s, at most 570>|check <plan> [<optional plan>|-]
# runhf1482.sh on the landing commit (LAND.sha beside this script), in run1482.sh's argument order for chain1482.sh.
D=$(cd "$(dirname "$0")" && pwd)
exec bash $D/runhf1482.sh "$(head -c 40 $D/LAND.sha)" "$@"
