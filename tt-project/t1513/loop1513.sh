#!/bin/bash
# loop1513.sh: the five arms one after another, each its own chain1513.sh (O first: it also decodes the reference latent).
D=$(cd "$(dirname "$0")" && pwd); PLAN=ex4-4-E-s44,ex4-4-E-s42,ex4-4-E-s43
for a in O S SS SA SF; do bash $D/chain1513.sh c$a $a $PLAN - 3 >> $D/loop1513.log 2>&1 || true; done
echo "loop done $(date -u +%H:%M) UTC" >> $D/loop1513.log
