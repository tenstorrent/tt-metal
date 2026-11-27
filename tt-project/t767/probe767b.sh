#!/bin/bash
# t767: retry_when probe for both boxes. Exit 0 once the blx04 chain <name> ended (its .done marker, or its driver
# <pid> gone) or probe767.sh passes for the exabox run; 1 while both wait. Usage: probe767b.sh <name> <pid> <submit log> [n]
D=$(dirname "$(readlink -f "$0")")
if [ -e $D/$1.done ] || ! kill -0 "$2" 2>/dev/null; then echo "t767: blx04 chain $1 ended (marker: $(cat $D/$1.done 2>/dev/null || echo none)); $(tail -1 $D/$1.results 2>/dev/null)"; exit 0; fi
echo "t767: blx04 chain $1 waits: $(tail -1 $D/$1.log | cut -c1-120)"
exec bash $D/probe767.sh "$3" "${4:-2}"
