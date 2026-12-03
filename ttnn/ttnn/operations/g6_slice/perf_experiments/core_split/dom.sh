#!/usr/bin/env bash
# dom.sh <cfg> <side> [VAR=VALUE ...]: the domain sweep (D loss ids in two chunks + guards) for one config.
H=$(dirname $0); cfg=$1; side=$2; shift 2
for s in D1 D2 G; do echo -n "$cfg $s: "; timeout 400 $H/cs_sweep.sh dom_${cfg}_$s $side $(cat $H/ids_$s.txt) "$@" | tail -1 | cut -c1-200; done
