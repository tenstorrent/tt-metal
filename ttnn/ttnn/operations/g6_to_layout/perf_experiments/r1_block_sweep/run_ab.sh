#!/usr/bin/env bash
# run_ab.sh <tag> "<variant specs>" <case> [<case>...]  -> logs/<tag>_<case>.{log,sum}
HERE=$(cd "$(dirname "$0")" && pwd)
tag=$1; specs=$2; shift 2
export G6_VARIANTS=$(python3 $HERE/variants.py $specs)
export AB_LOGDIR=$HERE/logs
bash $HERE/../p2_coordinator/ab.sh "$tag" "$@"
