#!/bin/bash
# submit-spec.sh <spec file>: submit one spec through blx04-submit.sh once; the job id is kept in <spec>.job
D=$(cd "$(dirname "$0")" && pwd); S=${1:?spec}
[ ! -s $S.job ] || { cat $S.job; exit 0; }
out=$($D/blx04-submit.sh $S 2>&1); rc=$?
echo "$out" | tail -5
id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
[ -z "$id" ] || echo "job=$id $(date +%s)" > $S.job
exit $rc
