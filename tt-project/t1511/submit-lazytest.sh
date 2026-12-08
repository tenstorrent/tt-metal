#!/bin/bash
# submit-lazytest.sh: submit spec-lazytest.txt once the box's hold is lifted; prints job=<id> into submit-lazytest.job
D=$(cd "$(dirname "$0")" && pwd)
[ ! -s $D/submit-lazytest.job ] || { cat $D/submit-lazytest.job; exit 0; }
out=$($D/blx04-submit.sh $D/spec-lazytest.txt 2>&1); rc=$?
echo "$out" | tail -5
id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
[ -z "$id" ] || echo "job=$id $(date +%s)" > $D/submit-lazytest.job
exit $rc
