#!/bin/bash
# gate.sh <absolute path>: run both pre-delete checks (precheck.sh); exit 0 only when check (a) has no hit
# (required=0 extra=0) and check (b) is clean. The caller then runs ls, du -sh and rm on the same literal path.
p=${1:?absolute path}; H=$(cd "$(dirname "$0")" && pwd); S=${TTP_RUN_DIR:?}/shows; o=$(mktemp)
"$H/precheck.sh" "$p" "$S" > "$o" 2>&1
grep -E 'namecheck|find rc|^check \(b\)|RESULT' "$o" | cut -c1-260
grep -q 'required=0 extra=0' "$o" && grep -qF "RESULT $p: (b) clean" "$o"; rc=$?; rm -f "$o"
[ $rc = 0 ] && echo "GATE pass $p" || echo "GATE refuse $p"
exit $rc
