#!/bin/bash
# t1661: the picture rows of the pins pairs (label fl1661a5) on the lane host, as one detached chain.
# Every step is fetch1661.sh's own: push the tools, check, run (one lock hold a call; 7 = call again, 75 = lane busy), get.
set -u
H=$(cd "$(dirname "$0")" && pwd)
say() { echo "QCHAIN $(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
bash "$H/fetch1661.sh" push || { say "push failed rc $?"; exit 3; }
for c in c768x1344 c1536x672; do
    bash "$H/fetch1661.sh" check "$c"; rc=$?
    [ $rc -eq 0 ] || { say "check $c rc $rc"; exit 4; }
    n=0
    while :; do
        bash "$H/fetch1661.sh" run "$c"; rc=$?
        [ $rc -eq 0 ] && break
        n=$((n + 1))
        case $rc in
        7 | 75) [ $n -lt 12 ] || { say "run $c: stopped after $n calls, rc $rc"; exit 5; } ;;
        *) say "run $c rc $rc"; exit 6 ;;
        esac
    done
    bash "$H/fetch1661.sh" get "$c" || { say "get $c rc $?"; exit 8; }
    say "DONE $c"
done
say "QCHAIN_END ok"
