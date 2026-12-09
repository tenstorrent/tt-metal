#!/bin/bash
# retry_when of run 6357: exit 0 once the wide and ff1 picture tables and chest sheets of chain c1656b are on the
# project host, or once the chain has ended (whatever its outcome); 1 while neither. Read-only.
P=/home/smarton/fasth3/data/t1656/post
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6342/c1656b.rc
have() {
    local a s
    for a in wide ff1; do
        [ -s "$P/QUAL-fl1656c-$a-vs-fl1656c-base.txt" ] || return 1
        for s in 44 42 43; do
            [ -s "$P/fl1656c-$a-vs-fl1656c-base/look/ex4s-n243-fx-e-s$s-chest.png" ] || return 1
        done
    done
}
have && { echo "the wide and ff1 tables and chest sheets are here"; exit 0; }
[ -e "$RC" ] && { echo "chain c1656b ended rc=$(cat "$RC")"; exit 0; }
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check "$RC" > /dev/null 2>&1
rc=$?
[ "$rc" = 0 ] && { echo "chain c1656b ended"; exit 0; }
echo "waiting on the wide and ff1 picture rows of chain c1656b (yyz2-d30u08)"
[ "$rc" = 1 ] && exit 1
exit "$rc"
