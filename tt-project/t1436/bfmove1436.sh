#!/bin/bash
# Task 1436, on blx04: move a render's kept state to another Beanfield box and start it there (coordinator's order of
# 09:57 PST 12-07: render A from yyz2-d35u08, paused for Quad's tray test, to yyz2-c31u02). The state was copied from
# the old box to $M/ref-small/<KEY> and checked against the old box's sha256 list ($M/<KEY>.sha256) before this runs.
# Steps, each safe to run again: copy to the new box's tmp-move/, bfplace1436.sh (sha256 check there, then ref/<KEY>),
# bfgo1436b.sh (driver, if none runs), one look. usage: bfmove1436.sh NEWBOX KEY OLDBOXDIR "<line for driver.log>"
H=$(cd "$(dirname "$0")" && pwd); M=/home/smarton/fasth3/data/t1436/move
new=$1; key=$2; old=$3; line=$(printf %s "$4" | tr -cd "A-Za-z0-9 .,:_/-"); B=/home/smarton/fasth3-ref1436
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "$(date -u +%FT%TZ) $*"; }
[ -d "$M/ref-small/$key" ] && [ -s "$M/$key.sha256" ] || { say "no state or sha256 list under $M"; exit 2; }
ok=0
for i in 1 2 3 4 5 6 7 8; do
  timeout 600 rsync -a --partial -e "$S" "$M/ref-small/$key" "$M/$key.sha256" "$new:$B/tmp-move/" \
    && timeout 120 rsync -a -e "$S" "$M/$old/results.txt" "$M/$old/rows.txt" "$M/$old/driver.log" "$new:$B/tmp-move/box/" && { ok=1; break; }
  say "copy try $i did not finish"; sleep 10
done
[ $ok = 1 ] || { say "the copy to $new failed 8 times"; exit 3; }
say "copied to $new"
bash "$H/bfrun1436.sh" "$new" bfplace1436.sh "$key" "$line" || { say "place failed"; exit 4; }
bash "$H/bfrun1436.sh" "$new" bfgo1436b.sh || { say "start failed"; exit 5; }
sleep 45
for i in 1 2 3; do
  timeout 60 $S "$new" "cd $B && cat job/driver.pid && ls small.done push.done 2>&1 | tr '\n' ' ' && echo && tail -n 4 driver.log && tail -n 6 ref/$key/run.log && ps -o pid,ppid,stat,nlwp,psr,etimes,args --ppid \$(cat job/driver.pid) | cut -c1-160" < /dev/null && break
  sleep 10
done
say "move done"
