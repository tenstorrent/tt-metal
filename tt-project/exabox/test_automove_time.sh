#!/bin/bash
# CPU-only, no ssh: `submit.sh automove` on a connection that reports up but does not answer ends inside its own
# time with exit 0 (task 1374: two runs hung until the schedule's 240 s kill), reports the 3rd such run in a row,
# and loses no move line when a call is cut. Stand-ins: the connection script, rsync and the login node's fh-move.sh.
set -u
X=$(dirname "$(readlink -f "$0")"); S=$(mktemp -d); trap 'rm -rf $S' EXIT; fails=0
R=$S/root/tt-project; mkdir -p $R/exabox/remote $R/harness/bin $R/state/exabox-conn $S/bin $S/remote/bin
cp $X/jobs_md.py $R/exabox/; touch $R/exabox/remote/fh-move.sh $R/exabox/remote/fh-lib.sh $R/exabox/remote/fh-submit.sh
cat > $R/harness/bin/fasth3-exabox-conn <<'EOF'
#!/bin/bash
case $1 in
  up) exit 0;; opts) echo "-o BatchMode=yes";; status) echo up;;
  ssh) shift
    case $(cat $STUB/mode) in
      stall-ssh) exec sleep 300;;
      cut) { sleep 0.3; bash -c "$*"; } | :; exit 124;;  # the far side runs, its output has nowhere to go
      *) exec bash -c "$*";;
    esac;;
esac
EOF
cat > $S/bin/rsync <<'EOF'
#!/bin/bash
[ "$(cat $STUB/mode)" != stall-rsync ] || exec sleep 300
exit 0
EOF
cat > $S/remote/bin/fh-move.sh <<'EOF'
#!/bin/bash
case "$*" in *--dry*) echo "job 7 (a): would move n1 -> n2"; exit 0;; esac
n=$(( $(cat $STUB/moves 2>/dev/null || echo 4241) + 1 )); echo $n > $STUB/moves
echo "job 7 (a): next on an idle node: left alone"; echo "MOVED job $n (score-a) n1 -> n2 (idle)"
EOF
printf '#!/bin/bash\necho "4242|score-a|n2|bh_wan_machines|2026-12-05T00:00:00|2026-12-05T00:01:00|COMPLETED|0:0"\n' > $S/bin/sacct
chmod +x $R/harness/bin/fasth3-exabox-conn $S/bin/rsync $S/bin/sacct $S/remote/bin/fh-move.sh
B=16  # the run's time (FH_AUTOMOVE_S): short for the stalled runs, so each call is cut after about 6 s
run() {  # run MODE [--dry]: sets out (stdout), err, rc and t (seconds)
  local t0=$(date +%s); echo $1 > $S/mode
  out=$(STUB=$S PATH=$S/bin:$PATH FH_LOCKED=1 FH_LOCAL_ROOT=$S/root FH_REMOTE_ROOT=$S/remote FH_AUTOMOVE_S=$B FH_AUTOMOVE_V=1 \
    bash $X/submit.sh automove ${2:-} 2> $S/err); rc=$?; err=$(cat $S/err); t=$(( $(date +%s) - t0 ))
}
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1: rc $rc, ${t} s, stdout '$out', stderr '$err'"; fails=1; }
cut=$R/state/exabox-conn/automove.cut
run stall-rsync
{ [ $rc = 0 ] && [ -z "$out" ] && [ $t -le 16 ] && [[ $err == *"toolkit sync got no answer"* ]] && [ "$(cat $cut)" = 1 ]; } \
  && ok "a stalled toolkit sync ends the run in ${t} s with exit 0 and no stdout" || bad "stalled toolkit sync"
run stall-ssh
{ [ $rc = 0 ] && [ -z "$out" ] && [ $t -le 16 ] && [[ $err == *"move call got no answer"* ]] && [ "$(cat $cut)" = 2 ]; } \
  && ok "a stalled move call ends the run in ${t} s with exit 0 and no stdout" || bad "stalled move call"
run cut
{ [ $rc = 0 ] && [[ $out == '{"text": "exabox auto-move: 3 runs in a row'*'"key": "exabox-automove-stalled"}' ]] \
  && grep -q "^MOVED job 4242 " $S/remote/automove.out; } \
  && ok "the 3rd cut run in a row reports the stall; the move made behind the cut call stays in the file" || bad "cut call"
B=60  # with under 10 s left a run skips the JOBS.md refresh
( exec 9>> $S/remote/automove.lock; flock 9; sleep 3 ) & holder=$!; sleep 0.5
run ok
{ [ $rc = 0 ] && [ -z "$out" ] && [ "$(cat $S/moves)" = 4242 ]; } \
  && ok "a run while an earlier one still holds automove.lock does nothing" || bad "held automove.lock"
wait $holder
run ok
{ [ $rc = 0 ] && [[ $out == *'"key": "exabox-automove-moved-4242"'*'"key": "exabox-automove-moved-4243"'* ]] \
  && [ ! -s $S/remote/automove.out ] && [ ! -e $cut ] && [ -s $R/exabox/JOBS.md ] && [[ $err == *"move call was answered"* ]]; } \
  && ok "the next run that gets through brings the kept line and its own, empties the file and refreshes JOBS.md" || bad "working run"
run ok --dry
{ [ $rc = 0 ] && [ "$out" = "job 7 (a): would move n1 -> n2" ] && [ "$(cat $S/moves)" = 4243 ]; } \
  && ok "--dry prints what would move and moves nothing" || bad "--dry"
exit $fails
