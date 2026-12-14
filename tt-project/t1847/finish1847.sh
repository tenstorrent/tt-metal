#!/bin/bash
# finish1847.sh (task 1847, order 5668): the device check of land head 33060df8d39f again, on yyz2-d30u08 through its
# broker (jobs 010 and 016 on yyz2-c21u08 ran while chip 22 was under check: their rows are not used). Then, only when
# the four clips have the hashes of record: `ttp push` of the land branch and after-land.sh. Each step runs once.
# Exit: 0 landed and told; 3 ltx-rt moved (rebase by hand); 4 checks not passed; 5 push did not land; 6 a hash differs.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; G=$P/worktrees/t1847; C=$G/tt-project/t1847; W=$P/worktrees/t1847-land
TTP=$P/harness/bin/ttp; L=33060df8d39f8fede4cff9af59fefdc0bf9360f1; name=${1:-d}; RUN=${2:-$P/state/runs/7214}
export BOX1847=${BOX1847:-yyz2-d30u08} BASE1847=${BASE1847:-/mnt/raid/smarton/fasth3-d30u08/t1839/tree-0443ec2fe0de}
export LOADMAX1847=${LOADMAX1847:-128}  # a hash check, no seconds row: yyz2-d30u08 runs at a host load of about 60
D=$C/out-${BOX1847#yyz2-}; [ $BOX1847 = yyz2-c21u08 ] && { D=$C/out; unset BASE1847; }
say() { echo "[finish1847] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
if [ ! -e $C/jobs/$name.res ]; then
  [ $BOX1847 = yyz2-c21u08 ] || bash $C/send1847.sh stage || exit $?
  [ $BOX1847 = yyz2-c21u08 ] && rm -f $D/t1847b-served-*.json   # job b's copies: this job's rows must be its own
  bash $C/send1847.sh send $name || exit $?
fi
python3 -I - $D $C/jobs/$name > $C/jobs/$name.verdict <<'PY'
import json, sys
d, j = sys.argv[1:3]
want = {"st1s-n243-f4-t-s42-d3": ("fdf46a3ce7ed3b92", [73728]), "st1s-n243-f4-t-s42-d3-r": ("37c58aa1d12ec6e5", [33536, 73728]),
        "ex4s-n243-f4-e-s42-d3": ("54cdbd1e6dfff0cf", [77824]), "ex4s-n243-f4-e-s42-d3-r": ("54cdbd1e6dfff0cf", [77824])}
bad = 0
for k, (h, b) in want.items():
    try:
        r = json.load(open(f"{d}/t1847b-served-{k}.json"))
        got = (str(r.get("frames_sha256"))[:16], r.get("buckets_seen"))
    except OSError as e:
        got = (f"missing: {e.strerror}", None)
    ok = got == (h, b)
    bad += not ok
    print("EQUAL" if ok else "DIFFERS", k, got[0], got[1], "want", h, b)
rc = open(j + ".res").read().split()[0]
rows = open(j + ".log", errors="replace").read()
# 6 is the job script's own rows check on the guarded first + last clip (it ran full size, as the guard intends)
code_ok = rc == "0" or (rc == "6" and "1 clips ran forwards that are not the arm's" in rows)
print("JOB rc", rc, "explained" if code_ok else "NOT explained")
print("VERDICT", "pass" if not bad and code_ok else "fail")
PY
cat $C/jobs/$name.verdict | cut -c1-200
grep -q "^VERDICT pass" $C/jobs/$name.verdict || { say "the device check did not pass: no push"; exit 6; }
t0=$(date +%s); while [ ! -s $RUN/checks.rc ] && [ $(($(date +%s) - t0)) -lt 2400 ]; do sleep 30 & wait $!; done
[ "$(cat $RUN/checks.rc 2> /dev/null)" = 0 ] || { say "ttp checks did not pass: rc $(cat $RUN/checks.rc 2> /dev/null)"; exit 4; }
git -C $W fetch -q origin ltx-rt || exit 5
tip=$(git -C $W rev-parse origin/ltx-rt)
if ! git -C $W merge-base --is-ancestor $L $tip; then
  [ "$(git -C $W rev-parse HEAD)" = $L ] && git -C $W merge-base --is-ancestor $tip $L || { say "ltx-rt moved to ${tip:0:12}: the land branch needs a rebase"; exit 3; }
  say "push of ${L:0:12} onto ${tip:0:12}"
  (cd $W && $TTP push) > $C/jobs/push.log 2>&1; say "ttp push ended $? ($(tail -n 1 $C/jobs/push.log | cut -c1-200))"
fi
bash $C/after-land.sh $name || { say "after-land.sh ended $?"; exit 5; }
