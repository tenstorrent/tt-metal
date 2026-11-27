#!/bin/bash
# t800 run 2: test of build by copy (--share-build) and the kernel cache per build key (FH_SHARE_KERNELS=1) on
# a new tree (t800a, build key bb82109aee38). The first submit (03:27 PST 11-27) was cut by a local timeout
# while the login node still synced the tree: wait for that sync (pid 2391287) to end, drop the empty run
# folder it left, then submit once. The run's name (or FAILED: why) goes to tt-project/t800/run2.run.
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t800; S=$T/run2.run
[ ! -s $S ] || { echo "[run2] already submitted: $(cat $S)"; exit 0; }
x() { timeout 100 tt-project/harness/bin/ttp lock exabox -- /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn ssh "$1"; }
o=
for i in $(seq 1 40); do
  o=$(x 'ps -o args= -p 2391287 2>/dev/null | grep -c "fh-sync.sh t800a"; true' 2>/dev/null | tail -1)
  [ "$o" = 0 ] && break
  echo "[run2 $(date -u +%T)] the login node still syncs t800a (${o:-no answer})"; sleep 30
done
[ "$o" = 0 ] || { echo "FAILED: the first sync of t800a did not end in 20 min" > $S; exit 1; }
x 'F=/data/smarton/fasth3; rmdir $F/runs/t800-share-1127T112716 2>/dev/null; ls -d $F/runs/t800-share-* 2>/dev/null; echo "want: $(tr "\n" " " < $F/trees/.t800a.want 2>/dev/null)"; git -C $F/trees/t800a rev-parse HEAD 2>&1 | head -1'
out=$(tt-project/exabox/submit.sh tt-project/worktrees/t800a tt-project/exabox/jobs/h3-batch.sh \
  --with tt-project/exabox/jobs/test_fh_batch.py --share-build --env FH_SHARE_KERNELS=1 --env FH_BATCH_ARMS=dense \
  --env FH_BATCH_SEEDS=0 --env FH_BATCH_REPS=2 --node auto --time 10 --repeat 2 --name t800-share \
  --purpose "t800 test on a new tree: build by copy (no build job) and the kernel cache per build key" 2>&1); rc=$?
echo "$out"
run=$(grep -oE 't800-share-[0-9]+T[0-9]+' <<<"$out" | head -1)
if [ $rc = 0 ] && [ -n "$run" ]; then echo "$run" > $S; else echo "FAILED: submit rc=$rc $run" > $S; fi
echo "[run2 $(date -u +%T)] $(cat $S)"
exit $rc
