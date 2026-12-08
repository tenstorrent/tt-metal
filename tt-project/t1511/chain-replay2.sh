#!/bin/bash
# chain-replay2.sh: once the tree build of 7ccb188ff397 (factory half of the Float32-slot fix) has ended, make a
# build copy with the kernel files of 5bb37b9e52db, lint the job and submit spec-replay2.txt once through chain_job
# (blx04 broker, 600 s, preemptable), wait for its end and print its RESULT rows. Relaunch the same command after a
# reboot: the job id is kept in replay2.state.
set -u
D=$(cd "$(dirname "$0")" && pwd); W=$(cd "$D/../.." && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
R=${T1511_BUILD_RUN:-$P/state/runs/5834}; B=/home/smarton/fasth3/data/builds/7ccb188ff397; H=5bb37b9e52db
L=/home/smarton/fasth3/data/t1511/lazybuild-$H; O=/home/smarton/fasth3/data/t1511/out/replay2
K=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute
say() { echo "$(date '+%F %T') $*"; }
say "waiting for the build lock $B.lock"
flock $B.lock true
n=0; while [ ! -s $R/build1511f1.rc ] && [ $n -lt 24 ]; do sleep 5; n=$((n + 1)); done
rc=$(cat $R/build1511f1.rc 2>/dev/null)
[ "$rc" = 0 ] && [ -d $B/build_Release/lib ] || { say "build did not end clean (rc='$rc'): see $B.log"; tail -5 $B.log | cut -c1-300; exit 3; }
if [ ! -d $L ]; then
  rm -rf $L.new; cp -a --reflink=auto $B $L.new && mv $L.new $L || { say "build copy failed"; exit 4; }
fi
for f in compute_streaming.hpp sdpa_streaming_common.hpp; do
  git -C $W show $H:$K/$f > $L/$K/$f.new && mv $L/$K/$f.new $L/$K/$f || { say "kernel file $f not written"; exit 4; }
done
say "build copy $L ready: $(cd $L/$K && sha256sum compute_streaming.hpp sdpa_streaming_common.hpp | cut -c1-12 | tr '\n' ' ')"
$P/harness/templates/device-lint.sh g15blx04 --timeout 600 --cold 300 t1511 bash $D/run-replay.sh $L $O || { rc=$?; say "device-lint refused (rc=$rc)"; exit $rc; }
source $P/harness/templates/chain/chainlib.sh
CHAIN_STATE=$D/replay2.state; CHAIN_LOG=$D/replay2.chain.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
rc=0; chain_job replay2.1 $D/blx04-submit.sh $D/spec-replay2.txt < /dev/null || rc=$?
say "replay2 job=${CHAIN_JOB_ID:-} status=${CHAIN_JOB_STATUS:-} exit=${CHAIN_JOB_EXIT:-} chain_rc=$rc test_rc=$(cat $O/rc 2>/dev/null)"
grep -a "^RESULT\| passed\| failed\|Error\|FATAL" $O/test.log 2>/dev/null | cut -c1-400 | tail -30
exit $rc
