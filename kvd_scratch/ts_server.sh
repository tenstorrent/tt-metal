#!/bin/bash
# start the kvd test server: ts_server.sh <fabric> [mesh 8x4|carve|stage]; env passes through
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
fab=${1:-torus_xy}; mesh=${2:-8x4}
rm -f $S/tsq/ready $S/tsq/req_* $S/ts_server.log
(env W=/home/pjosipovic/tt-metal-worktrees/kvd-strip KVD_TS_DIR=$S/tsq KVD_FABRIC=$fab LOGURU_LEVEL=WARNING $S/kvd_run_mesh.sh $mesh ts_server.log tests/nightly/blackhole/sdpa/test_zz_kvd_testserver.py -s --tb=short > /dev/null 2>&1 &)
for i in $(seq 300); do [[ -f $S/tsq/ready ]] && { echo READY; exit 0; }; grep -q EXIT= $S/ts_server.log 2>/dev/null && { echo SERVER_DIED; grep -m3 "SKIP\|Error" $S/ts_server.log; exit 1; }; sleep 1; done
