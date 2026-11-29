#!/bin/bash
# (re)start the split server on kvd-strip with KVD_STATS + DPRINT on chip 0; usage: stats_server.sh <mesh> [topk dir]
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
mesh=$1; tk=${2:-$S/topk_dumps}
[[ -f $S/splitq/ready ]] && pgrep -f -u $USER "test_zz_split_server_scratch" > /dev/null && timeout 120 $S/split_req.sh $S/stop.json > /dev/null && sleep 8
rm -f $S/splitq/ready $S/splitq/req_* $S/kvd_dprint.txt $S/split_server.log
(env W=/home/pjosipovic/tt-metal-worktrees/kvd-strip ${NOSTATS:-KVD_STATS=1 TT_METAL_DPRINT_CORES=all TT_METAL_DPRINT_CHIPS=${DPCHIPS:-0} TT_METAL_DPRINT_RISCVS=BR,NC TT_METAL_DPRINT_FILE=$S/kvd_dprint.txt} TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SPARSE_MLA_REAL_DATA_4X4=1 SPLIT_SERVER_DIR=$S/splitq SPLIT_TOPK_DIR=$tk $S/kvd_run_mesh.sh $mesh split_server.log models/demos/deepseek_v3_d_p/tests/sparse_mla/test_zz_split_server_scratch.py -s --tb=short > /dev/null 2>&1 &)
for i in $(seq 300); do [[ -f $S/splitq/ready ]] && break; grep -q EXIT= $S/split_server.log 2>/dev/null && { echo SERVER_DIED; exit 1; }; sleep 2; done
echo READY
