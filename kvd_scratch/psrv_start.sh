#!/bin/bash
# start the presend experiment server on the carve (background); requests: psrv_req.sh
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
D=$S/psrv; rm -rf $D; mkdir -p $D
SPARSE_MLA_KV_DISPATCH_LANES=1 KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR PRESEND_SERVER_DIR=$D PRESEND_TOPK_DIR=$S/topk_carve   $S/kvd_run_mesh.sh carve psrv.log models/demos/deepseek_v3_d_p/tests/sparse_mla/test_zz_presend_server_scratch.py -s --tb=short
