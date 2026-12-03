#!/usr/bin/env bash
# sweep.sh <tag> <case> [<case> ...]: one A/B process per case (stock, base = the op, dm = recommended DM decode
# forced on). Cases: production ids or the synthetic keys below. Lines go to logs/<tag>.txt.
HERE=/localdev/pmilojevic/campaign/bh-lb-18/slots/chip2/ttnn/ttnn/operations/g6_to_layout/perf_experiments/bf8b_dm_decode
tag=$1; shift
DM=${DM_SWEEP_KNOBS:-'"DM_DECODE_MAX_LIVE_DATUMS":1073741824,"DM_DECODE_R3":true,"DM_DECODE_IMPL":3,"DM_DECODE_DST":2'}
declare -A SYN=(
  [h2]='{"shape":[1,1,2,256],"layout":"BLOCK","grid":[[[0,0],[7,0]]],"shard":[32,32],"out":"L1"}'
  [h4]='{"shape":[1,1,4,256],"layout":"BLOCK","grid":[[[0,0],[7,0]]],"shard":[32,32],"out":"L1"}'
  [h8]='{"shape":[1,1,8,256],"layout":"BLOCK","grid":[[[0,0],[7,0]]],"shard":[32,32],"out":"L1"}'
  [h16]='{"shape":[1,1,16,256],"layout":"BLOCK","grid":[[[0,0],[7,0]]],"shard":[32,32],"out":"L1"}'
  [h32]='{"shape":[1,1,32,256],"layout":"BLOCK","grid":[[[0,0],[7,0]]],"shard":[32,32],"out":"L1"}'
  [w1024]='{"shape":[1,1,1,1024],"layout":"BLOCK","grid":[[[0,0],[7,0]]],"shard":[32,128],"out":"L1"}'
)
for c in "$@"; do
  case_spec=${SYN[$c]:-$c}
  echo "## $c $case_spec" | tee -a $HERE/logs/$tag.txt
  DM_CASE="$case_spec" DM_VARIANTS='[{"name":"base","pd":"op"},{"name":"dm","knobs":{'"$DM"'}}]' \
    $HERE/ab.sh ${tag}_$c | tee -a $HERE/logs/$tag.txt
done
