#!/bin/bash
# Decode-bucket served gates (doc/AB_buckets.md): served_check at max_num_seqs 8 and 32 with buckets on, every bucket
# change switching with HYST=1 (unset: the generator default), speed at 1 / 8 / max users. Run under tools/devjob.sh:
#   PRIO=1 SNAPSHOT=1 tools/devjob.sh bk_serve 3600 bash models/autoports/qwen_qwen4_35b_a3b/tools/bk_serve.sh
# Env: LEGS ("8 32"), BK8 / BK32 (QWEN4_DECODE_BUCKETS of each leg, "auto" = 1, 2, 4, 8, 16 below max), HYST,
# POOL32 (262144: A's pin 294912 less the bucket stacks' 1.54 GB, which a pinned pool does not deduct)
HERE=$(cd "$(dirname "$0")" && pwd)
TAG=${TAG:-bk}
RC=0
for B in ${LEGS:-8 32}; do
  if [ "$B" = 32 ]; then BK=${BK32:-auto}; export QWEN4_KV_POOL_TOKENS=${POOL32:-262144}; EXTRA="--extra-conc 8";
  else BK=${BK8:-auto}; unset QWEN4_KV_POOL_TOKENS; EXTRA=""; fi
  echo "=== B=$B buckets $BK hyst ${HYST:-default} load $(cut -d' ' -f1-3 /proc/loadavg)"
  [ -n "$HYST" ] && export QWEN4_BUCKET_HYST=$HYST
  QWEN4_DECODE_BUCKETS=$BK MAXSEQS=$B SERVED_CHECK=1 CHECK_ARGS="$EXTRA" \
    OUT=/home/ubuntu/bringup/serve_logs/${TAG}_b${B}_$(date -u +%Y%m%dT%H%M) \
    bash "$HERE/serve_run.sh" --profile qwen4 || RC=1
done
exit $RC
