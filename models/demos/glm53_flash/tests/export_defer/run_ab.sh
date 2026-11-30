#!/bin/bash
# GLM53F_EXPORT_DEFER A/B (tt-blaze G53F-0326 follow-up), run from host 29 against a FREE prefill galaxy H (default 30:
# the live stack's prefill runner must be DOWN -- the script refuses while any process holds H's chips). One runner
# process with GLM53F_EXPORT_DEFER=1 + the per-prompt switch (driver.py writes the arm before each prompt):
#   D  bytes: crc32 of every byte the export writes, sync (today's _export) vs split vs hold, same prompts
#   T  timing: sync vs hold interleaved, AB_ROUNDS rounds of 16 / 8 / 3(+ragged) / 1-chunk prompts
#   A  an aborted burst under hold (no last chunk): must drain at the socket guard, not hang
# One model build (~29 min) + a targeted warm-up, then ~15 min of prompts. Env:
#   H, SRC (this worktree), WT (H's built tree that prefill_up.sh syncs into), PYBIN, RUN (scratch dir on H), OUT (on 29),
#   REUSE (0 = GLM53F_PREFIX_REUSE off: needed by D, repeated prompts would be skipped; 1 = the serving env incl. the
#   128 GiB host store, T only, with AB_DISTINCT=1), PHASES (default D,T,A,S), ROUNDS (default 5)
# WT's runner files are backed up and restored on exit; prefill_up.sh re-syncs SRC's live branch at the next start anyway.
set -u
H=${H:-30}; P=10.82.97.$H
SRC=${SRC:-/home/ttuser/sdawle/tt-metal-glm53fp-overhead}
WT=${WT:-/home/ttuser/sdawle/tt-metal-glm53fp-wave}; PYBIN=${PYBIN:-/home/ttuser/sdawle/tt-metal-glm53fp/python_env/bin/python}
RUN=${RUN:-/home/ttuser/sdawle/prefill_runs/defer_ab}
OUT=${OUT:-/home/ttuser/sdawle/glm53f_logs/g53f0326_defer_ab/$(date +%m%d_%H%M)}
CHUNK=${CHUNK:-12288}; MAXSEQ=${MAXSEQ:-1056768}; SERVICE=glm53f_defer_ab
REUSE=${REUSE:-0}; PHASES=${PHASES:-D,T,A,S}; ROUNDS=${ROUNDS:-5}; DISTINCT=$([ "$REUSE" = 1 ] && echo 1 || echo 0)
[ "$REUSE" = 1 ] && PHASES=${PHASES//D,/}
GP=/mnt/tt-data/sdawle/glm53f/prefill
FILES="models/demos/glm53_flash/tt/runners models/demos/common/prefill/adapter.py"
mkdir -p $OUT
log() { echo "[defer-ab] $(date +%T) $*" | tee -a $OUT/ab.log; }
R() { ssh -o BatchMode=yes -o ServerAliveInterval=30 -o LogLevel=ERROR $P "$1" < /dev/null; }

busy=$(R "sudo -n lsof /dev/tenstorrent/* 2>/dev/null | awk 'NR>1{print \$1\":\"\$2}' | sort -u | tr '\n' ' '")
[ -z "$busy" ] || { log "host $H chips are held ($busy) -- not running (take the live prefill runner down first)"; exit 1; }
log "host $H free; SRC $(git -C $SRC log --oneline -1 | cut -c1-12) ($(git -C $SRC status --short | wc -l) local change(s)), REUSE $REUSE, PHASES $PHASES, OUT $OUT"

R "rm -rf $RUN && mkdir -p $RUN/scripts && cd $WT && tar czf $RUN/wt_runner_files_backup.tgz $FILES" || { log "backup failed"; exit 1; }
restore() {
  R "[ -f $RUN/runner.pid ] && kill -0 \$(cat $RUN/runner.pid) 2>/dev/null && { kill -TERM \$(cat $RUN/runner.pid); sleep 20; kill -KILL \$(cat $RUN/runner.pid) 2>/dev/null; }; cd $WT && rm -f models/demos/glm53_flash/tt/runners/export_defer.py && tar xzf $RUN/wt_runner_files_backup.tgz && md5sum models/demos/glm53_flash/tt/runners/runtime.py" | sed 's/^/  restored /' | tee -a $OUT/ab.log
  rsync -a $P:$RUN/runner.log $P:$RUN/driver.log $P:$RUN/results.json $OUT/ 2>/dev/null
}
trap restore EXIT
for f in $FILES; do rsync -a --exclude __pycache__ $SRC/$f $P:$WT/$(dirname $f)/ || { log "sync of $f failed"; exit 1; }; done
rsync -a $SRC/models/demos/glm53_flash/tests/export_defer/ $P:$RUN/scripts/

REUSE_ENV="GLM53F_PREFIX_REUSE=0"
[ "$REUSE" = 1 ] && REUSE_ENV="GLM53F_PREFIX_REUSE=1 GLM53F_PREFIX_CKPTS=8 GLM53F_PREFIX_HOST_GB=128"
cat > $OUT/env.sh <<EOF
cd $WT
export TT_METAL_HOME=$WT TT_METAL_RUNTIME_ROOT=$WT PYTHONPATH=$WT:$WT/ttnn ARCH_NAME=blackhole HF_HOME=$GP/hf_home \\
  TT_METAL_CACHE=/dev/shm/tt-metal-cache-glm53fp-wave LOGURU_LEVEL=INFO TT_METAL_SHM_TRACKING_DISABLED=1
export PREFILL_MANIFEST=models/demos/glm53_flash/tt/runners/manifests/glm53_flash.json PREFILL_MODEL=glm53_flash \\
  PREFILL_SP=8 PREFILL_TP=4 PREFILL_NUM_LAYERS=46 PREFILL_CHUNK_SIZE=$CHUNK PREFILL_MAX_SEQ_LEN=$MAXSEQ PREFILL_NUM_USERS=1 \\
  PREFILL_H2D_SERVICE_ID=$SERVICE PREFILL_TTNN_CACHE=$GP/mesh_cache PREFILL_ENABLE_LAYER_ACK=1 \\
  PREFILL_ENABLE_MIGRATION=0 PREFILL_MIGRATION_EXPORT_TO_FILE=1 PREFILL_MIGRATION_TABLE_PATH=$RUN/glm_table.pb \\
  PREFILL_MIGRATION_DEVICE_MAP_PATH=$RUN/glm_devmap.txt GLM53F_KDA_VERSIONS=2 PREFILL_LAYER_COMPLETION_RING=/tt_defer_ab_lcr \\
  GLM53F_RUNNER_WARMUP=c$((16 * CHUNK + 777)),c$((3 * CHUNK + 5000)),4092:0 GLM53F_RUNNER_BUCKETS=512:4096,1024:8192,2048:12288
export GLM53_MESH_CACHE=$GP/mesh_cache GLM53_PARTITION_USERS=0 GLM53_PREFILL_EXPERTS=regions GLM53_REGIONS_T=6144 GLM53_PREFILL_QBLOCK=512 GLM53_MODEL_TRACE_MB=0 \\
  GLM53_REGIONS_BUF=full GLM53_REGIONS_COMBINE=fused GLM53_PREFILL_ABLOCK=2048 GLM53_CCL_GATHER_TOPOLOGY=ring GLM53_INDEXER_NO_CROP=1 \\
  GLM53_REGIONS_RANK=mm GLM53_REGIONS_UNTILIZE=used GLM53_REGIONS_SPANS=1 GLM53_INDEXER_EXPAND=custom GLM53_INDEXER_COLSPLIT=1 GLM53_KDA_CHRONO_ANCHOR=1 \\
  GLM53_PREFILL_FIXED_SHAPES=1 GLM53F_RUNNER_DRAM_GUARD_MIB=32
export $REUSE_ENV GLM53F_EXPORT_DEFER=1 GLM53F_EXPORT_DEFER_SWITCH=$RUN/switch \\
  AB_SWITCH=$RUN/switch AB_OUT=$RUN AB_RUNNER_LOG=$RUN/runner.log AB_ROUNDS=$ROUNDS AB_DISTINCT=$DISTINCT AB_PHASES=$PHASES
EOF
rsync -a $OUT/env.sh $P:$RUN/env.sh
R "rm -f /dev/shm/*${SERVICE}* /dev/shm/*defer_ab_lcr*; source $RUN/env.sh && echo sync > $RUN/switch && (setsid nohup timeout 14400 $PYBIN -m models.demos.common.prefill.runners.prefill_runner > $RUN/runner.log 2>&1 < /dev/null & echo \$! > $RUN/runner.pid); sleep 2; cat $RUN/runner.pid" | sed 's/^/  runner pid /' | tee -a $OUT/ab.log
for i in $(seq 1 240); do
  R "grep -q 'entering request loop' $RUN/runner.log" && { log "runner ready after ~$((i * 15)) s"; break; }
  R "kill -0 \$(cat $RUN/runner.pid) 2>/dev/null" || { log "runner DIED"; R "grep -h 'Error\|TT_FATAL\|TT_THROW\|Traceback' $RUN/runner.log | head -8 | cut -c1-240" | tee -a $OUT/ab.log; exit 1; }
  sleep 15
done
R "grep -q 'entering request loop' $RUN/runner.log" || { log "runner not ready after 60 min"; exit 1; }
R "grep -h 'model built\|warm-up\|EXPORT_DEFER\|defer:' $RUN/runner.log | cut -c1-240" | tee -a $OUT/ab.log
log "driver start"
R "source $RUN/env.sh && timeout 5400 systemd-run --user --scope -q -p MemoryMax=40G nice -n 19 $PYBIN $RUN/scripts/driver.py > $RUN/driver.log 2>&1; echo driver rc \$?" | tee -a $OUT/ab.log
R "grep '\[ab\]' $RUN/driver.log" | tee -a $OUT/ab.log
for i in $(seq 1 12); do R "kill -0 \$(cat $RUN/runner.pid) 2>/dev/null" || break; sleep 10; done
R "kill -0 \$(cat $RUN/runner.pid) 2>/dev/null && echo 'runner still up after the sentinel' || echo 'runner exited'; grep -c 'finish deferred' $RUN/runner.log; grep -h 'socket probe\|probe failed\|no socket probe' $RUN/runner.log | head -3 | cut -c1-200" | tee -a $OUT/ab.log
log "done"
