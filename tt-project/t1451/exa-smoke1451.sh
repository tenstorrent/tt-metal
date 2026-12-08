#!/bin/bash
# exa-smoke1451.sh: task #1451's exabox job for tt-project/exabox/submit.sh (runs inside fh-job.sbatch): the smoke of
# the exabox lane and the staging batch of its node. Two ErosMax v1.0 low-step clips of the hedgehog first+last stream
# request (case ex4, seed 44, 10 s, 1344x768, raw frames), the same requests and start noise as blx04 job 454's clips
# of task 1422 (label srv, /home/smarton/fasth3/data/t1422/out/srv on blx04):
#   srv-ex4fl-10-f4-eu-s44     one pass of 4 Euler forwards
#   srv-ex4fl-10-f3r1-2e-s44   the fast recipe: 3 small forwards + learned upscale + 1 full-size refine
# Picture rows only: no speed number is read from this job.
# Tree (FH_TREE_DIR) = t1451 (ltx-rt 9ef37adb150f). Load switches = job 454's (serving's ErosMax). Weights under
# /data/smarton/fasth3/t1451: v1/v1t.safetensors, upscaler/upscaler.safetensors; the converted leaves of this box are
# written by the job into /data/smarton/fasth3/t1451/dit_cache (T1451_CONVERT=1: no leaf of the file exists here yet).
# Kernels: the toolkit's cache of the tree (/data/smarton/fasth3/jit/t1451).
# Exit 75 = clips left (submit.sh --repeat runs it again on the same node; kept leaves, kernels and clips stay);
# exit 77 = out of time with nothing added in this job (no repeat);
# 0 = both clips kept and split for the fetch; 1 = a clip failed twice.
# --with tt-project/t1451/drive_t1451.py, cases.json, ex4-first.png, ex4-last.png.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W1=$FH_TREE_DIR; J=${SLURM_JOB_ID:-$$}; JOB_DEADLINE=$FH_DEADLINE; RUN=$FH_OUT; X=$F/t1451
PLAN=${T1451X_PLAN:-ex4fl-10-f4-eu-s44,ex4fl-10-f3r1-2e-s44}
SHA=9ef37adb150f7e27122c226bc8b5f9fa4fc021d4
for f in drive_t1451.py cases.json ex4-first.png ex4-last.png; do
  [ -r $RUN/$f ] || { echo "[t1451x] no $f in the run folder"; exit 3; }
done
for f in $X/v1/v1t.safetensors $X/upscaler/upscaler.safetensors; do
  [ -r $f ] || { echo "[t1451x] no $f"; exit 3; }
done
TMPDIR=/tmp/fh-$USER-$J; mkdir -p $RUN/home $RUN/srv $X/dit_cache $TMPDIR || exit 3
export TMPDIR HOME=$RUN/home
DRV=$W1/models/tt_dit/tests/models/minimax_h3/test_fh${J}_srv.py
trap 'rm -f $DRV; rm -rf "${TMPDIR:?}"' EXIT
trap 'exit 143' TERM INT
cd $RUN || exit 3
left() { echo $((JOB_DEADLINE - $(date +%s))); }
log() { echo "[t1451x] $*" | tee -a $RUN/exa-smoke1451.log; }
size() { find "$@" -type f -printf '%s\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%.1f G in %d files", s / 2^30, n}'; }

render() {  # 0 = the plan is kept, 75 = later, other = failed
  local h prc
  h=$(git -C $W1 rev-parse HEAD 2>/dev/null)
  [ -z "$h" ] || [ "$h" = $SHA ] || { log "the tree is at $h, not $SHA"; return 3; }
  [ "$(left)" -ge 300 ] || { log "$(left) s left: later"; return 75; }
  cp $RUN/drive_t1451.py $DRV || return 3
  (
    for k in $(env | grep -oE '^(H3|MINIMAX_H3|TT_DIT|LTX)_[A-Z0-9_]+'); do unset $k; done
    unset FH_SHARE_KERNELS; fh_h3_env $W1 || exit 3
    export H3_TRANSFORMER_FILE=$X/v1/v1t.safetensors TT_DIT_CACHE_DIR=$X/dit_cache \
      MINIMAX_H3_LOWRES_UPSCALER=$X/upscaler/upscaler.safetensors H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 \
      MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi \
      MINIMAX_H3_SDPA_MM_FIDELITY=lofi
    export T1422_ROOT=$RUN/srv T1422_LABEL=srv T1422_JOB=$J T1422_PLAN=$PLAN T1422_OPT= T1422_CASES=$RUN/cases.json \
      T1422_FRAMES=$RUN T1422_COMMIT=$SHA T1451_CONVERT=1 \
      T1422_LOAD_KEYS="H3_SOL_ATTN H3_VAE_TILE_OVERLAP MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER"
    cd $RUN/srv || exit 3
    env | grep -E '^(H3|MINIMAX_H3|TT_DIT|LTX|T1422|T1451|TT_METAL)_|^(PYTHONPATH|LD_LIBRARY_PATH)=' | sort > env.txt
    python - "$W1" <<'EOF' || exit 3
import importlib.util
import sys

import ttnn

tree = sys.argv[1]
origin = importlib.util.find_spec("models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3").origin
print("[t1451x] ttnn", ttnn.__file__, "pipeline", origin)
sys.exit(0 if ttnn.__file__.startswith(tree + "/") and origin.startswith(tree + "/") else 3)
EOF
    lf=$(left); export T1422_DEADLINE=$((JOB_DEADLINE - 90))
    timeout --foreground -k 10 $((lf - 25)) python -u -m pytest -c $W1/pytest.ini --rootdir=$W1 -sv -p no:cacheprovider \
      --timeout=$((lf - 60)) "$DRV" -k test_t1422 2>&1 | tee run.last.log | tee -a run.log
    prc=${PIPESTATUS[0]}
    if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
      [ ! -e done ] || exit 0
      echo "[t1451x] the test passed, the plan is not all kept ($(cat stopped 2>/dev/null)): later"; exit 75
    elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
      echo "[t1451x] stopped by the clock or a signal (rc $prc): later"; exit 75
    elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log \
      && ! grep -aqE '[0-9]+ error' run.last.log; then
      echo "[t1451x] cut by the test's own timeout (rc $prc): later"; exit 75
    fi
    echo "T1451X_PYTEST_FAIL rc=$prc"; exit 6
  ); prc=$?
  rm -f $DRV
  if [ $prc = 0 ] && ls srv/*.error > /dev/null 2>&1; then  # a clip the driver gave up on: its message is the answer
    for f in srv/*.error; do log "clip error: $(head -c 400 $f)"; mv $f $f.j$J; done
    rm -f srv/done; prc=6
  fi
  return $prc
}

phase() {  # phase <name> <command...>: 0 done, 75 later, 1 failed twice
  local p=$1 rc; shift
  [ ! -e done.$p ] || return 0
  [ ! -e fail.$p ] || return 1
  "$@"; rc=$?
  if [ $rc = 0 ]; then echo j$J > done.$p; log "phase $p done"; return 0; fi
  [ $rc != 75 ] && [ "$(left)" -ge 90 ] || { log "phase $p out of time (rc $rc)"; return 75; }
  echo "rc=$rc job=$J" >> try.$p
  [ "$(grep -c . try.$p)" -lt 2 ] || { mv try.$p fail.$p; log "phase $p FAILED twice (rc $rc)"; return 1; }
  log "phase $p failed rc=$rc: one more try"; return 75
}

parts() {  # the raw clips in pieces the fetch takes (it skips files over 300 MB), with the sums to join them by
  local f b
  [ "$(left)" -ge 120 ] || return 75
  rm -rf parts.tmp; mkdir -p parts.tmp || return 3
  for f in srv/*.yuv; do
    b=$(basename $f)
    split -b 190m -d $f parts.tmp/$b.part || return 3
  done
  ( cd srv && sha256sum *.yuv ) > parts.tmp/clips.sha256 || return 3
  ( cd parts.tmp && sha256sum *.part* ) > parts.tmp/parts.sha256 || return 3
  rm -rf parts; mv parts.tmp parts
}

# What this job has added so far: clips, forwards, weight leaves and kernels. A job that runs out of time having added
# none of them (out of time in the weight load, nothing kept) ends with exit 77, so submit.sh --repeat does not run it
# again: the load seconds are then reported instead (coordinator, 17:45 PST 12-07).
prog() { echo "$(ls srv/*.yuv 2>/dev/null | wc -l) $(find . -maxdepth 2 -name progress.jsonl -exec cat {} + 2>/dev/null | wc -l) $(find $X/dit_cache $F/jit/$(basename $W1) -type f 2>/dev/null | wc -l)"; }
P0=$(prog)
log "job $J node $(hostname -s) plan $PLAN tree $W1 left $(left) s leaves $(size $X/dit_cache) kernels $(size $F/jit/$(basename $W1))"
phase render render; rc=$?
[ $rc != 0 ] || { phase parts parts; rc=$?; }
if [ $rc = 75 ] && [ "$(prog)" = "$P0" ]; then
  log "job $J ran out of time and added no clip, forward, leaf or kernel (clips, forwards, files: $P0): exit 77, no repeat"; rc=77
fi
log "job $J rc=$rc clips $(ls srv/*.yuv 2>/dev/null | wc -l) records $(ls srv/srv-*.json 2>/dev/null | wc -l) leaves $(size $X/dit_cache) kernels $(size $F/jit/$(basename $W1)) left $(left) s"
for f in srv/srv-*.json; do
  [ -r "$f" ] || continue
  log "$(python - "$f" <<'EOF'
import json
import sys

r = json.load(open(sys.argv[1]))
q = r.get("request", r)
n = [(d.get("video") or "")[:16] for d in q.get("noise_sha256", r.get("noise_sha256", []))]
print(r.get("name"), "crc32", r.get("crc32"), "latent", str(r.get("latent_sha256"))[:16], "noise", n)
EOF
)"
done
echo "T1451X_EXIT=$rc"; exit $rc
