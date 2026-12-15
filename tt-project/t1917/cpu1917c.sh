#!/bin/bash
# cpu1917.sh: on a Beanfield CPU host, one CPU run of the authors' Diffusers MiniMax-H3 code with a LightX2V adapter
# (task 1917), by tt-project/t1917/ref1917.py. Modeled on tt-project/t1542/bean/job1542.sh: same venv build, same
# `nice -n 19 taskset -c $CPUS env -i ... python -I` call. Host CPUs only: no device is opened, nothing is reset,
# no credential is read or written (a weights fetch, when one is needed, is tokenless).
#
# Environment (all seven are required):
#   T        the rig folder on the box, under /mnt/raid/smarton/ (e.g. /mnt/raid/smarton/fasth3-c21u08/cpu1917)
#   OUT      name of this run's folder under T (no slash)
#   CPUS     taskset list (e.g. 40-63)      THREADS  torch threads (e.g. 24)
#   DTYPE    float32 | bfloat16: the transformer's number format (every other part float32, no autocast)
#   REQ      lxr: task 1542's request (ref2va, anchored first + last, adapter ref2v 4step v1.0, seed 44, noise by seeds)
#            fl:  plain first + last (fl2va, image / last_image, adapter fl2v 4step v1.3, seed 42, our tree's draw order)
#   FRAMES   243 or 107 (under 120 the pipeline's 5 s lower limit is lifted)
# Optional: LANE (a folder with models/minimax-h3 and models/lightx2v-h3-turbo; default /mnt/raid/smarton/fasth3-c21u08),
#   VENV (an existing venv built from the same requirements-ref.txt; none is built then), TEXT_STATE (a text-state.pt of
#   the SAME request: prompt, pictures, size, and for lxr the frame count; the text stage is skipped), SEED, PROMPT,
#   FIRST, LAST (files; defaults in/ex4-prompt.txt in/anchor-first.png in/anchor-last.png for lxr, in/fl/prompt.txt
#   in/fl/first.jpg in/fl/last.jpg for fl), NOISE_DIR (fl: noise1446.py's files, must equal the draws), NEED_GB,
#   NEED_TEXT_GB, CAP_GB.
# Staged under T by the caller: bin/{ref1917.py, anchor1542.py, cpu1917.sh, requirements-ref.txt,
#   modular_model_index.json, SHA256SUMS.h3 (the whole /home/smarton/models/minimax-h3/SHA256SUMS), SHA256SUMS.lx (the
#   whole /home/smarton/models/lightx2v-h3-turbo/SHA256SUMS)}, in/..., optionally dl-lx/<adapter> and MANIFEST.sha256.
# Written: T/OUT/forwardNN.pt after each forward (the file to watch: T/OUT/forward??.pt), final-latent-video.pt,
#   embeds.pt (the prompt embeddings as a plain float32 tensor), record.json, DONE.
# It resumes: a relaunch reads saved forwards back and goes on from the last block checkpoint inside a forward.
# A file T/stop pauses every run of this rig after its next saved state (exit 75). No guard process is started.
# Exit: 0 done; 75 paused by T/stop; 2 bad environment; 3-8 a set-up refusal; 9 the render is done but embeds.pt is
#   not; 10 the render ended with 0 and wrote no DONE; else the render's own code.
set -uo pipefail
T=${T:?the rig folder}; OUTN=${OUT:?the run folder name}; CPUS=${CPUS:?}; THREADS=${THREADS:?}
DT=${DTYPE:?float32 or bfloat16}; REQ=${REQ:?lxr or fl}; FRAMES=${FRAMES:?}
L=${LANE:-/mnt/raid/smarton/fasth3-c21u08}   # the device lane's folder: its weights are read, never written
export PATH=/usr/local/bin:/usr/bin:/bin
say() { echo "[1917 $OUTN $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/*/*|/mnt/raid/smarton/fasth3-*|/home/smarton/fasth3-t1917*) ;; *) say "STOP: T is $T, not a folder under /mnt/raid/smarton/ (or /home/smarton/fasth3-t1917 on yyz2-d26u08)"; exit 2 ;; esac
case $T in *[[:space:]]*|*..*) say "STOP: T has a space or .. in it"; exit 2 ;; esac
case $OUTN in ""|*/*|.*|*[[:space:]]*) say "STOP: OUT must be a plain folder name"; exit 2 ;; esac
case $DT in float32|bfloat16) ;; *) say "STOP: DTYPE $DT is not float32 or bfloat16"; exit 2 ;; esac
case $FRAMES in ""|*[!0-9]*) say "STOP: FRAMES $FRAMES is not a number"; exit 2 ;; esac
case $THREADS in ""|*[!0-9]*) say "STOP: THREADS $THREADS is not a number"; exit 2 ;; esac
case $REQ in
  lxr) WF=ref2va; TPART=transformer_ref; LX=minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors; SEED=${SEED:-44}
       PROMPT=${PROMPT:-$T/in/ex4-prompt.txt}; FIRST=${FIRST:-$T/in/anchor-first.png}; LAST=${LAST:-$T/in/anchor-last.png}
       FKEY=$FRAMES ;;   # the ref2va text state holds the frame count
  fl)  WF=fl; TPART=transformer; LX=minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors; SEED=${SEED:-42}
       PROMPT=${PROMPT:-$T/in/fl/prompt.txt}; FIRST=${FIRST:-$T/in/fl/first.jpg}; LAST=${LAST:-$T/in/fl/last.jpg}
       FKEY=any ;;       # the fl2va text state does not
  *) say "STOP: REQ $REQ is not lxr or fl"; exit 2 ;;
esac
O=$T/$OUTN; D=$T/dl-minimax-h3; M=$L/models/minimax-h3; CAP_GB=${CAP_GB:-220}
for f in $T/bin/ref1917c.py $T/bin/anchor1542.py $T/bin/modular_model_index.json $T/bin/SHA256SUMS.h3 $T/bin/SHA256SUMS.lx \
  $PROMPT $FIRST $LAST; do
  [ -s $f ] || { say "STOP: $f is missing or empty"; exit 3; }
done
taskset -c $CPUS true 2>/dev/null || { say "STOP: this box does not have CPUs $CPUS"; exit 6; }
mkdir -p $T/home $T/run $T/model $T/sums $T/text $O || { say "STOP: cannot make folders under $T"; exit 3; }
cd $T/run || exit 3
[ -e $O/DONE ] && { say "already done: $(head -c 80 $O/DONE)"; exit 0; }
exec 9> $O/lock; flock -n 9 || { say "STOP: another launch holds $O/lock"; exit 8; }
[ -e $T/stop ] && { say "the stop file $T/stop is here (a pause): not starting"; exit 75; }
# The text state is shared by the runs of one request (float32 and bfloat16, and for fl every frame count).
KEY=$( { echo "$REQ $FKEY 1344x768"; cat $PROMPT $FIRST $LAST; } | sha256sum | cut -c1-12 )
TS=$T/text/$REQ-$KEY
NEEDTEXT=0; [ -e $O/text-state.pt ] || [ -n "${TEXT_STATE:-}" ] || [ -e $TS/text-state.pt ] || NEEDTEXT=1

# ---- set-up, one launch at a time per rig ----
exec 8> $T/setup.lock; flock 8
if [ -e $T/MANIFEST.sha256 ] && [ ! -e $T/manifest.ok ]; then
  (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256) || { say "STOP: the staged files differ from MANIFEST.sha256"; exit 3; }
  touch $T/manifest.ok
fi
[ -e $T/MANIFEST.sha256 ] || say "no MANIFEST.sha256 in $T: the staged files are not checked"
if [ -n "${VENV:-}" ]; then
  V=$VENV; [ -x $V/bin/python ] || { say "STOP: VENV $V has no bin/python"; exit 4; }
else
  V=$T/venv
  if [ ! -e $T/venv.ok ]; then
    [ -s $T/bin/requirements-ref.txt ] || { say "STOP: $T/bin/requirements-ref.txt is missing"; exit 4; }
    UV=$(command -v uv || true); for u in $HOME/.local/bin/uv $HOME/.cargo/bin/uv; do [ -z "$UV" ] && [ -x $u ] && UV=$u; done
    export UV_CACHE_DIR=$T/uv-cache UV_PYTHON_INSTALL_DIR=$T/uv-python; rm -rf $T/venv
    if [ -n "$UV" ]; then
      PYV=3.10; [ -x /usr/bin/python3.10 ] && PYV=/usr/bin/python3.10
      nice -n 19 $UV venv --python $PYV $T/venv && nice -n 19 $UV pip install --python $T/venv/bin/python \
        --no-deps --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
        -r $T/bin/requirements-ref.txt || { say "STOP: the venv build (uv) failed"; exit 4; }
    else
      nice -n 19 /usr/bin/python3.10 -m venv $T/venv && PIP_CACHE_DIR=$T/pip-cache nice -n 19 $T/venv/bin/pip install -q \
        --no-deps --extra-index-url https://download.pytorch.org/whl/cpu \
        -r $T/bin/requirements-ref.txt || { say "STOP: no uv here and the venv build with python3.10 -m venv failed"; exit 4; }
    fi
    touch $T/venv.ok
  fi
fi
E="env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8"
vers=$(nice -n 19 $E OMP_NUM_THREADS=2 $V/bin/python -I -c "import torch, diffusers, peft, safetensors
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3Blocks
print('torch', torch.__version__, 'diffusers', diffusers.__version__, 'peft', peft.__version__)" 2>&1 | tail -n 1)
case $vers in torch*) say "venv $V: $vers" ;; *) say "STOP: the venv $V does not import the authors' code: $vers"; exit 4 ;; esac

# The weights: a copy that hashes to the list is linked (the lane's, then an earlier fetch into T); else a tokenless fetch.
have() {  # have ROOT PART: ROOT's copy of PART hashes to the list
  [ -e $1/$2 ] && (cd $1 && nice -n 19 sha256sum -c --quiet $T/sums/$2) >> $T/sums/$2.log 2>&1
}
PARTS="audio_scheduler audio_vae processor scheduler tokenizer vae $TPART model_index.json"
[ $NEEDTEXT = 1 ] && PARTS="$PARTS text_encoder"
FETCH=""
for p in $PARTS; do
  [ -e $T/sums/$p.ok ] && [ -e $T/model/$p ] && continue
  grep -E "  \./$p(/|\$)" $T/bin/SHA256SUMS.h3 > $T/sums/$p
  [ -s $T/sums/$p ] || { say "STOP: SHA256SUMS.h3 has no line for $p"; exit 5; }
  if have $M $p; then ln -sfn $M/$p $T/model/$p; touch $T/sums/$p.ok; say "$p: the lane's copy hashes to the list ($(grep -c . $T/sums/$p) files)"
  elif have $D $p; then ln -sfn $D/$p $T/model/$p; touch $T/sums/$p.ok; say "$p: the copy in $D hashes to the list"
  else FETCH="$FETCH $p"; fi
done
H="$E HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1"
if [ -n "$FETCH" ]; then  # the whole set is about 140 GB; 100 GB of the disk stays free
  say "absent or different in the lane:$FETCH: fetching into $D"
  [ "$(df -BG --output=avail $T | tail -n 1 | tr -dc 0-9)" -ge 250 ] || { say "STOP: under 250 GB free on the disk of $T: no fetch of$FETCH"; exit 6; }
  inc=(); for p in $FETCH; do case $p in model_index.json) inc+=(--include "$p") ;; *) inc+=(--include "$p/*") ;; esac; done
  ok=0; for try in 1 2 3 4 5; do
    nice -n 19 $H $V/bin/hf download MiniMaxAI/MiniMax-H3 "${inc[@]}" --local-dir $D && { ok=1; break; }
    sleep 30
  done
  [ $ok = 1 ] || { say "STOP: the fetch of$FETCH failed"; exit 5; }
  for p in $FETCH; do
    have $D $p || { say "STOP: the fetched $p differs from the list ($T/sums/$p.log)"; exit 5; }
    ln -sfn $D/$p $T/model/$p; touch $T/sums/$p.ok
  done
fi
cmp -s $T/bin/modular_model_index.json $T/model/modular_model_index.json || cp $T/bin/modular_model_index.json $T/model/
WL=$T/weights-$REQ.safetensors
if [ ! -e $T/sums/$LX.ok ] || [ ! -e $WL ]; then
  grep -E "  $LX\$" $T/bin/SHA256SUMS.lx > $T/sums/$LX
  [ -s $T/sums/$LX ] || { say "STOP: SHA256SUMS.lx has no line for $LX"; exit 5; }
  W=""
  for w in $L/models/lightx2v-h3-turbo $T/dl-lx; do
    [ -z "$W" ] && have $w $LX && W=$w
  done
  if [ -z "$W" ]; then
    W=$T/dl-lx; say "adapter $LX: in neither the lane nor $W: fetching (1.4 GB)"
    [ "$(df -BG --output=avail $T | tail -n 1 | tr -dc 0-9)" -ge 20 ] || { say "STOP: under 20 GB free on the disk of $T: no fetch"; exit 6; }
    ok=0; for try in 1 2 3 4 5; do
      nice -n 19 $H $V/bin/hf download lightx2v/Minimax-h3-Turbo --include $LX --local-dir $W && { ok=1; break; }
      sleep 30
    done
    [ $ok = 1 ] && have $W $LX || { say "STOP: the adapter $LX could not be fetched or differs from the list"; exit 5; }
  fi
  ln -sfn $W/$LX $WL; touch $T/sums/$LX.ok; say "adapter: $W/$LX hashes to the list"
fi
flock -u 8; exec 8>&-

# ---- the runs ----
if [ -z "${NEED_GB:-}" ]; then  # on record: float32 243 frames peaks at 166 to 174 GB; the other three are estimates
  case $DT in
    float32) NEED_GB=160; [ $FRAMES -ge 200 ] && NEED_GB=200 ;;
    *) NEED_GB=100; [ $FRAMES -ge 200 ] && NEED_GB=130 ;;
  esac
fi
avail() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
RUN="nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $V/bin/python -I $T/bin/ref1917c.py"
ARGS="--prompt-file $PROMPT --model $T/model --weights $WL --seed $SEED --height 768 --width 1344 --num-frames $FRAMES --first $FIRST --last $LAST --workflow $WF --transformer-dtype $DT --lx-shift ${VSHIFT:-12} --audio-shift ${ASHIFT:-3} --cap-gb $CAP_GB --threads $THREADS --stop-file $T/stop"
[ $FRAMES -lt 120 ] && ARGS="$ARGS --lift-min-duration"
[ -n "${ADOPT:-}" ] && ARGS="$ARGS --adopt-saved-input $ADOPT"   # cpu1917c.sh: a run moved to another box (ref1917c.py)
[ $REQ = lxr ] && [ $SEED = 44 ] && [ $FRAMES = 243 ] && [ -e $T/in/arm.json ] && ARGS="$ARGS --arm-json $T/in/arm.json"
[ $REQ = fl ] && [ -n "${NOISE_DIR:-}" ] && ARGS="$ARGS --noise-dir $NOISE_DIR"
[ -n "${STOP_AFTER:-}" ] && ARGS="$ARGS --stop-after-forward $STOP_AFTER"  # e.g. 1: forward 1 only (fl243); the run then ends with no DONE (exit 10)
CH=""
trap '[ -n "$CH" ] && kill -TERM $CH 2>/dev/null' TERM INT
py() {  # the python runs as a child so that its end is seen here; a TERM of this script is passed on to it
  $RUN "$@" & CH=$!
  echo $CH > $O/pid; wait $CH; local rc=$?
  while kill -0 $CH 2>/dev/null; do wait $CH; rc=$?; done
  CH=""; return $rc
}
hostname -s > $O/node
echo "task 1917 (FastH3): CPU-only render $OUTN ($REQ, $FRAMES frames, $DT), CPUs $CPUS, $THREADS threads, nice 19, launcher pid $$, since $(date -u +%FT%TZ). To pause it: touch $T/stop" > $T/CLAIM-$OUTN.txt
if [ ! -e $O/text-state.pt ]; then
  if [ -n "${TEXT_STATE:-}" ]; then
    [ -s "$TEXT_STATE" ] || { say "STOP: TEXT_STATE $TEXT_STATE is missing or empty"; exit 3; }
    say "text state: copied from $TEXT_STATE (the caller's word that it is this request's)"
    cp "$TEXT_STATE" $O/text-state.tmp && mv $O/text-state.tmp $O/text-state.pt || { say "STOP: the copy failed"; exit 7; }
  else
    mkdir -p $TS; exec 7> $TS/lock; flock 7   # a launch of the same request may be in its text stage: wait for it
    if [ ! -e $TS/text-state.pt ]; then
      a=$(avail); need=${NEED_TEXT_GB:-200}
      [ "$a" -ge "$need" ] || { say "STOP: ${a} GB of memory available, under the $need GB the text stage needs (peak 187 GB on record)"; exit 6; }
      say "text stage into $TS: CPUs $CPUS, $THREADS threads, nice 19, ${a} GB available"
      py --stage text --out $TS $ARGS; rc=$?
      [ $rc = 0 ] && [ -e $TS/text-state.pt ] || { say "STOP: the text stage ended with $rc and wrote no text-state.pt"; [ $rc = 0 ] && rc=7; exit $rc; }
    fi
    flock -u 7; exec 7>&-
    cp $TS/text-state.pt $O/text-state.tmp && mv $O/text-state.tmp $O/text-state.pt || { say "STOP: the copy of the text state failed"; exit 7; }
    [ -e $TS/text.json ] && cp $TS/text.json $O/text.json
  fi
  [ -e $T/stop ] && { say "the stop file is here after the text stage: leaving"; exit 75; }
fi
EMB=0
if [ ! -e $O/embeds.pt ]; then
  py --stage embeds --out $O; rc=$?
  [ $rc = 0 ] && [ -e $O/embeds.pt ] || { EMB=1; say "the embeds stage ended with $rc and wrote no embeds.pt; the render goes on"; }
fi
a=$(avail)
[ "$a" -ge "$NEED_GB" ] || { say "STOP: ${a} GB of memory available, under the $NEED_GB GB this render is given"; exit 6; }
say "render: $REQ, $DT, 4 forwards, $FRAMES frames, seed $SEED, CPUs $CPUS, $THREADS threads, nice 19, ${a} GB available; saved forwards: $(ls $O/forward??.pt 2>/dev/null | wc -l)"
py --stage run --out $O $ARGS; rc=$?
if [ $rc = 75 ]; then say "paused by the stop file after a saved state: a relaunch goes on"; exit 75; fi
[ $rc = 0 ] || { say "FAILED: the render ended with $rc; saved forwards: $(ls $O/forward??.pt 2>/dev/null | wc -l)"; exit $rc; }
[ -e $O/DONE ] || { say "FAILED: the render ended with 0 and wrote no DONE"; exit 10; }
[ $EMB = 0 ] || { say "the render is done; embeds.pt is not written"; exit 9; }
say "done: $(ls $O/forward??.pt 2>/dev/null | wc -l) forwards, $O/final-latent-video.pt"
exit 0
