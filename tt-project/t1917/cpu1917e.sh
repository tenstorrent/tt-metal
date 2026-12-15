#!/bin/bash
# cpu1917e.sh: task 1917 row R5, a copy of cpu1917.sh for REQ=eros: on a Beanfield CPU host, forward 1 of the small pass
# of the ErosMax stream recipe with the authors' Diffusers MiniMax-H3 code, by tt-project/t1917/ref1917e.py: v1t.safetensors
# (ComfyUI comfy_pruned layout) in the authors' transformer, no adapter, 896x512, first + last (fl2va), 5 sigma points,
# shift 12 / 3, stopped after forward 1. Same `nice -n 19 taskset -c $CPUS env -i ... python -I` call as cpu1917.sh.
# Host CPUs only: no device is opened, nothing is reset, no credential is read or written.
#
# Environment (all seven are required):
#   T        the rig folder on the box, under /mnt/raid/smarton/ (e.g. /mnt/raid/smarton/fasth3-d35u02/cpu1917)
#   OUT      name of this run's folder under T (no slash)
#   CPUS     taskset list (e.g. 40-63)      THREADS  torch threads (e.g. 24)
#   DTYPE    float32 | bfloat16: the transformer's number format (the AdaLN linears and the table stay float32;
#            every other part float32, no autocast)
#   REQ      eros (the only one)
#   FRAMES   243 (under 120 the pipeline's 5 s lower limit is lifted)
# Optional: LANE (a folder with models/minimax-h3 and models/v1; default /mnt/raid/smarton/fasth3-d35u02),
#   V1T (default $LANE/models/v1/v1t.safetensors; must be 40,222,982,712 bytes with the sha256 below: hashed once, then
#   a stamp in T/sums/v1t.ok keyed on path, size and mtime), VENV (an existing venv built from the same
#   requirements-ref.txt; none is built then), TEXT_STATE (a text-state.pt of the SAME request: prompt, pictures, size,
#   PROMPT_PICTURES; the text stage is skipped: the bfloat16 run takes the float32 run's), SEED (42), PROMPT, FIRST,
#   LAST (files; defaults in/eros/prompt.txt in/eros/first.png in/eros/last.png; the pictures may be the 1344x768
#   canvas ones: the authors' resize step brings them to 896x512), PROMPT_PICTURES (0, the default: text-only prompt,
#   the served recipe; 1: both pictures in the prompt), STOP_AFTER (1: forwards to run), VSHIFT (12), ASHIFT (3),
#   NEED_GB, NEED_TEXT_GB, CAP_GB.
# Staged under T by the caller: bin/{ref1917e.py, anchor1542.py, cpu1917e.sh, convert_comfy_minimax_h3.py (the tree's
#   file at commit c1386094baad, sha256 checked here), requirements-ref.txt, modular_model_index.json, SHA256SUMS.h3
#   (the whole /home/smarton/models/minimax-h3/SHA256SUMS)}, in/..., optionally MANIFEST.sha256.
# Written: T/OUT/text-state.pt, embeds.pt (the prompt embeddings as a plain float32 tensor), forward00.pt (x, v, xa,
#   va, timestep; the file to watch), v1t-keys.json, record.json, DONE.
# It resumes: a relaunch reads saved forwards back and goes on from the last block checkpoint inside a forward.
# A file T/stop pauses every run of this rig after its next saved state (exit 75). No guard process is started.
# Exit: 0 done; 75 paused by T/stop; 2 bad environment; 3-8 a set-up refusal; 9 the run is done but embeds.pt is
#   not; 10 the run ended with 0 and wrote no DONE; else the run's own code.
set -uo pipefail
T=${T:?the rig folder}; OUTN=${OUT:?the run folder name}; CPUS=${CPUS:?}; THREADS=${THREADS:?}
DT=${DTYPE:?float32 or bfloat16}; REQ=${REQ:?eros}; FRAMES=${FRAMES:?}
L=${LANE:-/mnt/raid/smarton/fasth3-d35u02}   # the device lane's folder: its weights are read, never written
V1T=${V1T:-$L/models/v1/v1t.safetensors}; PP=${PROMPT_PICTURES:-0}; STOP_AFTER=${STOP_AFTER:-1}
V1T_SHA=204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b; V1T_BYTES=40222982712
CONV=$T/bin/convert_comfy_minimax_h3.py   # the tree's own file at commit c1386094baad
CONV_SHA=f6bb8cc2cb084f24d07a9ee7512f7b577ae55664d92ee62fa905cc3a74ebfc7a
export PATH=/usr/local/bin:/usr/bin:/bin
say() { echo "[1917 $OUTN $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/*/*|/mnt/raid/smarton/fasth3-*|/home/smarton/fasth3-t1917*) ;; *) say "STOP: T is $T, not a folder under /mnt/raid/smarton/ (or /home/smarton/fasth3-t1917 on yyz2-d26u08)"; exit 2 ;; esac
case $T in *[[:space:]]*|*..*) say "STOP: T has a space or .. in it"; exit 2 ;; esac
case $OUTN in ""|*/*|.*|*[[:space:]]*) say "STOP: OUT must be a plain folder name"; exit 2 ;; esac
case $DT in float32|bfloat16) ;; *) say "STOP: DTYPE $DT is not float32 or bfloat16"; exit 2 ;; esac
case $FRAMES in ""|*[!0-9]*) say "STOP: FRAMES $FRAMES is not a number"; exit 2 ;; esac
case $THREADS in ""|*[!0-9]*) say "STOP: THREADS $THREADS is not a number"; exit 2 ;; esac
case $PP in 0|1) ;; *) say "STOP: PROMPT_PICTURES $PP is not 0 or 1"; exit 2 ;; esac
case $STOP_AFTER in ""|*[!0-9]*) say "STOP: STOP_AFTER $STOP_AFTER is not a number"; exit 2 ;; esac
case $V1T in /*) ;; *) say "STOP: V1T $V1T is not an absolute path"; exit 2 ;; esac
case $V1T in *[[:space:]]*) say "STOP: V1T has a space in it"; exit 2 ;; esac
case $REQ in
  eros) WF=fl; TPART=transformer; SEED=${SEED:-42}
        PROMPT=${PROMPT:-$T/in/eros/prompt.txt}; FIRST=${FIRST:-$T/in/eros/first.png}; LAST=${LAST:-$T/in/eros/last.png}
        FKEY=any ;;       # the fl2va text state does not hold the frame count
  *) say "STOP: REQ $REQ is not eros (cpu1917.sh runs lxr and fl)"; exit 2 ;;
esac
O=$T/$OUTN; D=$T/dl-minimax-h3; M=$L/models/minimax-h3; CAP_GB=${CAP_GB:-220}
for f in $T/bin/ref1917e.py $T/bin/anchor1542.py $T/bin/modular_model_index.json $T/bin/SHA256SUMS.h3 $CONV \
  $PROMPT $FIRST $LAST; do
  [ -s $f ] || { say "STOP: $f is missing or empty"; exit 3; }
done
taskset -c $CPUS true 2>/dev/null || { say "STOP: this box does not have CPUs $CPUS"; exit 6; }
mkdir -p $T/home $T/run $T/model $T/sums $T/text $O || { say "STOP: cannot make folders under $T"; exit 3; }
cd $T/run || exit 3
[ -e $O/DONE ] && { say "already done: $(head -c 80 $O/DONE)"; exit 0; }
exec 9> $O/lock; flock -n 9 || { say "STOP: another launch holds $O/lock"; exit 8; }
[ -e $T/stop ] && { say "the stop file $T/stop is here (a pause): not starting"; exit 75; }
# The text state is shared by the runs of one request (float32 and bfloat16, every frame count).
KEY=$( { echo "$REQ $FKEY 896x512 pp$PP"; cat $PROMPT $FIRST $LAST; } | sha256sum | cut -c1-12 )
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
vers=$(nice -n 19 $E OMP_NUM_THREADS=2 $V/bin/python -I -c "import torch, diffusers, safetensors
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3Blocks
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3TextEncoderStep
print('torch', torch.__version__, 'diffusers', diffusers.__version__, 'safetensors', safetensors.__version__)" 2>&1 | tail -n 1)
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
# The converter: the tree's own file, by hash. v1t: size first, then sha256 once (40 GB); the stamp holds the hash,
# the size, the mtime and the resolved path, so a rerun on the same file does not hash again.
got=$(sha256sum $CONV | cut -d' ' -f1)
[ "$got" = $CONV_SHA ] || { say "STOP: $CONV hashes to $got, not the tree's file at c1386094baad ($CONV_SHA)"; exit 3; }
[ -r $V1T ] || { say "STOP: V1T $V1T is missing or not readable"; exit 5; }
VR=$(readlink -f $V1T); VB=$(stat -Lc %s $V1T); VM=$(stat -Lc %Y $V1T)
[ "$VB" = $V1T_BYTES ] || { say "STOP: $V1T has $VB bytes, not $V1T_BYTES"; exit 5; }
STAMP="$V1T_SHA $V1T_BYTES $VM $VR"
if [ "$(cat $T/sums/v1t.ok 2>/dev/null)" != "$STAMP" ]; then
  say "v1t: hashing $VR (40 GB, once per file)"
  got=$(nice -n 19 taskset -c $CPUS sha256sum $VR | cut -d' ' -f1)
  [ "$got" = $V1T_SHA ] || { say "STOP: $V1T hashes to $got, not $V1T_SHA"; exit 5; }
  echo "$STAMP" > $T/sums/v1t.tmp && mv $T/sums/v1t.tmp $T/sums/v1t.ok
fi
say "v1t: $VR, $VB bytes, sha256 ${V1T_SHA:0:16} (stamp $T/sums/v1t.ok)"
flock -u 8; exec 8>&-

# ---- the runs ----
if [ -z "${NEED_GB:-}" ]; then  # estimates, no run of this rig is on record: the base transformer is loaded first in
  case $DT in                   # float32 (about 129 GB) whatever DTYPE says; v1t then takes 80 GB (float32) or 40 GB
    float32) NEED_GB=160 ;;
    *) NEED_GB=140 ;;
  esac
fi
avail() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
RUN="nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $V/bin/python -I $T/bin/ref1917e.py"
ARGS="--prompt-file $PROMPT --model $T/model --v1t $VR --converter $CONV --seed $SEED --height 512 --width 896 --num-frames $FRAMES --first $FIRST --last $LAST --workflow $WF --prompt-pictures $PP --our-noise 0 --stop-after-forward $STOP_AFTER --transformer-dtype $DT --lx-shift ${VSHIFT:-12} --audio-shift ${ASHIFT:-3} --cap-gb $CAP_GB --threads $THREADS --stop-file $T/stop"
[ $FRAMES -lt 120 ] && ARGS="$ARGS --lift-min-duration"
CH=""
trap '[ -n "$CH" ] && kill -TERM $CH 2>/dev/null' TERM INT
py() {  # the python runs as a child so that its end is seen here; a TERM of this script is passed on to it
  $RUN "$@" & CH=$!
  echo $CH > $O/pid; wait $CH; local rc=$?
  while kill -0 $CH 2>/dev/null; do wait $CH; rc=$?; done
  CH=""; return $rc
}
hostname -s > $O/node
echo "task 1917 (FastH3): CPU-only run $OUTN ($REQ, 896x512, $FRAMES frames, $DT), CPUs $CPUS, $THREADS threads, nice 19, launcher pid $$, since $(date -u +%FT%TZ). To pause it: touch $T/stop" > $T/CLAIM-$OUTN.txt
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
say "run: $REQ (v1t), $DT, 896x512, stops after forward $STOP_AFTER, prompt pictures $PP, $FRAMES frames, seed $SEED, CPUs $CPUS, $THREADS threads, nice 19, ${a} GB available; saved forwards: $(ls $O/forward??.pt 2>/dev/null | wc -l)"
py --stage run --out $O $ARGS; rc=$?
if [ $rc = 75 ]; then say "paused by the stop file after a saved state: a relaunch goes on"; exit 75; fi
[ $rc = 0 ] || { say "FAILED: the render ended with $rc; saved forwards: $(ls $O/forward??.pt 2>/dev/null | wc -l)"; exit $rc; }
[ -e $O/DONE ] || { say "FAILED: the render ended with 0 and wrote no DONE"; exit 10; }
[ $EMB = 0 ] || { say "the render is done; embeds.pt is not written"; exit 9; }
say "done: $(ls $O/forward??.pt 2>/dev/null | wc -l) forwards saved ($(head -c 80 $O/DONE)); $O/record.json"
exit 0
