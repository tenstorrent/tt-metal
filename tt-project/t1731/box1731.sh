#!/bin/bash
# t1731 (from t1588), box side (yyz2-d35u02): venv, import check, sha256 checks. CPU and disk only: opens no device, takes no lock.
# Usage: box1731.sh venv | check [tree-<12 hex> <build key>] | fetch flash|base|transformer | sha <list under in/> <folder under the lane> <marker> [regex of the list's lines]
#        | get <marker> <https://huggingface.co/... url> <sha256> <path under the lane> | ups
# Rule 4 of the box: no CPU step while a device job runs. Each mode holds $T/job.lock shared; job1731.sh takes it
# exclusive, so a step started during a job ends with 75 and a job started during a step ends with 75.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d35u02; B=$T/build-7521c0d87053; W=$T/tree-a03c58046a92
[ "$(hostname -s)" = bh-glx-803-d35u02 ] || { echo "box1731: this is $(hostname -s), not yyz2-d35u02"; exit 2; }
LOW="nice -n 19 ionice -c3 taskset -c 60-63"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
mkdir -p $T/home $T/tmp
exec 8>> $T/job.lock
flock -n -s 8 || { echo "box1731: a device job holds $T/job.lock: no CPU step now"; exit 75; }
case ${1:?venv, check, fetch, sha, get or ups} in
get)
  # one public file at a pinned commit, no token (curl sends none); the sha256 is the judge, not curl's exit code
  M=$T/DONE-${2:?marker}; U=${3:?url}; S=${4:?sha256}; F=$T/${5:?path under the lane}
  [ -e $M ] && { echo "get $2: already done"; exit 0; }
  case $U in https://huggingface.co/*) ;; *) echo "get: only https://huggingface.co/ urls"; exit 2 ;; esac
  case $5 in models/*) ;; *) echo "get: only under models/"; exit 2 ;; esac
  mkdir -p ${F%/*}
  if ! { [ -e $F ] && echo "$S  $F" | $LOW sha256sum -c --quiet 2> /dev/null; }; then
    $LOW $CLEAN curl -fsSL --connect-timeout 30 --speed-limit 100000 --speed-time 60 --retry 3 -C - -o $F.part "$U" \
      || echo "curl rc $?"
    echo "$S  $F.part" | $LOW sha256sum -c --quiet || { echo "GET_BAD $2: sha256 differs or no file"; rm -f $F.part; exit 5; }
    mv $F.part $F
  fi
  echo "GET_OK $2: $(stat -c %s $F) bytes, sha256 ${S:0:16}"; touch $M
  ;;
ups)
  # the two-pass latent upscaler: the public file, re-made into task 1104's checked copy (task 1452's ups1452.py)
  [ -e $T/DONE-upscaler ] && { echo "ups: already done"; exit 0; }
  [ -e $T/DONE-venv ] || { echo "ups: no venv yet"; exit 3; }
  D=$T/dl-upscaler; U=$T/models/upscaler; mkdir -p $D $U
  SRC=6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909; OURS=e45171c819d6e80b288ec10b164160632a0da661833174d5d4d1818e3defe4e9
  if ! echo "$SRC  $D/public.safetensors" | sha256sum -c --quiet 2> /dev/null; then
    $LOW $CLEAN curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 100000 --speed-time 60 -o $D/public.safetensors \
      https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/85a0187096046badc0a71ab6bd6be182ab06c0f4/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors \
      || { echo "ups: download failed"; exit 5; }
    echo "$SRC  $D/public.safetensors" | $LOW sha256sum -c --quiet || { echo "ups: the public file's sha256 differs"; exit 5; }
  fi
  $LOW $CLEAN $T/venv/bin/python -I $T/bin/ups1452.py $D/public.safetensors $T/bin/ups-header.bin $U/upscaler.safetensors.new || exit 5
  echo "$OURS  $U/upscaler.safetensors.new" | $LOW sha256sum -c --quiet || { echo "UPS_BAD: the re-made copy's sha256 differs"; exit 5; }
  mv $U/upscaler.safetensors.new $U/upscaler.safetensors; rm -rf $D
  echo "UPS_OK $(stat -c %s $U/upscaler.safetensors) bytes, sha256 ${OURS:0:16}"; touch $T/DONE-upscaler
  ;;
venv)
  [ -e $T/DONE-venv ] && { echo "venv: already done"; exit 0; }
  rm -rf $T/venv
  $LOW $CLEAN uv venv -q --python /usr/bin/python3.10 $T/venv || exit 3
  $LOW $CLEAN UV_CACHE_DIR=$T/uv-cache uv pip install -q --python $T/venv/bin/python --no-deps \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r $T/in/req.txt || exit 4
  $T/venv/bin/python -I -c 'import torch, numpy, pytest; print("VENV_OK torch", torch.__version__)' && touch $T/DONE-venv
  ;;
check)
  # check [tree-<12 hex> <build key>]: another staged tree with a build of its own; its marker is DONE-check-<build key>
  M=DONE-check
  if [ -n "${2:-}" ]; then W=$T/$2; B=$T/build-${3:?build key}; M=DONE-check-$3; fi
  [ -s $W/COMMIT ] && [ -e $B/ttnn/ttnn/_ttnn.so ] || { echo "check: no $W/COMMIT or no $B/ttnn/ttnn/_ttnn.so"; exit 3; }
  mkdir -p $T/tmp/check/jit
  $LOW env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 TT_VISIBLE_DEVICES= \
    W=$W B=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/tmp/check/jit \
    $T/venv/bin/python -I -B $T/bin/imp.py > $T/tmp/check/imp.log 2>&1
  rc=$?; grep -a IMPORT_OK $T/tmp/check/imp.log | cut -c1-200 || tail -n 12 $T/tmp/check/imp.log | cut -c1-240
  [ $rc = 0 ] && grep -aq IMPORT_OK $T/tmp/check/imp.log && touch $T/$M
  exit $rc
  ;;
fetch)
  # Weights from public Hugging Face with no token (own HF_HOME, implicit token off): the files blx04's sha256 lists name.
  [ -e $T/DONE-venv ] || { echo "fetch: no venv yet"; exit 3; }
  HFENV="$CLEAN HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1"
  case ${2:?flash, base or transformer} in
  flash) REPO=VideoRebirthAI/hyperflow-h3-flash; D=$T/models/flash; L=$T/in/SHA256SUMS.flash; RE=. ;;
  base) REPO=MiniMaxAI/MiniMax-H3; D=$T/models/minimax-h3; L=$T/in/SHA256SUMS.minimax-h3
    RE='  \./(text_encoder|vae|audio_vae|processor|tokenizer|scheduler|audio_scheduler)/|  \./(model_index|modular_model_index)\.json$' ;;
  transformer) REPO=MiniMaxAI/MiniMax-H3; D=$T/models/minimax-h3; L=$T/in/SHA256SUMS.minimax-h3; RE='  \./transformer/' ;;
  *) echo "fetch flash, base or transformer"; exit 2 ;;
  esac
  mkdir -p $D $T/hf-home
  # a weight file with none of hf's own records beside it is a cut copy from the rate test: it goes first
  [ -d $D/.cache/huggingface ] || find $D -type f -name '*.safetensors' -delete
  INC=(); while read -r _ f; do INC+=(--include "${f#./}"); done < <(grep -E -- "$RE" $L)
  [ ${#INC[@]} -ge 2 ] || { echo "fetch $2: no line of the list matches"; exit 3; }
  # hf's own exit code is not the judge (this venv's hf ends a whole download with a click "Exit: 0" trace and rc 1):
  # the sha256 check against blx04's list is
  $LOW $HFENV $T/venv/bin/hf download $REPO "${INC[@]}" --local-dir $D --max-workers 4 > $T/tmp/hf-$2.log 2>&1 \
    || echo "hf rc $?: $(tail -n 1 $T/tmp/hf-$2.log | cut -c1-200)"
  echo "FETCH_END $2: $((${#INC[@]} / 2)) files asked, $(du -sh --exclude=.cache $D | cut -f1) in $D"
  ;;
sha)
  L=$T/in/${2:?list}; D=$T/${3:?folder}; M=$T/DONE-${4:?marker}
  [ -e $M ] && { echo "sha $4: already done"; exit 0; }
  cd $D || exit 3
  case ${5:-.} in   # a part of the list by name: a regex with brackets does not survive the ssh command line
  base) R='  \./(text_encoder|vae|audio_vae|processor|tokenizer|scheduler|audio_scheduler)/|  \./(model_index|modular_model_index)\.json$' ;;
  transformer) R='  \./transformer/' ;;
  *) R=${5:-.} ;;
  esac
  F=$T/tmp/sha-$4.list; grep -E -- "$R" $L > $F; n=$(grep -c . $F)
  [ "$n" -ge 1 ] || { echo "sha $4: no line of $2 matches"; exit 3; }
  if $LOW sha256sum -c --quiet $F; then echo "SHA_OK $4: $n files equal blx04's list"; touch $M; else echo "SHA_BAD $4"; exit 5; fi
  ;;
*) echo "venv, check, fetch, sha, get or ups"; exit 2 ;;
esac
