#!/bin/bash
# t1598, box side (f202): venv, import check, weights by link or fetch, sha256 checks. CPU and disk only, at nice 19:
# opens no device. Works only inside the lane folder it lies in; reads sulphur's files only where `link` is told to.
# Usage: box1598.sh venv | check | fetch flash|base | link <list under in/> <sulphur's folder> <folder under the lane> [@base]
#        | sha <list under in/> <folder under the lane> <marker> [@base]
set -uo pipefail
T=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd -P) || exit 2
[ -s $T/lane.env ] || { echo "box1598: $T is not the lane folder (no lane.env)"; exit 2; }
. $T/lane.env
[ "$(hostname -s)" = "$HOST_S" ] || { echo "box1598: this is $(hostname -s), not f202"; exit 2; }
B=$T/build-$BUILD; W=$T/tree-${SHA:0:12}
# no taskset: an ssh session of ours on f202 is already kept to CPUs 16-31,48-63 (nproc 32), off the serving worker's
LOW="nice -n 19 ionice -c3"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
BASE_RE='  \./(text_encoder|vae|audio_vae|processor|tokenizer|scheduler|audio_scheduler)/|  \./(model_index|modular_model_index)\.json$'
mkdir -p $T/home $T/tmp
case ${1:?venv, check, fetch, link or sha} in
venv)
  [ -e $T/DONE-venv ] && { echo "venv: already done"; exit 0; }
  rm -rf $T/venv
  $LOW $CLEAN uv venv -q --python /usr/bin/python3.10 $T/venv || exit 3
  $LOW $CLEAN UV_CACHE_DIR=$T/uv-cache uv pip install -q --python $T/venv/bin/python --no-deps \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r $T/in/req.txt || exit 4
  $T/venv/bin/python -I -c 'import torch, numpy, pytest; print("VENV_OK torch", torch.__version__)' && touch $T/DONE-venv
  ;;
check)
  # the import check opens no device: TT_VISIBLE_DEVICES is set empty for it
  mkdir -p $T/tmp/check/jit
  $LOW env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 TT_VISIBLE_DEVICES= \
    W=$W B=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/tmp/check/jit \
    $T/venv/bin/python -I -B $T/bin/imp.py > $T/tmp/check/imp.log 2>&1
  rc=$?; grep -a IMPORT_OK $T/tmp/check/imp.log | cut -c1-200 || tail -n 12 $T/tmp/check/imp.log | cut -c1-240
  [ $rc = 0 ] && grep -aq IMPORT_OK $T/tmp/check/imp.log && touch $T/DONE-check
  exit $rc
  ;;
fetch)
  # Weights from public Hugging Face with no token (own HF_HOME, implicit token off): the files blx04's sha256 lists name.
  [ -e $T/DONE-venv ] || { echo "fetch: no venv yet"; exit 3; }
  HFENV="$CLEAN HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1"
  case ${2:?flash or base} in
  flash) REPO=VideoRebirthAI/hyperflow-h3-flash; D=$T/models/flash; L=$T/in/SHA256SUMS.flash; RE=. ;;
  base) REPO=MiniMaxAI/MiniMax-H3; D=$T/models/minimax-h3; L=$T/in/SHA256SUMS.minimax-h3; RE=$BASE_RE ;;
  *) echo "fetch flash or base"; exit 2 ;;
  esac
  mkdir -p $D $T/hf-home
  INC=(); while read -r _ f; do [ -e "$D/${f#./}" ] || INC+=(--include "${f#./}"); done < <(grep -E -- "$RE" $L)
  [ ${#INC[@]} -ge 2 ] || { echo "FETCH_END $2: every file of the list is there already"; exit 0; }
  $LOW $HFENV $T/venv/bin/hf download $REPO "${INC[@]}" --local-dir $D --max-workers 4 > $T/tmp/hf-$2.log 2>&1 \
    || echo "hf rc $?: $(tail -n 1 $T/tmp/hf-$2.log | cut -c1-200)"
  # hf's own exit code is not the judge: the sha256 check against blx04's list is
  echo "FETCH_END $2: $((${#INC[@]} / 2)) files asked, $(du -shL --exclude=.cache $D | cut -f1) in $D"
  ;;
link)
  # Weights sulphur lets us read in place (its answer to question (b)): one symlink per file of blx04's list that exists
  # there. Nothing of sulphur's is written, moved or copied; `sha` then checks the bytes through the links.
  L=$T/in/${2:?list}; SRC=${3:?the folder sulphur named}; D=$T/${4:?folder under the lane}; RE=${5:-.}
  [ "$RE" = @base ] && RE=$BASE_RE
  case $SRC in /*) ;; *) echo "link: an absolute folder"; exit 2 ;; esac
  [ -d "$SRC" ] || { echo "link: no folder $SRC"; exit 3; }
  n=0; miss=0
  while read -r _ f; do
    f=${f#./}
    [ -e "$D/$f" ] && continue
    if [ -f "$SRC/$f" ]; then mkdir -p "$(dirname "$D/$f")" && ln -s "$SRC/$f" "$D/$f" && n=$((n + 1)); else miss=$((miss + 1)); fi
  done < <(grep -E -- "$RE" $L)
  echo "LINK_END: $n files linked from $SRC, $miss of the list not there (fetch them)"
  ;;
sha)
  L=$T/in/${2:?list}; D=$T/${3:?folder}; M=$T/DONE-${4:?marker}
  [ -e $M ] && { echo "sha $4: already done"; exit 0; }
  cd $D || exit 3
  RE=${5:-.}; [ "$RE" = @base ] && RE=$BASE_RE
  F=$T/tmp/sha-$4.list; grep -E -- "$RE" $L > $F; n=$(grep -c . $F)
  [ "$n" -ge 1 ] || { echo "sha $4: no line of $2 matches"; exit 3; }
  if $LOW sha256sum -c --quiet $F; then echo "SHA_OK $4: $n files equal blx04's list"; touch $M; else echo "SHA_BAD $4"; exit 5; fi
  ;;
*) echo "venv, check, fetch, link or sha"; exit 2 ;;
esac
