#!/bin/bash
# t1597, box side (f201 = om-f2-gbh01, TYO2): venv, weights from Hugging Face (no login, no token), sha256 checks
# against blx04's lists, import check. CPU and disk only: opens no device, takes no lock, writes only under the lane
# folder. All at nice 19, idle io class, CPUs 56-63 (the box is shared with Quad's runs and sulphur's serving set-up).
# Usage: box1597.sh venv | check | fetch flash|base|transformer | sha <list under in/> <folder under the lane> <marker> [base|transformer|regex]
#        box1597.sh weights   (fetch + sha of Flash, base H3 without the transformer, then the transformer)
set -uo pipefail
T=/home/smarton/fasth3-f201; B=$T/build-f1d42f712847; W=$T/tree-ba296b215de6
[ "$(hostname -s | tr A-Z a-z)" = om-f2-gbh01 ] || { echo "box1597: this is $(hostname -s), not f201"; exit 2; }
LOW="nice -n 19 ionice -c3 taskset -c 56-63"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
REB='  \./(text_encoder|vae|audio_vae|processor|tokenizer|scheduler|audio_scheduler)/|  \./(model_index|modular_model_index)\.json$'
mkdir -p $T/home $T/tmp $T/models $T/cache/jit $T/cache/dit $T/out $T/jobs || exit 3
case ${1:?venv, check, fetch, sha or weights} in
venv)
  [ -e $T/DONE-venv ] && { echo "venv: already done"; exit 0; }
  rm -rf $T/venv
  $LOW $CLEAN UV_CACHE_DIR=$T/uv-cache UV_PYTHON_DOWNLOADS=never uv venv -q --python /usr/bin/python3.10 $T/venv || exit 3
  $LOW $CLEAN UV_CACHE_DIR=$T/uv-cache uv pip install -q --python $T/venv/bin/python --no-deps \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r $T/in/req.txt || exit 4
  $T/venv/bin/python -I -c 'import torch, numpy, pytest; print("VENV_OK torch", torch.__version__)' && touch $T/DONE-venv
  ;;
check)
  # the import check: the tree and the build copy load in this venv with every device hidden (TT_VISIBLE_DEVICES empty)
  mkdir -p $T/tmp/check/jit
  $LOW env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 TT_VISIBLE_DEVICES= \
    W=$W B=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/tmp/check/jit \
    $T/venv/bin/python -I -B $T/bin/imp.py > $T/tmp/check/imp.log 2>&1
  rc=$?; grep -a IMPORT_OK $T/tmp/check/imp.log | cut -c1-200 || tail -n 12 $T/tmp/check/imp.log | cut -c1-240
  [ $rc = 0 ] && grep -aq IMPORT_OK $T/tmp/check/imp.log && touch $T/DONE-check; exit $rc
  ;;
fetch)
  [ -e $T/DONE-venv ] || { echo "fetch: no venv yet"; exit 3; }
  HFENV="$CLEAN HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1"
  case ${2:?flash, base or transformer} in
  flash) REPO=VideoRebirthAI/hyperflow-h3-flash; D=$T/models/flash; L=$T/in/SHA256SUMS.flash; RE=. ;;
  base) REPO=MiniMaxAI/MiniMax-H3; D=$T/models/minimax-h3; L=$T/in/SHA256SUMS.minimax-h3; RE=$REB ;;
  transformer) REPO=MiniMaxAI/MiniMax-H3; D=$T/models/minimax-h3; L=$T/in/SHA256SUMS.minimax-h3; RE='  \./transformer/' ;;
  *) echo "flash, base or transformer"; exit 2 ;;
  esac
  mkdir -p $D $T/hf-home
  INC=(); while read -r _ f; do INC+=(--include "${f#./}"); done < <(grep -E -- "$RE" $L)
  [ ${#INC[@]} -ge 2 ] || { echo "fetch $2: no line of the list matches"; exit 3; }
  # hf's own exit code is not the judge (it can end a whole download with rc 1): the sha256 check is
  $LOW $HFENV $T/venv/bin/hf download $REPO "${INC[@]}" --local-dir $D --max-workers 4 > $T/tmp/hf-$2.log 2>&1 \
    || echo "hf rc $?: $(tail -n 1 $T/tmp/hf-$2.log | cut -c1-200)"
  echo "FETCH_END $2: $((${#INC[@]} / 2)) files asked, $(du -sh --exclude=.cache $D | cut -f1) in $D"
  ;;
sha)
  L=$T/in/${2:?list}; D=$T/${3:?folder}; M=$T/DONE-${4:?marker}
  [ -e $M ] && { echo "sha $4: already done"; exit 0; }
  cd $D || exit 3
  case ${5:-.} in base) R=$REB ;; transformer) R='  \./transformer/' ;; *) R=${5:-.} ;; esac
  F=$T/tmp/sha-$4.list; grep -E -- "$R" $L > $F; n=$(grep -c . $F)
  [ "$n" -ge 1 ] || { echo "sha $4: no line of $2 matches"; exit 3; }
  if $LOW sha256sum -c --quiet $F; then echo "SHA_OK $4: $n files equal blx04's list"; touch $M; else echo "SHA_BAD $4"; exit 5; fi
  ;;
weights)
  ME=$T/bin/box1597.sh
  for k in flash base transformer; do
    case $k in flash) A="SHA256SUMS.flash models/flash flash" ;; *) A="SHA256SUMS.minimax-h3 models/minimax-h3 $k $k" ;; esac
    [ -e $T/DONE-$k ] || $ME fetch $k
    # the two index files of base H3 are blx04's copies (in/h3-index), as on the earlier lanes
    [ $k = base ] && cp -f $T/in/h3-index/model_index.json $T/in/h3-index/modular_model_index.json $T/models/minimax-h3/
    $ME sha $A || echo "WEIGHTS_FAIL $k"
  done
  echo "WEIGHTS_END $(ls $T | grep '^DONE-' | tr '\n' ' ')"
  [ -e $T/DONE-flash ] && [ -e $T/DONE-base ] && [ -e $T/DONE-transformer ]
  ;;
*) echo "venv, check, fetch, sha or weights"; exit 2 ;;
esac
