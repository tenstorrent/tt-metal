#!/bin/bash
# t1594, box side (yyz2-d26u08): venv, the tip's checkout and its build on this box, weights from Hugging Face, sha256
# checks, import check. CPU and disk only: opens no device, takes no lock. Builds on CPUs 16-39, copies on 12-15, all at
# nice 19 (CPUs 40-63 are left to task 1495's reference render).
# Usage: box1594.sh venv | src | build | check | fetch flash|base|transformer | sha <list under in/> <folder under the lane> <marker> [regex]
#        box1594.sh all      (venv, then src + build beside the fetches and their sha checks, then check)
set -uo pipefail
T=/home/smarton/fasth3-d26u08; W=$T/tt-metal; B=$W; SHA=ba296b215de653fbed0076d0a75e3e1915e176db
[ "$(hostname -s)" = bh-glx-803-d26u08 ] || { echo "box1594: this is $(hostname -s), not yyz2-d26u08"; exit 2; }
LOW="nice -n 19 ionice -c3 taskset -c 12-15"
BLD="nice -n 19 ionice -c3 taskset -c 16-39"; NB=24
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0"
case ${1:?venv, src, build, check, fetch, sha or all} in
all)
  ME=$T/bin/box1594.sh
  $ME venv || { echo "ALL_FAIL venv"; exit 3; }
  ( $ME src && $ME build; echo "build side rc $?" ) > $T/tmp/all-build.log 2>&1 &
  $ME fetch flash; $ME sha SHA256SUMS.flash models/flash flash
  $ME fetch base
  $ME sha SHA256SUMS.minimax-h3 models/minimax-h3 base '  \./(text_encoder|vae|audio_vae|processor|tokenizer|scheduler|audio_scheduler)/|  \./(model_index|modular_model_index)\.json$'
  $ME fetch transformer; $ME sha SHA256SUMS.minimax-h3 models/minimax-h3 transformer '  \./transformer/'
  wait; cat $T/tmp/all-build.log | tail -n 6 | cut -c1-240
  $ME check
  echo "ALL_END $(ls $T | grep '^DONE-' | tr '\n' ' ')"
  [ -e $T/DONE-check ] && [ -e $T/DONE-flash ] && [ -e $T/DONE-base ] && [ -e $T/DONE-transformer ]
  ;;
src)
  # the tip from public GitHub (no login): one commit deep, with its submodules; the checkout's HEAD is the judge
  [ -e $T/DONE-src ] && { echo "src: already done"; exit 0; }
  mkdir -p $W && cd $W || exit 3
  G="$LOW $CLEAN git"
  [ -d .git ] || $G init -q . || exit 3
  $G fetch -q --depth 1 https://github.com/tenstorrent/tt-metal.git $SHA > $T/tmp/src.log 2>&1 || { tail -n 3 $T/tmp/src.log; exit 4; }
  $G -c advice.detachedHead=false checkout -q --detach FETCH_HEAD >> $T/tmp/src.log 2>&1 || { tail -n 3 $T/tmp/src.log; exit 4; }
  $G submodule update -q --init --recursive --depth 1 >> $T/tmp/src.log 2>&1 || { tail -n 3 $T/tmp/src.log; exit 5; }
  [ "$($G rev-parse HEAD)" = $SHA ] || { echo "src: HEAD is not $SHA"; exit 6; }
  echo $SHA > $W/COMMIT; echo "SRC_OK $SHA, $(du -sh $W | cut -f1)"; touch $T/DONE-src
  ;;
build)
  # the tree's own build script, as blx04's fasth3-build runs it (ccache on, Release, clang-20), in place
  [ -e $T/DONE-build ] && { echo "build: already done"; exit 0; }
  [ -e $T/DONE-src ] || { echo "build: no checkout yet"; exit 3; }
  cd $W || exit 3; mkdir -p $T/ccache
  $BLD $CLEAN CCACHE_DIR=$T/ccache CMAKE_BUILD_PARALLEL_LEVEL=$NB MAKEFLAGS=-j$NB ./build_metal.sh --enable-ccache > $T/tmp/build.log 2>&1
  rc=$?
  if [ $rc = 0 ] && ls $W/ttnn/ttnn/_ttnn*.so > /dev/null 2>&1 && [ -d $W/build_Release/lib ]; then
    echo "BUILD_OK $(ls $W/ttnn/ttnn/ | grep -c '_ttnn') _ttnn, $(ls $W/build_Release/lib | wc -l) libs, $(du -sh $W | cut -f1)"; touch $T/DONE-build
  else
    echo "BUILD_FAIL rc $rc"; grep -anE 'error|Error|FAILED' $T/tmp/build.log | head -n 5 | cut -c1-300; tail -n 20 $T/tmp/build.log | cut -c1-300; exit 7
  fi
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
  # blx04's two index files (the list holds their sha256), sent with the small stage
  [ $2 != base ] || cp $T/in/h3-index/model_index.json $T/in/h3-index/modular_model_index.json $D/
  echo "FETCH_END $2: $((${#INC[@]} / 2)) files asked, $(du -sh --exclude=.cache $D | cut -f1) in $D"
  ;;
sha)
  L=$T/in/${2:?list}; D=$T/${3:?folder}; M=$T/DONE-${4:?marker}
  [ -e $M ] && { echo "sha $4: already done"; exit 0; }
  cd $D || exit 3
  F=$T/tmp/sha-$4.list; grep -E -- "${5:-.}" $L > $F; n=$(grep -c . $F)
  [ "$n" -ge 1 ] || { echo "sha $4: no line of $2 matches"; exit 3; }
  if $LOW sha256sum -c --quiet $F; then echo "SHA_OK $4: $n files equal blx04's list"; touch $M; else echo "SHA_BAD $4"; exit 5; fi
  ;;
*) echo "venv, src, build, check, fetch, sha or all"; exit 2 ;;
esac
