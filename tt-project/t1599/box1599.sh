#!/bin/bash
# t1599, box side (f302 = OM-F3-GBH02, a TYO2 serving box): venv, import check, weight links or fetch, sha256 checks.
# CPU and disk only, inside the lane folder only: opens no device and submits nothing. Sulphur's files are read
# (and linked to, where sulphur said so), never changed. The lane folder is the one this script was staged into.
# Usage: box1599.sh venv | check | link flash|base|transformer|adapters <sulphur's folder> | fetch flash|base|transformer
#        | sha <list under in/> <folder under the lane> <marker> [@base|@transformer]
set -uo pipefail
T=$(dirname "$(dirname "$(readlink -f "$0")")"); B=$T/build-f1d42f712847; W=$T/tree-ba296b215de6
[ "$(hostname -s)" = OM-F3-GBH02 ] || { echo "box1599: this is $(hostname -s), not f302"; exit 2; }
[ -s $T/LANE ] && [ "$(cat $T/LANE)" = "$T" ] || { echo "box1599: $T is not the lane folder (its LANE file does not name it)"; exit 2; }
LOW="nice -n 19 ionice -c3"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
BASE_RE='  \./(text_encoder|vae|audio_vae|processor|tokenizer|scheduler|audio_scheduler)/|  \./(model_index|modular_model_index)\.json$'
part() {  # sets D (folder), L (blx04's sha256 list) and RE (the list's lines) for one weight set
  case $1 in
  flash) REPO=VideoRebirthAI/hyperflow-h3-flash; D=$T/models/flash; L=$T/in/SHA256SUMS.flash; RE=. ;;
  base) REPO=MiniMaxAI/MiniMax-H3; D=$T/models/minimax-h3; L=$T/in/SHA256SUMS.minimax-h3; RE=$BASE_RE ;;
  transformer) REPO=MiniMaxAI/MiniMax-H3; D=$T/models/minimax-h3; L=$T/in/SHA256SUMS.minimax-h3; RE='  \./transformer/' ;;
  adapters) REPO=; D=$T/models/lightx2v-h3-turbo; L=$T/in/SHA256SUMS.adapters; RE=. ;;
  *) echo "flash, base, transformer or adapters"; exit 2 ;;
  esac
}
mkdir -p $T/home $T/tmp
case ${1:?venv, check, link, fetch or sha} in
venv)
  [ -e $T/DONE-venv ] && { echo "venv: already done"; exit 0; }
  rm -rf $T/venv
  $LOW $CLEAN uv venv -q --python /usr/bin/python3.10 $T/venv || exit 3
  $LOW $CLEAN UV_CACHE_DIR=$T/uv-cache uv pip install -q --python $T/venv/bin/python --no-deps \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r $T/in/req.txt || exit 4
  $T/venv/bin/python -I -c 'import torch, numpy, pytest; print("VENV_OK torch", torch.__version__)' && touch $T/DONE-venv
  ;;
check)
  # the import check opens no device: TT_VISIBLE_DEVICES is empty for it
  mkdir -p $T/tmp/check/jit
  $LOW env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 TT_VISIBLE_DEVICES= \
    W=$W B=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/tmp/check/jit \
    $T/venv/bin/python -I -B $T/bin/imp.py > $T/tmp/check/imp.log 2>&1
  rc=$?; grep -a IMPORT_OK $T/tmp/check/imp.log | cut -c1-200 || tail -n 12 $T/tmp/check/imp.log | cut -c1-240
  [ $rc = 0 ] && grep -aq IMPORT_OK $T/tmp/check/imp.log && touch $T/DONE-check
  exit $rc
  ;;
link)
  # Weights sulphur lets us read in place: one symlink in the lane folder per top-level entry blx04's list names.
  # Nothing of sulphur's is written; the sha256 check (`sha`) still judges what the links point at.
  part "${2:?flash, base, transformer or adapters}"
  SRC="${3:?the folder of sulphur to link to}"   # no apostrophe in this word: one here made the branch run on into fetch (run 6116)
  case $SRC in *..*) echo "link: no .. in the folder"; exit 2 ;; /mnt/sulphur/*) ;; *) echo "link: a folder under /mnt/sulphur"; exit 2 ;; esac
  [ -d $SRC ] || { echo "link $2: no folder $SRC"; exit 3; }
  mkdir -p $D; n=0
  for top in $(grep -E -- "$RE" $L | awk '{print $2}' | sed 's|^\./||' | cut -d/ -f1 | sort -u); do
    [ -e $SRC/$top ] || { echo "link $2: $SRC/$top is not there"; exit 3; }
    if [ -e $D/$top ] && [ ! -L $D/$top ]; then echo "link $2: $D/$top is a real file or folder: left as it is"; continue; fi
    ln -sfn $SRC/$top $D/$top; n=$((n + 1))
  done
  echo "LINK_END $2: $n links in $D to $SRC"
  ;;
fetch)
  # Weights from public Hugging Face with no token (own HF_HOME, implicit token off): the files blx04's sha256 lists name.
  [ -e $T/DONE-venv ] || { echo "fetch: no venv yet"; exit 3; }
  HFENV="$CLEAN HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1"
  part "${2:?flash, base or transformer}"; [ -n "$REPO" ] || { echo "fetch flash, base or transformer"; exit 2; }
  mkdir -p $D $T/hf-home
  INC=(); while read -r _ f; do
    f=${f#./}; [ -L $D/${f%%/*} ] && { echo "fetch $2: $D/${f%%/*} is a link to sulphur's copy: nothing fetched into it"; exit 3; }
    INC+=(--include "$f")
  done < <(grep -E -- "$RE" $L)
  [ ${#INC[@]} -ge 2 ] || { echo "fetch $2: no line of the list matches"; exit 3; }
  $LOW $HFENV $T/venv/bin/hf download $REPO "${INC[@]}" --local-dir $D --max-workers 4 > $T/tmp/hf-$2.log 2>&1 \
    || echo "hf rc $?: $(tail -n 1 $T/tmp/hf-$2.log | cut -c1-200)"
  # hf's own exit code is not the judge (this venv's hf ends a whole download with a click "Exit: 0" trace and rc 1):
  # the sha256 check against blx04's list is
  echo "FETCH_END $2: $((${#INC[@]} / 2)) files asked, $(du -shL --exclude=.cache $D | cut -f1) in $D"
  ;;
sha)
  L=$T/in/${2:?list}; D=$T/${3:?folder}; M=$T/DONE-${4:?marker}
  [ -e $M ] && { echo "sha $4: already done"; exit 0; }
  cd $D || exit 3
  RE=${5:-.}   # @base and @transformer name the line sets here: a regex with ( and | does not survive the ssh command line
  case $RE in @base) RE=$BASE_RE ;; @transformer) RE='  \./transformer/' ;; esac
  F=$T/tmp/sha-$4.list; grep -E -- "$RE" $L > $F; n=$(grep -c . $F)
  [ "$n" -ge 1 ] || { echo "sha $4: no line of $2 matches"; exit 3; }
  if $LOW sha256sum -c --quiet $F; then echo "SHA_OK $4: $n files equal blx04's list"; touch $M; else echo "SHA_BAD $4"; exit 5; fi
  ;;
*) echo "venv, check, link, fetch or sha"; exit 2 ;;
esac
