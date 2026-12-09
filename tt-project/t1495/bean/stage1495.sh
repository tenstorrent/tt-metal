#!/usr/bin/env bash
# Task 1495: stages the render for a Beanfield box (blx04 side; run by go1495.sh under `ttp lock <box>`).
#   stage1495.sh ARM BOX
# Small files only go over ssh: the on-box scripts of this folder, the driver ref1495.py, the upscaler code
# (tt-project/t1094/*.py, for --up-code), task 1437's pinned package list and its sha256 list of ComfyUI at the pinned
# commit, the prompt and the start picture. ComfyUI, the Python packages and the five weight files are fetched by the
# box itself (job1495.sh). No token and no key is copied. The folder may be set up already (a restart): its files of
# this list are written again and checked. With PUSH_STATE=1 (a resume on another box) the forwards that
# watch1495.sh fetched to <ARM>/state are copied to <T>/out-<ARM> and checked by sha256 there.
# Exit 2 box not reached, no /mnt/raid/smarton, or the folder holds the other arm; 3 rsync failed; 4 usage or a
# file missing here; else the remote check's code.
set -euo pipefail
ARM=${1:?arm}; A=${2:?ssh alias}
case "$ARM" in W | N) ;; *) echo "stage1495: arm W or N" >&2; exit 4 ;; esac
# a Beanfield host that machines.allowed names, never a serving box (go1495.sh's check_box decides the rest)
case "$A" in
  yyz2-c28u02 | yyz2-c28u08 | yyz2-b20u20) echo "stage1495: $A is a serving or closed box" >&2; exit 4 ;;
  # in FastH3's machine list since 12-09 (coordinator, 00:45 and 00:51 EST): no /mnt/raid, only cpu1495/ in our lane folder
  yyz2-d26u08) [ "${T1495:-}" = /home/smarton/fasth3-d26u08/cpu1495 ] || { echo "stage1495: on $A only into /home/smarton/fasth3-d26u08/cpu1495 (T1495)" >&2; exit 4; } ;;&
  yyz2-b20u08 | yyz2-c31u08 | yyz2-d27u08 | yyz2-c21u02 | yyz2-d30u20 | yyz2-d35u08 | yyz2-d26u02)
    echo "stage1495: $A is withdrawn (user message id 4245, 18:06 EST 12-08): nothing of ours goes there" >&2; exit 4 ;;
  yyz2-*) /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp config FastH3 machines.allowed 2> /dev/null | grep -q "\"$A\"" \
    || { echo "stage1495: machines.allowed does not name $A" >&2; exit 4; } ;;
  *) echo "stage1495: $A is not a Beanfield host" >&2; exit 4 ;;
esac
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1495; B=$E/bean
D=/home/smarton/fasth3/data/t1495/$ARM; T=${T1495:-/mnt/raid/smarton/fasth3-t1495}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
S=$D/stage/$A.$(date +%s)/fasth3-t1495
mkdir -p "$S"/{bin,code/t1094,in}
cp "$B/job1495.sh" "$B/boxstat1495.sh" "$B/busy1495.sh" "$B/watchdog1495.sh" "$S/bin/" || exit 4
cp "$E/ref1495.py" "$R/tt-project/t1437/requirements.txt" "$R/tt-project/t1437/comfyui.sha256" "$S/code/" || exit 4
cp "$R"/tt-project/t1094/*.py "$S/code/t1094/" || exit 4
cp /home/smarton/fasth3/data/t1124/ex4-prompt.txt /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg "$S/in/" || exit 4
echo "$ARM" > "$S/arm"
(cd "$S" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
$SSH "$A" "test -d $(dirname $T) && mkdir -p $T && { test ! -e $T/arm || grep -qx $ARM $T/arm; }" < /dev/null \
  || { echo "stage1495: $A not reached, no /mnt/raid/smarton there, or $T holds the other arm" >&2; exit 2; }
push() {  # source folder, target folder on the box
  local try
  for try in 1 2 3; do
    timeout 3000 rsync -a --partial -e "$SSH" "$1/" "$A:$2/" < /dev/null && return 0
    sleep 20
  done
  echo "stage1495: rsync of $1 to $A failed three times" >&2; exit 3
}
push "$S" "$T"
$SSH "$A" "cd $T && sha256sum -c --quiet MANIFEST.sha256 && echo \"staged on \$(hostname -s): \$(wc -l < MANIFEST.sha256) files, arm \$(cat arm), driver sha256 \$(sha256sum code/ref1495.py | cut -c1-16)\"" < /dev/null
if [ "${PUSH_STATE:-0}" = 1 ]; then
  [ -n "$(ls "$D/state" 2> /dev/null)" ] || { echo "stage1495: PUSH_STATE=1 but $D/state is empty" >&2; exit 4; }
  (cd "$D/state" && find . -type f ! -name state.sha256 -print0 | sort -z | xargs -0 sha256sum > state.sha256)
  $SSH "$A" "mkdir -p $T/out-$ARM" < /dev/null
  push "$D/state" "$T/out-$ARM"
  $SSH "$A" "cd $T/out-$ARM && sha256sum -c --quiet state.sha256 && echo \"state on \$(hostname -s): \$(wc -l < state.sha256) files, sha256 ok, forwards p1 \$(ls | grep -c '^p1-fwd-[0-9]*\\.json\$') p2 \$(ls | grep -c '^p2-fwd-[0-9]*\\.json\$')\"" < /dev/null
fi
