#!/bin/bash
# notes1487.sh 1|2 [--dry]: once push N of task 1487 is on origin/ltx-rt, send its notes, each once: the `landed:`
# note, the note to sulphur (sulphur<N>.txt beside this script, the commit ids filled in) and the obligation line
# (1: progress, 2: receipt). The landed commit is found on origin/ltx-rt by the subject of the reviewed head.
# --dry prints the texts and sends nothing. Safe to run twice: what was sent is recorded in notes<N>.sent.
# Exit 0: all sent (now or before). 1: the commit is not on origin/ltx-rt. 5: a note failed (run it again).
# 75: GitHub from blx04 does not answer.
set -o pipefail
N=$1; DRY=$2; D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; TTP=$P/tt-project/harness/bin/ttp; G="git -C $P/tt-project/worktrees/t1487-land"
H1=15bb9b9ec9601964cb74102a7e5b4be672dc876e; H2=e1004b93bcb6bb60cd945812fe8f9bcea51da18b
case "$N" in 1|2) ;; *) echo "usage: notes1487.sh 1|2 [--dry]"; exit 2;; esac
S=$D/notes$N.sent
sha_of() { $G log origin/ltx-rt -300 --format='%H %s' | awk -v s="$($G log -1 --format=%s $1)" 'substr($0, 42) == s { print $1; exit }'; }
if [ "$DRY" = --dry ]; then
  SHA1=$(sha_of $H1); SHA2=$(sha_of $H2); : ${SHA1:=1111111111111111111111111111111111111111} ${SHA2:=2222222222222222222222222222222222222222}
else
  timeout 60 $G fetch -q origin ltx-rt || { echo "task 1487: GitHub from blx04 does not answer (git fetch)"; exit 75; }
  SHA1=$(sha_of $H1); SHA2=$(sha_of $H2)
  [ -n "$SHA1" ] || { echo "task 1487: the first commit is not on origin/ltx-rt"; exit 1; }
  [ "$N" = 1 ] || [ -n "$SHA2" ] || { echo "task 1487: the second commit is not on origin/ltx-rt"; exit 1; }
fi
VB=$(tr -d '|&\\\n' 2>/dev/null < $D/vbench.line); : ${VB:=VBench is owed: its scoring started at 05:24 PST 12-08 on the Beanfield host, nothing is scored on blx04}
if [ "$N" = 1 ]; then
  LANDED="landed: ${SHA1:0:12} minimax_h3: ErosMax two-pass start-picture clips are held at the colour of their own first frame (per-clip chroma trim after the decode; key MINIMAX_H3_CHROMA_RAMP_TRIM, off at 0; https://github.com/tenstorrent/tt-metal/commit/$SHA1; device rows on head 15bb9b9ec960 pass; $VB)"
  OBL="progress"; EV="task 1487: first commit on ltx-rt, https://github.com/tenstorrent/tt-metal/commit/$SHA1 (key MINIMAX_H3_CHROMA_RAMP_TRIM); rows /home/smarton/fasth3/private/erosmax-colour/t1487; sulphur told; the second commit (picture gain) is pushed next"
else
  LANDED="landed: ${SHA2:0:12} minimax_h3: ErosMax two-pass start-picture clips are held at the colour of the start picture (picture gain on top of the ramp trim; key MINIMAX_H3_CHROMA_PICTURE_REF, off at 0; MINIMAX_H3_CHROMA_RAMP_TRIM=0 turns both off; https://github.com/tenstorrent/tt-metal/commit/$SHA2; device rows of blx04 jobs 055 and 080 on head 1e107b01c3ec; the landed head differs from it in tests and comments only, proven by an ast.dump comparison (python -I) of every changed file under models/tt_dit/pipelines: policy.py reads equal, tt-project/t1487/astproof1487.sh; lean review pass on e1004b93bcb6; $VB)"
  OBL="receipt"; EV="task 1487: both commits on ltx-rt, https://github.com/tenstorrent/tt-metal/commit/$SHA1 and https://github.com/tenstorrent/tt-metal/commit/$SHA2 (keys MINIMAX_H3_CHROMA_RAMP_TRIM, MINIMAX_H3_CHROMA_PICTURE_REF); rows /home/smarton/fasth3/private/erosmax-colour/t1487/device-p0c/read.txt; sulphur told after each; $VB"
fi
TEXT=$(sed -e "s/@SHA1@/$SHA1/g" -e "s/@SHA2@/$SHA2/g" -e "s|@VB@|$VB|g" $D/sulphur$N.txt)
if [ "$DRY" = --dry ]; then
  printf '%s\n--- to sulphur (%s characters):\n%s\n--- obligation %s o569: %s\n' "$LANDED" "${#TEXT}" "$TEXT" "$OBL" "$EV"; exit 0
fi
cd $P/tt-project/worktrees/t1487 || exit 5
touch $S
once() {  # once <name> <command...>: run it unless notes<N>.sent has the name; record it with the command's last line
  local k=$1; shift
  grep -q "^$k " $S && return 0
  local out; out=$("$@" 2>&1) || { echo "task 1487: $k failed: $(echo "$out" | tail -3)"; return 1; }
  echo "$k $(echo "$out" | tail -1 | cut -c1-200)" >> $S
}
once landed $TTP note "$LANDED" || exit 5
once sulphur $TTP note --to sulphur "$TEXT" || exit 5
once obligation $TTP obligation --task 1487 $OBL o569 "$EV" || exit 5
echo "task 1487: notes of push $N sent ($S)"
