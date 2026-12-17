#!/bin/bash
# Task 2029: the notes that follow the key's landing on ltx-rt. Run once, in the task's run, after `ttp push`:
#   after-land.sh <landed sha>
# It checks that the sha is on origin/ltx-rt and is the key's commit, then posts the `landed:` note, the note to the
# serving project and the receipt of obligation o1100. A second call posts nothing (marker in the data folder).
set -u
SHA=${1:?usage: after-land.sh <landed sha>}
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2029
DONE=/home/smarton/fasth3/data/t2029/after-land.done
SUBJECT="minimax_h3: H3_SOL_DENSE_BLOCKS names blocks that stay dense under Sol-Attn"
[ ! -e "$DONE" ] || { echo "after-land: already posted for $(cat "$DONE")"; exit 0; }
cd "$W" || exit 2
git fetch -q origin ltx-rt || { echo "after-land: fetch failed"; exit 1; }
FULL=$(git rev-parse --verify -q "$SHA^{commit}") || { echo "after-land: no commit $SHA"; exit 2; }
git merge-base --is-ancestor "$FULL" origin/ltx-rt || { echo "after-land: $SHA is not on origin/ltx-rt"; exit 1; }
[ "$(git log -1 --format=%s "$FULL")" = "$SUBJECT" ] || { echo "after-land: $SHA is not the key's commit"; exit 2; }
S=${FULL:0:12}
URL=https://github.com/tenstorrent/tt-metal/commit/$FULL
ttp note "landed: $S $SUBJECT (does nothing unless set; the Flash sparse preset is not landed) $URL"
ttp note --to sulphur "Nothing to do on serving for this landing; please leave H3_SOL_DENSE_BLOCKS unset, as it is today.

ltx-rt commit $S ($URL) adds that key for our sparse-attention test jobs: it names transformer blocks that stay dense while Sol sparse attention runs on the others. Unset or empty it changes no schedule, trace or log line. Checked on the device with the key unset (blx04 broker job 262): the dense Flash reference clip of seed 52 and its sparse twin gave the same picture and sound hashes as before the change.

$S is the lowest ltx-rt commit that has the key. The served tree 82482c13efa1 does not contain it and needs nothing from it.

The Flash sparse preset is not landed: its last arm still makes the static background flicker in the first second of the clip (x1.132 of dense against a line of 1.10), so Flash stays dense as served.
[Authored by AI]"
ttp obligation receipt o1100 "the key H3_SOL_DENSE_BLOCKS is on ltx-rt as $S ($URL), off unless set; key cells pass on blx04 broker job 262 (unset: dense 6861e59100e75c7e and N 213c4a7522cb1a37 as job 236; set: N-E4's table and picture hash d78d2048912a5a60); arm N-E4 rows delivered: it misses seed 52 (static background frames 1-23 x1.132 against 1.10; imaging quality 0.6981 against dense 0.7052), pairs in /home/smarton/fasth3/private/flash-sparse-schedule/ne4/; the preset is not landed"
echo "$S" > "$DONE"
echo "after-land: notes posted for $S"
