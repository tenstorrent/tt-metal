#!/bin/bash
# after1862.sh: after task 1862's push has landed. Run it from a worker run of task 1862. It finds the landed commit
# on origin/ltx-rt, writes the landed: note, moves the serve line forward (with a backup), tells sulphur and adds the
# line to ROWS-floor.md. Each step runs once (state file). Exit 0: all done. 1: not landed yet. 3: held, with the reason.
set -u
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
LAND=$ROOT/tt-project/worktrees/t1862-land
TASK=$ROOT/tt-project/worktrees/t1862
HEAD=cfce12888e58c3c4ad3cd104fcbef91d12ac13e3
D=/home/smarton/fasth3/data/flash-ref-overhead
F=/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
S=$D/jobs/t1862-after.state
SUBJECT="H3 Flash: a sheet job of 4 forwards reads the block table without its floor"
did() { grep -q "^$1 " "$S" 2>/dev/null; }
git -C "$LAND" fetch -q origin ltx-rt || { echo "after1862: the fetch of ltx-rt failed"; exit 1; }
NEW=$(git -C "$LAND" log origin/ltx-rt -1 --format=%H -F --grep="$SUBJECT")
[ -n "$NEW" ] || { echo "after1862: the commit is not on origin/ltx-rt yet"; exit 1; }
# The device checks ran on $HEAD. A push that rebased gives another sha: a standard run judges that head first.
[ "$NEW" = "$HEAD" ] || { echo "RESULT landed as $NEW, not the device-checked $HEAD: serve line held, sulphur not told"; exit 3; }
cd "$TASK" || exit 3
did landed || { "$TTP" note "landed: $NEW H3 Flash: a picture-sheet job of 4 forwards reads the block table without its floor (task 1862)" && echo "landed $NEW" >> "$S"; }
if ! did serve; then
  old=$(sed -n '1s/^serve: \([0-9a-f]\{40\}\).*/\1/p' "$F")
  [ -n "$old" ] || { echo "RESULT serve line unreadable: held"; exit 3; }
  t=$(TZ=America/Los_Angeles date +%H:%M)
  if [ "$old" = "$NEW" ]; then
    echo "serve already at $NEW" >> "$S"
  elif git -C "$LAND" merge-base --is-ancestor "$old" "$NEW"; then
    cp -p "$F" "$F.bak-1214-t1862" && { echo "serve: $NEW  # moved $t PST 12-14: a Flash picture-sheet job of 4 forwards reads the block table without its floor: sound back at the floor-off level, about 0.7 s more a clip (device check t1862 job jf, broker job 136 on yyz2-d30u08: 12 clips byte-equal with the earlier clip of the same request)"
      sed '1d' "$F"; } > "$F.t1862.tmp" && mv -f "$F.t1862.tmp" "$F" || { echo "RESULT serve write failed: held"; exit 3; }
    "$TTP" note "SERVE line: ${old:0:12} -> ${NEW:0:12} at $t PST 12-14"
    echo "serve ${old:0:12} -> ${NEW:0:12} at $t PST" >> "$S"
  else
    echo "RESULT serve line ${old:0:12} is not an ancestor of ${NEW:0:12}: held"; exit 3
  fi
fi
if ! did sulphur; then
  line=$(grep '^serve ' "$S" | tail -1)
  M="Please warm one Flash picture-sheet job of 4 forwards at load once you serve ltx-rt ${NEW:0:12} (https://github.com/tenstorrent/tt-metal/commit/$NEW); our serve line: $line. What changes for you: a Flash picture-sheet job of 4 forwards reads the block table without its floor. Its sound is back at the level without the floor (it read 0.5 to 1.2 dB quieter) for about 0.7 s more a clip (12.2 s against 11.5 s on yyz2-d30u08 under host load: not a clean seconds row). Voice, video-reference, 6-forward and plain jobs are unchanged: 12 of 12 check clips byte-equal (broker job 136). On a 4x8 mesh the denoise is not traced, so no new trace: the first such job in a worker pays a one-time compile (at most about 3 s in our check). No key to set. [Authored by AI]"
  [ ${#M} -le 1000 ] || { echo "RESULT sulphur note has ${#M} characters: not sent"; exit 3; }
  out=$("$TTP" note --to sulphur "$M" 2>&1) || { echo "RESULT sulphur note not sent: $(echo "$out" | tail -1 | cut -c1-200)"; exit 3; }
  id=$(echo "$out" | grep -oE '\b[0-9a-f]{16}\b' | head -1)
  echo "sulphur note ${id:-?}" >> "$S"
  echo "- Landed as $NEW; $line; sulphur note ${id:-?}." >> "$D/ROWS-floor.md"
fi
echo "RESULT $(tr '\n' ';' < "$S")"
