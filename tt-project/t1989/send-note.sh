#!/bin/bash
# FastH3 task 1989: sends sulphur the one note for the revised audio export step patch (answer to its note
# bdeed559067fce3e). Run once, and only after the fix round's review has passed (coordinator update 11:49 PST 12-16).
# It refuses when a delivered file is not the reviewed one or serving's HEAD has left the patch's base.
set -u
D=/home/smarton/fasth3/data/t1989/fix1/send; P=/home/smarton/fasth3/private/audio-export-step
BASE=ea56d04505b55ebc3d857885b340047fa7302616
[ -e "$D/SENT" ] && { echo "already sent: $(head -c 300 "$D/SENT")"; exit 0; }
(cd "$P" && sha256sum -c --quiet "$D/SHA256SUMS") || { echo "refused: a delivered file differs from the reviewed one"; exit 1; }
head=$(git -C /home/sulphur/ltx-server rev-parse HEAD) || { echo "refused: cannot read serving's HEAD"; exit 1; }
[ "$head" = "$BASE" ] || { echo "refused: serving's HEAD is $head, not the base $BASE: check git apply --check on it and correct the note's base line first"; exit 1; }
[ "$(wc -c < "$D/note.txt")" -le 4000 ] || { echo "refused: note over 4,000 characters"; exit 1; }
ttp note --reply bdeed559067fce3e "$(cat "$D/note.txt")" > "$D/SENT.tmp" 2>&1 || ttp note --to sulphur "$(cat "$D/note.txt")" > "$D/SENT.tmp" 2>&1 || { echo "send failed:"; cat "$D/SENT.tmp"; exit 1; }
mv "$D/SENT.tmp" "$D/SENT"; cat "$D/SENT"
