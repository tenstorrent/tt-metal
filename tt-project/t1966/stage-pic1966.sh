#!/bin/bash
# Task 1966: picture read + sheet for hybrid/card clip pairs, CPU work on yyz2-c31u02 (nice 19).
# usage: stage-pic1966.sh LABEL FIRST.jpg LAST.jpg PAIRS.tsv ROWS_DIR SHEET_DIR
#   PAIRS.tsv: hybrid_mp4 <TAB> card_mp4 <TAB> tag   (local paths; '#' lines skipped)
# Run it detached: ttp detach pic1966 --idle-ok "CPU read on yyz2-c31u02" -- ttp lock --cpu yyz2-c31u02 -- bash stage-pic1966.sh ...
# Copies the clips + kit to /mnt/raid/smarton/fasth3-t1735/t1966p/LABEL, runs 'measure' then 'sheet', fetches
# rows-LABEL.jsonl + table-LABEL.md to ROWS_DIR and the sheet files (chmod a+r) to SHEET_DIR, then deletes the staging dir
# (KEEP=1 keeps it).
set -eu
L=$1; FIRST=$2; LAST=$3; PAIRS=$4; ROWS=$5; SHEET=$6
K=$(cd "$(dirname "$0")" && pwd)
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1966p/$L
FF=$B/venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2
BGPY=/mnt/raid/smarton/fasth3-checks/venv/bin/python
SSH="ssh -o BatchMode=yes $H"
mkdir -p "$ROWS" "$SHEET"
T=$(mktemp -d "$ROWS/.stage.XXXXXX"); trap 'rm -rf "$T"' EXIT
$SSH "rm -rf $R; mkdir -p $R/clips $R/kit/h3tools $R/bin $R/out"
: > "$T/pairs.tsv"
while IFS=$'\t' read -r h c t; do
  [ -z "${h:-}" ] && continue; case "$h" in \#*) continue;; esac
  rsync -a -e "ssh -o BatchMode=yes" "$h" "$H:$R/clips/$t-hybrid.mp4"
  rsync -a -e "ssh -o BatchMode=yes" "$c" "$H:$R/clips/$t-card.mp4"
  printf '%s\t%s\t%s\n' "$R/clips/$t-hybrid.mp4" "$R/clips/$t-card.mp4" "$t" >> "$T/pairs.tsv"
done < "$PAIRS"
rsync -a -e "ssh -o BatchMode=yes" "$K/pic1966.py" $H:$R/kit/
rsync -a -e "ssh -o BatchMode=yes" "$K/h3tools/" $H:$R/kit/h3tools/
rsync -a -e "ssh -o BatchMode=yes" "$FIRST" $H:$R/first.jpg
rsync -a -e "ssh -o BatchMode=yes" "$LAST" $H:$R/last.jpg
rsync -a -e "ssh -o BatchMode=yes" "$T/pairs.tsv" $H:$R/pairs.tsv
# ffmpeg 9 has no -vsync; the project's readers pass '-vsync 0'
$SSH "printf '%s\n' '#!/bin/bash' 'a=(); while [ \$# -gt 0 ]; do if [ \"\$1\" = -vsync ]; then a+=(-fps_mode passthrough); shift 2; else a+=(\"\$1\"); shift; fi; done' 'exec nice -n 19 $FF \"\${a[@]}\"' > $R/bin/ffmpeg; chmod +x $R/bin/ffmpeg"
PY="nice -n 19 $B/venv/bin/python -I $R/kit/pic1966.py"
$SSH "cd $R && PATH=$R/bin:\$PATH $PY measure --label $L --first $R/first.jpg --last $R/last.jpg --out $R/out --bgpy $BGPY --pairs-file $R/pairs.tsv"
$SSH "cd $R && $PY sheet --first $R/first.jpg --last $R/last.jpg --out $R/sheet --ffmpeg $FF --pairs-file $R/pairs.tsv"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/out/ "$ROWS/"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/sheet/ "$SHEET/"
chmod a+rx "$SHEET"; chmod a+r "$SHEET"/* "$ROWS"/*"$L"* 2>/dev/null || true
[ "${KEEP:-0}" = 1 ] || $SSH "rm -rf $R"
echo "pic1966 done $L rows=$ROWS sheet=$SHEET"
