#!/bin/bash
# Task 2062: clip read + sheet for same-noise pairs, CPU work on yyz2-c31u02 (nice 19). stage-pic1966.sh's form.
# usage: stage-pic2062.sh LABEL PAIRS.tsv ROWS_DIR SHEET_DIR LEFT RIGHT "LEFT LABEL" "RIGHT LABEL" [diff]
#   PAIRS.tsv: pairs2062.py's file (local paths). LEFT/RIGHT: the row names of the two sides.
# Run it detached: ttp detach <name> --idle-ok "CPU read on yyz2-c31u02" -- ttp lock --cpu yyz2-c31u02 -- bash stage-pic2062.sh ...
# Copies the clips + kit to /mnt/raid/smarton/fasth3-t1735/t2062p/LABEL, runs 'measure' then 'sheet', fetches
# rows-LABEL.jsonl + table-LABEL.md to ROWS_DIR and the sheet files (chmod a+r) to SHEET_DIR, then deletes the staging dir
# (KEEP=1 keeps it).
set -eu
L=$1; PAIRS=$2; ROWS=$3; SHEET=$4; LN=$5; RN=$6; LL=$7; RL=$8; DIFF=${9:-}
K=$(cd "$(dirname "$0")" && pwd)
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t2062p/$L
FF=$B/venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2
BGPY=/mnt/raid/smarton/fasth3-checks/venv/bin/python
RS="ssh -o BatchMode=yes"
mkdir -p "$ROWS" "$SHEET"
T=$(mktemp -d "$ROWS/.stage.XXXXXX"); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/in" "$T/kit" "$T/bin"
: > "$T/pairs.tsv"
put() { if [ "$1" = - ]; then printf -- '-'; else ln -sf "$1" "$T/in/$2"; printf '%s' "$R/in/$2"; fi; }
while IFS=$'\t' read -r l r t la ra pf pl; do
  [ -z "${l:-}" ] && continue; case "$l" in \#*) continue;; esac
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(put "$l" "$t-left.mp4")" "$(put "$r" "$t-right.mp4")" "$t" \
    "$(put "${la:--}" "$t-left.npy")" "$(put "${ra:--}" "$t-right.npy")" \
    "$(put "${pf:--}" "$t-first.png")" "$(put "${pl:--}" "$t-last.png")" >> "$T/pairs.tsv"
done < "$PAIRS"
cp "$K/pic2062.py" "$T/kit/"; cp -r "$K/../t1966/h3tools" "$T/kit/h3tools"
# ffmpeg 9 has no -vsync; the project's readers pass '-vsync 0'
printf '%s\n' '#!/bin/bash' 'a=(); while [ $# -gt 0 ]; do if [ "$1" = -vsync ]; then a+=(-fps_mode passthrough); shift 2; else a+=("$1"); shift; fi; done' "exec nice -n 19 $FF \"\${a[@]}\"" > "$T/bin/ffmpeg"
chmod +x "$T/bin/ffmpeg"
PY="nice -n 19 $B/venv/bin/python -I $R/kit/pic2062.py"
{
  echo "set -eu; cd $R"
  printf 'PATH=%s/bin:$PATH %s measure --label %q --names %q %q --out %s/out/rows --bgpy %s --pairs-file %s/pairs.tsv\n' "$R" "$PY" "$L" "$LN" "$RN" "$R" "$BGPY" "$R"
  printf '%s sheet --label %q --names %q %q --labels %q %q --out %s/out/sheet --ffmpeg %s --rows %s/out/rows/rows-%s.jsonl --pairs-file %s/pairs.tsv %s\n' \
    "$PY" "$L" "$LN" "$RN" "$LL" "$RL" "$R" "$FF" "$R" "$L" "$R" "${DIFF:+--diff}"
} > "$T/run.sh"
$RS $H "rm -rf $R; mkdir -p $R/out"
rsync -aL -e "$RS" "$T/" "$H:$R/"
$RS $H "bash $R/run.sh"
rsync -a -e "$RS" "$H:$R/out/" "$T/out/"
cp -f "$T"/out/rows/* "$ROWS/"; cp -f "$T"/out/sheet/* "$SHEET/"
chmod a+rx "$SHEET"; chmod a+r "$SHEET"/* "$ROWS"/*"$L"* 2>/dev/null || true
[ "${KEEP:-0}" = 1 ] || $RS $H "rm -rf $R"
echo "pic2062 done $L rows=$ROWS sheet=$SHEET"
