#!/bin/bash
# t1994: common-mask still-pixel flicker of a pairs file, read on yyz2-c31u02 (host CPUs only).
# usage: stage-flk1994.sh LABEL PAIRS.tsv ROWS_DIR    -> ROWS_DIR/flk-LABEL.jsonl
# Run it detached: ttp detach <name> --idle-ok "CPU read on yyz2-c31u02" -- ttp lock --cpu yyz2-c31u02 -- bash stage-flk1994.sh ...
set -eu
L=$1; PAIRS=$2; ROWS=$3
K=$(cd "$(dirname "$0")" && pwd)
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1994p/flk-$L
FF=$B/venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2
RS="ssh -o BatchMode=yes"
mkdir -p "$ROWS"
T=$(mktemp -d "$ROWS/.stage.XXXXXX"); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/in" "$T/kit" "$T/bin"
: > "$T/pairs.tsv"
while IFS=$'\t' read -r l r t rest; do
  [ -z "${l:-}" ] && continue; case "$l" in \#*) continue;; esac
  ln -sf "$l" "$T/in/$t-left.mp4"; ln -sf "$r" "$T/in/$t-right.mp4"
  printf '%s\t%s\t%s\n' "$R/in/$t-left.mp4" "$R/in/$t-right.mp4" "$t" >> "$T/pairs.tsv"
done < "$PAIRS"
cp "$K/pic1994.py" "$K/flk1994.py" "$T/kit/"; cp -r "$K/../t1966/h3tools" "$T/kit/h3tools"
# ffmpeg 9 has no -vsync; the project's readers pass '-vsync 0'
printf '%s\n' '#!/bin/bash' 'a=(); while [ $# -gt 0 ]; do if [ "$1" = -vsync ]; then a+=(-fps_mode passthrough); shift 2; else a+=("$1"); shift; fi; done' "exec nice -n 19 $FF \"\${a[@]}\"" > "$T/bin/ffmpeg"
chmod +x "$T/bin/ffmpeg"
$RS $H "rm -rf $R; mkdir -p $R"
rsync -aL -e "$RS" "$T/" "$H:$R/"
$RS $H "cd $R && PATH=$R/bin:\$PATH nice -n 19 $B/venv/bin/python -I $R/kit/flk1994.py $R/pairs.tsv" > "$T/flk.jsonl"
cp -f "$T/flk.jsonl" "$ROWS/flk-$L.jsonl"
$RS $H "rm -rf $R"
echo "flk1994 done $L rows=$ROWS/flk-$L.jsonl"
