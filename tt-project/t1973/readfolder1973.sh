#!/bin/bash
# Task 1973: read a folder of sound tracks the way task 1973 read its clips: the words (Whisper medium), the
# stretches between pauses (the pause-based segment reader) and the cut recipe. CPU only, on yyz2-c31u02's host CPUs.
#   bash readfolder1973.sh FOLDER NAME OUTDIR PROMPT.txt [threads] [base|tiny]
#   LINE1973="another line" bash readfolder1973.sh ...     for a line other than the 11-word one
# FOLDER      tracks on the project host: .wav, or .npy [2, N] at 32 kHz. A track's tag is its file name without the
#             ending; seed and forwards are read from 's<N>' and 'f<N>' in the name (0 when absent); the kind is
#             plain when the name holds 'plain', else voice.
# NAME        the name of this read (letters, digits, - and _); the box works in its folder in/NAME.
# OUTDIR      where the rows and tables go on the project host (made when missing).
# PROMPT.txt  the prompt the clips were rendered with (extra words are checked against its sentences).
# Run it under the CPU lock: ttp lock --cpu yyz2-c31u02 -- bash readfolder1973.sh ...
set -euo pipefail
F=$(realpath "$1"); N=$2; O=$3; P=$(realpath "$4"); TH=${5:-4}; SM=${6:-base}
[[ $N =~ ^[A-Za-z0-9_-]+$ ]] || { echo "NAME: letters, digits, - and _ only"; exit 2; }
[[ $SM == base || $SM == tiny ]] || { echo "small model: base or tiny"; exit 2; }
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1973; W=$R/in/$N
T=$(dirname "$(realpath "$0")"); D=/home/smarton/fasth3/data/t1973
E="ssh -o BatchMode=yes"
mkdir -p "$O"; O=$(realpath "$O")
L=$O/list-$N.tsv; : > "$L"
for f in "$F"/*.wav "$F"/*.npy; do
  [ -e "$f" ] || continue
  b=$(basename "$f"); tag=${b%.*}
  seed=$(grep -oE '(^|[-_])s[0-9]+' <<<"$tag" | grep -oE '[0-9]+' | tail -n 1 || true)
  fwd=$(grep -oE '(^|[-_])f[0-9]+' <<<"$tag" | grep -oE '[0-9]+' | tail -n 1 || true)
  kind=voice; [[ $tag == *plain* ]] && kind=plain
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$W/tracks/$b" "$kind" "${seed:-0}" "${fwd:-0}" "$(basename "$P" .txt)" >> "$L"
done
[ -s "$L" ] || { echo "no .wav or .npy in $F"; exit 2; }
# the line, as the readers see it: lower case, letters and spaces only
LN=$(sed "s/'//g; s/[^A-Za-z ]/ /g" <<<"${LINE1973:-}" | tr 'A-Z' 'a-z' | xargs)
V=""; if [ -n "$LN" ]; then export LINE1973="$LN"; V="LINE1973='$LN'"; fi
$E $H "mkdir -p $W/tracks $W/prompts $W/out"
rsync -a -e "$E" --include='*.wav' --include='*.npy' --exclude='*' "$F"/ $H:$W/tracks/
rsync -a -e "$E" "$P" $H:$W/prompts/
rsync -a -e "$E" $T/words1973.py $T/seg1973.py $T/cut1973.py "$L" $D/voiceB-ref.wav $H:$W/
PY="$V nice -n 19 venv/bin/python -I"; X=$W/out; LL=$W/list-$N.tsv
$E $H "cd $B && $PY $W/words1973.py $B $LL $W/prompts $W/voiceB-ref.wav $X/words.jsonl $TH > $X/words.log 2>&1 \
 && $PY $W/seg1973.py $B $LL $X/words.jsonl $X/seg.jsonl $TH > $X/seg.log 2>&1 \
 && $PY $W/cut1973.py $B $LL $X/cut-$SM.jsonl $R/dl-whisper-$SM $TH > $X/cut-$SM.log 2>&1; \
 echo remote-rc=\$?; tail -q -n 1 $X/words.log $X/seg.log $X/cut-$SM.log 2>/dev/null | cut -c1-200"
rsync -a -e "$E" $H:$X/ "$O"/
python3 $T/table1973.py "$O"/words.jsonl --clips > "$O"/words-table.txt
python3 $T/segtable1973.py "$O"/seg.jsonl --clips > "$O"/seg-table.txt
python3 $T/cuttable1973.py "$O"/cut-$SM.jsonl > "$O"/cut-$SM-table.txt
wc -l "$O"/words.jsonl "$O"/seg.jsonl "$O"/cut-$SM.jsonl | head -n 3
echo "tables: $O/words-table.txt $O/seg-table.txt $O/cut-$SM-table.txt"
echo readfolder-1973-done
