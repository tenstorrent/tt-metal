#!/bin/bash
# step2b.sh: once the still of stage1224.sh is decoded, its rows by RULE.txt (the start picture through the export
# alone and through the authors' VAE encode -> decode) and the still lines, into the private folder. CPU only.
set -u
R=/home/smarton/fasth3/tt-metal/tt-project
S=/home/smarton/fasth3/data/t1224/stage1224
O=/home/smarton/fasth3/data/t1224/step2/b
P=/home/smarton/fasth3/private/first-frame-drop
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
if [ ! -e "$S/still/0021.png" ] || ! grep -q '^done still' "$S/stage1224.txt"; then
  echo "step2b: the still is not decoded yet"
  exit 1
fi
cd /tmp
nice -n 19 "$PY" -I "$R/t1224/rows1224.py" export "$R/t1224/clips1224b.json" "$O" || exit 1
nice -n 19 "$PY" -I "$R/t1224/rows1224.py" rows "$R/t1224/clips1224b.json" "$O" > "$P/rows-step2.txt.tmp" || exit 1
{ echo; echo "# stage1224.txt, the still:"; grep -E '^(== the start picture|still f)' "$S/stage1224.txt"; } >> "$P/rows-step2.txt.tmp"
mv "$P/rows-step2.txt.tmp" "$P/rows-step2.txt"
cat "$P/rows-step2.txt"
