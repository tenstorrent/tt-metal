#!/bin/bash
# hf1344.sh: the authors' HyperFlow 8 clip at 1344x768 (task 1194's CPU run) against its device twin (job 349),
# once that clip exists: the two rows by RULE.txt and the two-region split of the authors' latents. CPU only.
set -u
R=/home/smarton/fasth3/tt-metal/tt-project
REF=/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344
O=/home/smarton/fasth3/data/t1224
P=/home/smarton/fasth3/private/first-frame-drop
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
if [ ! -e "$REF/frames/cpu-hyperflow-8fwd/0000.png" ] || [ ! -e "$REF/latents/cpu-hyperflow-8fwd/final-latents.pt" ]; then
  echo "hf1344: task 1194's CPU HyperFlow clip is not under $REF yet"
  exit 1
fi
cd /tmp
nice -n 19 "$PY" -I "$R/t1224/rows1224.py" export "$R/t1224/clips1224d.json" "$O/hf1344" || exit 1
nice -n 19 "$PY" -I "$R/t1224/rows1224.py" rows "$R/t1224/clips1224d.json" "$O/hf1344" > "$P/rows-hf1344.txt" || exit 1
"$R/harness/bin/fasth3-cpu" /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B "$R/t1224/stage1224.py" hf "$O/stage1224" || exit 1
grep -A 8 "the authors' HyperFlow 8-forward run" "$O/stage1224/stage1224.txt" > "$P/stage-hf1344.txt"
cat "$P/rows-hf1344.txt" "$P/stage-hf1344.txt"
