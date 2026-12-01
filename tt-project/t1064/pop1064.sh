#!/bin/bash
# pop1064.sh: population check (task 1064, CPU only). Whole-frame spectrum and rhythm of Chili's clips and of our
# served clips of the same 4 slow-camera prompts and 2 seeds (the chat agent's files, read only):
#   chili-slo   Chili's own files (x264 crf 17)
#   turbo8e-slo 10Eros-Max Turbo, 8 forwards, Sol off (dense), the /v1 export (x264 ultrafast crf 20, no sharpen)
#   h3-slo      plain H3 through /v1, same export
# Not one export: our rows here are crf 20, Chili's crf 17, so a softer Chili is not an encoder effect of ours.
set -u
R=/home/smarton/fasth3/tt-metal; PY=$R/python_env/bin/python; D=/home/smarton/fasth3/data/t1064; REF=/home/smarton/chat-run/ref
args=()
[ $# -gt 0 ] || set -- chili-slo turbo8e-slo h3-slo   # more sets: name them as arguments (mystic8e-slo is Sol, not dense)
for set in "$@"; do for ex in 1 2 3 4; do for s in 42 43; do
  f=$REF/$set-ex$ex-t2v-10s_$s.mp4; [ -f "$f" ] && args+=("$set-ex$ex-s$s=$f")
done; done; done
$R/tt-project/harness/bin/fasth3-cpu "$PY" -I $R/tt-project/t1064/spectrum1064.py measure $D/pop-spectrum.jsonl "${args[@]}" || exit 1
$R/tt-project/harness/bin/fasth3-cpu "$PY" -I $R/tt-project/t1064/rhythm1064.py measure $D/pop-rhythm.jsonl $D/pop-series "${args[@]}" || exit 1
echo POP-DONE
