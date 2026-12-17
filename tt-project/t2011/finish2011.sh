#!/bin/bash
# finish2011.sh: once the held VBench rows are in: vbench.txt, the held sentence, INDEX.txt and the reply text (not sent).
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t2011; cd "$R"
tt-project/harness/bin/fasth3-cpu python_env/bin/python "$T/report2011.py" > "$T/tmp/report.log" 2>&1
vb=$(python_env/bin/python "$T/tmp/vbheld.py" 2> "$T/tmp/vbheld.err") || { cat "$T/tmp/vbheld.err"; exit 3; }
echo "$vb" > "$T/tmp/vbheld.txt"
tt-project/harness/bin/fasth3-cpu python_env/bin/python "$T/index2011.py" "$T/tmp/index-head.txt"
echo "reply: $("$T/tmp/build-reply.sh" "$vb") characters; $vb"
cut -c1-700 "$T/tmp/vbheld.err"
