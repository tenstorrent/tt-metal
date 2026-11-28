#!/bin/bash
# t979: keep obligation o176 on time while the scores come in: one `ttp progress report result` each time the
# number of score lines left has dropped and 45 minutes have passed since the last report. Ends with after979
# (post.done) or after 8 h. usage: ttp detach prog979 --idle-ok "waits on VBench scoring" -- prog979.sh
D=/home/smarton/fasth3/tt-metal/tt-project/t979; R=/home/smarton/fasth3/data/t979
PY="/home/smarton/fasth3/tt-metal/python_env/bin/python -I"
last=-1; told=0; end=$(( $(date +%s) + 28800 ))
while [ ! -e $R/post.done ] && [ "$(date +%s)" -lt $end ]; do
  read -r whole left first <<< "$($PY $D/vblist979.py --stage)"
  now=$(date +%s)
  if [ -n "$left" ] && [ "$left" != "$last" ] && [ $((now - told)) -ge 2700 ]; then
    [ "$last" != -1 ] && ttp progress report result --key t979-score \
      "VBench scoring: $whole of 11 cells exported, $left score lines left ($first of the 4-step Mystic reference cells); table $R/post/vbsum.txt" || true
    last=$left; told=$now
  fi
  sleep 300
done
