#!/bin/bash
# task 1895 diagnostics on blx04: background stability (bgstab.py) then the Console line (flickfair1883.py), one process at a time
R=/home/smarton/fasth3/tt-metal; CPU=$R/tt-project/harness/bin/fasth3-cpu; PY=$R/python_env/bin/python
A=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance; C=/home/smarton/fasth3/data/console-lines/clips
echo "BG start $(date -u +%T)"
$CPU $PY $R/tt-project/t990/bgstab.py --pairs $A/diag/bg-pairs.txt --out $A/diag/bg.jsonl --viz $A/diag/bgviz > $A/diag/bg.txt 2>&1; echo "BG rc $? $(date -u +%T)"
for s in 45 46; do
  O=$A/clips/t1895ex4-served/t1895ex4-served-ex4s-n243-f6-e-s$s
  $CPU $PY -I $R/tt-project/t1883/flickfair1883.py --clip D=$O-d5.mp4 --clip A=$O-d0.mp4 --other console42=$C/ttc-lx-ex4s-e-s42/ttc-lx-ex4s-e-s42.mp4 --other console43=$C/ttc-lx-ex4s-e-s43/ttc-lx-ex4s-e-s43.mp4 --other console44=$C/ttc-lx-ex4s-e-s44/ttc-lx-ex4s-e-s44.mp4 --label "t1895 ex4-s$s delivered export, Console LightX2V ex4 as delivered" --out $A/diag/console-ex4-s$s.json > $A/diag/console-ex4-s$s.txt 2>&1; echo "CON s$s rc $? $(date -u +%T)"
done
echo DIAG-DONE
