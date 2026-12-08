#!/bin/bash
# Task 1474: the model-free steps after lanes i, j and k of run 5468. CPU only, nothing on the device.
# Waits on each lane's end file (or its process going away), then rebuilds the rows, compares the latents of arm BD
# with arm D and runs the picture rows: BD against D on the 15 s trap cells, Sol-Attn against dense with the
# moving-camera scene. One line a step on stdout.
#   ttp detach after1474 --cores 4 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1474/after1474.sh
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1474; R=$T/state/runs/5468
TIM=/home/smarton/fasth3/private/flash/timings
CPU=$T/harness/bin/fasth3-cpu
ARMS="P=flashp1 D=flashd1 X=flashx1 LV=flashlv1 LD=flashld1 LT=flashlt1 LB=flashlb1 BD=flashbd1"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
ended() { [ -e "$R/${1}1474.rc" ] || ! grep -qa seq1474.sh "/proc/$2/cmdline" 2>/dev/null; }
waitl() { until ended "$1" "$2"; do sleep 30; done; echo "$1 ended rc=$(head -c 8 "$R/${1}1474.rc" 2>/dev/null || echo none) $(now)"; }
waitl lanei 3726451
waitl lanej 3727182
$CPU python3 $D/post1474.py --out $TIM $ARMS > /dev/null; echo "rows rc=$? $(now)"
$CPU python3 $D/same1474.py flashbd1 flashd1 > $TIM/SAME-flashbd1-vs-flashd1.txt 2>&1; echo "same rc=$? $(now)"
QUAL_ONLY='*-n362-f6-[at]-*' bash $D/qual1474.sh flashbd1 flashd1 n362 > /dev/null 2>&1; echo "qual BD 15 s rc=$? $(now)"
waitl lanek 4177873
cp -n $TIM/QUAL-flashp1-vs-flashd1.txt $TIM/QUAL-flashp1-vs-flashd1-before-cams.txt
bash $D/qual1474.sh flashp1 flashd1 n243 > /dev/null 2>&1; echo "qual P against D with the camera scene rc=$? $(now)"
$CPU python3 $D/post1474.py --out $TIM $ARMS > /dev/null; echo "rows rc=$? $(now)"
echo "after1474 done $(now)"
