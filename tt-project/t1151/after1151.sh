#!/bin/bash
# after1151.sh: the mechanical reads of task #1151's device clips, a label at a time as its chain ends (CPU only,
# one process at a time through fasth3-cpu): after1151.py (facts, fits, method forms, clips, sheets, stage f), then
# stage_e.py (the authors' VAE on the CPU against the device's decode and encode). Text lands in
# /home/smarton/fasth3/private/darkening/device-<label>.txt and stage-e-<label>.txt; after1151.done ends the wait.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" --step none after1151 -- bash after1151.sh
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1151; P=/home/smarton/fasth3/tt-metal/tt-project
O=/home/smarton/fasth3/private/darkening; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python3
REF=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
rm -f $D/after1151.done
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
mkdir -p $R/tmp; cd $R/tmp
for L in lx hf; do
  n=0; until [ -e $D/c1151$L.done ]; do n=$((n + 1)); [ $n -le 600 ] || break; sleep 60; done
  echo "$L: chain ended $(cat $D/c1151$L.done 2>/dev/null || echo 'not in 10 h'), reads start $(now)"
  $P/harness/bin/fasth3-cpu $PY -I -B $D/after1151.py $L > $O/device-$L.txt.tmp 2>&1; echo "$L after1151.py rc=$? $(now)"
  mv $O/device-$L.txt.tmp $O/device-$L.txt
  ttp progress report result --key "after.$L" "$(head -1 $O/device-$L.txt | cut -c1-120): fits, method forms, sheets and stage f in $O/device-$L.txt" || true
  [ $L = lx ] && f=4 || f=8
  name=$L-ex4s-10-f$f-a-s44
  if [ -e $R/out/$L/$name.json ]; then
    $P/harness/bin/fasth3-cpu $REF -I -B $D/stage_e.py $R/stage_e_$L $R/out/$L $name > $R/stage_e_$L.log 2>&1; echo "$L stage_e.py rc=$? $(now)"
    cp $R/stage_e_$L/stage_e.txt $O/stage-e-$L.txt 2>/dev/null
    ttp progress report result --key "after.$L.e" "stage e of $L (CPU decode and encode against the device's): $O/stage-e-$L.txt" || true
  else
    echo "$L: no $name.json, stage e skipped"
  fi
done
echo "done $(now)" > $D/after1151.done
