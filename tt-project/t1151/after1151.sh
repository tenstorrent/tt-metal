#!/bin/bash
# after1151.sh <run folder>: the mechanical reads of task #1151's device clips (CPU only, one process at a time through
# fasth3-cpu). A label's after1151.py (facts, fits, method forms, clips, sheets) runs once its chain has ended; when
# all four detached chains have ended (their t1151-*.rc in the run folder) post1151.py makes the pairs, TABLE.txt, the
# main comparison and the reference request's sheet; last the CPU report's two fp32 steps on LightX2V's first clip
# (stage_e.py, enc_bias.py: one fp32 process, started only above 120 GB available memory, stopped under 60 GB).
# Text lands in /home/smarton/fasth3/private/darkening-proof; after1151.done ends the wait. Rerun: finished files are kept.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" t1151-after -- bash tt-project/t1151/after1151.sh <run folder>
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1151; P=/home/smarton/fasth3/tt-metal/tt-project
O=/home/smarton/fasth3/private/darkening-proof; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python3
REF=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
RUN=${1:?the run folder with the chains t1151-lx, -hf, -gr, -main}
rm -f $D/after1151.done
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
avail() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
ended() { for n in lx hf gr main; do [ -e $RUN/t1151-$n.rc ] || return 1; done; }
gated() {  # one fp32 CPU process in its own process group: not started under 120 GB available, stopped under 60 GB
  [ "$(avail)" -ge 120 ] || { echo "not started: $(avail) GB available, 120 needed"; return 75; }
  setsid "$@" & p=$!
  while kill -0 $p 2>/dev/null; do
    [ "$(avail)" -ge 60 ] || { echo "stopped at $(avail) GB available (under 60)"; kill -- -$p; wait $p; return 76; }
    sleep 5
  done
  wait $p
}
reads() {
  L=$1
  echo "$L: chain ended $(cat $D/$L.done 2>/dev/null || echo 'without a done file'), reads start $(now)"
  $P/harness/bin/fasth3-cpu $PY -I -B $D/after1151.py $L > $O/device-$L.txt.tmp 2>&1; echo "$L after1151.py rc=$? $(now)"
  mv $O/device-$L.txt.tmp $O/device-$L.txt
  ttp progress report result --key "after.$L" "$(head -1 $O/device-$L.txt | cut -c1-120): fits, method forms and sheets in $O/device-$L.txt" || true
}
mkdir -p $R/tmp $O; cd $R/tmp
seen=" "; n=0
while :; do
  for L in lx hf; do
    case "$seen" in *" $L "*) continue ;; esac
    if [ -e $D/$L.done ] || ended; then seen="$seen$L "; reads $L; fi
  done
  ended && [ "$seen" = " lx hf " ] && break
  n=$((n + 1)); [ $n -le 900 ] || { echo "the chains had not all ended after 15 h"; break; }
  sleep 60
done
$P/harness/bin/fasth3-cpu $PY -I -B $D/post1151.py > $O/post.txt.tmp 2>&1; echo "post1151.py rc=$? $(now)"
mv $O/post.txt.tmp $O/post.txt
ttp progress report result --key after.post "pairs, TABLE.txt, main comparison and reference sheet: $O/post.txt" || true
name=lx-ex4s-10-f4-a-s44
if [ -e $R/out/lx/$name.json ]; then
  gated $P/harness/bin/fasth3-cpu $REF -I -B $D/stage_e.py $R/stage_e_lx $R/out/lx $name > $R/stage_e_lx.log 2>&1; echo "stage_e.py rc=$? $(now)"
  cp $R/stage_e_lx/stage_e.txt $O/stage-e-lx.txt 2>/dev/null
  gated $P/harness/bin/fasth3-cpu $REF -I -B $D/enc_bias.py $R/stage_e_lx $R/out/lx $name > $O/enc-bias-lx.txt 2>&1; echo "enc_bias.py rc=$? $(now)"
  ttp progress report result --key after.cpu "CPU report steps on $name: $O/stage-e-lx.txt, $O/enc-bias-lx.txt" || true
else
  echo "no $name.json: the CPU report's steps did not run"
fi
echo "done $(now)" > $D/after1151.done
