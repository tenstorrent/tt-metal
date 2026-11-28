#!/bin/bash
# note951.sh <run dir of score951ra/rb>: task 951's first-2 VBench line the moment it is in (order 1254: the
# default-on change follows the 5-seed check at once). Waits, detached, until the 30 VBench logs of the default
# and the first-2 arm of eros243f4 have their `VB ` line, or both scoring jobs ended; then writes
# vbsum-eros243f4.txt and posts the first-2 line with `ttp note`. The task's wake confirms and hands off.
# Launch: ttp detach note951 --idle-ok "waits on the scoring jobs score951ra/rb" -- bash tt-project/t875/note951.sh <run dir>
set -u
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t875; RUN=${1:?run dir of score951ra/rb}
count() { grep -l '^VB ' $R/vb/eros243f4_f4_k[02]*.log 2> /dev/null | wc -l; }
end=$(($(date +%s) + 6 * 3600))
while [ "$(count)" -lt 30 ]; do
  [ -e "$RUN/score951ra.rc" ] && [ -e "$RUN/score951rb.rc" ] && break
  [ "$(date +%s)" -ge $end ] && break
  sleep 60
done
n=$(count)
$G/tt-project/harness/bin/fasth3-cpu python3 $G/tt-project/t875/vbsum875.py eros243f4 > /dev/null || exit 1
line=$(grep -m1 'f4_k2s23' $R/vbsum-eros243f4.txt | tr -s ' ' | sed 's/^ //')
if [ "$n" -ge 30 ] && ! grep -Eq 'n=[0-4]( |$)|(subject|background|imaging|motion|dynamic) -( |$)' <<< "$line" \
  && grep -q 'not lower than the default on any mean' <<< "$line"; then
  text="t951 first 2 low-res, 10Eros-Max 10 s 4 forwards: VBench of 5 seeds is in and holds: $line. Look and loudness (-0.8 LU) passed before, so the cell passes by the rule; default-on line for #884: LOWRES_DEFAULTS (EROS_MAX_BETA7_FIX1, 72, 48, 84, 4): (2, \"2/3\"). The wake confirms."
else
  text="t951 first 2 low-res, 10Eros-Max 10 s 4 forwards: $n of 30 VBench logs in, no automatic pass: $line. The wake judges."
fi
echo "$text" | tee $R/first2-note.txt
$G/tt-project/harness/bin/ttp note "$text"
