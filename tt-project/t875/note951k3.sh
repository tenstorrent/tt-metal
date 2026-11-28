#!/bin/bash
# note951k3.sh <run dir of score951ra/rb>: task 951's first-3 VBench line the moment it is in. Waits, detached,
# until the 5 VBench logs of the first-3 arm of eros243f4 have their `VB ` line, or both scoring jobs ended; then
# writes vbsum-eros243f4.txt and posts the first-3 line with `ttp note`. The task's wake confirms and hands off.
# Run once more by hand it only prints the note it already posted.
# Launch: ttp detach note951k3 --idle-ok "waits on the scoring jobs score951ra/rb" -- bash tt-project/t875/note951k3.sh <run dir>
echo 'note951k3.sh is retired (user msg 1532: no default for first 3): tt-project/t875/final951.py does this step' >&2; exit 0
set -u
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t875; RUN=${1:?run dir of score951ra/rb}
[ -s $R/first3-note.txt ] && { cat $R/first3-note.txt; exit 0; }
count() { grep -l '^VB ' $R/vb/eros243f4_f4_k3s23_s[0-4].log 2> /dev/null | wc -l; }
end=$(($(date +%s) + 6 * 3600))
while [ "$(count)" -lt 5 ]; do
  [ -e "$RUN/score951ra.rc" ] && [ -e "$RUN/score951rb.rc" ] && break
  [ "$(date +%s)" -ge $end ] && break
  sleep 60
done
n=$(count)
$G/tt-project/harness/bin/fasth3-cpu python3 $G/tt-project/t875/vbsum875.py eros243f4 > /dev/null || exit 1
line=$(grep -m1 'f4_k3s23' $R/vbsum-eros243f4.txt | tr -s ' ' | sed 's/^ //')
if [ "$n" -ge 5 ] && ! grep -Eq 'n=[0-4]( |$)|(subject|background|imaging|motion|dynamic) -( |$)' <<< "$line" \
  && grep -q 'not lower than the default on any mean' <<< "$line"; then
  text="t951 first 3 low-res, 10Eros-Max 10 s 4 forwards (5.70 s a clip against 6.94 s for first 2): VBench of 5 seeds is in and holds: $line. Look and loudness (-1.4 LU) passed before, so the arm passes by the rule. The wake confirms and names the default."
else
  text="t951 first 3 low-res, 10Eros-Max 10 s 4 forwards: $n of 5 VBench logs in, no automatic pass: $line. The wake judges."
fi
echo "$text" | tee $R/first3-note.txt
$G/tt-project/harness/bin/ttp note "$text"
