#!/bin/bash
# end1770.sh (task 1770, run 7146): detached driver for the end of the authors' 243-frame render lxlong243b on
# yyz2-c31u02. Model-free, CPU and files only, no device. Safe to run twice (each stage is skipped when its mark exists).
# Order (the coordinator's updates of 14:15 and 15:50 PST 12-13: Quad's crash test on that box starts about 20:30 PST):
#   0 while the decode runs: copy the per-forward latents, the start noise and the text state off the box (sha256 checked)
#   1 wait for the render's rc file (a look a minute); still running at 20:20 PST: exit 5 (the run tells the new time)
#   2 fetch the outputs first (lx243.sh, FETCH_ONLY: frames.tar, final latents, record; FILES.sha256 checked)
#   3 ended1770.sh: the render-ended note to ttproject and `SENT render-ended:`
#   4 remove our own folder on the box (only after 0 and 2 passed; nothing uses it, all files ours, links not followed)
#   5 no FastH3 process left there: the reply to Quad's note dab26b34338cddb6 and `SENT render-ended quad:`
#   6 the reads on the project host (lx243.sh: encode, dark96.py, darkL.py rows)
# Exit 0: all stages ran (the log names any note or removal left to the run). 4: the render failed or is gone.
# 5: it still ran at 20:20 PST or the box did not answer until then. 7: the fetch did not complete.
cd /home/smarton/fasth3/tt-metal || exit 1
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t1740/lx243; H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1740; O=$R/out-n243
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"; SLIP=1797222000   # 20:20 PST 12-13
E=$D/early; mkdir -p $E $D/end
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say() { echo "$(now) $*"; }
onbox() { $T lock --cpu $H -- timeout 120 $SSH $H bash -s; }   # the remote script comes on stdin: its command line names no path

# 0: the intermediates (final: all four forwards ended 18:47 PST)
if [ ! -e $E/COPIED ]; then
  for try in 1 2 3 4 5 6; do
    $T lock --cpu $H -- $T copy -- rsync -a --partial --inplace --timeout=120 -e "$SSH" \
      "$H:$O/forward0[0-3].pt" "$H:$O/noise-*.pt" $H:$O/text-state.pt $E/ >> $D/end/early-rsync.log 2>&1; rc=$?
    [ $rc = 0 ] && break; say "early copy: try $try rc $rc"; sleep 30
  done
  if [ $rc = 0 ]; then
    echo "cd $O && sha256sum forward0[0-3].pt noise-*.pt text-state.pt" | onbox > $E/remote.sha256 2> $D/end/early-sha.err
    if [ -s $E/remote.sha256 ] && (cd $E && sha256sum -c remote.sha256 > sha.txt 2>&1) && [ "$(grep -c ': OK' $E/sha.txt)" = 8 ]; then
      touch $E/COPIED; say "early copy: 8 files equal to the box's sha256"
    else say "early copy: sha256 not equal or not read: $(grep -v ': OK' $E/sha.txt 2>/dev/null | head -n 2 | tr '\n' ' ')"; fi
  fi
fi

# 1: the render's end
while :; do
  $T detach --check --host $H --mirror /home/smarton/fasth3/tt-metal/tt-project/state/runs/7070 $R/detach/lxlong243b.rc > $D/end/check.out 2>&1; r=$?
  case $r in
    0) say "render lxlong243b ended with rc 0"; break ;;
    1|75|255) ;;
    *) say "render lxlong243b failed or is gone (check exit $r): $(tail -n 2 $D/end/check.out | tr '\n' ' ' | cut -c1-240)"; exit 4 ;;
  esac
  if [ "$(date +%s)" -ge $SLIP ]; then say "render lxlong243b not seen ended at 20:20 PST (last check exit $r): $(tail -n 1 $D/end/check.out | cut -c1-200)"; exit 5; fi
  sleep 60
done

# 2: the outputs first
for try in 1 2 3 4 5; do
  FETCH_ONLY=1 bash tt-project/t1740/lx243.sh >> $D/end/fetch.log 2>&1; rc=$?
  [ $rc = 75 ] || break
done
[ -e $D/in/CHECKED ] || { say "fetch: not complete (lx243.sh rc $rc): $(tail -n 2 $D/end/fetch.log | tr '\n' ' ' | cut -c1-300)"; exit 7; }
say "fetch: done, $(du -s --block-size=1M $D/in | cut -f1) MB in $D/in, equal to FILES.sha256"

# 3: ttproject
bash tt-project/t1740/ended1770.sh > $D/end/ended.log 2>&1; say "ended1770.sh exit $? (3 = note to ttproject sent): $(tail -n 1 $D/end/ended.log | cut -c1-200)"

# 4: our folder on the box
if [ -e $E/COPIED ] && [ ! -e $D/end/GONE ]; then
  onbox > $D/end/rm.out 2>&1 <<'REMOTE'
R=/mnt/raid/smarton/fasth3-t1740
[ -e "$R" ] || { echo "GONE $R (absent)"; exit 0; }
[ -d "$R" ] && [ ! -L "$R" ] || { echo "REFUSE: $R is not a plain folder"; exit 3; }
use=""
for p in /proc/[0-9]*; do
  c=$(readlink "$p/cwd" 2>/dev/null); a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
  case "$c $a" in *fasth3-t1740*) use="$use ${p#/proc/}" ;; esac
done
[ -z "$use" ] || { echo "REFUSE: in use by pid$use"; exit 4; }
[ "$(find "$R" -xdev ! -user "$(id -un)" -print -quit | wc -l)" = 0 ] || { echo "REFUSE: a file of another user under $R"; exit 5; }
rm -rf --one-file-system "$R"
[ ! -e "$R" ] && echo "GONE $R" || { echo "LEFT $R"; exit 6; }
REMOTE
  grep -q '^GONE' $D/end/rm.out && touch $D/end/GONE
  say "removal: $(tail -n 1 $D/end/rm.out | cut -c1-200)"
else
  [ -e $D/end/GONE ] || say "removal: not tried (the early copy is not checked): left to the run"
fi

# 5: Quad
if [ -e $D/end/GONE ] && [ ! -s $D/quad-note.id ]; then
  echo 'ps -eo pid=,user=,etime=,args= | grep -i fasth3 | grep -v "grep -i fasth3" | cut -c1-200; echo LISTED' | onbox > $D/end/ps.out 2>&1
  if grep -q '^LISTED' $D/end/ps.out && [ "$(grep -c -v '^LISTED' $D/end/ps.out)" = 0 ]; then
    t=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
    text="FastH3 task 1770, on your note dab26b34338cddb6: our CPU render lxlong243b on yyz2-c31u02 has ended (exit 0), its outputs are copied off the box and checked, and our folder /mnt/raid/smarton/fasth3-t1740 there is removed. As of $t nothing of FastH3 runs on yyz2-c31u02: its process list shows no process with fasth3 in its command line. Task 1770 starts nothing on that box until your free note. [Authored by AI]"
    $T note --reply dab26b34338cddb6 "$text" > $D/end/quad-note.out 2>&1; nr=$?
    id=$(sed -n 's/.* as \([0-9a-f]\{16\}\).*/\1/p' $D/end/quad-note.out | head -n 1)
    [ -n "$id" ] || id=$(grep -o -E '[0-9a-f]{16}' $D/end/quad-note.out | grep -v dab26b34338cddb6 | head -n 1)
    if [ $nr = 0 ] && [ -n "$id" ]; then
      echo "$id" > $D/quad-note.id
      $T note "SENT render-ended quad: $id (reply to Quad's note dab26b34338cddb6 at $t: nothing of FastH3 runs on yyz2-c31u02, our folder there is removed)" 2>&1 | cut -c1-200
      say "Quad: note $id sent"
    else say "Quad: note not sent (rc $nr): $(tail -n 2 $D/end/quad-note.out | tr '\n' ' ' | cut -c1-240): left to the run"; fi
  else say "Quad: a FastH3 process still runs on the box or the list was not read: $(head -n 3 $D/end/ps.out | tr '\n' ';' | cut -c1-300): note left to the run"; fi
fi

# 6: the reads here
bash tt-project/t1740/lx243.sh > $D/end/read.log 2>&1; rc=$?
say "lx243.sh exit $rc: $(tail -n 2 $D/end/read.log | tr '\n' ' ' | cut -c1-600)"
exit 0
