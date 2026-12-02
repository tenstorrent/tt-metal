#!/bin/bash
# twins1124.sh: the device twins of task #1124's CPU references, one label after another, so never more than one of
# this task's jobs waits on blx04's broker. Each label is one chain1124.sh (its jobs, retries and memory wait).
# A label whose test failed (chain fail 1) or that met a device fault (99) ends the labels of its tree: the next
# wake reads the log first. Launch: ttp detach twins1124 --idle-ok "waits on the blx04 broker" -- bash twins1124.sh
set -u
D=$(cd "$(dirname "$0")" && pwd)
HF="c4-s42,c4-s42-sol0,ex4-s44"; HFD="c4-s42,ex4-s44"; LX="c4-s42,ex4-s44"; LXO="-"  # no shift-12 clips since 00:18 PST 12-02 (run1124.sh drops them from older plans too)
bad=
one() {  # <name> <label> <plan> <optional plan>
  local tree=ltx-rt rc; case $2 in *.e) tree=main ;; esac
  case " $bad " in *" $tree "*) echo "$1 ($2) skipped: an earlier $tree label failed"; return ;; esac
  bash $D/chain1124.sh "$@" || true
  rc=$(cat $D/$1.done 2>/dev/null)
  echo "$1 ($2) ended fail=${rc:-?} $(TZ=America/Los_Angeles date '+%H:%M PST'): $(tail -1 $D/$1.results 2>/dev/null)"
  case ${rc:-1} in 1 | 99 | 13) bad="$bad $tree" ;; esac
  [ "${rc:-1}" != 99 ] || { echo "device fault: nothing more is submitted"; exit 9; }
}
# tw-hfs (hf.s) is kept: blx04 job 114, 3 clips (its exit 6 was run1124.sh's own pass check, since fixed).
# Order since 01:55 PST 12-02: main's LightX2V job 127 is already in line and is taken up again, then HyperFlow first.
one tw-lxe lx.e "$LX" "$LXO"
one tw-hfd hf.d "$HFD" -
one tw-hfe hf.e "$HFD" -
one tw-lxs lx.s "$LX" "$LXO"
one tw-lxd lx.d "$LX" "$LXO"
[ -z "$bad" ] || { echo "failed trees:$bad"; exit 1; }
echo "all labels done"
