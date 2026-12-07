#!/bin/bash
# CPU-only: remote/fh-submit.sh takes a cpu job over 30 minutes only with --ref-render (a CPU-only reference render of
# the authors' code: up to 480, never 20; charter exabox line), and --ref-render only for a cpu job. The job folder
# does not exist, so every call ends before any Slurm or disk call.
set -u
X=$(dirname "$(readlink -f "$0")"); fails=0
try() {  # try <want: time|dir|mode> <options...>
  local want=$1 out rc pat; shift
  out=$(bash $X/remote/fh-submit.sh --dir /nonexistent/t1420 "$@" 2>&1); rc=$?
  case $want in time) pat="refused: --time";; dir) pat="need --dir";; mode) pat="--ref-render is for a cpu job";; esac
  case $out in *"$pat"*) [ $rc = 5 ] && echo "ok   $* -> $want" || { echo "FAIL $* rc $rc"; fails=1; };; *) echo "FAIL $*: $out"; fails=1;; esac
}
try time --mode cpu --time 31
try dir --mode cpu --time 30
try dir --mode cpu --time 31 --ref-render
try dir --mode cpu --time 480 --ref-render
try time --mode cpu --time 481 --ref-render
try time --mode cpu --time 20 --ref-render
try mode --mode device --time 10 --ref-render
try time --mode device --time 31
exit $fails
