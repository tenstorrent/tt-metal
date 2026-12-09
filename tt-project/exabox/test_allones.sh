#!/bin/bash
# test_allones.sh: CPU-only check that the exabox job script refuses a node whose chips read all ones (0xffffffff)
# before the device step starts. No device, no Slurm, no ssh: fh-job.sbatch runs in a sandbox with a copy of the
# driver's per-chip files (FH_SYSFS) and stand-ins for ls /dev/tenstorrent, df, curl and hostname.
# Case "broken" holds 8 of 32 chips reading all ones as clock and firmware version (aiclk 24x1350 8x4294967295,
# firmware 24x19.17.1.0 8x255.255.255.255); case "id" holds one chip whose id alone reads all ones. The job script's
# Cases "mute", "gone" and "one" hold chips that do not answer at all (clock file empty or missing: 32, 32 and 1 of 32).
# The job script's memory check is set to 0 G, so any machine can run this.
#   usage: tt-project/exabox/test_allones.sh [<dir with fh-lib.sh and fh-job.sbatch>]   (default: remote/ beside it)
set -u
SRC=${1:-$(dirname "$(readlink -f "$0")")/remote}; S=$(mktemp -d); trap 'rm -rf $S' EXIT; fails=0
ok() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: got '$2', want '$3'"; fails=$((fails + 1)); fi; }
mkdir -p $S/bin $S/stub $S/trees/t
for f in fh-lib.sh fh-job.sbatch; do sed "s|/data/smarton/fasth3|$S|g; s|^FH_MIN_FREE_G=[0-9]*|FH_MIN_FREE_G=0|" $SRC/$f > $S/bin/$f; done
echo build_key=k | tee $S/trees/.t.want > $S/trees/.t.built
printf '#!/bin/bash\n[ "$1" = /dev/tenstorrent ] && { seq 0 31; exit 0; }\nexec /bin/ls "$@"\n' > $S/stub/ls
printf '#!/bin/bash\ncase "$*" in *avail*) echo 999G;; *pcent*) echo 50%%;; esac\n' > $S/stub/df
printf '#!/bin/bash\necho testnode\n' > $S/stub/hostname; printf '#!/bin/bash\nexit 7\n' > $S/stub/curl; chmod +x $S/stub/*
chips() {  # <name> <how many of the 32 chips read all ones> [<file that reads all ones> <value>]
  local i d; rm -rf $S/sys-$1
  for i in $(seq 0 31); do
    d="$S/sys-$1/tenstorrent!$i"; mkdir -p "$d"; echo 1350 > "$d/tt_aiclk"; echo 19.17.1.0 > "$d/tt_fw_bundle_ver"; echo 1E2A3B4C5D6E7F80 > "$d/tt_asic_id"
    [ $i -lt $((32 - $2)) ] || if [ $# -gt 2 ]; then echo "$4" > "$d/$3"; else echo 4294967295 > "$d/tt_aiclk"; echo 255.255.255.255 > "$d/tt_fw_bundle_ver"; fi
  done
}
job() {  # <name>: one device-mode run of the job script on that node state; sets rc
  rm -rf $S/run $S/nodes; mkdir -p $S/run; echo 'echo ran > $FH_OUT/ran' > $S/run/job.sh
  FH_SYSFS=$S/sys-$1 FH_MODE=device FH_JOBDIR=$S/run FH_TREES=t FH_MINUTES=2 FH_NAME=test SLURM_JOB_ID=1 SLURM_JOB_PARTITION=p \
    PATH=$S/stub:$PATH bash $S/bin/fh-job.sbatch > $S/out-$1.txt 2>&1; rc=$?
}
chips broken 8; chips healthy 0; chips id 1 tt_asic_id FFFFFFFFFFFFFFFF
ok "the recorded clock line"       "$(FH_SYSFS=$S/sys-broken bash -c ". $S/bin/fh-lib.sh; fh_aiclk")" "24x1350 8x4294967295 "
ok "broken node: chips counted"    "$(FH_SYSFS=$S/sys-broken bash -c ". $S/bin/fh-lib.sh; fh_allones" 2>&1)" 8
ok "healthy node: none counted"    "$(FH_SYSFS=$S/sys-healthy bash -c ". $S/bin/fh-lib.sh; fh_allones" 2>&1)" 0
ok "an id alone reading all ones"  "$(FH_SYSFS=$S/sys-id bash -c ". $S/bin/fh-lib.sh; fh_allones" 2>&1)" 1
job broken
ok "broken node: job exits 30 (the run driver then takes the next candidate)" $rc 30
ok "broken node: job.sh never ran" "$(ls $S/run/ran 2>/dev/null)" ""
ok "broken node: recorded as unfit (fh-submit.sh skips it for 12 h)" "$(grep -c '8 of 32 chips read 0xffffffff' $S/nodes/testnode.bad 2>/dev/null)" 1
job healthy
ok "healthy node: job exits 0"     $rc 0
ok "healthy node: job.sh ran"      "$(cat $S/run/ran 2>/dev/null)" ran
ok "healthy node: not recorded"    "$(ls $S/nodes/testnode.bad 2>/dev/null)" ""
# chips that do not answer at all (bh-glx-120-b05u08, 12-09: every entry in /dev/tenstorrent, every sysfs read empty)
silent() {  # <name> <how many of the 32 chips do not answer> <empty|gone>: the clock file is empty or missing
  local i; chips $1 0
  for i in $(seq $((32 - $2)) 31); do
    if [ $3 = empty ]; then : > "$S/sys-$1/tenstorrent!$i/tt_aiclk"; : > "$S/sys-$1/tenstorrent!$i/tt_fw_bundle_ver"; else rm -f "$S/sys-$1/tenstorrent!$i/tt_aiclk"; fi
  done
}
silent mute 32 empty; silent gone 32 gone; silent one 1 empty
ok "healthy node: 32 chips answer"   "$(FH_SYSFS=$S/sys-healthy bash -c ". $S/bin/fh-lib.sh; fh_reads" 2>&1)" 32
ok "broken node: 24 chips answer"    "$(FH_SYSFS=$S/sys-broken bash -c ". $S/bin/fh-lib.sh; fh_reads" 2>&1)" 24
ok "empty reads: no chip answers"    "$(FH_SYSFS=$S/sys-mute bash -c ". $S/bin/fh-lib.sh; fh_reads" 2>&1)" 0
ok "empty reads: none reads all ones (the old check alone passed)" "$(FH_SYSFS=$S/sys-mute bash -c ". $S/bin/fh-lib.sh; fh_allones" 2>&1)" 0
ok "no clock files: no chip answers" "$(FH_SYSFS=$S/sys-gone bash -c ". $S/bin/fh-lib.sh; fh_reads" 2>&1)" 0
for c in mute gone one; do
  job $c
  ok "$c: job exits 30"              $rc 30
  ok "$c: job.sh never ran"          "$(ls $S/run/ran 2>/dev/null)" ""
  ok "$c: recorded as unfit"         "$(grep -c 'chips answer a clock read' $S/nodes/testnode.bad 2>/dev/null)" 1
done
ok "one silent chip: the record counts 31" "$(grep -c 'only 31 of 32 chips answer' $S/nodes/testnode.bad 2>/dev/null)" 1
# the pre-check script itself: its .fit line carries the count, and it writes none when a chip does not answer
NC=$(dirname "$(readlink -f "$0")")/jobs/node-check.sh
rm -rf $S/run $S/nodes; mkdir -p $S/run; cp $NC $S/run/job.sh
FH_SYSFS=$S/sys-healthy FH_MODE=device FH_JOBDIR=$S/run FH_TREES=t FH_MINUTES=2 FH_NAME=test SLURM_JOB_ID=1 SLURM_JOB_PARTITION=p \
  PATH=$S/stub:$PATH bash $S/bin/fh-job.sbatch > $S/out-nc.txt 2>&1; rc=$?
ok "pre-check on a healthy node: exit 0" $rc 0
ok "pre-check on a healthy node: .fit says 32 answer" "$(grep -c ' 32 answer a clock read' $S/nodes/testnode.fit 2>/dev/null)" 1
rm -rf $S/nodes; mkdir -p $S/nodes
( cd $S/run && FH_SYSFS=$S/sys-mute FH_MODE=device FH_BIN=$S/bin SLURM_JOB_ID=1 PATH=$S/stub:$PATH bash $S/run/job.sh > $S/out-nc2.txt 2>&1 ); rc=$?
ok "pre-check script alone on silent chips: exit 30" $rc 30
ok "pre-check script alone on silent chips: no .fit" "$(ls $S/nodes/testnode.fit 2>/dev/null)" ""
[ $fails = 0 ] && echo "PASS" || { echo "$fails check(s) failed"; tail -n 5 $S/out-*.txt; exit 1; }
