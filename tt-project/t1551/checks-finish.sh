#!/bin/bash
# t1551: finish the push-check overflow on yyz2-c31u02 after the stage: (1) the seed clone on the box (a bare
# single-branch clone of the public repo's ltx-rt, made on the box, no token; as tt-project/t1476/dry-run.sh made it
# on the old host), (2) tt-project/t1551/checks-after.sh (mirror base, ledger entry, full pre-check), (3) one dry
# run of the three push test scripts under the wrapper there (tt-project/t1476/dry-run.sh yyz2-c31u02).
# Host CPUs 4,5,36-41 at nice 19; files only under /mnt/raid/smarton/fasth3-checks (ledger 8347) and the mirror.
R=/home/smarton/fasth3/tt-metal; H=$R/tt-project/harness; D=/home/smarton/fasth3/data/t1551; A=yyz2-c31u02
ST=/mnt/raid/smarton/fasth3-checks; RC=4,5,36-41
say() { echo "$(TZ=America/Toronto date '+%H:%M EST %m-%d') $*" >> "$D/checks.log"; }
fail() { say "FAILED: $*"; touch "$D/CHECKS_FAILED"; exit 1; }
cd "$R" || exit 1
rm -f "$D/CHECKS_FAILED" "$D/CHECKS_READY" "$D/CHECKS_DRY_OK"
"$H/bin/fasth3-checks-spill-pre" --box "$A" >> "$D/checks.log" 2>&1 || fail "the box pre-check refuses $A"
ttp occupancy "$A" --step test > /dev/null || fail "occupancy refuses $A"
remote="set -e; export GIT_TERMINAL_PROMPT=0; cd $ST
if [ ! -d seed.git ]; then rm -rf seed.git.part
  timeout 1500 nice -n 19 taskset -c $RC git clone -q --bare --single-branch --branch ltx-rt https://github.com/tenstorrent/tt-metal.git seed.git.part
  mv seed.git.part seed.git; fi
echo \"SEED_OK \$(du -sh seed.git | cut -f1) shallow=\$(git -C seed.git rev-parse --is-shallow-repository) head=\$(git -C seed.git rev-parse --short=12 refs/heads/ltx-rt)\""
b=$(printf '%s' "$remote" | base64 -w0)
out=$(ttp lock --shared --timeout 120 "$A" -- ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$A" "echo $b | base64 -d | bash" 2>&1 < /dev/null | tail -n 2 | tr '\n' ' ' | cut -c1-300)
say "seed clone: $out"
case $out in *SEED_OK*) ;; *) fail "no seed clone on $A" ;; esac
"$R/tt-project/t1551/checks-after.sh" || exit 1
[ -e "$D/CHECKS_READY" ] || fail "checks-after.sh left no CHECKS_READY"
"$R/tt-project/t1476/dry-run.sh" "$A" > "$D/dry.log" 2>&1; rc=$?
say "dry run rc $rc: $(grep -E '^(CHECK|DRY_|CLEAN)' "$D/dry.log" | tr '\n' ';' | cut -c1-700)"
[ "$rc" -eq 0 ] || fail "the dry run of the three check scripts did not pass (log $D/dry.log)"
touch "$D/CHECKS_DRY_OK"
