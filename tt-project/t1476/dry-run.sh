#!/usr/bin/env bash
# dry-run.sh (FastH3 task 1476, run 5603): one dry run of FastH3's three push test commands on the spill host
# yyz2-d26u02, on the current origin/ltx-rt head, composed as the harness's spill route composes them:
#   <checks.spill_wrap_cmd> bash -e -o pipefail -c '<run>'   with cwd = a full checkout of the head.
# It also makes the seed clone (`delivery.checks_seed`): a bare single-branch clone of the public repo's ltx-rt made on
# the host itself (no token, nothing through the relay), so the harness's first copy sends only the commits it lacks.
# Host CPU only, nice 19, the wrapper's 8 cores; files only under /mnt/raid/smarton/fasth3-checks; dry/ is removed.
# Exit 0 DRY_OK, 1 DRY_FAIL, 75 not now (a guard refused). Start: ttp detach dry1476 --idle-ok "..." -- <this>
set -u
ROOT=/home/smarton/fasth3/tt-metal
BOX=${1:-yyz2-d26u02}  # task 1551: the spill host as an argument (yyz2-c31u02)
ST=/mnt/raid/smarton/fasth3-checks
RC=4,5,36-41
CH='"${FASTH3_CHECKS:-/home/smarton/fasth3/tt-metal/tt-project/harness/checks}"'
SHA=$(git -C "$ROOT" rev-parse origin/ltx-rt) || exit 1
stamp() { TZ=America/Los_Angeles date '+%H:%M:%S %Z'; }
on() {  # on <remote bash script>: one ssh under the box's shared lock
    local b; b=$(printf '%s' "$1" | base64 -w0)
    ttp lock --shared --timeout 120 "$BOX" -- ssh -o BatchMode=yes -o ConnectTimeout=20 "$BOX" "echo $b | base64 -d | bash"
}
guard() {
    "$ROOT/tt-project/harness/bin/fasth3-checks-spill-pre" "$BOX" || { echo "DRY_NOT_NOW pre hook"; exit 75; }
    ttp occupancy "$BOX" --step test >/dev/null || { echo "DRY_NOT_NOW occupancy"; exit 75; }
}
echo "dry-run start $(stamp) head $SHA"
guard
on "set -e; export GIT_TERMINAL_PROMPT=0; cd $ST
if [ ! -d seed.git ]; then rm -rf seed.git.part
  timeout 1500 nice -n 19 taskset -c $RC git clone -q --bare --single-branch --branch ltx-rt https://github.com/tenstorrent/tt-metal.git seed.git.part
  mv seed.git.part seed.git; fi
git -C seed.git cat-file -e $SHA^{commit} 2>/dev/null || timeout 600 nice -n 19 taskset -c $RC git -C seed.git fetch -q origin '+refs/heads/ltx-rt:refs/heads/ltx-rt'
git -C seed.git cat-file -e $SHA^{commit}
echo \"SEED_OK \$(du -sh seed.git | cut -f1) shallow=\$(git -C seed.git rev-parse --is-shallow-repository) head=\$(git -C seed.git rev-parse --short=12 refs/heads/ltx-rt)\"
rm -rf dry; mkdir dry
nice -n 19 taskset -c $RC git clone -q --shared --no-checkout seed.git dry/$SHA
nice -n 19 taskset -c $RC git -C dry/$SHA checkout -q --detach $SHA
echo \"CHECKOUT_OK \$(git -C dry/$SHA rev-parse --short=12 HEAD) \$(du -sh dry | cut -f1)\"" || { echo "DRY_FAIL seed or checkout (rc $?) $(stamp)"; exit 1; }
echo "seed and checkout done $(stamp)"
fail=0
for x in ltx-unit-tests ltx-ref-tests h3-host-tests; do
    guard
    on "cd $ST/dry/$SHA || exit 9
if [ $x = h3-host-tests ] && [ ! -e models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py ]; then echo 'CHECK $x skipped (if_exists)'; exit 0; fi
s=\$(date +%s); $ST/bin/fasth3-checks-wrap bash -e -o pipefail -c '$CH/$x.sh' > $ST/dry/$x.log 2>&1; rc=\$?; e=\$(date +%s)
echo \"CHECK $x rc \$rc \$((e-s)) s: \$(grep -aE '[0-9]+ (passed|failed|error)' $ST/dry/$x.log | tail -n 2 | tr '\n' ' ' | cut -c1-300)\"
[ \$rc = 0 ] || { echo '--- tail'; tail -c 1500 $ST/dry/$x.log; }
exit \$rc" || fail=1
done
on "cd $ST && git -C dry/$SHA status --porcelain | head -n 5; rm -rf dry; echo \"CLEAN \$(du -sh $ST | cut -f1) \$(df -h /mnt/raid | tail -n 1 | tr -s ' ' | cut -d' ' -f4,5)\"; uptime | sed 's/.*load/load/'"
[ $fail = 0 ] && { echo "DRY_OK $SHA $(stamp)"; exit 0; }
echo "DRY_FAIL $SHA $(stamp)"; exit 1
