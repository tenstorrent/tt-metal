#!/bin/bash
# t966: wait for the device chain and the checks of the run that started them, then land (land966.sh) if both
# passed. Run detached in that run, after chain966 and `ttp checks --detach`, with ponytail.json in its run dir:
#   ttp detach finish966 --idle-ok "waits on the blx04 broker, then the push queue" -- bash tt-project/t966/finish966.sh
# Exit: land966.sh's (0 landed and notes posted; 3 not ready; 4 the push did not land; 8 landed, a note step
# failed), or 5: the chain did not finish both lengths, 6: the checks did not pass. Nothing is pushed on 3, 5, 6.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t966; T=$P/harness/bin/ttp; RUN=${TTP_RUN_DIR:?}
cd $P/worktrees/t966 || exit 3
say() { echo "[finish966] $(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
end() { $T progress report "$1" --key t966-land "$2" || true; say "$2"; exit "$3"; }
while :; do $T detach --check $RUN/chain966.rc > /dev/null 2>&1; r=$?; [ $r = 1 ] || break; sleep 30; done
[ "$(cat $D/chain966.done 2>/dev/null)" = 0 ] ||
  end failure "the device chain ended without both lengths (check rc=$r, done=$(cat $D/chain966.done 2>/dev/null)): nothing pushed" 5
say "the device chain finished: $(tail -2 $D/chain966.results | head -1)"
while [ ! -e $RUN/checks.rc ]; do sleep 20; done
$T checks --result $RUN --passed > $RUN/finish966.checks 2>&1 ||
  end failure "ttp checks did not pass on the head ($(tail -1 $RUN/finish966.checks)): nothing pushed" 6
say "checks passed"
jobs=$(grep -o 'job=[0-9]*' $D/chain966.results | cut -d= -f2 | paste -sd' ' | sed 's/ / and /g')
bash $D/land966.sh "blx04 jobs $jobs"; rc=$?
k=failure; [ $rc = 0 ] && k=result
end $k "land966.sh rc=$rc: $(cat /home/smarton/fasth3/data/t966/land/landed.sha 2>/dev/null || echo not landed)" $rc
