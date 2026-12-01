#!/bin/bash
# notes1064.sh: sends one 'result:' note per step-2 arm of task 1064 as soon as both its seeds are scored (the
# coordinator's 17:50 PST update). Arms at or under Chili's fur F have their ABSENT note from fin1064.sh instead.
# Ends when fin1064 has ended (its rc file) and every scored arm is noted. CPU only, reads the score files.
set -u
R=/home/smarton/fasth3/tt-metal; PY=$R/python_env/bin/python; D=/home/smarton/fasth3/data/t1064; T=$R/tt-project/t1064
RUN=$R/tt-project/state/runs/3869
send() {
    nice -n 19 "$PY" -I "$T/report1064.py" armnotes | while IFS='|' read -r arm text; do
        grep -qx "$arm" "$D/arm-noted.txt" 2>/dev/null && continue
        ttp note "$text Scored by $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')." && echo "$arm" >> "$D/arm-noted.txt" && echo "noted $arm"
    done
}
while :; do
    send
    [ -e "$RUN/fin1064.rc" ] && break
    sleep 60
done
send
echo NOTES-DONE
