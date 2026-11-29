#!/bin/bash
# Waits for sulphur's whole 0.25 Mystic file (wait025.sh; it also passes at 02:00 PST 11-29), then runs
# onpass025.sh: land025.sh pushes the hash commit when the whole file's hash matches, and lands nothing
# on a mismatch. Run detached, model-free:
#   ttp detach land025w --idle-ok "waits on sulphur's copy of the 0.25 Mystic file" -- bash watch025.sh
D=/home/smarton/fasth3/tt-metal/tt-project/t997
until bash $D/wait025.sh > /dev/null 2>&1; do sleep 60; done
bash $D/onpass025.sh
ttp progress report result --key t997-land025 "0.25 hash landing: land025 rc $(cat $D/land025.rc 2>/dev/null)" || true
exit 0
