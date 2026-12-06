#!/usr/bin/env bash
# Task 1388: the chains named on the command line one after the other, so this task has one job in blx04's line at a
# time (FastH3 device jobs run one at a time, behind other tenants). A chain that ended with a device fault (rc 99)
# stops the wrapper: no next chain on a faulty box. <name>.done holds 0 when every chain ended 0, else 1. A rerun
# skips a chain whose .done is 0.
#   first1388.sh <name> <chain>...   chains: q3 q3b vb vh q10a q10b q10d q10f q10g
#     q3    old Eros on the head, seeds 42-44: arm a31 (3 small + 1 full), b41 (4 small + 1 full), tx (one pass, text-only
#           prompt) and sv (as served): sv is the same-process time base, and its hash against task 1357's kept clip
#           shows the weights file under its new path is the served one
#     q3b   the arms of RULE-2P.txt's addition of 12-05 22:08 PST on seeds 42-44: a31t (a31 with the text-only prompt),
#           f24 (3 small forwards, learned upscale, re-noise to the file's node 24, one full-size forward) and f24t
#           (f24 with the text-only prompt); served and tx are job 179's clips (kept records are skipped)
#     vb    ErosMax two passes (2p4) seed 42 on ltx-rt 2e9396fa9340
#     vh    the same on the head 8f7435b42188: its clip must equal vb's by hash
#     q10a  arm a31 on seeds 45-51;  q10b  arm b41 on seeds 45-51 (the better arm of RULE-2P.txt only)
#     q10d  arm a31t,  q10f  arm f24,  q10g  arm f24t on seeds 45-51 (only the arm that meets the six conditions)
#           each with sv on seeds 45-51 in the same job: served is measured at the same tree and decode
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1388
W=${1:?name}; shift
plan() { local a=$1 s o=; shift; for s in "$@"; do o="$o,ex4fl-10-$a-s$s"; done; echo "${o#,}"; }
rm -f "$D/$W.done"
rc=0
for c in "$@"; do
    n=c1388$c
    case $c in
        q3) set -- q7a "$(plan a31 42 43 44),$(plan b41 42 43 44),$(plan tx 42 43 44),$(plan sv 42 43 44)" - 2 ;;
        q3b) set -- q7a "$(plan a31t 42 43 44),$(plan f24 42 43 44),$(plan f24t 42 43 44)" - 2 ;;
        vb) set -- v1tb "$(plan 2p4 42)" - 2 ;;
        vh) set -- v1t "$(plan 2p4 42)" - 2 ;;
        q10a) set -- q7a "$(plan a31 45 46 47 48 49 50 51),$(plan sv 45 46 47 48 49 50 51)" - 2 ;;
        q10b) set -- q7a "$(plan b41 45 46 47 48 49 50 51),$(plan sv 45 46 47 48 49 50 51)" - 2 ;;
        q10d) set -- q7a "$(plan a31t 45 46 47 48 49 50 51),$(plan sv 45 46 47 48 49 50 51)" - 2 ;;
        q10f) set -- q7a "$(plan f24 45 46 47 48 49 50 51),$(plan sv 45 46 47 48 49 50 51)" - 2 ;;
        q10g) set -- q7a "$(plan f24t 45 46 47 48 49 50 51),$(plan sv 45 46 47 48 49 50 51)" - 2 ;;
        *) echo "unknown chain $c" >&2; rc=1; continue ;;
    esac
    if [ "$(cat "$D/$n.done" 2> /dev/null)" != 0 ]; then
        "$D/chain1388.sh" "$n" "$1" "$2" "$3" "$4"
    fi
    r=$(cat "$D/$n.done" 2> /dev/null || echo none)
    echo "$n ended rc $r $(TZ=America/Los_Angeles date '+%H:%M PST')"
    [ "$r" = 0 ] || rc=1
    [ "$r" = 99 ] && break
done
echo $rc > "$D/$W.done"
exit 0
