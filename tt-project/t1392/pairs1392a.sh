#!/bin/bash
# Task #1392 part A: pair files for the note to sulphur. Left: served Mystic (v1tm025), text-only prompt, blx04 job 156.
# Right: Mystic 0.25 on the full ErosMax file (v1nm025) + LightX2V, tree request, blx04 job 175. Seeds 42 / 43 / 44,
# raw exports, 1280 px wide, labelled. CPU only, each call through fasth3-cpu; what is on disk is not made again.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
exec 8>&-
P=/home/smarton/fasth3/private/blur-textonly; O=$P/mystic-fullfile/pairs; mkdir -p "$O" "$P/mystic-fullfile/log"
rc=0
for s in 42 43 44; do
    o=$O/mystic-served-textonly-vs-fullfile-tree-s$s.mp4
    [ -s "$o" ] && continue
    "$CPU" "$PY" -I "$T/t1361/pairs1361.py" video "$o" "served Mystic, text-only prompt, s$s" "$P/mystic/clips/mys-ex4s-10-f8r3l-text-s$s-raw.mp4" \
        "Mystic 0.25 on full ErosMax + LightX2V, tree request, s$s" "$P/mystic-fullfile/clips/lxf-ex4s-10-f4-2p-tree-s$s-raw.mp4" >> "$P/mystic-fullfile/log/pairs1392a.log" 2>&1 </dev/null || rc=1
done
ls -l "$O"/mystic-served-textonly-vs-fullfile-tree-s4[234].mp4
exit $rc
