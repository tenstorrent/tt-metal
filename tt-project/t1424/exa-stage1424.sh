#!/bin/bash
# t1424 (blx04, detached): copies the two packed python trees (source files only) for the pending pre-check batch
# (Slurm job in exa.job, submitted 02:20 PST 12-07 with exa-sub1424.sh) to exabox over FastH3's one shared connection:
# one rsync, resumable with --partial (a rerun resumes; no retry loop), then one ssh that checks the sha256 there.
# Writes exa.copied beside it when both match.
set -u; R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1424; X=/home/smarton/fasth3/data/t1424/tmp/exa
C=$R/tt-project/harness/bin/fasth3-exabox-conn
$C up || { echo "exabox connection down"; exit 75; }
timeout 1400 rsync -a --partial --inplace --info=stats1 -e "ssh $($C opts)" $X/root/in/ exabox-login:/data/smarton/fasth3/t1424/in/
rc=$?; [ $rc = 0 ] || { echo "rsync rc=$rc (a rerun resumes)"; exit 1; }
out=$(timeout 120 $C ssh 'cd /data/smarton/fasth3/t1424/in && sha256sum -c tree-74d30a3909cd.tgz.sha256 tree-6796f8d2b3e8.tgz.sha256 && echo COPIED' 2>&1 | tail -3); echo "$out"
case "$out" in *COPIED*) echo "$out" > $D/exa.copied.tmp && mv $D/exa.copied.tmp $D/exa.copied;; *) exit 1;; esac
