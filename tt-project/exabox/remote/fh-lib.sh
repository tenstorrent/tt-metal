# fh-lib.sh: shared settings of FastH3's exabox toolkit (sourced; lives in /data/smarton/fasth3/bin).
# Everything of ours on exabox is under $F. Slurm commands here print a "topology" banner: filter it.
F=/data/smarton/fasth3
FH_PART=bh_wan_machines                      # the user's partition; others only by --part, never bh_sc36_2
# candidates in order (EXABOX.md node table): clean CI health result and no bad history first
FH_NODES="bh-glx-120-a07u08 bh-glx-120-a06u02 bh-glx-120-a07u02 bh-glx-120-a06u08 bh-glx-120-a09u02"
# keep every job off these until the data centre repairs them (tray power faults; coordinator update 22:35 PST 11-26)
FH_KEEP_OFF="bh-glx-120-a08u02:DIIM-909 bh-glx-120-b02u02:DIIM-913 bh-glx-120-b02u08:DIIM-963 bh-glx-120-b03u02:DIIM-912"
FH_MIN_FREE_G=64                             # free host memory a node needs (a09u08 had 6-9 G on 11-26)
FH_HC_LOGS=/data/ci-provisioner/workflows/hc_dispatch   # the cluster's fabric health logs (read-only for us)
FH_MAX_JOBS=2                                # at most 2 nodes for all of FastH3 (each job holds one whole node)
fh_alloc() { echo "$(date -u +%FT%TZ) $*" >> $F/alloc.log; }
fh_slurm() { "$@" 2>/dev/null | grep -vi topology; }
# chip clocks as found, read-only from the driver's sysfs files: "<count>x<MHz> ..."
fh_aiclk() { cat /sys/class/tenstorrent/tenstorrent\!*/tt_aiclk 2>/dev/null | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}'; }
# the state of a tree that a build depends on (index entries of built sources; python, docs and models/ left out)
fh_build_key() { git -C "$1" ls-files -s | grep -vE '\.(py|md|ipynb|rst|png|jpg)$' | grep -vE "	(tt-project|models|docs|\.github)/" | sha1sum | cut -d' ' -f1; }
