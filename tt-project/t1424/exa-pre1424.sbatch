#!/bin/bash
# t1424 (exabox, one self-ending CPU-only batch, no device use): the seconds-long hugepage pre-check of the node Slurm
# gives it, then the two python trees unpacked under /data/smarton/fasth3/t1424 (today's ltx-rt 74d30a3909cd and the
# 11-15 tree 6796f8d2b3e8). Ends clean (exit 0) when the pre-check fails: end.<job> then says "unfit".
# Submitted with plain sbatch on bh_wan_machines, no node named, bh-glx-120-b03u02 excluded (exa-sub1424.sh).
set -u; F=/data/smarton/fasth3; T=$F/t1424; n=$(hostname -s); j=${SLURM_JOB_ID:-nojob}
end() { echo "$1 node=$n job=$j $(date -u +%FT%TZ) $2" > $T/end.$j.tmp && mv $T/end.$j.tmp $T/end.$j; echo "T1424_PRE=$1 $2"; exit 0; }
echo "[t1424-pre] job $j on $n at $(date -u +%FT%TZ)"
grep -E 'HugePages_(Total|Free)|Hugepagesize' /proc/meminfo; free -g | sed -n 1,2p; uptime
mib=$(awk '/^HugePages_Free/ {f = $2} /^Hugepagesize/ {s = $2} END {print int(f * s / 1024)}' /proc/meminfo)
echo "[t1424-pre] $n: $mib MiB of hugepages free, $(ls /dev/tenstorrent 2>/dev/null | wc -l) chips listed (none opened)"
[ "$mib" -ge 1024 ] || end unfit "only $mib MiB of hugepages free (the weights' pin ring needs 1024)"
for s in 74d30a3909cd 6796f8d2b3e8; do
  d=$T/tree-$s
  if [ "$(cut -c1-12 $d/COMMIT 2>/dev/null)" = $s ] && [ -e $d/.staged ]; then echo "[t1424-pre] $d already staged"; continue; fi
  (cd $T/in && sha256sum -c --quiet tree-$s.tgz.sha256) || end failed "tree-$s.tgz does not match its sha256"
  rm -rf $d.new $d; mkdir -p $d.new && tar -xzf $T/in/tree-$s.tgz -C $d.new || end failed "tree-$s.tgz did not unpack"
  [ "$(cut -c1-12 $d.new/COMMIT 2>/dev/null)" = $s ] || end failed "tree-$s has no COMMIT $s"
  touch $d.new/.staged; mv $d.new $d; echo "[t1424-pre] staged $d ($(find $d -type f | wc -l) files)"
done
# what a render of old Eros here would still need (read only)
echo "[t1424-pre] raw q7a: $(ls $F/models/*/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors 2>/dev/null | head -1 || true)"
echo "[t1424-pre] converted q7a: $(ls -d $F/dit_cache/*/minimax-h3/*q7a* 2>/dev/null | head -3 | paste -sd' ')"
echo "[t1424-pre] builds: $(ls $F/trees 2>/dev/null | tail -5 | paste -sd' ')"
end fit "$mib MiB of hugepages free; trees 74d30a3909cd and 6796f8d2b3e8 staged"
