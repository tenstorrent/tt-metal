#!/bin/bash
# t1147: one read-only pass over the data folder (run through fasth3-cpu under a timeout):
# every symlink with its target, every regular file of 16 MiB or more and every yuv, npy, pt or csv of 1 MiB or more (size, link
# count, mtime, inode),
# and the first-level build trees. Writes *.raw beside this script; deletes nothing.
D=/home/smarton/fasth3/data
T=${T1147_OUT:-/home/smarton/fasth3/tt-metal/tt-project/t1147}
find "$D" -xdev \
  \( -type l -fprintf "$T/links.raw" '%p\t%l\n' \) , \
  \( -type f \( -size +16383k -o \( -size +1023k \( -name '*.yuv' -o -name '*.npy' -o -name '*.pt' -o -name '*.csv' \) \) \) -fprintf "$T/files.raw" '%s\t%n\t%T@\t%i\t%p\n' \) , \
  \( -type d -name 'tree*' -fprintf "$T/trees.raw" '%p\n' \)
echo "scan rc=$? $(TZ=America/Los_Angeles date '+%F %T %Z')"
# symlinks kept by open tasks outside the data folder: their tt-project folders (root and worktrees)
: > "$T/links-tp.raw"
for n in $(awk '{print $1}' "$T/open-tasks.txt"); do
  for d in /home/smarton/fasth3/tt-metal/tt-project/t$n /home/smarton/fasth3/tt-metal/tt-project/worktrees/t$n/tt-project/t$n; do
    [ -d "$d" ] && timeout 60 find "$d" -maxdepth 6 -type l -printf '%p\t%l\n' >> "$T/links-tp.raw"
  done
done
echo "links-tp rc=$? $(wc -l < "$T/links-tp.raw")"
