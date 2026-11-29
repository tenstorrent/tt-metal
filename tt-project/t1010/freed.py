#!/usr/bin/env python3
"""t1010: how much `du` shrinks if the given folders are deleted: the blocks of every inode whose links all lie in them."""
import os, sys

seen = {}  # (dev, ino) -> [links found here, nlink, bytes on disk]
per = {}
for top in sys.argv[1:]:
    for d, dirs, files in os.walk(top):
        for fn in files + [x for x in dirs if os.path.islink(os.path.join(d, x))]:
            st = os.lstat(os.path.join(d, fn))
            r = seen.setdefault((st.st_dev, st.st_ino), [0, st.st_nlink, st.st_blocks * 512, top])
            r[0] += 1
total = 0
for n, nlink, b, top in seen.values():
    if n == nlink:
        total += b
        per[top] = per.get(top, 0) + b
for top in sys.argv[1:]:
    print(f"{per.get(top, 0) / 2**30:7.2f} G first counted in {top}")
print(f"{total / 2**30:7.2f} G freed by deleting all {len(sys.argv) - 1}")
