# mkroot840.py <tree> <new root> <relative folder>=<replacement folder>...
# Builds a runtime root for one kernel arm: every entry of the tree is a symlink, except the folders on the way to a
# replaced folder (real folders) and the replaced folders themselves (copies of their replacement). .git is left out.
import os
import shutil
import sys

src, dst = sys.argv[1], sys.argv[2]
swaps = dict(a.split("=", 1) for a in sys.argv[3:])


def build(rel):
    s, d = os.path.join(src, rel), os.path.join(dst, rel)
    os.makedirs(d)
    for e in sorted(os.listdir(s)):
        r = os.path.join(rel, e) if rel else e
        if r == ".git":
            continue
        if r in swaps:
            shutil.copytree(swaps[r], os.path.join(d, e))
        elif any(k.startswith(r + "/") for k in swaps):
            build(r)
        else:
            os.symlink(os.path.join(s, e), os.path.join(d, e))


for k in swaps:
    assert os.path.isdir(os.path.join(src, k)), f"{k} is not a folder of {src}"
build("")
