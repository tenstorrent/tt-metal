# task 1758 (from task 1711's asm1711.py): make the links of one kind from plan.tsv (L: from the lane's build, D: inside
# our tree, S: symlinks).   python3 -I asm1758.py <lane build> <dst> <plan.tsv> <L|D|S>
import os, shutil, sys
lane, dst, plan, kind = sys.argv[1:5]
n = 0
for line in open(plan, encoding="utf-8", errors="surrogateescape"):
    k, src, p = line.rstrip("\n").split("\t")
    if k != kind: continue
    d = os.path.join(dst, p)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    if os.path.lexists(d): os.unlink(d)
    if k == "S": os.symlink(src, d)
    else:
        s = os.path.join(lane if k == "L" else dst, src)
        try: os.link(s, d)
        except OSError: shutil.copy2(s, d)
    n += 1
print("made", kind, n)
