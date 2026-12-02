"""Task #1132: compare local model files with the official Hugging Face file lists.

Usage: python3 -I cmp1132.py <local.sha256> <local root> <official list> [<name prefix filter>]
local.sha256 lines: "<sha256>  <size>  <path>"; official list lines (tree.py): "<path> <size> <sha256 | git:oid> [lfs size]".
A large (LFS) file is compared by sha256, a small one by its git blob id (same as `git hash-object`).
"""
import hashlib
import os
import sys


def blob_id(path):
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main():
    local_list, root, official_list = sys.argv[1:4]
    root = root.rstrip("/") + "/"
    official = {}
    for line in open(official_list):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        official[p[0]] = (int(p[1]), p[2])
    seen = set()
    same = diff = extra = 0
    for line in open(local_list):
        p = line.split()
        if len(p) != 3 or not p[2].startswith(root):
            continue
        sha, size, path = p[0], int(p[1]), p[2]
        rel = path[len(root):]
        if rel not in official:
            extra += 1
            print(f"NOT-IN-OFFICIAL {rel} {size} {sha[:12]}")
            continue
        seen.add(rel)
        osize, oid = official[rel]
        if oid.startswith("git:"):
            ok = osize == size and blob_id(path) == oid[4:]
            how = "git blob id"
        else:
            ok = osize == size and sha == oid
            how = "sha256"
        if ok:
            same += 1
            print(f"same {rel} {size} {how} {sha[:12]}")
        else:
            diff += 1
            print(f"DIFFERENT {rel} local {size} {sha[:12]} official {osize} {oid[:16]} ({how})")
    missing = sorted(k for k in official if k not in seen)
    print(f"TOTAL same {same} different {diff} local-only {extra} official-not-on-disk {len(missing)}")
    tops = {}
    for k in missing:
        tops[k.split("/")[0] if "/" in k else k] = tops.get(k.split("/")[0] if "/" in k else k, 0) + 1
    print("official-not-on-disk by top folder:", " ".join(f"{k}:{v}" for k, v in sorted(tops.items())))


main()
