"""Move derived files from the staging directory into the final cache directory without overwriting anything.

    python3 move.py <staging dir> <final dir> --manifest <file> [--manifest <file> ...]

Each file named by a manifest is hard-linked into the final directory (`os.link` fails if the name exists) and then
unlinked from staging. Staging and final must be on one filesystem. Nothing else in the final directory is touched.
"""

from __future__ import annotations

import argparse
import grp
import os
import sys
import time

import derive


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("staging")
    parser.add_argument("final")
    parser.add_argument("--manifest", action="append", required=True)
    args = parser.parse_args()

    entries = []
    for manifest in args.manifest:
        with open(manifest) as handle:
            for line in handle:
                sha, size, kind, target, source = line.split()
                entries.append((target, int(size)))
    names = [n for n, _ in entries]
    assert len(set(names)) == len(names), "a target name appears twice in the manifests"

    os.umask(0o002)
    gid = derive.cache_gid()
    if not os.path.isdir(args.final):
        os.mkdir(args.final, 0o2775)
        print(f"{stamp()} CREATED {args.final}", flush=True)
    # Only when different: chmod by a user outside the group clears setgid, and the parent's setgid already gave both.
    final_stat = os.stat(args.final)
    if final_stat.st_gid != gid:
        os.chown(args.final, -1, gid)
    if final_stat.st_mode & 0o7777 != 0o2775:
        os.chmod(args.final, 0o2775)
    final_stat = os.stat(args.final)
    print(f"{stamp()} FINAL DIR mode={final_stat.st_mode & 0o7777:o} gid={final_stat.st_gid}", flush=True)
    if final_stat.st_gid != gid or final_stat.st_mode & 0o7777 != 0o2775:
        print(f"{stamp()} STOP final dir must be mode 2775 group {gid}", flush=True)
        return 2
    before = {e.name: e.stat() for e in os.scandir(args.final)}
    staged = {e.name: e.stat().st_size for e in os.scandir(args.staging)}
    clash = sorted(set(names) & set(before))
    absent = sorted(n for n, size in entries if staged.get(n) != size)
    print(f"{stamp()} START files={len(entries)} final_entries_before={len(before)} clashes={len(clash)} not_staged={len(absent)}", flush=True)
    if clash or absent:
        print(f"{stamp()} STOP clash={clash[:5]} not_staged={absent[:5]}", flush=True)
        return 2

    last = time.time()
    for done, (name, _) in enumerate(entries, 1):
        os.link(os.path.join(args.staging, name), os.path.join(args.final, name))
        os.unlink(os.path.join(args.staging, name))
        if time.time() - last > 30:
            last = time.time()
            print(f"{stamp()} PROGRESS {done}/{len(entries)}", flush=True)

    after = {e.name: e.stat() for e in os.scandir(args.final)}
    changed = [n for n, st in before.items() if n not in after or (after[n].st_ino, after[n].st_size, after[n].st_mtime_ns) != (st.st_ino, st.st_size, st.st_mtime_ns)]
    wrong = [n for n, size in entries if n not in after or after[n].st_size != size]
    left = sorted(set(names) & {e.name for e in os.scandir(args.staging)})
    print(f"{stamp()} END moved={len(entries)} final_entries_after={len(after)} preexisting_changed={len(changed)} wrong_size={len(wrong)} left_in_staging={len(left)}", flush=True)
    return 1 if changed or wrong or left else 0


if __name__ == "__main__":
    sys.exit(main())
