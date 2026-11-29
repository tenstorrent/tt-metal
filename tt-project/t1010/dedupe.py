#!/usr/bin/env python3
"""t1010: replace byte-identical copies of large cache files under ~/fasth3/data by hard links.

  dedupe.py plan  <task-states.tsv> <sub>[,<sub>...] <out dir>   scan, sha256, write plan.jsonl + hashes.tsv
  dedupe.py apply <out dir>                                      link the copies named in plan.jsonl

Only folders t<N> of finished tasks are read. A copy is replaced only in a folder whose task is
done or cancelled; a folder of a failed or superseded task can only hold the kept file. Protected
folders (the spec's list) and folders of open tasks are never read. A copy is linked to a temporary
name beside it and renamed over it, after its size, mtime and inode are checked again and no
process has it open.
"""
import fnmatch, hashlib, json, mmap, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

DATA = "/home/smarton/fasth3/data"
PROTECTED = {927, 932, 940, 974, 979, 990, 997, 1003, 1006, 1007, 1008}
REPLACE_OK = {"done", "cancelled"}
KEEP_ONLY = {"failed", "superseded"}
MIN_SIZE = int(os.environ.get("T1010_MIN_SIZE", 1 << 20))
# compilers and linkers replace their output; text files beside it are rewritten in place: leave those unlinked
SKIP_EXT = (".log", ".txt", ".d", ".csv", ".json", ".h", ".hpp", ".yaml", ".S", ".ld", ".cpp", ".cc")
FRESH_S = 3600  # a file written in the last hour may belong to a running job


def roots(states_tsv):
    status = {}
    for line in open(states_tsv):
        f = line.rstrip("\n").split("\t")
        status[int(f[0])] = f[1]
    out = {}
    for name in sorted(os.listdir(DATA)):
        m = re.fullmatch(r"t(\d+)[a-z]*", name)
        if not m or int(m.group(1)) in PROTECTED:
            continue
        s = status.get(int(m.group(1)))
        if s in REPLACE_OK or s in KEEP_ONLY:
            out[name] = s
    return out


def perm(path, st):
    """Mode, group and ACL: a copy is linked only to a file with the same ones."""
    try:
        acl = os.getxattr(path, "system.posix_acl_access").hex()
    except OSError:
        acl = ""
    # the group counts only where it gives a right others lack (0644 or 0666: it does not)
    gid = st.st_gid if (st.st_mode >> 3) & 7 != st.st_mode & 7 else "*"
    return f"{st.st_mode:o}:{gid}:{acl}"


def task_no(path):
    return int(re.match(r"t(\d+)", path[len(DATA) + 1:]).group(1))


TLS = threading.local()


def sha256(path):
    # O_DIRECT: reading 200 G through the page cache would push out what the box's serving holds there
    h = hashlib.sha256()
    buf = getattr(TLS, "buf", None)
    if buf is None:
        buf = TLS.buf = mmap.mmap(-1, 8 << 20)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError:
        fd = os.open(path, os.O_RDONLY)
    try:
        while True:
            n = os.readv(fd, [buf])
            if not n:
                break
            h.update(memoryview(buf)[:n])
    finally:
        os.close(fd)
    return h.hexdigest()


def plan(states_tsv, subs, out):
    os.makedirs(out, exist_ok=True)
    now = time.time()
    by_size = {}  # size -> {ino: record}
    for name, s in roots(states_tsv).items():
        for sub in sorted(os.listdir(os.path.join(DATA, name))):
            top = os.path.join(DATA, name, sub)
            if not any(fnmatch.fnmatch(sub, pat) for pat in subs) or os.path.islink(top) or not os.path.isdir(top):
                continue
            for d, _, files in os.walk(top):
                for fn in files:
                    p = os.path.join(d, fn)
                    st = os.lstat(p)
                    if not (st.st_mode & 0o170000) == 0o100000 or st.st_size < MIN_SIZE:
                        continue
                    if now - st.st_mtime < FRESH_S:
                        continue
                    r = by_size.setdefault(st.st_size, {}).setdefault(
                        st.st_ino, {"ino": st.st_ino, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                    "uid": st.st_uid, "dev": st.st_dev, "perm": perm(p, st), "paths": []})
                    r["paths"].append({"path": p, "replace_ok": s in REPLACE_OK})
    todo = [r for inos in by_size.values() if len(inos) > 1 for r in inos.values()]
    print(f"plan: {sum(len(v) for v in by_size.values())} inodes scanned, {len(todo)} to hash, "
          f"{sum(r['size'] for r in todo) / 2**30:.1f} G", flush=True)
    # T1010_REUSE: the hashes.tsv of an earlier scan; an inode it names, unchanged since, is not read again
    known, known_at = {}, 0
    if os.environ.get("T1010_REUSE"):
        known_at = os.stat(os.environ["T1010_REUSE"]).st_mtime - 2 * FRESH_S
        for line in open(os.environ["T1010_REUSE"]):
            h, size, ino, _ = line.split("\t", 3)
            known[(int(ino), int(size))] = h

    def digest(r):
        if r["mtime_ns"] / 1e9 < known_at and (r["ino"], r["size"]) in known:
            return known[(r["ino"], r["size"])]
        return sha256(r["paths"][0]["path"])

    with ThreadPoolExecutor(4) as ex:
        for r, h in zip(todo, ex.map(digest, todo)):
            r["sha256"] = h
    groups = {}
    with open(os.path.join(out, "hashes.tsv"), "w") as f:
        for r in todo:
            f.write(f"{r['sha256']}\t{r['size']}\t{r['ino']}\t{r['paths'][0]['path']}\n")
            groups.setdefault((r["size"], r["sha256"], r["uid"], r["dev"], r["perm"]), []).append(r)
    saved = n = 0
    with open(os.path.join(out, "plan.jsonl"), "w") as f:
        for (size, h, _, _, _), rs in sorted(groups.items(), key=lambda kv: -kv[0][0]):
            if len(rs) < 2:
                continue
            # keep the file no task may replace, else the oldest task's (the one symlinks point to)
            rs.sort(key=lambda r: (all(p["replace_ok"] for p in r["paths"]), task_no(r["paths"][0]["path"]), r["paths"][0]["path"]))
            keeper, copies = rs[0], []
            for r in rs[1:]:
                # every path of the inode must be replaceable, or the inode's blocks stay anyway
                if all(p["replace_ok"] for p in r["paths"]):
                    copies.append(r)
            if copies:
                f.write(json.dumps({"size": size, "sha256": h, "keeper": keeper, "copies": copies}) + "\n")
                saved += size * len(copies)
                n += sum(len(r["paths"]) for r in copies)
    print(f"plan: {n} paths to link, {saved / 2**30:.1f} G to free", flush=True)


def open_now():
    """(dev, ino) of every file a readable process has open, and every mapped path."""
    inos, paths = set(), set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    st = os.stat(f"/proc/{pid}/fd/{fd}")
                    inos.add((st.st_dev, st.st_ino))
                except OSError:
                    pass
            with open(f"/proc/{pid}/maps") as f:
                for line in f:
                    if DATA in line:
                        paths.add(line.split(None, 5)[-1].strip())
        except OSError:
            pass
    return inos, paths


def same(path, r):
    st = os.lstat(path)
    return (st.st_mode & 0o170000) == 0o100000 and (st.st_ino, st.st_size, st.st_mtime_ns) == (r["ino"], r["size"], r["mtime_ns"])


def apply(out):
    done = set()
    ledger = os.path.join(out, "linked.jsonl")
    if os.path.exists(ledger):
        done = {json.loads(l)["copy"] for l in open(ledger)}
    linked = skipped = freed = 0
    seen_at, inos, maps = 0, set(), set()
    with open(ledger, "a") as led, open(os.path.join(out, "skipped.jsonl"), "a") as skp:
        for line in open(os.path.join(out, "plan.jsonl")):
            g = json.loads(line)
            keep = g["keeper"]["paths"][0]["path"]
            for r in g["copies"]:
                why = None
                try:
                    if any(p["path"].endswith(SKIP_EXT) for p in r["paths"]):
                        why = "a text file a build may rewrite in place"
                    elif not same(keep, g["keeper"]):
                        why = "kept file changed since it was hashed"
                    elif not all(same(p["path"], r) for p in r["paths"]):
                        why = "copy changed since it was hashed"
                    else:
                        if time.time() - seen_at > 15:
                            inos, maps = open_now()
                            seen_at = time.time()
                        if (r["dev"], r["ino"]) in inos or any(p["path"] in maps for p in r["paths"]):
                            why = "copy is open in a running process"
                except OSError as e:
                    why = f"stat: {e}"
                for p in r["paths"]:
                    if p["path"] in done:
                        continue
                    if why is None:
                        tmp = p["path"] + ".t1010-link.tmp"
                        try:
                            os.link(keep, tmp)
                            os.replace(tmp, p["path"])
                        except OSError as e:
                            why = f"link: {e}"
                            if os.path.lexists(tmp):
                                os.unlink(tmp)
                    if why is None:
                        led.write(json.dumps({"copy": p["path"], "kept": keep, "size": g["size"], "sha256": g["sha256"],
                                              "old_ino": r["ino"], "new_ino": g["keeper"]["ino"]}) + "\n")
                        led.flush()
                        linked += 1
                        if linked % 2000 == 0:
                            os.fsync(led.fileno())
                    else:
                        skp.write(json.dumps({"copy": p["path"], "why": why}) + "\n")
                        skipped += 1
                if why is None:
                    freed += g["size"]
        led.flush()
        os.fsync(led.fileno())
    print(f"apply: {linked} paths linked, {skipped} skipped, {freed / 2**30:.1f} G freed", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan(sys.argv[2], sys.argv[3].split(","), sys.argv[4])
    else:
        apply(sys.argv[2])
