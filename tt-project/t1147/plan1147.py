#!/usr/bin/env python3
# t1147: pre-delete checks for one row and its delete script (every rm with a literal absolute path).
# usage: plan1147.py <row> <target>...   target: files:<dir under data>:<.ext>  or  dir:<dir under data>
#        or clips:<dir under data> (mp4 files, each only when a file of the same name and size, with the same
#        first and last 64 KiB, exists under /home/smarton/fasth3/private; never-touch sub-folders left out)
# Reads scan1147.sh's *.raw, task-status.tsv, open-tasks.txt and broker-status.txt beside it.
# Checks per target: finished task under 1122, not on the never-touch list, not LTX; no file in an open
# task's tt-project folder names it; the broker's job list does not name it; no symlink from outside
# resolves into it; hard-linked files are left. Prints OK/SKIP lines; writes del-<row>.sh. Deletes nothing.
import os, re, shlex, subprocess, sys, time
# T1147_OUT: another folder for the inputs read and the files written (jit1147.sh gives each run its own)
T = os.environ.get("T1147_OUT") or os.path.dirname(os.path.abspath(__file__))
R = "/home/smarton/fasth3/tt-metal"
D = "/home/smarton/fasth3/data"
NEVER = ["ltx25", "t1060", "t1094", "t1037/dl-weights", "t1066/frames", "t707/vbench_env", "t1101", "t1104/port",
         "shared", "gemma-3-12b-it", "t1022", "t1105", "t1108", "t1109", "t1110", "t1117", "t1029", "t940",
         "t1039/comfy-src", "t498", "t503", "t772", "t807", "t648", "t764/masks", "t925"]
DONE = {"done", "failed", "cancelled", "superseded"}
st, title = {}, {}
for l in open(T + "/task-status.tsv"):
    a = l.rstrip("\n").split("\t")
    st[a[0]] = a[1]; title[a[0]] = a[2] if len(a) > 2 else ""
open_ids = [l.split()[0] for l in open(T + "/open-tasks.txt") if l.split()[0] != "1147"]
gdirs = [d for n in open_ids for d in (f"{R}/tt-project/t{n}", f"{R}/tt-project/worktrees/t{n}/tt-project/t{n}")
         if os.path.isdir(d)]
broker = open(T + "/broker-status.txt").read()
links = []
for f in ("links.raw", "links-tp.raw"):
    for l in open(f"{T}/{f}", errors="replace"):
        p = l.rstrip("\n").split("\t")[0]
        links.append((p, os.path.realpath(p)))
files = []
for l in open(T + "/files.raw", errors="replace"):
    s, n, m, ino, p = l.rstrip("\n").split("\t", 4)
    files.append((p, int(s), int(n), float(m)))

def inside(p, root):
    return p == root or p.startswith(root + "/")

PRIV = "/home/smarton/fasth3/private"
_priv = None
def priv_index():
    """name -> [(size, path)] of the mp4 files under the private folder (one bounded find by name)."""
    global _priv
    if _priv is None:
        r = subprocess.run(["timeout", "60", "find", PRIV, "-maxdepth", "6", "-type", "f", "-name", "*.mp4",
                            "-printf", "%f\t%s\t%p\n"], capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"private folder scan failed rc {r.returncode}")
        _priv = {}
        for l in r.stdout.splitlines():
            f, sz, pp = l.split("\t", 2)
            _priv.setdefault(f, []).append((int(sz), pp))
    return _priv

def ends(p, size):
    with open(p, "rb") as f:
        a = f.read(65536)
        f.seek(max(0, size - 65536))
        return a, f.read(65536)

def base_checks(rel, sub_ok=False):
    """rel: path under the data folder. Returns a reason to skip, or None."""
    top = rel.split("/")[0]
    m = re.match(r"t(\d+)$", top)
    if not m:
        return "not a task folder"
    n = m.group(1)
    if int(n) >= 1122:
        return "task 1122 or above"
    if st.get(n) not in DONE:
        return f"task {n} is {st.get(n, 'unknown')}"
    if re.search(r"\bLTX\b(?!-rt)", title.get(n, ""), re.I):
        return f"task {n} is LTX work: {title[n][:60]}"
    for nv in NEVER:
        if inside(rel, nv) or (inside(nv, rel) and not sub_ok):
            return f"never-touch list ({nv})"
    p = f"{D}/{rel}"
    if not os.path.isdir(p) or os.path.islink(p):
        return "not a real folder"
    if re.search(rf"(?<![0-9A-Za-z]){top}(?![0-9A-Za-z])", broker):
        return "named in the broker's job list"
    # open tasks' own files (job scripts, drivers, notes) that name the folder
    r = subprocess.run(["grep", "-rIlF", "-e", rel, "-e", f"{top}/{{", "--"] + gdirs, capture_output=True, text=True)
    if r.stdout.strip():
        return "named by open task files: " + " ".join(r.stdout.split()[:4])
    return None

def link_hits(paths, root):
    """symlinks outside root that resolve to one of paths, or to root or a folder above a path."""
    ps = set(paths)
    out = []
    for l, t in links:
        if inside(l, root):
            continue
        if t in ps or inside(root, t) and t != D and inside(t, D + "/" + os.path.relpath(root, D).split("/")[0]):
            out.append(l)
    return out

row = sys.argv[1]
lines = []
tot = 0
for tg in sys.argv[2:]:
    kind, rel, *ext = tg.split(":")
    root = f"{D}/{rel}"
    why = base_checks(rel, sub_ok=(kind == "clips"))
    if why:
        print(f"SKIP {tg}: {why}"); continue
    q = shlex.quote
    if kind == "dir" and row == "jit":
        # looser than base_checks, for the model-free run: an open task's file that names the task folder
        # at all and speaks of jit keeps it
        top = rel.split("/")[0]
        r = subprocess.run(["grep", "-rIlE", "-e", rf"(^|[^0-9A-Za-z]){top}([^0-9A-Za-z]|$)", "--"] + gdirs,
                           capture_output=True, text=True)
        # logs are left out: a chain log's queue lines ("t893 goes first on blx04") name tasks, not folders
        loose = [f for f in r.stdout.split("\n") if f and not f.endswith((".log", ".out"))
                 and "jit" in open(f, errors="replace").read()]
        if loose:
            print(f"SKIP {tg}: open task files name {top} and jit: {' '.join(loose[:4])}"); continue
    if kind == "dir":
        hits = [l for l, t in links if not inside(l, root) and inside(t, root)]
        hits += link_hits([], root)
        if hits:
            print(f"SKIP {tg}: symlinks resolve into it: {' '.join(hits[:4])}"); continue
        r = subprocess.run(["timeout", "120", "du", "-sxBM", root], capture_output=True, text=True)
        if r.returncode:
            print(f"SKIP {tg}: size scan failed"); continue
        mb = int(r.stdout.split()[0].rstrip("M"))
        lk = sum(1 for p, s, n, m in files if inside(p, root) and n > 1)
        if lk and row != "jit":
            print(f"SKIP {tg}: {lk} hard-linked files of 16 MiB or more"); continue
        tot += mb
        print(f"OK {tg} {mb} M, {len(os.listdir(root))} entries")
        note = " (files shared with other copies counted)" if row == "jit" else ""
        lines.append(f"okd {q(root)} && {{ $N rm -rf --one-file-system -- {q(root)}; log \"deleted {root} size {mb}M{note} rm-rc $?\"; }}")
    elif kind == "clips":
        r = subprocess.run(["timeout", "120", "find", root, "-xdev", "-type", "f", "-name", "*.mp4",
                            "-printf", "%s\t%n\t%p\n"], capture_output=True, text=True)
        if r.returncode:
            print(f"SKIP {tg}: file scan failed"); continue
        fs, nocopy, nocopy_b, linked = [], 0, 0, 0
        for l in r.stdout.splitlines():
            sz, n, p = l.split("\t", 2)
            sz = int(sz)
            if any(inside(p, f"{D}/{nv}") for nv in NEVER):
                continue
            if int(n) > 1:
                linked += 1; continue
            c = [pp for s2, pp in priv_index().get(os.path.basename(p), []) if s2 == sz]
            c = [pp for pp in c if ends(pp, sz) == ends(p, sz)]
            if c:
                fs.append((p, sz, c[0]))
            else:
                nocopy += 1; nocopy_b += sz
        hits = link_hits([p for p, sz, c in fs], root)
        if hits:
            print(f"SKIP {tg}: symlinks resolve to it: {' '.join(hits[:4])}"); continue
        mb = sum(sz for p, sz, c in fs) // 2**20
        tot += mb
        print(f"OK {tg} {len(fs)} mp4 with a private copy {mb} M; {nocopy} without one {nocopy_b // 2**20} M stay"
              + (f"; {linked} hard-linked stay" if linked else ""))
        if fs:
            lines.append(f"okd {q(root)} && {{")
            for p, sz, c in sorted(fs):
                lines.append(f"  okf {q(p)} && [ \"$(stat -c %s {q(c)} 2>/dev/null)\" = {sz} ] && {{ $N rm -f -- {q(p)}; "
                             f"log \"deleted {p} size {sz // 2**20}M rm-rc $? copy {c}\"; }}")
            lines.append("}")
    else:
        fs = [(p, s, n, m) for p, s, n, m in files if inside(p, root) and p.endswith(ext[0])]
        keep = [p for p, s, n, m in fs if n > 1]
        fs = [f for f in fs if f[2] == 1]
        hits = link_hits([p for p, s, n, m in fs], root)
        if hits:
            print(f"SKIP {tg}: symlinks resolve to it: {' '.join(hits[:4])}"); continue
        if not fs:
            print(f"SKIP {tg}: no {ext[0]} files of 1 MiB or more"); continue
        mb = sum(s for p, s, n, m in fs) // 2**20
        tot += mb
        new = max(m for p, s, n, m in fs)
        print(f"OK {tg} {len(fs)} files {mb} M, newest {time.strftime('%m-%d %H:%M', time.localtime(new))}"
              + (f", {len(keep)} hard-linked left" if keep else ""))
        lines.append(f"okd {q(root)} && {{")
        for p, s, n, m in sorted(fs):
            lines.append(f"  okf {q(p)} && {{ $N rm -f -- {q(p)}; log \"deleted {p} size {s // 2**20}M rm-rc $?\"; }}")
        lines.append("}")
print(f"row {row}: {tot / 1024:.1f} G planned")
hdr = f'''#!/bin/bash
# t1147 row {row}: generated by plan1147.py at {time.strftime('%F %T %Z')} after its checks passed.
# Every rm carries a literal absolute path. Before each: the folder is real and no process has a file
# open in it (lsof), a file is a regular single-link file. Niced, on cores 16-23 (run through fasth3-cpu).
T={T}
N="nice -n 19"
log() {{ echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" >> "$T/deleted.log"; }}
okd() {{ [ -d "$1" ] && [ ! -L "$1" ] || {{ log "kept $1: not a real folder"; return 1; }}
  o=$(timeout 60 lsof +D "$1" 2>/dev/null); rc=$?
  [ $rc -ne 124 ] && [ -z "$o" ] || {{ log "kept $1: a process has files open in it, or lsof timed out"; return 1; }}; }}
okf() {{ [ -f "$1" ] && [ ! -L "$1" ] && [ "$(stat -c %h "$1")" = 1 ] || {{ log "kept $1: not a single-link regular file"; return 1; }}; }}
log "row {row} start, /home free $(df -BG --output=avail /home | tail -1 | tr -dc 0-9) G"
'''
with open(f"{T}/del-{row}.sh", "w") as f:
    f.write(hdr + "\n".join(lines) + f'\nlog "row {row} end, /home free $(df -BG --output=avail /home | tail -1 | tr -dc 0-9) G"\necho del-{row}-end\n')
