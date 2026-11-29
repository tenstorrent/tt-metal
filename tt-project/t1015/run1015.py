#!/usr/bin/env python3
"""t1015: run t1010's dedupe.py, unchanged, with the folders of tasks finished since then let in.

  run1015.py plan <sub>[,<sub>...] <out dir>    as dedupe.py plan, on task-states.txt beside this file
  run1015.py check <out dir>...                 refuse (exit 3) a plan that names a folder outside the scope
  run1015.py apply <out dir>                    as dedupe.py apply
  run1015.py verify <out dir>...                every linked path is on the kept file's inode, samples re-read

Let in: t974, t990, t1003 (done). Still protected: t979 (the running task 997 works in its data
folder, and 1007 seeds from it), t927, t932, t940 and the open tasks. t1008 has no data folder.
"""
import importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
STATES = os.path.join(HERE, "task-states.txt")
spec = importlib.util.spec_from_file_location("dedupe", os.path.join(HERE, "..", "t1010", "dedupe.py"))
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
NEW = {974, 990, 1003}
d.PROTECTED = {927, 932, 940, 979, 983, 997, 1006, 1007, 1008}


def folder(path):
    return path[len(d.DATA) + 1:].split("/", 1)[0]


def check(outs):
    roots = d.roots(STATES)
    bad, pairs, tot = [], {}, {"new": [0, 0], "old": [0, 0]}
    for out in outs:
        for line in open(os.path.join(out, "plan.jsonl")):
            g = json.loads(line)
            kept = folder(g["keeper"]["paths"][0]["path"])
            for r in [g["keeper"]] + g["copies"]:
                for p in r["paths"]:
                    f, n = folder(p["path"]), d.task_no(p["path"])
                    if f not in roots or n in d.PROTECTED or n > 1008 or (r is not g["keeper"] and roots[f] not in d.REPLACE_OK):
                        bad.append(p["path"])
            for r in g["copies"]:
                f = folder(r["paths"][0]["path"])
                k = "new" if d.task_no(r["paths"][0]["path"]) in NEW else "old"
                for t in (pairs.setdefault(f"{f} -> {kept}", [0, 0]), tot[k]):
                    t[0] += len(r["paths"])
                    t[1] += g["size"]
    gb = lambda b: round(b / 2**30, 2)
    print(json.dumps({"refused_paths": len(bad), "refused_sample": bad[:10],
                      "in_t974_t990_t1003": {"paths": tot["new"][0], "G": gb(tot["new"][1])},
                      "in_folders_1010_covered": {"paths": tot["old"][0], "G": gb(tot["old"][1])},
                      "pairs": {k: {"paths": v[0], "G": gb(v[1])} for k, v in sorted(pairs.items(), key=lambda kv: -kv[1][1])}}, indent=1))
    sys.exit(3 if bad else 0)


def verify(outs):
    n = wrong = tmp = read = 0
    for out in outs:
        for line in open(os.path.join(out, "linked.jsonl")):
            l = json.loads(line)
            n += 1
            if os.lstat(l["copy"]).st_ino != os.stat(l["kept"]).st_ino:
                wrong += 1
            if os.path.lexists(l["copy"] + ".t1010-link.tmp"):
                tmp += 1
            if n % 500 == 0:
                read += 1
                if d.sha256(l["copy"]) != l["sha256"]:
                    wrong += 1
    skipped = sum(1 for out in outs for _ in open(os.path.join(out, "skipped.jsonl")))
    print(json.dumps({"linked_paths": n, "not_on_kept_inode_or_changed": wrong, "temporary_names_left": tmp,
                      "samples_re_read": read, "skipped_paths": skipped}))
    sys.exit(1 if wrong or tmp else 0)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "plan":
        d.plan(STATES, sys.argv[2].split(","), sys.argv[3])
    elif a == "apply":
        d.apply(sys.argv[2])
    elif a == "check":
        check(sys.argv[2:])
    else:
        verify(sys.argv[2:])
