#!/usr/bin/env python3
"""FastH3 task 2071: read final.txt (the removal log, df and listing of exabox) and write the last note's text
or the hand-off. Usage: finish.py check | note | result <out.json> [<note output file>]"""
import json, re, sys
import os
T = os.environ.get("T2071_T", "/home/smarton/fasth3/data/t2071")
LINK = "[task #%s](http://127.0.0.1:18701/#task=%s)"
# folder, MiB before (du; result folders: sum of file sizes in the manifest), action when removed, reason
ROWS = [
    ("dit_cache", 298590, "removed", "converted weight caches, rebuilt from weights"),
    ("models", 218338, "removed", "staged weights, copies of the project host's"),
    ("t1451", 120958, "removed", "task 1451's weights, upscaler, caches, kernel cache (the note's 119 GB)"),
    ("trees", 19547, "removed", "source trees and builds"),
    ("jit", 17059, "removed", "kernel caches"),
    ("cpm-cache", 6878, "removed", "build dependency cache"),
    ("uv-cache", 6096, "removed", "package cache"),
    ("python_env", 3289, "removed", "venv"),
    ("ccache", 2171, "removed", "compiler cache"),
    ("vbench_env", 1996, "removed", "scoring venv"),
    ("t48", 1258, "removed", "staged copy"),
    ("vbench_cache", 891, "removed", "scoring model cache"),
    ("t772", 25, "removed", "results; all 8 files already on the host (size, sha256)"),
    ("score", 7353, "435 files (34 MiB) copied, then removed", "5,218 of 5,653 files already on the host"),
    ("runs", 1760, "484 files (928 MiB) copied, then removed", "845 of 1,329 files already on the host"),
    ("t789", 1145, "195 files copied, then removed", "only on exabox"),
    ("t832", 644, "132 files copied, then removed", "2 of 134 files already on the host"),
    ("t1029", 165, "7 files (97 MiB) copied, then removed", "1,001 of 1,008 files already on the host"),
    ("t1424/in", None, "removed", "packed python trees (about 172 MB)"),
]
KEPT = ("bin (toolkit), nodes (pre-check files), uv-python (107 MiB, needed to rebuild the scoring env), t778 (65 MiB), "
        "t417 (39 MiB), t793 (13 MB, not a copy; also copied to the host), t1424 scripts and logs, t1110, t160, t482, "
        "t496, score-nodes, small loose files and the removal log t2071-rm.log")
BEFORE = (82037140224, 3862205696, "96%")  # df -k of /data at 12:13 PST 12-17: used, free

def pst(z):  # 2026-12-18T00:53:07Z -> 16:53 PST 12-17
    import datetime
    try:
        d = datetime.datetime.strptime(z, "%Y-%m-%dT%H:%M:%SZ") - datetime.timedelta(hours=8)
    except ValueError:
        return z
    return d.strftime("%H:%M PST %m-%d")

def read():
    txt = open(T + "/final.txt", errors="replace").read()
    log, _, rest = txt.partition("===DF")
    rm = {}
    for m in re.finditer(r"^(\S+)\s+RM (\S+): rc=(\d+) left=(\w+)", log, re.M):
        rm[m.group(2)] = (m.group(1), m.group(3), m.group(4), m.group(0))
    notrm = re.findall(r"^\S+Z (?:NOT REMOVED|SKIP) .*$", log, re.M)
    df = re.search(r"^(\S+Z)\n\S+\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+%)", rest.lstrip("\n"), re.M)
    du = dict((m.group(2), int(m.group(1))) for m in re.finditer(r"^(\d+)\s+/data/smarton/fasth3/(\S+)$", rest.partition("===DU")[2], re.M))
    return rm, notrm, df, du

def main():
    mode = sys.argv[1]
    rm, notrm, df, du = read()
    bad = [n for n, *_ in ROWS if rm.get(n, ("", "", ""))[1:3] != ("0", "no")]
    if bad or notrm or not df:
        print("finish: not all removed. bad or missing RM lines:", bad, "| NOT REMOVED/SKIP lines:", notrm[:6], "| df read:", bool(df))
        return 1
    if mode == "check":
        print("finish: all %d RM lines are rc=0 left=no" % len(ROWS)); return 0
    mib = sum(s for _, s, _, _ in ROWS if s)
    gib = mib / 1024.0
    left = sum(du.values())
    dfz, tot, used, free, pct = df.group(1), int(df.group(2)), int(df.group(3)), int(df.group(4)), df.group(5)
    dfline = ("df of /data: 12:13 PST 12-17 used {:,} KB, free {:,} KB ({}); {} used {:,} KB, free {:,} KB ({}): "
              "{:.0f} GiB more free. Others write and remove there too, so df does not equal our du.").format(
                  BEFORE[0], BEFORE[1], BEFORE[2], pst(dfz), used, free, pct, (free - BEFORE[1]) / 1048576.0)
    if mode == "note":
        big = ", ".join("%s %d GiB" % (n, round(s / 1024.0)) for n, s, _, _ in ROWS[:5])
        rest = ", ".join(n for n, s, _, _ in ROWS[5:13])
        res = ", ".join(n for n, s, _, _ in ROWS[13:])
        print("FastH3's clean-up of /data/smarton/fasth3 on exabox has ended; this is the last reply. Removed: " + big + ", then " + rest
              + ", and the result folders " + res + " (every result file is on our project host, checked by size and sha256, "
              "before its folder went). In all about {:.0f} GiB by du. Left there: {} MiB: {}. ".format(gib, left or "about 300", KEPT) + dfline
              + " The removals were slow on that file system: trees (19 GiB of small files) took 4 hours. Nothing outside /data/smarton/fasth3 "
              "was changed; t9145, h3-tt-metal and h3-dist are not FastH3's by our records and were left alone. Before a next exabox job "
              "FastH3 stages its weights, trees and environments again. [Authored by AI]")
        return 0
    out = sys.argv[2]
    last = ""
    if len(sys.argv) > 3:
        try:
            last = " ".join(open(sys.argv[3], errors="replace").read().split())[-300:]
        except OSError:
            pass
    table = "| folder | MiB before | action | reason |\n|---|---|---|---|\n"
    for n, s, a, why in ROWS:
        table += "| %s | %s | %s %s | %s |\n" % (n, "{:,}".format(s) if s else "about 165", a, pst(rm[n][0]), why.replace("task 1451", LINK % (1451, 1451)))
    table += "| t793 | 12 | kept on exabox, also copied | under 100 MB, not a copy |\n| bin, nodes, uv-python, t778, t417, small folders | under 110 each | kept | toolkit, pre-check files, small and not copies |\n"
    proof = "; ".join(rm[n][3].split(" df:")[0] for n, *_ in ROWS)
    summary = (
        "The clean-up of exabox's /data/smarton/fasth3 has ended: every planned folder is removed (each RM line of the removal log: rc=0 left=no), "
        "about {:,} MiB ({:.0f} GiB) by du; {} MiB are left there. ".format(mib, gib, left or "about 300") + dfline + " "
        "No unique result was lost: the 1,257 files that were only on exabox (2,999 MB) were copied to /home/smarton/fasth3/data/exabox-keep and each checked by size "
        "and sha256 (copied.tsv: path, size, sha256; bad 0); the other 7,074 result files were already on the host (cmp.matched.tsv). "
        "Notes to ttproject on 12c73cc4f8828be1: first 6e5b9ae9e5392b48, second 5fecb7a12388ebcc, last: " + (last or "see last-note.out") + ". "
        "Ledger: closed #8180, #8456, #7943; #6362, #6401 and #7750 now say what is left; added #11481 (exabox-keep) and #11494 (data/t2071) on blx04, 14 days each. "
        "What was written where. Exabox: only below /data/smarton/fasth3 (the removals; my helper files t2071-* there are removed again, the removal log "
        "t2071-rm.log stays). Project host: /home/smarton/fasth3/data/exabox-keep (kept results), /home/smarton/fasth3/data/t2071 (manifest, compare lists, "
        "chunks, driver log, copied.tsv, final.txt), tt-project/t2071/ and the note block in tt-project/exabox/STAGED.md (committed), the detached jobs' files in "
        "tt-project/state/runs/8441 and 8503; the first helper /tmp/t2071-rm.sh was moved to tt-project/t2071/rm-host-first.sh, nothing is left in /tmp. "
        "Before a next exabox job the staging must be redone (weights, caches, trees, device env, scoring env via exabox/score-stage.sh cache then env). "
        "Kept on exabox: " + KEPT + ".\n\n" + table + "\nRemoval log lines (proof): " + proof)
    res = {
        "status": "done", "outcome": "kept", "summary": summary,
        "no_push": "clean-up on exabox and ledger records only; no code change",
        "artifacts": [T + "/final.txt", T + "/copied.tsv", T + "/cmp.matched.tsv", "/home/smarton/fasth3/data/exabox-keep",
                      "/home/smarton/fasth3/tt-metal/tt-project/t2071/NOTES.md"],
        "metrics": {"mib_removed_du": mib, "gib_removed_du": round(gib, 1), "mib_left_du": left, "df_free_kb_before": BEFORE[1],
                    "df_free_kb_after": free, "df_used_kb_before": BEFORE[0], "df_used_kb_after": used, "files_copied": 1257,
                    "mb_copied": 2999.1, "copies_bad": 0},
        "tried": [], "context_gaps": [], "followups": [],
    }
    json.dump(res, open(out + ".tmp", "w"), indent=1)
    import os
    os.replace(out + ".tmp", out)
    print("finish: hand-off written to", out)
    return 0

sys.exit(main())
