#!/usr/bin/env python3
# task 1937: add to FastH3's own ledger entries for yyz2-c21u08 what task 1937 removed of the files they name.
# usage: ledger-edit.py <saved `ttp machines change list` output> [--go]   (without --go it only prints)
import re, subprocess, sys
src = open(sys.argv[1]).read().splitlines(); go = "--go" in sys.argv
W = "2026-12-15 14:25 PST"
ADD = {
 "9660": "task 1937 removed models/minimax-h3/transformer_ref (61.7 G) on 2026-12-15 14:27 PST: equal in sha256 to public MiniMaxAI/MiniMax-H3 at 12253298adb8, refetch about 5 min; folder t1707 stays",
 "8827": f"task 1937 removed on {W}: 90 run-output files of t1686/out (9.8 G, each equal in sha256 to its copy on the project host) and the kernel cache t1686/cache/jit-ee42344e8464 (2.4 G); the rest of t1686 stays",
 "8987": f"task 1937 removed on {W}: 2 files of out/t924v (1.4 G) and 25 files of t924/ref (0.35 G), each equal in sha256 to its copy on the project host; the rest stays",
 "9086": f"task 1937 removed on {W}: 58 run-output files of t1700/out (2.3 G), each equal in sha256 to its copy on the project host; the rest of t1700 stays",
 "9699": f"task 1937 removed on {W}: 27 files of t1712/pack (4.6 G), 36 of t1712/out (0.25 G) and 2 of t1712/tree-2714361fe8e8, each equal in sha256 to its copy on the project host; the rest of t1712 stays",
 "8515": f"task 1937 removed on {W}: 72 run-output files of out/t1617fl and out/t1617flb (0.84 G), each equal in sha256 to its copy on the project host; the rest stays",
 "9777": f"task 1937 removed on {W}: 45 run-output files of out/t1713-* (0.2 G), each equal in sha256 to its copy on the project host; the rest stays",
}
for l in src:
    m = re.match(r"^#(\d+) yyz2-c21u08: (.*?) \(by FastH3 #", l)
    if not m or m.group(1) not in ADD: continue
    i, what = m.groups()
    if "task 1937 removed" in what: print(i, "already edited"); continue
    new = what + " | " + ADD[i]
    print(i, len(new), "..." + new[-120:])
    if go:
        r = subprocess.run(["ttp", "machines", "change", "edit", i, "--what", new], capture_output=True, text=True)
        print("  rc", r.returncode, (r.stdout + r.stderr).strip()[-200:])
