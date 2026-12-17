# Read-only: per-forward times of task 2049's clips, by the arm of the clip that ran before
# (a job's run order: pair = D41w D52 S41w S52 D42 S42 D43 S43 D44 S44; diag = S41w S42 D41w D42 S2-42 SB42 SB44).
import json
D = "/home/smarton/fasth3/data/t2049/"
ORDER = {"out-pair": [("D", 41), ("D", 52), ("S", 41), ("S", 52), ("D", 42), ("S", 42), ("D", 43), ("S", 43), ("D", 44), ("S", 44)],
         "out-diag": [("S", 41), ("S", 42), ("D", 41), ("D", 42), ("S2", 42), ("SB", 42), ("SB", 44)]}
for job, order in ORDER.items():
    rows = {}
    for arm in sorted({a for a, _ in order}):
        for line in open(D + job + "/" + arm + "/results.jsonl"):
            r = json.loads(line)
            rows[(arm, r["seed"], r["kind"] == "warm")] = r
    prev = None
    for arm, seed in order:
        r = rows[(arm, seed, seed == 41)]
        f = r["forward_s"]
        fam = "D" if arm == "D" else "S"
        head = f[0] if fam == "D" else f[0] + f[1]
        print("%-8s %-2s s%d behind=%-4s wall=%7.3f text=%.3f first=%s head=%.3f rest=%.3f sum=%.3f denoise=%.3f" % (
            job, arm, seed, prev, r["wall_s"], r["sections_s"]["encoder"], f[0], head, sum(f) - head, sum(f), r["sections_s"]["denoising"]))
        prev = fam
