import sys, subprocess, collections

txt = subprocess.run(["strings", sys.argv[1]], capture_output=True, text=True).stdout
recs = collections.defaultdict(list)
for l in txt.splitlines():
    if ": KVN " not in l:
        continue
    head, rest = l.split(": KVN ")
    chip = int(head.split(":")[0])
    v = list(map(int, rest.split()))
    recs[chip].append(v)
gmax = 0
for chip in sorted(recs):
    vs = sorted(recs[chip], key=lambda v: v[3])
    last = vs[-1][3]
    cur = [v for v in vs if last - v[3] < 50000]
    tot = [sum(v[4 + c] for v in cur) for c in range(9)]
    ends = len(cur)  # one END a RISC a class (its own classes only: about half)
    print(chip, len(cur), tot)
