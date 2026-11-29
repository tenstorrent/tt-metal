import sys

# usage: resolve.py file choice,choice,...   choice: o (HEAD), t (theirs), b (HEAD then theirs), tb (theirs then HEAD)
path, choices = sys.argv[1], sys.argv[2].split(",")
out, state, ours, theirs, k = [], None, [], [], 0
for line in open(path).read().split("\n"):
    if line.startswith("<<<<<<< "):
        state, ours, theirs = "o", [], []
        continue
    if state == "o" and line.startswith("======="):
        state = "t"
        continue
    if state == "t" and line.startswith(">>>>>>> "):
        c = choices[k]
        k += 1
        out += {"o": ours, "t": theirs, "b": ours + theirs, "tb": theirs + ours}[c]
        state = None
        continue
    (ours if state == "o" else theirs if state == "t" else out).append(line)
assert k == len(choices), (k, len(choices))
open(path, "w").write("\n".join(out))
