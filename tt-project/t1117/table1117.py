"""table1117.py <out TABLE.txt> <head.txt>: task #1109's TABLE.txt with task #1117's prompt clause rows (a copy of
t1109/table1109.py: two labels more, s000nc and s025nc, the ex4 prompt without its plant clause (case ex4nc), whose job
records are in /home/smarton/fasth3/data/t1117; and one block that sets each of them beside the full-prompt row of the
same model and seed).

Reads only this task's own text files: bgkept.jsonl (the measure rows), strips/READS.txt and strips/existing/READS.txt
(the stills reads, written before the measure), clips/index.jsonl (one row per exported clip) and the job records in
/home/smarton/fasth3/data/t1109/out/<label>/. <head.txt> is the hand-written part (the answer and what did not run);
this script adds the rows and the checks under it. Writes <out>.tmp, then renames. No clip is opened here."""
import json
import os
import re
import sys
import time

OUT = "/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt"
R = "/home/smarton/fasth3/data/t1109"
R2 = "/home/smarton/fasth3/data/t1117"  # the no-clause labels
NC = "prompt without the plant clause, this box"
TREE = "2c54fa19e0ee"
LINE, LO, HI = 0.40, 0.35, 0.45


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def reads():
    v = {}
    for l in open(f"{OUT}/strips/READS.txt"):
        m = re.match(r"^([A-Za-z0-9_.-]+): (KEPT|REPAINTED|PARTLY) \|", l)
        if m:
            v[m.group(1)] = m.group(2)
    for l in open(f"{OUT}/strips/existing/READS.txt"):
        m = re.match(r"^([A-Za-z0-9_.-]+)\s+(KEPT|REPAINTED|PARTLY)\s", l)
        if m:
            v[m.group(1)] = m.group(2)
    return v


def measure_says(k):
    if k is None:
        return "-"
    s = "repainted" if k < LINE else "kept"
    return s + (" (near the line)" if LO <= k <= HI else "")


def row(arm, seed, model, fwd, attn, source, name, m, stills, strip, tree):
    k = m.get(name)
    kept = stills == "KEPT"
    if k is None:
        nums, says, verdict = ["-", "-", "-"], "-", stills or "-"
    else:
        nums = [f"{k[x]:.2f}" for x in ("kept_50", "kept_100", "kept_min")]
        says = measure_says(k["kept_min"])
        agree = (k["kept_min"] >= LINE) == kept
        verdict = (stills or "-") + ("" if agree or stills is None else "  DISPUTED: the stills decide")
    return [arm, str(seed), tree, model, str(fwd), attn, source] + nums + [says, stills or "-", verdict, strip]


def clause_pairs(rows):
    """One block a model: each no-clause row beside the full-prompt row of the same model, forwards and seed."""
    full = {(r[3], r[4], r[1]): r for r in rows if r[2] == TREE and r[0] in ("control", "Turbo's rate", "end, this box")
            and r[5].startswith("dddddddd")}
    lines = []
    for model in sorted({r[3] for r in rows if r[0] == NC}):
        mine = [r for r in rows if r[0] == NC and r[3] == model]
        was_rep = [(r, full.get((r[3], r[4], r[1]))) for r in mine]
        rep = [(r, f) for r, f in was_rep if f and f[11] == "REPAINTED"]
        kept = [(r, f) for r, f in was_rep if f and f[11] == "KEPT"]
        lines.append(f"Prompt clause, {model}, 8 forwards all dense, by stills: of the {len(rep)} seeds REPAINTED with the full prompt, "
                     f"{sum(r[11] == 'KEPT' for r, _ in rep)} KEPT, {sum(r[11] == 'PARTLY' for r, _ in rep)} PARTLY and "
                     f"{sum(r[11] == 'REPAINTED' for r, _ in rep)} REPAINTED without the clause; of the {len(kept)} seeds KEPT with the full "
                     f"prompt, {sum(r[11] == 'KEPT' for r, _ in kept)} KEPT, {sum(r[11] == 'PARTLY' for r, _ in kept)} PARTLY and "
                     f"{sum(r[11] == 'REPAINTED' for r, _ in kept)} REPAINTED without it")
        for r, f in was_rep:
            lines.append(f"  seed {r[1]}: without the clause {r[11]} (kept_50 {r[7]}, kept_100 {r[8]}, kept_min {r[9]}; {r[13]}); "
                         + (f"full prompt {f[11]} (kept_50 {f[7]}, kept_100 {f[8]}, kept_min {f[9]}; {f[13]})" if f else "full prompt: no row"))
    return lines or ["Prompt clause: no row without the clause yet"]


def main(out, head):
    V = reads()
    M = {}
    for d in jl(f"{OUT}/bgkept.jsonl") + jl(f"{OUT}/strips/existing/bgkept.jsonl"):
        M[d["clip"][:-4]] = d
    idx = {d["name"]: d for d in jl(f"{OUT}/clips/index.jsonl")}
    rows, disputed, n_new = [], [], 0

    def add(*a):
        r = row(*a)
        rows.append(r)
        if "DISPUTED" in r[12]:
            disputed.append(a[6])

    # 1. the seven older clips of step 1 (seed 42): the check of the measure against the stills
    older = [("chili", "Chili"), ("look-t8", "Turbo 8 (older look clip)"), ("look-m025", "Mystic 0.25 (older look clip)"),
             ("ours-m025-r8d", "Mystic 0.25 (ours, older)"), ("ours-full", "full render, not Turbo (older)"),
             ("ours-fix8", "ours-fix8 (older)"), ("ltx-720", "LTX 1280x704 (older, not rendered here)")]
    for stem, model in older:
        n = f"{stem}-ex4-i2v-10s_42"
        add("measure check", 42, model, "as named", "not in a log of ours", f"existing: /home/smarton/chili-ours/{n}.mp4", n, M,
            V.get(n), f"strips/existing/{n}.jpg", "not ours")
    # 2. the relayer's ends, served API, another box
    for stem, model in (("turbo8", "Turbo, served"), ("mystic8d", "Mystic 0.25, served")):
        for seed in (42, 44, 43):
            n = f"{stem}-ex4-i2v-10s_{seed}"
            if n in M or n in V:
                add("end, relayer, served API, another box", seed, model, 8,
                    "all dense as the relayer names it; not in a log of ours" if stem == "mystic8d" else "served default; not in a log of ours",
                    f"existing: /home/smarton/chat-run/drift2/{n}.mp4", n, M, V.get(n), f"strips/relayer/{n}.jpg", "served tree")
    # 3. this box, this tree: the control, the sweep, the same-box 0.25 end, the adapters
    labels = [("s000", "strength 0: Turbo file as served (v1t.safetensors)"),
              ("s000r", "strength 0: Turbo file as served (v1t.safetensors)"), ("s005", "Turbo + Mystic LoRA fused in memory at 0.05"),
              ("s010", "Turbo + Mystic LoRA fused in memory at 0.10"), ("s015", "Turbo + Mystic LoRA fused in memory at 0.15"),
              ("s025", "Mystic 0.25 file as served (v1tm025.safetensors)"),
              ("s000nc", "strength 0: Turbo file as served (v1t.safetensors)"), ("s025nc", "Mystic 0.25 file as served (v1tm025.safetensors)"),
              ("hf", "HyperFlow adapter on the plain H3 transformer"), ("lx", "LightX2V adapter on the plain H3 transformer")]
    noise = {}
    for lab, model in labels:
        mine = sorted((d for d in idx.values() if d["label"] == lab and d["case"] == ("ex4nc" if lab.endswith("nc") else "ex4")),
                      key=lambda d: (-d["forwards"], d["mode"] != "t", {42: 0, 44: 1, 43: 2}.get(d["seed"], 9), d["seed"]))
        for d in mine:
            n = d["name"]
            n_new += 1
            noise.setdefault(d["seed"], set()).add(json.dumps(d["noise_sha256"], sort_keys=True))
            attn = f"{d['pattern_ran']} from the log; {d['attention']}"
            rec = f"{R2 if lab.endswith('nc') else R}/out/{lab}/{n}.json"
            if os.path.exists(rec):
                j = json.load(open(rec))
                if j.get("ring_matmul_lofi") is not None:
                    attn += f"; ring attention matmuls LoFi: {'yes' if j['ring_matmul_lofi'] else 'no'}"
            arm = {"s000": "control", "s000r": "Turbo's rate", "s025": "end, this box", "hf": "adapter", "lx": "adapter",
                   "s025nc": NC, "s000nc": NC}.get(lab, "sweep")
            add(arm, d["seed"], model, d["forwards"], attn, f"NEW (blx04 job {d['job']})", n, M, V.get(n), f"strips/{n}.jpg", TREE)
    cols = ["arm", "seed", "tree", "model", "fwd", "attention mode", "source", "kept_50", "kept_100", "kept_min", "measure says",
            "stills", "row verdict", "strip"]
    w = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(cols)]
    lines = [open(head).read().rstrip("\n"), "",
             f"ROWS ({len(rows)}: {n_new} NEW on ltx-rt {TREE} on blx04, {len(rows) - n_new} existing). Every NEW row renders the full ex4 prompt, but the arm '{NC}' (case ex4nc). kept_* from bgkept.py on the clip as exported; "
             f"'measure says' is kept_min against {LINE:.2f} ({LO:.2f}-{HI:.2f} near the line); 'stills' is the read written first; the row verdict is the stills read.",
             " | ".join(c.ljust(w[i]) for i, c in enumerate(cols)), "-+-".join("-" * x for x in w)]
    lines += [" | ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows]
    c1 = idx.get("dddd-1344-c1-s42")
    if c1:
        lines += ["", f"Not an ex4 row (case 1, start + last frame, so no background verdict): dddd-1344-c1-s42, Mystic 0.25 file as served, 4 forwards, "
                      f"{c1['pattern_ran']} from the log, seed 42, NEW (blx04 job {c1['job']}): clips/dddd-1344-c1-s42.mp4, strips/dddd-1344-c1-s42.jpg"]
    same = all(len(v) == 1 for v in noise.values())
    # Turbo's own rate at the served cell (the 19:00 PST update): the Turbo file, 8 forwards all dense, this box, every seed
    t8 = [r for r in rows if r[0] in ("control", "Turbo's rate") and r[4] == "8"]
    rate = ("Turbo's own rate (Turbo file, 8 forwards all dense, this box, by stills): "
            f"{sum(r[11] == 'REPAINTED' for r in t8)} of {len(t8)} seeds REPAINTED, {sum(r[11] == 'PARTLY' for r in t8)} PARTLY, "
            f"{sum(r[11] == 'KEPT' for r in t8)} KEPT, {sum(r[11] == '-' for r in t8)} not read"
            + "".join(f"; {x}: seeds {', '.join(r[1] for r in t8 if r[11] == x)}" for x in ("REPAINTED", "PARTLY") if any(r[11] == x for r in t8)))
    lines += ["", "CHECKS (from the files, by table1117.py)",
              f"start noise: the same per seed over all {n_new} NEW ex4 clips: {'yes' if same else 'NO: ' + str({k: len(v) for k, v in noise.items()})} (noise_sha256 in clips/index.jsonl)",
              rate,
              f"disputed rows (measure and stills differ; the stills decide, RULE 4): {', '.join(disputed) if disputed else 'none'}",
              f"rows without a stills read or a measure: {', '.join(r[13] for r in rows if r[11] == '-' or r[9] == '-') or 'none'}",
              *clause_pairs(rows),
              f"written {time.strftime('%H:%M PST %m-%d', time.gmtime(time.time() - 8 * 3600))}"]
    with open(out + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(out + ".tmp", out)
    print(f"{out}: {len(rows)} rows, {n_new} new, disputed {disputed}, noise same per seed {same}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
