"""Task #1191: makes post1191.py from task #1168's post1168.py (this file is the whole difference between the two). It
writes a temp file and renames it over post1191.py. Every replacement must match exactly once (or the count given)."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "t1168" / "post1168.py"
DST = HERE / "post1191.py"
s = SRC.read_text()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"patch: {n} matches (want {count}) of: {old[:90]!r}")
    s = s.replace(old, new)


# 1. names and folders
rep('"""post1168.py: task #1168\'s copy of task #1150\'s post1168.py. It keeps #1150\'s clips, pairs, table rows and page blocks\n',
    '"""post1191.py: task #1191\'s copy of task #1168\'s post1168.py (made by patch_post1191.py). It keeps the clips, pairs,\n'
    "table rows and page blocks of tasks #1150 and #1168 and adds this task's (pairs1191.json = pairs1168.json plus ours):\n"
    "the second seed (42) of ErosMax 8, its block that sets seed 44 beside seed 42, and RULE-SEED42.txt's pass line by\n"
    "script. POST1191_DRY=<folder> makes `table` write TABLE.txt and index.html there instead (a check before the real one).\n"
    "What follows is task #1168's text, with the names changed:\n"
    "post1168.py: task #1168's copy of task #1150's post1150.py. It keeps #1150's clips, pairs, table rows and page blocks\n")
s = s.replace("POST1168", "POST1191")
rep("  post1168.py ", "  post1191.py ", 7)
rep('TMP = Path("/home/smarton/fasth3/data/t1168/tmp")', 'TMP = Path("/home/smarton/fasth3/data/t1191/tmp")')
rep("/home/smarton/fasth3/private/four-defaults and /home/smarton/fasth3/data/t1168/tmp.",
    "/home/smarton/fasth3/private/four-defaults and /home/smarton/fasth3/data/t1191/tmp (job records are read from\n"
    "/home/smarton/fasth3/data/t1191/out, the start picture in place from task #1168's data folder).")
rep("Clips and pairs are listed in pairs1168.json beside this file.", "Clips and pairs are listed in pairs1191.json beside this file.")
rep('return json.loads((HERE / "pairs1168.json").read_text())', 'return json.loads((HERE / "pairs1191.json").read_text())')
rep('RECORDS = ("/home/smarton/fasth3/data/t1150/out/", "/home/smarton/fasth3/data/t1168/out/")  # job records of tasks #1150 and #1168',
    'RECORDS = ("/home/smarton/fasth3/data/t1150/out/", "/home/smarton/fasth3/data/t1168/out/", "/home/smarton/fasth3/data/t1191/out/")  # job records of tasks #1150, #1168 and #1191')
rep('reads = json.loads((HERE / "reads1168.json").read_text()) if (HERE / "reads1168.json").exists() else {}',
    'reads = json.loads((HERE / "reads1191.json").read_text()) if (HERE / "reads1191.json").exists() else {}')

# 2. the table's head
rep('txt = ["TABLE.txt of FastH3 tasks 1150 and 1168 (order 2483): the four ComfyUI-layout speed defaults off (B) against on (A).",',
    'txt = ["TABLE.txt of FastH3 tasks 1150, 1168 and 1191 (order 2483): the four ComfyUI-layout speed defaults off (B) against on (A).",')
rep('''           "Task 1168's pairs (the second look, names m8-* and v1t-qx-*) say in their titles which arm is A and which is B.", ""]''',
    '''           "Task 1168's pairs (the second look, names m8-* and v1t-qx-*) say in their titles which arm is A and which is B.",
           "Task 1191's pairs (the second seed of ErosMax 8, names v1t-*-s42) do too; its to_qkv-alone pair is also judged by RULE-SEED42.txt",
           "beside this file, and the block 'Second seed (task 1191)' sets seed 44's numbers beside seed 42's.", ""]''')
rep("<title>The four speed defaults off against as served (tasks 1150 and 1168)</title>",
    "<title>The four speed defaults off against as served (tasks 1150, 1168 and 1191)</title>")

# 3. a look names its own head; the seeds block follows the looks
rep('''        txt += [f"== Second look (task 1168): {lines[0]}", *("   " + x for x in lines[1:]), ""]
        page += [f"<h2 id='look-{n + 1}'>Second look (task 1168): {html.escape(lines[0])}</h2>", "<pre>" + html.escape("\\n".join(lines[1:])) + "</pre>"]
''',
    '''        head = look.get("head", "Second look (task 1168)")
        txt += [f"== {head}: {lines[0]}", *("   " + x for x in lines[1:]), ""]
        page += [f"<h2 id='look-{n + 1}'>{html.escape(head)}: {html.escape(lines[0])}</h2>", "<pre>" + html.escape("\\n".join(lines[1:])) + "</pre>"]
    lines = seeds_lines(c, rows, meth, got)
    if lines:
        txt += [f"== Second seed (task 1191): {lines[0]}", *("   " + x for x in lines[1:]), ""]
        page += [f"<h2 id='seeds'>Second seed (task 1191): {html.escape(lines[0])}</h2>", "<pre>" + html.escape("\\n".join(lines[1:])) + "</pre>"]
''')
rep('''    for dst, body in ((OUT / "TABLE.txt", "\\n".join(txt) + "\\n"), (OUT / "pages" / "index.html", "\\n".join(page) + "\\n")):
''',
    '''    dry = os.environ.get("POST1191_DRY")
    for dst, body in ((OUT / "TABLE.txt", "\\n".join(txt) + "\\n"), (OUT / "pages" / "index.html", "\\n".join(page) + "\\n")):
        if dry:
            dst = Path(dry) / dst.name
''')

# 4. the seeds block and RULE-SEED42.txt's pass line
rep('''def table():
    c, rows = cfg(), {r["key"]: r for r in index()}
''',
    '''def seed42_rule(ma, mb, p8):
    """RULE-SEED42.txt's pass line on the method.py rows of a to_qkv-alone pair (A the four on, B to_qkv at hifi2 alone)
    and its PSNR at frame 8: (word, numbers). Addendum 3 first, then HARM, HOLDS, SMALLER, and NO GAIN for the rest. The
    by-eye half of HOLDS (the frame-difference images and temporal crops) is a read of the crops, not made here."""
    v = verdicts(ma, mb)
    s = [rel(ma[k], mb[k]) for k in ("static_text", "static_leaves")]
    d = [rel(ma["sharp"][f], mb["sharp"][f]) for f in ("24", "120")]
    pc = lambda xs: "/".join("%+.0f%%" % (100 * x) for x in xs)
    nums = (f"static text/leaves {pc(s)} (A {ma['static_text']:.3f}/{ma['static_leaves']:.3f}, B {mb['static_text']:.3f}/{mb['static_leaves']:.3f}), "
            f"detail f24/f120 {pc(d)}, brightness {v['brightness']['by_numbers']}")
    if p8 is not None and p8 < 20:
        return "NOT DECIDED", f"PSNR at frame 8 is {p8} dB (under 20): 'different pictures' by RULE.txt's addendum 3, numbers only; {nums}"
    high = [n for n, x in zip(("the sign text", "the leaves"), s) if x >= 0.20]
    if high or max(d) <= -0.10:
        why = ([f"static regions 20% or more higher on {' and '.join(high)}" + (" only" if len(high) == 1 else "")] if high else []) \\
            + (["detail 10% or more lower at both frames"] if max(d) <= -0.10 else [])
        return "HARM", f"{'; '.join(why)}; {nums}"
    if max(s) <= -0.20:
        if v["brightness"]["by_numbers"] == "WORSE":
            return "HOLDS NOT MET", f"static regions 20% or more lower on both windows, but brightness is worse by its own margin; {nums}"
        return "HOLDS", f"static regions 20% or more lower on both windows, no measure worse by its margin (PSNR at frame 8 {p8} dB); {nums}"
    if max(s) < 0 and min(s) <= -0.10:
        return "SMALLER", f"lower on both windows but not by 20% on both: does not hold by the margin; {nums}"
    return "NO GAIN", nums


def seeds_lines(c, rows, meth, got):
    """The config's "seeds" block ({"title", "rows": [{"seed", "on", "qkv", "off", "pair"}]}): one model's three arms (the
    four on, to_qkv at hifi2 alone, the four off) at each seed side by side, to_qkv alone against the four on, the four
    off against the four on, the share of the four-off static change to_qkv alone reaches, a forward's seconds from the
    job records, and RULE-SEED42.txt's word for each seed's to_qkv-alone pair. Clips not made yet are said as such."""
    sd = c.get("seeds")
    if not sd:
        return []
    pc = lambda xs: "/".join("%+.0f%%" % (100 * x) for x in xs)

    def fwd(k):
        st = rows.get(k, {}).get("step_s")
        return round(float(np.median(st)), 3) if st else None

    out = [sd["title"], "seed | arm | static text, leaves | detail f24, f120 | luma mean f24, f120 | a forward (median s) | clip s | job"]
    names, words = (("on", "the four on"), ("qkv", "to_qkv at hifi2 alone"), ("off", "the four off")), {}
    for row in sd["rows"]:
        for k, lab in names:
            x, r = meth.get(c["clips"][row[k]]["path"]), rows.get(row[k], {})
            out.append(f"{row['seed']} | {lab} ({row[k]}) | " + ("not made yet" if not x else
                       f"{x['static_text']:.3f}, {x['static_leaves']:.3f} | {x['sharp']['24']:.3f}, {x['sharp']['120']:.3f} | "
                       f"{x['luma']['24']['mean']:.1f}, {x['luma']['120']['mean']:.1f} | {fwd(row[k])} | {r.get('render_s')} | {r.get('job')}"))
    for row in sd["rows"]:
        m = {k: meth.get(c["clips"][row[k]]["path"]) for k, _ in names}
        f = {k: fwd(row[k]) for k, _ in names}
        line = f"Seed {row['seed']}: to_qkv alone compared with the four on: "
        if m["on"] and m["qkv"]:
            vq = verdicts(m["on"], m["qkv"])
            line += f"static text/leaves {pc(vq['static']['rel'])}, detail f24/f120 {pc(vq['detail']['rel'])}"
            line += f", {f['qkv'] - f['on']:+.3f} s a forward ({f['qkv']} against {f['on']}). " if f["on"] and f["qkv"] else ". "
        else:
            line += "not made yet. "
        line += "The four off compared with the four on: "
        if m["on"] and m["off"]:
            ve = verdicts(m["on"], m["off"])
            line += f"static {pc(ve['static']['rel'])} ({ve['static']['by_numbers']}), detail {pc(ve['detail']['rel'])} ({ve['detail']['by_numbers']})"
            line += f", {f['off'] - f['on']:+.3f} s a forward. " if f["on"] and f["off"] else ". "
            if m["qkv"] and ve["static"]["by_numbers"] == "GAIN":
                sh = [(m["qkv"][k] - m["on"][k]) / (m["off"][k] - m["on"][k]) for k in ("static_text", "static_leaves")]
                line += (f"to_qkv alone reaches {' / '.join('%.0f%%' % (100 * x) for x in sh)} of the four-off static gain ("
                         + ("two thirds or more on both windows" if min(sh) >= 2 / 3 else "under two thirds on one window or both") + ").")
            elif m["qkv"]:
                line += "The four off show no static GAIN at this seed, so there is no four-off static gain for to_qkv alone to reach."
        else:
            line += "not made yet."
        out.append(line.rstrip())
        if m["on"] and m["qkv"]:
            p8 = ((got.get(row["pair"]) or {}).get("psnr") or {}).get("8")
            words[row["seed"]] = seed42_rule(m["on"], m["qkv"], p8)
    second = sd["rows"][-1]["seed"]
    for seed, (word, nums) in words.items():
        out.append((f"Second seed ({seed}), by the numbers of RULE-SEED42.txt: {word}: {nums}." if seed == second else
                    f"First seed ({seed}) by the same line, for comparison: {word}: {nums}."))
    if second in words and len(words) == len(sd["rows"]):
        ws = [w for w, _ in words.values()]
        out.append("Two seeds: " + ("they agree by the numbers: to_qkv at hifi2 alone holds its static-region gain at both (the crops' read decides the by-eye half)."
                                    if all(w == "HOLDS" for w in ws) else
                                    "they do not agree by the numbers: " + ", ".join(f"seed {k} {w}" for k, (w, _) in words.items()) + "."))
    elif second not in words:
        out.append(f"Second seed ({second}), by RULE-SEED42.txt: the to_qkv-alone pair is not made yet.")
    return out


def table():
    c, rows = cfg(), {r["key"]: r for r in index()}
''')

# 5. a pair of this task also says the seeds block's lines in its chat text; the short text keeps the pair video's path
rep('''        (2, "Pair video: " + video.rsplit(": ", 1)[-1] if video else None),
''',
    '''        (0, "Pair video: " + video.rsplit(": ", 1)[-1] if video else None),
''')
rep('''            for other in p.get("also", []):  # a second pair of the same new clip: its numbers in the same text
''',
    '''            if p.get("task") == 1191:
                t += [x for x in seeds_lines(c, rows, meth, got)[1:] if " | " not in x]
            for other in p.get("also", []):  # a second pair of the same new clip: its numbers in the same text
''')
rep('''        (6, first("The ends")),
''',
    '''        (6, first("The ends")),
        (0, first("Second seed")),
        (0, first("Two seeds")),
        (8, first("First seed")),
        (9, first("Seed 44")),
        (1, next((x for x in t if x.startswith("Seed ") and not x.startswith("Seed 44")), None)),
''')

# 6. POST1191_DRY also keeps index() and proof() (table() calls both) from writing into the shared folder
for name in ('dst = OUT / "clips" / "index.jsonl"\n', 'dst = OUT / "pairs" / "proof.json"\n'):
    rep("    " + name, "    " + name + '    if os.environ.get("POST1191_DRY"):\n        dst = Path(os.environ["POST1191_DRY"]) / dst.name\n')

DST = Path(os.environ.get("POST1191_DST") or DST)  # a dry run writes elsewhere
tmp = DST.with_name("." + DST.name + ".tmp")
tmp.write_text(s)
compile(s, str(DST), "exec")
os.replace(tmp, DST)
print(f"patched {DST}: {len(s.splitlines())} lines")
