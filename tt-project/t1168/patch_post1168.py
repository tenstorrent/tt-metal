"""Task #1168: makes post1168.py from task #1150's post1150.py (this file is the whole difference between the two). It
writes a temp file and renames it over post1168.py. Every replacement must match exactly once (or the count given)."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "t1150" / "post1150.py"
DST = HERE / "post1168.py"
s = SRC.read_text()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"patch: {n} matches (want {count}) of: {old[:90]!r}")
    s = s.replace(old, new)


# 1. names and folders
rep('"""post1150.py: task #1150\'s pairs, stills, numbers, table and page (CPU only; run through harness/bin/fasth3-cpu with\n'
    "`python -I` from /home/smarton/fasth3/data/t1150/tmp).\n",
    '"""post1168.py: task #1168\'s copy of task #1150\'s post1150.py. It keeps #1150\'s clips, pairs, table rows and page blocks\n'
    "and adds this task's (pairs1168.json = pairs1150.json plus ours). CPU only; run through harness/bin/fasth3-cpu with\n"
    "`python -I` from /home/smarton/fasth3/data/t1168/tmp. Changed against post1150.py: the folders, records of both tasks\n"
    "count as ours, a clip's \"off_only\" list names a several-off arm, the proof also checks the model's first block, the\n"
    "weights, prompt, step schedule, seed and tree of the two arms, a pair's text names its render date, box and tree and\n"
    "RULE.txt's addendum 3, the config's \"looks\" give an arm's share of the four-off change, and tellsplit is gone (task\n"
    "#1150's tell-split.txt is not rewritten).\n")
rep("  post1150.py tellsplit                pairs/tell-split.txt: the split by the numbers\n", "")
rep("post1150.py", "post1168.py", 9)
rep("Clips and pairs are listed in pairs1150.json beside this file. Nothing here opens a device or writes outside\n"
    "/home/smarton/fasth3/private/four-defaults and /home/smarton/fasth3/data/t1150/tmp.\n",
    "Clips and pairs are listed in pairs1168.json beside this file. Nothing here opens a device or writes outside\n"
    "/home/smarton/fasth3/private/four-defaults and /home/smarton/fasth3/data/t1168/tmp.\n")
rep("import html\nimport json\nimport os\nimport re\n", "import datetime\nimport html\nimport json\nimport os\nimport re\n")
rep("import zlib\nfrom pathlib import Path\n", "import zlib\nimport zoneinfo\nfrom pathlib import Path\n")
rep('TMP = Path("/home/smarton/fasth3/data/t1150/tmp")\nPIC = "/home/smarton/fasth3/data/t1150/frames/ex4-first.png"\n',
    'TMP = Path("/home/smarton/fasth3/data/t1168/tmp")\nPIC = "/home/smarton/fasth3/data/t1168/frames/ex4-first.png"  # the same file as task #1150\'s (sha256 checked by prep1168.sh)\n')
rep('(HERE / "pairs1150.json")', '(HERE / "pairs1168.json")')
rep('(HERE / "reads1150.json")', '(HERE / "reads1168.json")', 2)
rep("POST1150", "POST1168", 13)

# 2. the index: render date and box of our own records
rep('''    steps = r.get("step_s") or []
    return {"job": f"blx04 {r.get('job')}", "label": r.get("label"), "arm_env": r.get("arm_env"), "load_switches": sw,
''', '''    steps = r.get("step_s") or []
    ours = {}
    if str(v["record"]).startswith(RECORDS):  # the tree is the SHA= line of the job's own broker log
        ours = {"rendered": rendered(v["record"]), "box": "blx04 (g15blx04) through its broker", "tree": job_log(r.get("job"), r.get("label"))[1].get("SHA")}
    return {**ours, "job": f"blx04 {r.get('job')}", "label": r.get("label"), "arm_env": r.get("arm_env"), "load_switches": sw,
''')
rep('''def record_of(v):
''', '''RECORDS = ("/home/smarton/fasth3/data/t1150/out/", "/home/smarton/fasth3/data/t1168/out/")  # job records of tasks #1150 and #1168


def rendered(record):
    """When the job wrote the clip's record (the file's time), in the project's zone."""
    return datetime.datetime.fromtimestamp(Path(record).stat().st_mtime, zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M PST")


def record_of(v):
''')

# 3. the proof
rep('''RECORDS = TMP.parent / "out"
FOUR = {''', '''FOUR = {''')
rep('''SHORT = {"MINIMAX_H3_AGMM_MODE": "matmul mode", "MINIMAX_H3_QKV_MM_FIDELITY": "to_qkv", "MINIMAX_H3_FF_UP_MM_FIDELITY": "FF-up", "MINIMAX_H3_SDPA_MM_FIDELITY": "SDPA"}
''', '''SHORT = {"MINIMAX_H3_AGMM_MODE": "matmul mode", "MINIMAX_H3_QKV_MM_FIDELITY": "to_qkv", "MINIMAX_H3_FF_UP_MM_FIDELITY": "FF-up", "MINIMAX_H3_SDPA_MM_FIDELITY": "SDPA"}
ON = {"MINIMAX_H3_AGMM_MODE": "balanced", "MINIMAX_H3_QKV_MM_FIDELITY": "lofi", "MINIMAX_H3_FF_UP_MM_FIDELITY": "lofi", "MINIMAX_H3_SDPA_MM_FIDELITY": "lofi"}  # the speed values, when an arm names them
# What the model's first block holds when one of the four is off (it held this in every arm of task #1150: pairs/proof.json).
BLOCK = {"matmul mode": ("agmm_mode_resolved", "accurate"), "to_qkv": ("qkv_fidelity", "MathFidelity.HiFi2"), "FF-up": ("ff1_fidelity", "MathFidelity.HiFi2"),
         "SDPA": ("sdpa_fidelity", "MathFidelity.HiFi2")}
''')
rep("record's label) and the header lines run1150.sh printed into it before the model was built.", "record's label) and the header lines run1150.sh or run1168.sh printed into it before the model was built.")
rep('''    """Every pair whose two clips are this task's: each arm's switches from its job log's load_switches= line, which of the
    four that line turns off, and the start noise of the two records compared. Nothing here is typed in by hand."""
    c, out = cfg(), {}
    mine = str(RECORDS)
''', '''    """Every pair whose two clips are task #1150's or #1168's: each arm's switches from its job log's load_switches= line,
    which of the four that line turns off (and that the model's first block held the same), and the start noise, weights,
    prompt, step schedule, seed and tree of the two records compared. Nothing here is typed in by hand."""
    c, out = cfg(), {}
    mine = RECORDS
''')
rep('''            if want is None:  # a split arm: "<name> off only"
                want = sorted(n for n in SHORT.values() if v["four"].startswith(n + " off only"))
''', '''            if want is None:  # a split arm: "<name> off only", or the names in the clip's "off_only" list
                want = sorted(v["off_only"]) if v.get("off_only") else sorted(n for n in SHORT.values() if v["four"].startswith(n + " off only"))
            odd = sorted(k for k in FOUR if sw.get(k) not in (None, FOUR[k], ON[k]))
''')
rep('''                first = {"error": f"{type(e).__name__}: {e}"[:160]}
            arms[arm] = {''', '''                first = {"error": f"{type(e).__name__}: {e}"[:160]}
            held = sorted(n for n, (k, val) in BLOCK.items() if first.get(k) == val) if first and "error" not in first else None
            arms[arm] = {"rendered": rendered(v["record"]), "first_block_off": held, "weights": r.get("weights"), "prompt_sha256": r.get("prompt_sha256"),
                         "video_sigmas": r.get("video_sigmas"), "seed": r.get("seed"),
                         ''')
rep('''                             (off == want, f"{arm}: the log turns off {off or 'none'}, the pair expects {want or 'none'}"),
''', '''                             (off == want, f"{arm}: the log turns off {off or 'none'}, the pair expects {want or 'none'}"),
                             (not odd, f"{arm}: the log sets {odd} to a value that is neither the speed value nor the off value"),
                             (held is None or held == off, f"{arm}: the model's first block holds {held or 'none'} off, the log line turns off {off or 'none'}"),
''')
rep('''            why.append(f"start noise differs: A {arms['A']['noise_sha256']}, B {arms['B']['noise_sha256']}")
''', '''            why.append(f"start noise differs: A {arms['A']['noise_sha256']}, B {arms['B']['noise_sha256']}")
        for k, what in (("weights", "weights file"), ("prompt_sha256", "prompt"), ("video_sigmas", "step schedule"), ("seed", "seed"), ("commit", "tree")) if p.get("task") else ():
            if arms["A"].get(k) != arms["B"].get(k) or arms["A"].get(k) is None:
                why.append(f"{what} differs or is not recorded: A {arms['A'].get(k)}, B {arms['B'].get(k)}")
''')

# 4. the chat text of a pair
rep('''        t = [f"task #1150 pair {name}: {p['title']}. Both clips ours (blx04 through the broker, served tree 9cf21b09f31b, full attention, no low-res stage).",
             f"A {A['path']}", f"B {B['path']}", f"Pair video with the difference videos under it: {g['video']}"]
''', '''        t = [f"task #{p.get('task', 1150)} pair {name}: {p['title']}. Both clips ours (blx04 through the broker, served tree 9cf21b09f31b, full attention, no low-res stage).",
             f"A {A['path']}", f"B {B['path']}", f"Pair video, each clip's difference video directly under it (one encode): {g['video']}"]
        ra, rb = rows.get(p["a"], {}), rows.get(p["b"], {})
        if ra.get("rendered") and rb.get("rendered"):
            t.append(f"Rendered: A {ra['rendered']} (job {ra.get('job')}, tree {str(ra.get('tree'))[:12]}), B {rb['rendered']} (job {rb.get('job')}, tree {str(rb.get('tree'))[:12]}); box {rb.get('box')}.")
''')
rep('''                     f"A {q['A']['forward_median_s']} s, B {q['B']['forward_median_s']} s. No timing run: a job's first clip holds its set-up.")
''', '''                     f"A {q['A']['forward_median_s']} s, B {q['B']['forward_median_s']} s"
                     + (f" (times 8: A {8 * q['A']['forward_median_s']:.2f} s, B {8 * q['B']['forward_median_s']:.2f} s for the clip's 8 forwards)" if q["A"]["forward_median_s"] and q["B"]["forward_median_s"] else "")
                     + ". No timing run: a job's first clip holds its set-up.")
''')
rep('''                     f"static text/leaves A {v['static']['a']}, B {v['static']['b']} ({pc(v['static']['rel'])}): {v['static']['by_numbers']}.")
''', '''                     f"static text/leaves A {v['static']['a']}, B {v['static']['b']} ({pc(v['static']['rel'])}): {v['static']['by_numbers']}.")
            t.append(overall(v, g.get("psnr") or {}))
            for look in c.get("looks", []):
                if p["b"] in look["arms"] and p["a"] == look["on"]:
                    t += [x for x in look_lines(c, rows, meth, look, only=p["b"])[1:] if " | " not in x]
            for other in p.get("also", []):  # a second pair of the same new clip: its numbers in the same text
                o = next(x for x in c["pairs"] if x["name"] == other)
                go, pa, pb = got.get(other) or {}, c["clips"][o["a"]]["path"], c["clips"][o["b"]]["path"]
                if go and pa in meth and pb in meth:
                    vo = verdicts(meth[pa], meth[pb])
                    t.append(f"Also pair {other} ({o['title'].split(': ', 1)[-1]}): {go['video']}; PSNR at frames 0/8/24/120/240 {go['psnr']} dB; detail {vo['detail']['by_numbers']} "
                             f"({pc(vo['detail']['rel'])}), brightness {vo['brightness']['by_numbers']}, static {vo['static']['by_numbers']} ({pc(vo['static']['rel'])}). "
                             + overall(vo, go.get("psnr") or {}))
''')
rep('''        t.append("This text is by script: numbers only. The by-eye half of RULE.txt (the 4x crops, her face) is not read yet; the read follows. Nobody watched motion.")
''', '''        t.append("This text is by script: numbers only. The by-eye half of RULE.txt (the 4x crops, her face) is not read yet; the read follows. Nobody watched motion.")
        if p.get("task"):
            t[-1] = "This text is by script: numbers only. The by-eye half of RULE.txt (the 4x crops) is not read yet; the read follows. Nobody watched motion."
''')
a = s.index("def tell_split():")
b = s.index("def rel(a, b):")
s = s[:a] + s[b:]
rep(''', "tell": lambda: tell(sys.argv[2:]), "tellsplit": tell_split}''', ''', "tell": lambda: tell(sys.argv[2:])}''')

# 5. the verdict of a pair as a whole, and the looks (an arm's share of the four-off change)
rep('''def split_lines(c, rows, meth):
''', '''def overall(v, psnr):
    """One line by the numbers of RULE.txt for a hedgehog pair: its addendum 3 first (under 20 dB at frame 8 = different
    pictures, no verdict), then a gain (GAIN on measure 1 or 3 and no measure worse by its own GAIN margin), a harm (a
    measure worse by that margin) or neither. The by-eye half of a GAIN is a read of the crops, not made here."""
    p8 = psnr.get("8")
    if p8 is not None and p8 < 20:
        return f"RULE.txt addendum 3: PSNR at frame 8 is {p8} dB (under 20), so the pair is 'different pictures': numbers only, no verdict."
    names = {"detail": "detail", "brightness": "brightness", "static": "static regions"}
    worse = [names[k] for k in names if v[k]["by_numbers"] == "WORSE"]
    gain = [names[k] for k in ("detail", "static") if v[k]["by_numbers"] == "GAIN"]
    same = f"(PSNR at frame 8 is {p8} dB: the same picture by addendum 3)"
    if worse:
        return f"By the numbers of RULE.txt: B is WORSE than A on {', '.join(worse)} by the rule's own margin" + (f", and shows GAIN on {', '.join(gain)}" if gain else "") + f" {same}."
    if gain:
        return f"By the numbers of RULE.txt: B shows the GAIN on {', '.join(gain)} and is worse on no measure by its margin; this line is by script, the by-eye half is the read of the 4x crops under the pair, once made {same}."
    return (f"By the numbers of RULE.txt: no gain and no harm in B (detail {v['detail']['by_numbers']}, brightness {v['brightness']['by_numbers']}, "
            f"static {v['static']['by_numbers']}) {same}.")


def look_lines(c, rows, meth, look, only=None):
    """A look of pairs1168.json ({"title", "on", "off", "arms"}): the four on and the four off of one model and seed as the
    two ends, and each arm between them: its numbers on measures 1 to 3, its share of the four-off change on measures 1
    and 3 (RULE.txt's split: an arm reaches the gain at two thirds of it at both points of a measure the ends show a
    GAIN on), its verdicts against both ends, and a forward's time from its job record, times 8 for the clip."""
    keys = [look["on"], *[k for k in look["arms"] if only in (None, k)], look["off"]]
    m = {k: meth.get(c["clips"][k]["path"]) for k in keys}
    out = [look["title"]]
    if not (m[look["on"]] and m[look["off"]]):
        return out + ["The two ends (the four on, the four off) are not both made yet."]

    def vals(r):
        return [r["sharp"]["24"], r["sharp"]["120"], r["static_text"], r["static_leaves"]]

    def fwd(k):
        st = rows.get(k, {}).get("step_s")
        return round(float(np.median(st)), 3) if st else None

    pc = lambda xs: "/".join("%+.0f%%" % (100 * x) for x in xs)
    a, b = vals(m[look["on"]]), vals(m[look["off"]])
    ends = verdicts(m[look["on"]], m[look["off"]])
    out.append(f"The ends (the four off against the four on): detail {ends['detail']['by_numbers']} ({pc(ends['detail']['rel'])}), brightness {ends['brightness']['by_numbers']}, "
               f"static {ends['static']['by_numbers']} ({pc(ends['static']['rel'])}).")
    out.append("arm | detail f24, f120 | static text, leaves | luma mean f24, f120 | share of the four-off change: detail f24, f120, static text, leaves | "
               "a forward (median s), times 8, clip s, job")
    for k in keys:
        lab = "the four on" if k == look["on"] else "the four off" if k == look["off"] else c["clips"][k]["four"]
        if not m[k]:
            out.append(f"{k} ({lab}) | not made yet")
            continue
        v, r, f = vals(m[k]), rows.get(k, {}), fwd(k)
        share = ["-" if abs(x1 - x0) < 1e-9 else "%.0f%%" % (100 * (x - x0) / (x1 - x0)) for x, x0, x1 in zip(v, a, b)]
        out.append(f"{k} ({lab}) | {v[0]:.3f}, {v[1]:.3f} | {v[2]:.3f}, {v[3]:.3f} | {m[k]['luma']['24']['mean']:.1f}, {m[k]['luma']['120']['mean']:.1f} | "
                   + ("-" if k in (look["on"], look["off"]) else ", ".join(share)) + f" | {f}, {'-' if f is None else '%.2f' % (8 * f)}, {r.get('render_s')}, {r.get('job')}")
    for k in keys[1:-1]:
        if not m[k]:
            continue
        v, lab = vals(m[k]), c["clips"][k]["four"]
        va, vb = verdicts(m[look["on"]], m[k]), verdicts(m[k], m[look["off"]])
        out.append(f"{k} ({lab}) against the four on: detail {va['detail']['by_numbers']} ({pc(va['detail']['rel'])}), brightness {va['brightness']['by_numbers']}, "
                   f"static {va['static']['by_numbers']} ({pc(va['static']['rel'])}). The four off against {k}: detail {vb['detail']['by_numbers']} ({pc(vb['detail']['rel'])}), "
                   f"brightness {vb['brightness']['by_numbers']}, static {vb['static']['by_numbers']} ({pc(vb['static']['rel'])}).")
        for meas, idx in (("detail", (0, 1)), ("static", (2, 3))):
            if ends[meas]["by_numbers"] != "GAIN":
                out.append(f"Measure {meas}: the ends show no GAIN by the numbers, so there is no four-off gain for {k} to reach (its shares are for information).")
            else:
                sh = [(v[i] - a[i]) / (b[i] - a[i]) for i in idx]
                out.append(f"Measure {meas}: {k} reaches {' and '.join('%.0f%%' % (100 * x) for x in sh)} of the four-off gain: "
                           + ("two thirds or more at both points" if min(sh) >= 2 / 3 else "under two thirds at one point or both") + ".")
        fo, fk, fe = fwd(look["on"]), fwd(k), fwd(look["off"])
        if fo and fk and fe:
            out.append(f"Cost of {k} from the job records' forwards (no timing run): {fk} s a forward against {fo} on and {fe} off; times 8: {8 * fk:.2f} s against "
                       f"{8 * fo:.2f} and {8 * fe:.2f}; {k} costs {8 * (fk - fo):+.2f} s a clip over the four on, the four off {8 * (fe - fo):+.2f} s.")
    return out


def split_lines(c, rows, meth):
''')

# 6. the table and the page
rep('''    txt = ["TABLE.txt of FastH3 task 1150 (order 2483): the four ComfyUI-layout speed defaults off (B) against on (A).",
           "Every number is from method.py on the clip files (one start picture), every verdict by RULE.txt beside this file.",
           "Reads of stills and crops are an AI's. Nobody watched motion. tt-metal main and the CPU reference are out of this task's scope.", ""]
    page = ["<!doctype html><meta charset=utf-8><title>The four speed defaults off against as served (task 1150)</title>",
''', '''    txt = ["TABLE.txt of FastH3 tasks 1150 and 1168 (order 2483): the four ComfyUI-layout speed defaults off (B) against on (A).",
           "Every number is from method.py on the clip files (one start picture), every verdict by RULE.txt beside this file.",
           "Reads of stills and crops are an AI's. Nobody watched motion. tt-metal main and the CPU reference are out of these tasks' scope.",
           "Task 1168's pairs (the second look, names m8-* and v1t-qx-*) say in their titles which arm is A and which is B.", ""]
    page = ["<!doctype html><meta charset=utf-8><title>The four speed defaults off against as served (tasks 1150 and 1168)</title>",
''')
rep('''            "The checks against tt-metal main and against a CPU reference are out of this task's scope. The rule was written before any clip was opened: "
''', '''            "The checks against tt-metal main and against a CPU reference are out of these tasks' scope. The rule was written before any clip was opened: "
''')
rep('''        txt.append("   " + line)
        page.append(f"<p>{html.escape(line)}</p>")
        if name in proved:
''', '''        txt.append("   " + line)
        page.append(f"<p>{html.escape(line)}</p>")
        if ra.get("rendered") and rb.get("rendered"):
            line = (f"rendered: A {ra['rendered']} ({ra.get('job')}, tree {str(ra.get('tree'))[:12]}), B {rb['rendered']} ({rb.get('job')}, tree {str(rb.get('tree'))[:12]}); "
                    f"box {rb.get('box')}; one encode for both clips, the pair video and the difference videos (x264 veryfast crf 17, no sharpening)")
            txt.append("   " + line)
            page.append(f"<p>{html.escape(line)}</p>")
        if name in proved:
''')
rep('''            for k in ("job", "video_id", "box_host", "served_mode", "steps", "label", "commit", "arm_env", "load_switches", "first_block", "noise_sha256", "sampler",
''', '''            for k in ("job", "rendered", "box", "tree", "video_id", "box_host", "served_mode", "steps", "label", "commit", "arm_env", "load_switches", "first_block", "noise_sha256", "sampler",
''')
rep('''                txt.append("   " + line)
                page.append(f"<p>{html.escape(line)}</p>")
        for kind in ("detail", "strip",''', '''                txt.append("   " + line)
                page.append(f"<p>{html.escape(line)}</p>")
            if p.get("task"):
                line = overall(v, g.get("psnr") or {})
                txt.append("   " + line)
                page.append(f"<p>{html.escape(line)}</p>")
        for kind in ("detail", "strip",''')
rep('''    for head, lines in (c.get("sections") or {}).items():
''', '''    for n, look in enumerate(c.get("looks", [])):
        lines = look_lines(c, rows, meth, look)
        txt += [f"== Second look (task 1168): {lines[0]}", *("   " + x for x in lines[1:]), ""]
        page += [f"<h2 id='look-{n + 1}'>Second look (task 1168): {html.escape(lines[0])}</h2>", "<pre>" + html.escape("\\n".join(lines[1:])) + "</pre>"]
    for head, lines in (c.get("sections") or {}).items():
''')

# 9. the chat text of a pair of ours fits what ttp notify sends (it cut the 3,665 characters of pair m8-qkv-s44 at 2,000):
# the whole text goes to tell-<name>.full.txt, the chat gets its main lines. Raw strings: the text is post1168.py's as it is.
rep(r'''def tell(names):
''', r'''def short_tell(t, name, full, limit=1950):
    """The chat text of a pair when the whole text is over what ttp notify sends (it cuts at 2,000 characters): the verdict,
    the numbers, the cost, the proof and where the rest is. Lines are the whole text's own, less brackets and paths; the
    least needed are left out, in the order of the numbers below, until it fits."""
    first = lambda pre: next((x for x in t if x.startswith(pre)), None)
    arms, secs, also, cost, video = first("Arms by script"), first("Device seconds"), first("Also pair"), first("Cost of"), first("Pair video")
    against = next((x for x in t if " against the four on: " in x), None)
    lines = [  # (0 = always kept; else the highest number is left out first), line
        (0, t[0].split(". Both clips")[0] + "."),
        (0, first("By the numbers of RULE.txt")),
        (3 if against else 0, first("method.py")),
        (4, first("PSNR of luma")),
        (6, first("The ends")),
        (0, against),
        *((5 if "for information" in x else 0, x) for x in t if x.startswith("Measure ")),
        (0, cost),
        (0, None if cost or not secs else "A forward" + secs.split("; a forward", 1)[-1].split(". No timing run")[0] + ", from the job records (no timing run)."),
        (0, (arms if "PROOF FAILED" in arms else re.sub(r" \([^()]*\)", "", arms)) if arms else first("PROOF NOT MADE")),
        (7, re.sub(r"\): /\S+\.mp4; PSNR at frames \S+ \{[^}]*\} dB; ", "): ", also) if also else None),
        (2, "Pair video: " + video.rsplit(": ", 1)[-1] if video else None),
        (0, "By script, numbers only: the stills are not read yet, the read follows. Nobody watched motion."),
        (0, f"Whole text {full}; page {OUT}/pages/index.html#{name}"),
    ]
    lines = [(k, x) for k, x in lines if x]
    while len("\n".join(x for _, x in lines)) > limit and any(k for k, _ in lines):
        worst = max(k for k, _ in lines)
        lines = [(k, x) for k, x in lines if k != worst]
    return [x for _, x in lines]


def tell(names):
''')
rep(r'''        dst = OUT / "pairs" / f"tell-{name}.txt"
        tmp = dst.with_suffix(".tmp")
        tmp.write_text("\n".join(t) + "\n")
        os.replace(tmp, dst)
        print(f"POST1168 tell {name}: {dst} ({len(' '.join(t))} characters)", flush=True)
''', r'''        dst = OUT / "pairs" / f"tell-{name}.txt"
        if p.get("task") and len("\n".join(t)) > 1950:
            full = OUT / "pairs" / f"tell-{name}.full.txt"
            tmp = full.with_suffix(".tmp")
            tmp.write_text("\n".join(t) + "\n")
            os.replace(tmp, full)
            try:
                t = short_tell(t, name, full)
            except Exception as e:  # then the whole text is sent (and cut) rather than none
                print(f"POST1168 tell {name}: short text failed ({e!r}); the whole text stays", flush=True)
        tmp = dst.with_suffix(".tmp")
        tmp.write_text("\n".join(t) + "\n")
        os.replace(tmp, dst)
        print(f"POST1168 tell {name}: {dst} ({len(' '.join(t))} characters)", flush=True)
''')

DST = Path(os.environ.get("POST1168_DST") or DST)  # a dry run writes elsewhere
tmp = DST.with_name("." + DST.name + ".tmp")
tmp.write_text(s)
compile(s, str(DST), "exec")
os.replace(tmp, DST)
print(f"patched {DST}: {len(s.splitlines())} lines")
