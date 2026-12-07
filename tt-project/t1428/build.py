#!/usr/bin/env python3
"""Build the fix-evidence page of FastH3 task #1428 from faults.py.

Writes TABLE.txt, MANIFEST.json and index.html in /home/smarton/fasth3/private/fix-evidence and copies each
clip, diff video and crop the page shows into media/<fault id>/ there. It measures nothing: every number comes
from faults.py, which names the record it was copied from. Files made by mkmedia.py (diff videos and 2x crops of
pairs that had none) are picked up from made/<fault id>/ in the page folder.
Usage: build.py [--no-copy]
"""
import html
import json
import os
import re
import shutil
import sys
import time

os.environ["TZ"] = "America/Los_Angeles"  # times a person reads are in the project's home zone
time.tzset()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import faults as F  # noqa: E402

OUT = "/home/smarton/fasth3/private/fix-evidence"
C = F.C
STATUS = {
    "served": "fixed and served",
    "ltxrt": "on ltx-rt, not served",
    "partial": "partial fix on ltx-rt, not served",
    "candidate": "candidate, no fix yet",
    "cause": "cause located, no fix yet",
    "none": "no fix yet",
    "nofault": "no fault found",
}
COLOR = {"cause": "#bc4c00", "served": "#1a7f37", "ltxrt": "#9a6700", "partial": "#9a6700", "candidate": "#bc4c00", "none": "#cf222e", "nofault": "#57606a"}
LOOKED = getattr(F, "LOOKED", {})
NOTES_TOP = [getattr(F, "USER_READ", ""), getattr(F, "GRAIN_NOTE", ""), getattr(F, "CHILI_NOTE", "")]
MADE = {}  # fault id -> {"diffs": [(path, label)], "crops": [(path, label)]}


def made(fid):
    """Diff videos and crops mkmedia.py made for this fault (listed in made/<id>/made.json)."""
    if fid not in MADE:
        p = os.path.join(OUT, "made", fid, "made.json")
        MADE[fid] = json.load(open(p)) if os.path.exists(p) else {"diffs": [], "crops": []}
    return MADE[fid]


def diffs_of(f):
    d = [] if isinstance(f["diffs"], str) else list(f["diffs"])
    return d + [tuple(x) for x in made(f["id"])["diffs"]]


def crops_of(f):
    return list(f["crops"]) + [tuple(x) for x in made(f["id"])["crops"]]


def counts():
    on = [f for f in F.FAULTS if f["status"] in ("served", "ltxrt", "partial")]
    pair = [f for f in on if f["pair"].get("like") and f["pair"].get("after") and not f.get("pair_is_not_the_fix")]
    return dict(
        faults=len(F.FAULTS),
        fix_on_ltxrt=len(on),
        partial=len([f for f in F.FAULTS if f["status"] == "partial"]),
        fix_with_pair=len(pair),
        fix_served=len([f for f in F.FAULTS if f["status"] == "served"]),
        candidate=len([f for f in F.FAULTS if f["status"] == "candidate"]),
        cause=len([f for f in F.FAULTS if f["status"] == "cause"]),
        none=len([f for f in F.FAULTS if f["status"] == "none"]),
        nofault=len([f for f in F.FAULTS if f["status"] == "nofault"]),
    )


def verdict():
    c = counts()
    return (
        "%(faults)d known faults: %(fix_on_ltxrt)d have a fix on ltx-rt (%(fix_served)d served, %(partial)d partial), %(fix_with_pair)d of them "
        "with a like-for-like before/after pair on disk; %(candidate)d have a candidate only; %(cause)d have the cause located but no fix yet; %(none)d have no fix; "
        "%(nofault)d showed no fault when checked." % c
    )


def table_txt():
    L = ["Fix evidence: each known picture fault of the served H3 models, before and after its fix",
         "FastH3 task #1428. Built %s. Page: %s/index.html  Manifest: %s/MANIFEST.json" % (time.strftime("%H:%M %Z %m-%d"), OUT, OUT),
         "", "VERDICT: " + verdict(), ""] + [x for x in NOTES_TOP if x] + ["",
         "Every number below is copied from the record named beside it. A pair counts only with the same seed, shape,",
         "start noise and one export for both clips; otherwise the row says 'not like for like' and what differs.", ""]
    L.append("%-16s %-34s %-14s %s" % ("fault", "status", "pair", "fix / candidate"))
    for f in F.FAULTS:
        p = f["pair"]
        pair = "none" if not p.get("after") else ("like for like" if p.get("like") else "not like")
        if f.get("pair_is_not_the_fix"):
            pair = "not of the fix"
        cm = ", ".join(c[0] for c in f["commits"]) or "-"
        L.append("%-16s %-34s %-14s %s" % (f["id"], STATUS[f["status"]], pair, cm))
    for n, f in enumerate(F.FAULTS, 1):
        p = f["pair"]
        L += ["", "=" * 100, "%d. %s  [%s]" % (n, f["name"], f["id"]), "=" * 100,
              "models:    " + f["models"],
              "status:    " + STATUS[f["status"]] + ". " + f["status_text"],
              "fix:       " + f["fix"]]
        for sha, when, what in f["commits"]:
            L.append("  commit   %s%s  (%s)  %s" % (C, sha, when, what))
        if f.get("switch"):
            L.append("switch:    " + f["switch"])
        L += ["served:    " + f["served"], "rule:      " + f["rule"], "verdict:   " + f["rule_verdict"],
              "before:    %s  (%s)" % (p["before"], p["before_label"])]
        L.append("after:     %s  (%s)" % (p["after"], p["after_label"]) if p.get("after") else "after:     none (%s)" % p["after_label"])
        L.append("pair:      seeds %s; %s; tree %s; rendered %s; %s" % (p["seeds"], p["shape"], p["tree"], p["date"], p["box"]))
        L.append("export:    " + p["export"])
        L.append("noise:     " + p["noise"])
        L.append("like for like: " + ("yes" if p.get("like") else "NO") + (". " + p["differs"] if p.get("differs") else ""))
        for path, lab in diffs_of(f):
            L.append("  diff     %s  (%s)" % (path, lab))
        if f["diffs"] == "make" and not made(f["id"])["diffs"]:
            L.append("  diff     none on disk yet: this task makes them on CPU from the two clips")
        for path, lab in crops_of(f):
            L.append("  crop     %s  (%s)" % (path, lab))
        for path, lab in f["extra"]:
            L.append("  also     %s  (%s)" % (path, lab))
        L.append("numbers (%s):" % f["numbers_src"])
        for row in f["numbers"]:
            L.append("  " + " | ".join(str(x) for x in row))
        L += ["frames:    " + f["seen"],
              "looked:    " + LOOKED.get(f["id"], "this task has not looked yet; the sentence above is the fix's own task's."),
              "seconds:   " + f["seconds"], "card:      " + f["card"], "not known: " + f["unknown"],
              "waits for: " + F.WAITS[f["id"]]]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- media

def media(fid, path, copy=True):
    """Copy one file into media/<fault id>/ and return its path relative to the page."""
    if not os.path.exists(path):
        return None
    if path.startswith(OUT + "/"):
        return os.path.relpath(path, OUT)
    d = os.path.join(OUT, "media", fid)
    os.makedirs(d, exist_ok=True)
    tag = os.path.basename(os.path.dirname(path))
    dst = os.path.join(d, os.path.basename(path))
    marker = dst + ".src"
    if os.path.exists(marker) and open(marker).read() != path:
        dst = os.path.join(d, tag + "-" + os.path.basename(path))
        marker = dst + ".src"
    if copy and not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(path)):
        tmp = dst + ".tmp"
        shutil.copyfile(path, tmp)
        os.replace(tmp, dst)
    with open(marker, "w") as fh:
        fh.write(path)
    return os.path.relpath(dst, OUT)


def esc(s):
    s = html.escape(str(s))
    s = re.sub(r"\b([0-9a-f]{12})\b", lambda m: '<a href="%s%s">%s</a>' % (C, m.group(1), m.group(1)) if m.group(1) in KNOWN else m.group(1), s)
    return s


KNOWN = set()
for _f in F.FAULTS:
    for _c in _f["commits"]:
        KNOWN.add(_c[0])
KNOWN |= set(getattr(F, "TREES", []))


def tile(fid, path, label, copy, cls=""):
    rel = media(fid, path, copy)
    cap = "<figcaption>%s<br><code>%s</code></figcaption>" % (esc(label), html.escape(path))
    if rel is None:
        return '<figure class="%s"><div class="missing">file not on disk</div>%s</figure>' % (cls, cap)
    if path.lower().endswith((".png", ".jpg", ".jpeg")):
        body = '<a href="%s"><img loading="lazy" src="%s"></a>' % (rel, rel)
    else:
        body = '<video controls muted loop playsinline preload="metadata" src="%s"></video>' % rel
    return '<figure class="%s">%s%s</figure>' % (cls, body, cap)


CSS = """
body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#f6f8fa;color:#1f2328}
main{max-width:1500px;margin:0 auto;padding:16px}
h1{font-size:24px;margin:8px 0}h2{font-size:19px;margin:0 0 6px}
section{background:#fff;border:1px solid #d0d7de;border-radius:8px;padding:14px 16px;margin:18px 0}
.badge{display:inline-block;color:#fff;border-radius:12px;padding:1px 10px;font-size:13px;font-weight:600;margin-left:8px;vertical-align:middle}
.row{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:8px 0}
.row3{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:10px;margin:8px 0}
figure{margin:0;background:#0d1117;border-radius:6px;overflow:hidden}
figure video,figure img{width:100%;display:block}
figcaption{color:#e6edf3;font-size:12.5px;padding:5px 8px;word-break:break-all}
figcaption code{color:#8b949e;font-size:11px}
.missing{color:#f85149;padding:40px;text-align:center}
table{border-collapse:collapse;margin:6px 0;font-size:13.5px}td,th{border:1px solid #d0d7de;padding:3px 8px;text-align:left;vertical-align:top}
th{background:#f6f8fa}dl{display:grid;grid-template-columns:120px 1fr;gap:3px 10px;margin:8px 0}dt{font-weight:600;color:#57606a}dd{margin:0}
.top td:first-child{white-space:nowrap}.note{color:#57606a;font-size:13px}.k{font-weight:600}
button{font:inherit;padding:3px 12px;margin:4px 0}
h3{font-size:14px;margin:12px 0 2px;color:#57606a;text-transform:uppercase;letter-spacing:.04em}
"""
JS = """
function playAll(id){document.querySelectorAll('#'+id+' .sync video').forEach(v=>{v.currentTime=0;v.play()})}
function pauseAll(id){document.querySelectorAll('#'+id+' .sync video').forEach(v=>v.pause())}
"""


def page(copy=True):
    H = ['<!doctype html><html><head><meta charset="utf-8"><title>H3 picture faults: before and after each fix</title>',
         "<style>%s</style><script>%s</script></head><body><main>" % (CSS, JS),
         "<h1>H3 picture faults: before and after each fix</h1>",
         '<p class="note">FastH3 task #1428, built %s on blx04. Each block is one known fault of the served H3 models. '
         "Left is before, right is after, both from the same seed, shape, start noise and export unless the block says "
         "<b>not like for like</b>. A diff video shows each frame minus the one before it, times 8: a still region that "
         "is black does not flicker. Every number is copied from the record named beside it; the table as text is in "
         '<a href="TABLE.txt">TABLE.txt</a>, the same fields with absolute paths in <a href="MANIFEST.json">MANIFEST.json</a>.</p>'
         % time.strftime("%H:%M %Z %m-%d"),
         "<p><b>%s</b></p>" % html.escape(verdict()),
         "".join('<p class="note">%s</p>' % esc(x) for x in NOTES_TOP if x),
         '<table class="top"><tr><th>fault</th><th>models</th><th>status</th><th>fix or candidate</th><th>pair</th><th>what is still open</th></tr>']
    for f in F.FAULTS:
        p = f["pair"]
        pair = "none" if not p.get("after") else ("like for like" if p.get("like") else "not like for like")
        if f.get("pair_is_not_the_fix"):
            pair = "not of the fix itself yet"
        cm = ", ".join('<a href="%s%s">%s</a>' % (C, c[0], c[0]) for c in f["commits"]) or "none"
        H.append('<tr><td><a href="#%s">%s</a></td><td>%s</td><td><span class="badge" style="background:%s;margin:0">%s</span></td><td>%s</td><td>%s</td><td>%s</td></tr>'
                 % (f["id"], html.escape(f["name"]), html.escape(f["models"].split(",")[0]), COLOR[f["status"]], STATUS[f["status"]], cm, pair, esc(F.WAITS[f["id"]])))
    H.append("</table>")
    for n, f in enumerate(F.FAULTS, 1):
        fid, p = f["id"], f["pair"]
        H.append('<section id="%s"><h2>%d. %s<span class="badge" style="background:%s">%s</span></h2>' % (fid, n, html.escape(f["name"]), COLOR[f["status"]], STATUS[f["status"]]))
        H.append("<dl><dt>Models</dt><dd>%s</dd><dt>Status</dt><dd>%s</dd><dt>Fix</dt><dd>%s</dd>" % (esc(f["models"]), esc(f["status_text"]), esc(f["fix"])))
        if f["commits"]:
            H.append("<dt>Commits</dt><dd>%s</dd>" % "<br>".join('<a href="%s%s">%s</a> (%s) %s' % (C, s, s, w, html.escape(t)) for s, w, t in f["commits"]))
        if f.get("switch"):
            H.append("<dt>Switch</dt><dd>%s</dd>" % esc(f["switch"]))
        H.append("<dt>Served</dt><dd>%s</dd><dt>Rule</dt><dd><code>%s</code><br>%s</dd></dl>" % (esc(f["served"]), esc(f["rule"]), esc(f["rule_verdict"])))
        like = "like for like" if p.get("like") else "<b>not like for like</b>"
        H.append("<h3>The pair</h3>")
        H.append('<p class="note">%s. Seeds %s; %s; tree %s; rendered %s; %s. Export: %s. Start noise: %s.%s</p>'
                 % (like, esc(p["seeds"]), esc(p["shape"]), esc(p["tree"]), esc(p["date"]), esc(p["box"]), esc(p["export"]), esc(p["noise"]),
                    (" " + esc(p["differs"])) if p.get("differs") else ""))
        H.append('<button onclick="playAll(\'%s\')">play all from the start</button> <button onclick="pauseAll(\'%s\')">pause</button>' % (fid, fid))
        H.append('<div class="row sync">')
        H.append(tile(fid, p["before"], ("BEFORE: " if p.get("after") else "NOW (no after clip): ") + p["before_label"], copy))
        if p.get("after"):
            H.append(tile(fid, p["after"], ("AFTER: " if p.get("like") or f["status"] in ("served", "ltxrt", "partial") else "") + p["after_label"], copy))
        else:
            H.append('<figure><div class="missing">no after clip: %s</div></figure>' % esc(p["after_label"]))
        H.append("</div>")
        d = diffs_of(f)
        if d:
            H.append('<h3>Diff videos (frame minus the one before, times 8)</h3><div class="row sync">')
            H += [tile(fid, a, b, copy) for a, b in d]
            H.append("</div>")
        elif f["diffs"] == "make":
            H.append('<p class="note">Diff videos of this pair are being made.</p>')
        c = crops_of(f)
        if c:
            H.append('<h3>Crops of the fault region</h3><div class="row3">')
            H += [tile(fid, a, b, copy) for a, b in c]
            H.append("</div>")
        if f["extra"]:
            H.append('<h3>Also on this fault</h3><div class="row3">')
            H += [tile(fid, a, b, copy) for a, b in f["extra"]]
            H.append("</div>")
        H.append("<h3>Numbers</h3><table>")
        for i, row in enumerate(f["numbers"]):
            H.append("<tr>" + "".join(("<th>%s</th>" if i == 0 else "<td>%s</td>") % esc(x) for x in row) + "</tr>")
        H.append('</table><p class="note">From: %s</p>' % esc(f["numbers_src"]))
        H.append("<dl><dt>What the frames show</dt><dd>%s</dd><dt>Looked at</dt><dd>%s</dd><dt>Seconds per clip</dt><dd>%s</dd><dt>Model card</dt><dd>%s</dd><dt>Not known</dt><dd>%s</dd><dt>Waits for</dt><dd>%s</dd></dl>"
                 % (esc(f["seen"]), esc(LOOKED.get(fid, "this task has not looked yet; the sentence above is the fix's own task's.")), esc(f["seconds"]), esc(f["card"]), esc(f["unknown"]), esc(F.WAITS[fid])))
        H.append("</section>")
    H.append("</main></body></html>")
    return "\n".join(H)


def manifest():
    out = dict(task="FastH3 task #1428", built=time.strftime("%Y-%m-%d %H:%M %Z"), page=OUT + "/index.html", table=OUT + "/TABLE.txt",
               verdict=verdict(), counts=counts(), status_words=STATUS, console_row=F.CONSOLE_FUR, notes=[x for x in NOTES_TOP if x], faults=[])

    def ent(fid, path, label):
        rel = media(fid, path, copy=False)
        return dict(path=path, label=label, on_disk=os.path.exists(path), page_copy=(os.path.join(OUT, rel) if rel else None))

    for f in F.FAULTS:
        p = dict(f["pair"])
        g = {k: f.get(k) for k in ("id", "name", "models", "status", "status_text", "fix", "switch", "served", "rule", "rule_verdict",
                                   "numbers_src", "seen", "seconds", "card", "unknown")}
        g["status_word"] = STATUS[f["status"]]
        g["commits"] = [dict(sha=s, url=C + s, landed=w, what=t) for s, w, t in f["commits"]]
        g["waits_for"] = F.WAITS[f["id"]]
        g["looked"] = LOOKED.get(f["id"], "this task has not looked yet")
        p["before"] = ent(f["id"], p["before"], p["before_label"])
        p["after"] = ent(f["id"], p["after"], p["after_label"]) if p.get("after") else None
        p["pair_is_the_fix_itself"] = not f.get("pair_is_not_the_fix", False)
        g["pair"] = p
        g["diff_videos"] = [ent(f["id"], a, b) for a, b in diffs_of(f)]
        g["crops"] = [ent(f["id"], a, b) for a, b in crops_of(f)]
        g["also"] = [ent(f["id"], a, b) for a, b in f["extra"]]
        g["numbers"] = dict(header=list(f["numbers"][0]), rows=[list(r) for r in f["numbers"][1:]])
        out["faults"].append(g)
    return out


def write(name, text):
    tmp = os.path.join(OUT, name + ".tmp")
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, os.path.join(OUT, name))


def main():
    copy = "--no-copy" not in sys.argv
    os.makedirs(OUT, exist_ok=True)
    write("TABLE.txt", table_txt())
    if "--table-only" in sys.argv:
        print(verdict())
        return
    write("index.html", page(copy))
    write("MANIFEST.json", json.dumps(manifest(), indent=1))
    miss = [e["path"] for g in manifest()["faults"] for e in [g["pair"]["before"], g["pair"]["after"]] + g["diff_videos"] + g["crops"] + g["also"] if e and not e["on_disk"]]
    print(verdict())
    print("missing files: %d %s" % (len(miss), miss[:5]))


if __name__ == "__main__":
    main()
