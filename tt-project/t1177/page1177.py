#!/usr/bin/env python3
"""page1177.py: rebuilds the page and TABLE of /home/smarton/fasth3/private/sulphur3 with task #1177's part.

It runs task 1140's page script as it is (tt-project/t1140/page1140.py: every clip of clips/index.jsonl through the
model accuracy method; a clip already measured is read from the cache) with two things of this task's own:
- the cache is this task's copy (/home/smarton/fasth3/data/t1177/page, copied once from task 1140's), so nothing is
  written under another task's data folder;
- the lines on what was seen are task 1140's seen1140.json with seen1177.json joined to them: a key both have
  keeps task 1140's line and gets this task's after it, marked as task 1177's.
Then it copies READING.md, RULE.md, INVENTORY.md and SIZING.md to the result folder's t1177/, puts a section of this
task (the reading, the temporal crops, the whole-frame sheets, the first-pass measures) on the page before the rows,
and appends the reading and the crops' numbers to TABLE.txt. The page, TABLE.txt, numbers.json and SWITCHES.txt as
they were before the run are kept under /home/smarton/fasth3/data/t1177/page-before/. Deletes nothing.

Run through fasth3-cpu with python -I, from another folder than the clips'."""
import html, json, shutil, sys, time
from pathlib import Path

D = Path(__file__).resolve().parent
T1140 = D.parent / "t1140"
sys.path.insert(0, str(T1140))  # -I leaves the script's folder out
import page1140 as P  # noqa: E402

R = Path("/home/smarton/fasth3/data/t1177")
OUT = P.OUT
MINE = OUT / "t1177"
MARK = "<!-- task 1177 -->"


def text_file(name):
    p = Path(name)
    return p.read_text() if p.exists() else ""


def section():
    reading = (D / "READING.md").read_text()
    sheets = sorted((OUT / "tcrop").glob("*.jpg"))
    whole = sorted((OUT / "tcrop" / "read").glob("sheet-*.jpg"))
    bg = sorted((MINE / "bg").glob("*.jpg"))
    link = lambda p: f"<a href='../{p.relative_to(OUT)}'>{html.escape(p.name)}</a>"  # noqa: E731
    return (
        MARK + "<h2 id='t1177'>Task 1177: the looks of the Sulphur 3 rows, judged by a rule written first</h2>"
        "<p class=s>Read by task 1177 from whole-frame sheets and temporal crops; nobody watched the clips play. "
        "The rule was written at 15:59 PST 12-02 before any clip was opened: "
        "<a href='../t1177/RULE.md'>RULE.md</a>. The clips this task found and their jobs: "
        "<a href='../t1177/INVENTORY.md'>INVENTORY.md</a>. The size of a CPU reference at full steps, on paper: "
        "<a href='../t1177/SIZING.md'>SIZING.md</a>. The reading below as a file: <a href='../t1177/READING.md'>READING.md</a>.</p>"
        f"<pre style='font-size:12px;color:#ddd'>{html.escape(reading)}</pre>"
        "<p>Temporal crops (one 256 px region, 8 consecutive frames at 4x, the same region in every arm, the change to "
        "the next frame x8 under each): " + " &middot; ".join(link(p) for p in sheets) + "</p>"
        "<p>Whole-frame sheets (one column an arm): " + " &middot; ".join(link(p) for p in whole) + "</p>"
        + "".join(f"<p><a href='../{p.relative_to(OUT)}'><img src='../{p.relative_to(OUT)}' style='width:1344px'></a></p>"
                  for p in whole if p.name in ("sheet-ex4-full-cut.jpg", "sheet-ex4-hf8-banner.jpg", "sheet-ex4-lx-start.jpg"))
        + "<p>Background-stability pictures (first pass): " + " &middot; ".join(link(p) for p in bg) + "</p>")


def main():
    stamp = time.strftime("%Y%m%d-%H%M%S")
    before = R / "page-before" / stamp
    before.mkdir(parents=True)
    for p in (OUT / "pages" / "index.html", OUT / "TABLE.txt", OUT / "numbers.json", OUT / "SWITCHES.txt"):
        if p.exists():
            shutil.copy2(p, before / p.name)
    cache = R / "page"
    if not cache.exists():
        shutil.copytree(P.CACHE, cache)
    P.CACHE = cache
    seen = json.loads((T1140 / "seen1140.json").read_text())
    for k, v in json.loads((D / "seen1177.json").read_text()).items():
        seen[k] = f"{seen[k]} Task 1177: {v}" if k in seen else f"Task 1177: {v}"
    here = R / "page-here"
    here.mkdir(exist_ok=True)
    (here / "seen1140.json").write_text(json.dumps(seen, indent=1))
    P.HERE = here
    P.main()
    MINE.mkdir(exist_ok=True)
    for n in ("READING.md", "RULE.md", "INVENTORY.md", "SIZING.md"):
        shutil.copy2(D / n, MINE / n)
    page = OUT / "pages" / "index.html"
    t = page.read_text()
    assert MARK not in t and "<h2" in t, "page not as page1140.py writes it"
    i = t.index("<h2")
    page.write_text(t[:i] + section() + t[i:])
    table = OUT / "TABLE.txt"
    crops = "".join(text_file(R / n) for n in ("tcrop1177.txt", "tcrop1177-lx.txt"))
    table.write_text(table.read_text() + "\n\n==== Task 1177: the looks, judged by t1177/RULE.md ====\n\n" + (D / "READING.md").read_text()
                     + "\n==== Task 1177: the temporal crops' numbers (tcrop1177.py; no verdict by themselves) ====\n\n" + crops)
    print("page:", page, "kept before:", before)


if __name__ == "__main__":
    main()
