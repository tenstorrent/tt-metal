#!/usr/bin/env python3
"""Task 1280: put the arm S background-stability rows (E10) on the sheet of task 990.

Reads the E10 blocks of TABLE-EULER.txt and inserts them as one marked section before
"5. The measure" of /home/smarton/fasth3/private/background-stability/index.html.
A rerun replaces the section. The sheet is written beside itself and renamed over.
"""
import html, os, pathlib, re, shutil, sys

X = pathlib.Path("/home/smarton/fasth3/private/stream-split/euler")
SHEET = pathlib.Path("/home/smarton/fasth3/private/background-stability/index.html")
B, E = "<!-- t1280 begin -->", "<!-- t1280 end -->"
ANCHOR = "<h2>5. The measure</h2>"


def e10_blocks():
    scene, out, cur = None, {}, None
    for line in (X / "TABLE-EULER.txt").read_text().splitlines():
        m = re.match(r"VERDICT scene (\w+):", line)
        if m:
            scene = m.group(1)
        if line.startswith("E10 background stability"):
            cur = out.setdefault(scene, [])
        elif cur is not None and not line.startswith("  "):
            cur = None
        if cur is not None:
            cur.append(line)
    return out


def main():
    blocks = e10_blocks()
    if sorted(blocks) != ["ex2", "ex4"]:
        sys.exit(f"E10 blocks found for {sorted(blocks)}, wanted ex2 and ex4")
    h = [B, "<h2 id='t1280-stream-4plus2-euler'>Added row: ErosMax stream chains, 4 small + 2 full with the Euler step against one pass 4 as served</h2>",
         "<p>Task 1280, blx04 jobs 553 and 557, tree ltx-rt 51a4e808fa4c, 10 s 1344x768 first+last-frame chains of 2 clips, same noise per pair. "
         "One pass 4 as served stands on the reference side (the sheet's dense column), the arm on the default side. "
         "Rule of this sheet (section 5). Whole table: <code>" + html.escape(str(X / "TABLE-EULER.txt")) + "</code>, "
         "rows: <code>" + html.escape(str(X / "rows/bg")) + "</code>.</p>"]
    for scene, what in (("ex4", "hedgehog, 5 seeds, 10 pairs"), ("ex2", "second scene, 2 seeds, 4 pairs")):
        h.append(f"<h3>{scene}: {what}</h3><pre>{html.escape(chr(10).join(blocks[scene]))}</pre>")
    h.append(E)
    sec = "\n".join(h) + "\n"
    s = SHEET.read_text()
    if B in s:
        s = s[:s.index(B)] + sec.rstrip("\n") + s[s.index(E) + len(E):]
    else:
        if s.count(ANCHOR) != 1:
            sys.exit("anchor not found once in the sheet")
        keep = X / "bg-sheet-before-t1280.html"
        if not keep.exists():
            shutil.copy2(SHEET, keep)
        s = s.replace(ANCHOR, sec + ANCHOR)
    tmp = SHEET.with_suffix(".html.t1280.tmp")
    tmp.write_text(s)
    os.replace(tmp, SHEET)
    print(f"sheet: section of {len(sec)} bytes, scenes {sorted(blocks)}; sheet now {len(s)} bytes")


if __name__ == "__main__":
    main()
