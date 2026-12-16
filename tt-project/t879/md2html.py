#!/usr/bin/env python3
"""GAP.md -> a plain HTML page (headings, paragraphs, lists, tables). Usage: md2html.py GAP.md > index.html"""
import html
import re
import sys


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


lines = open(sys.argv[1]).read().split("\n")
out = [
    "<!doctype html><html><head><meta charset='utf-8'><title>Gap to the 8.0 s target</title><style>"
    "body{font:14px/1.45 sans-serif;margin:24px;max-width:1500px}table{border-collapse:collapse;margin:10px 0}"
    "td,th{border:1px solid #999;padding:4px 7px;vertical-align:top;text-align:left}th{background:#eee}"
    "code{background:#f3f3f3}</style></head><body>"
]
i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("#"):
        n = len(ln) - len(ln.lstrip("#"))
        out.append("<h%d>%s</h%d>" % (n, inline(ln[n:].strip()), n))
        i += 1
    elif ln.startswith("|"):
        out.append("<table><tr>%s</tr>" % "".join("<th>%s</th>" % inline(c) for c in cells(ln)))
        i += 2
        while i < len(lines) and lines[i].startswith("|"):
            out.append("<tr>%s</tr>" % "".join("<td>%s</td>" % inline(c) for c in cells(lines[i])))
            i += 1
        out.append("</table>")
    elif re.match(r"(- |\d+\. )", ln):
        tag = "ul" if ln.startswith("- ") else "ol"
        out.append("<%s>" % tag)
        while i < len(lines) and (re.match(r"(- |\d+\. )", lines[i]) or lines[i].startswith("  ")):
            if re.match(r"(- |\d+\. )", lines[i]):
                item = [re.sub(r"^(- |\d+\. )", "", lines[i])]
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip():
                    item.append(lines[i].strip())
                    i += 1
                out.append("<li>%s</li>" % inline(" ".join(item)))
            else:
                i += 1
        out.append("</%s>" % tag)
    elif ln.strip():
        para = []
        while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||- |\d+\. )", lines[i]):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>%s</p>" % inline(" ".join(para)))
    else:
        i += 1
out.append("</body></html>")
print("\n".join(out))
