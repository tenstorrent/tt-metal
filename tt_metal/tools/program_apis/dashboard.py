#!/usr/bin/env python3
"""A web dashboard over program_apis.sqlite. Read-only: it changes nothing in the demo.

    python3 tt_metal/tools/program_apis/program_apis.py db     # write the database, once per re-run
    python3 tt_metal/tools/program_apis/dashboard.py           # then open http://127.0.0.1:8765/

    Programs
      program               menu: Models, TTNN ops, LLK functions
        Models              the program's models and how each run went
          model             menu: TTNN ops, LLK functions (for that model)
        TTNN ops            for the whole program
        LLK functions       for the whole program

The database is opened afresh for every page, so a new `program_apis.py db`
shows up on the next refresh. Needs only the Python standard library.
"""

import argparse
import html
import sqlite3
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

HERE = Path(__file__).resolve().parent
LAYERS = [("compute_api", "Compute API"), ("llk_api", "LLK API (llk_*)"), ("llk_core", "LLK core (_llk_*)")]

STYLE = """
:root { color-scheme: light dark; --bg: #f5f6f8; --card: #ffffff; --text: #1b2230; --muted: #667085;
        --line: #e2e5ea; --accent: #3451d1; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #14171c; --card: #1d2128; --text: #e6e8eb; --muted: #98a2b3; --line: #2d333c; --accent: #93a5ff; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
header { background: var(--card); border-bottom: 1px solid var(--line); padding: 12px 24px; }
header .brand { font-weight: 600; }
header .crumbs { color: var(--muted); margin-top: 2px; }
header .crumbs .sep { margin: 0 6px; }
main { max-width: 1040px; margin: 0 auto; padding: 24px; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 28px 0 8px; }
p.sub { color: var(--muted); margin: 0 0 20px; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 16px; }
a.tile { display: block; background: var(--card); border: 1px solid var(--line); border-radius: 10px;
         padding: 18px 20px; color: var(--text); }
a.tile:hover { border-color: var(--accent); text-decoration: none; }
.tile .num { font-size: 30px; font-weight: 600; line-height: 1.1; }
.tile .title { font-size: 17px; font-weight: 600; }
.tile .num + .title { margin-top: 6px; }
.tile .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
table { width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--line);
        border-radius: 10px; overflow: hidden; }
th, td { text-align: left; padding: 7px 14px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
tr:last-child td { border-bottom: 0; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
td.name { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13.5px; }
.badge { display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }
.badge.complete { background: #1f9d5530; color: #1f9d55; }
.badge.partial { background: #d9770630; color: #d97706; }
.badge.failed, .badge.none { background: #dc262630; color: #dc2626; }
.note { background: #d9770618; border: 1px solid #d9770660; border-radius: 10px; padding: 10px 14px; margin: 0 0 20px; }
footer { color: var(--muted); font-size: 13px; text-align: center; padding: 8px 24px 32px; }
"""


class NotFound(Exception):
    pass


class Raw(str):
    """HTML that is already escaped."""


def e(value):
    return html.escape(str(value))


def url(*parts):
    return "/" + "/".join(quote(p, safe="") for p in parts)


def link(href, text):
    return Raw(f'<a href="{e(href)}">{e(text)}</a>')


def table(headers, rows, numeric=(), names=(0,)):
    """headers: column titles. rows: lists of cells, plain values or Raw. numeric / names: column indexes."""

    def cls(i):
        return ' class="n"' if i in numeric else ' class="name"' if i in names else ""

    head = "".join(f"<th{' class=n' if i in numeric else ''}>{e(h)}</th>" for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f"<td{cls(i)}>{c if isinstance(c, Raw) else e(c)}</td>" for i, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    if not rows:
        body = f'<tr><td colspan="{len(headers)}">Nothing recorded.</td></tr>'
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def tiles(items):
    """items: (href, title, number or None, sub)."""
    out = []
    for href, title, number, sub in items:
        num = "" if number is None else f'<div class="num">{e(number)}</div>'
        out.append(
            f'<a class="tile" href="{e(href)}">{num}<div class="title">{e(title)}</div>'
            f'<div class="sub">{e(sub)}</div></a>'
        )
    return '<div class="tiles">' + "".join(out) + "</div>"


def badge(status):
    return Raw(f'<span class="badge {e(status or "none")}">{e(status or "not run")}</span>')


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def page(title, crumbs, body, sub=""):
    trail = '<span class="sep">/</span>'.join(link(href, text) if href else e(text) for text, href in crumbs)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)} - Program APIs</title><style>{STYLE}</style></head>
<body><header><div class="brand">Program APIs</div><div class="crumbs">{trail}</div></header>
<main><h1>{e(title)}</h1><p class="sub">{e(sub)}</p>{body}</main>
<footer>Proof of idea on mock data: the programs are invented and the models are stand-ins.</footer>
</body></html>"""


# ------------------------------------------------------------------------- data


def get_program(con, name):
    row = con.execute("SELECT name, platform FROM program WHERE name = ?", (name,)).fetchone()
    if not row:
        raise NotFound(f"no program named {name!r}")
    return row


def models_of(con, program):
    """The program's models, each with its run on the program's platform (if any) and its list sizes."""
    return con.execute(
        """SELECT pm.model, m.stands_in_for, r.status, r.tests_total, r.tests_passed, r.tests_skipped,
                  r.commit_id, r.seconds, r.dir,
                  (SELECT count(*) FROM run_ttnn_op o WHERE o.model = pm.model AND o.platform = p.platform) AS ops,
                  (SELECT count(*) FROM run_llk_function f
                    WHERE f.model = pm.model AND f.platform = p.platform) AS llk
             FROM program p JOIN program_model pm ON pm.program = p.name JOIN model m ON m.name = pm.model
             LEFT JOIN run r ON r.model = pm.model AND r.platform = p.platform
            WHERE p.name = ? ORDER BY pm.model""",
        (program["name"],),
    ).fetchall()


def program_counts(con, program):
    ops = con.execute("SELECT count(DISTINCT op) FROM program_op WHERE program = ?", (program["name"],)).fetchone()[0]
    llk = con.execute(
        "SELECT count(DISTINCT function) FROM program_llk WHERE program = ?", (program["name"],)
    ).fetchone()[0]
    return ops, llk


def tests(m):
    return "not run" if m["status"] is None else f"{m['tests_passed']} of {m['tests_total']} tests passed"


def run_note(models, kind):
    """Say so when a list is built on a missing or partial run."""
    bad = [m for m in models if m["status"] != "complete"]
    if not bad:
        return ""
    text = "This list is incomplete. " + "; ".join(f"{m['model']}: {tests(m)}" for m in bad) + ". "
    if kind == "ops":
        text += (
            "The op tracer records an op only after it returns, "
            "so an op called only by tests that did not finish is missing."
        )
    else:
        text += "LLK functions are read from the compiled kernels, so a test that stopped after compiling still counts."
    return f'<div class="note">{e(text)}</div>'


def needed_by(program, value):
    """'mock-cnn:6,mock-llm:8' -> links to each model, with its count in brackets."""
    out = []
    for item in sorted(value.split(",")):
        model, _, count = item.rpartition(":")
        out.append(f"{link(url('p', program['name'], 'm', model), model)} ({e(count)})")
    return Raw(", ".join(out))


# ------------------------------------------------------------------------ pages


def programs_page(con):
    items = []
    for program in con.execute("SELECT name, platform FROM program ORDER BY name").fetchall():
        models = models_of(con, program)
        ops, llk = program_counts(con, program)
        sub = f"{program['platform']} · {plural(len(models), 'model')} · {ops} TTNN ops · {llk} LLK functions"
        items.append((url("p", program["name"]), program["name"], None, sub))
    body = tiles(items) if items else "<p>The database has no programs.</p>"
    return page("Programs", [("Programs", None)], body, "Pick a program to see what it needs.")


def program_page(con, program):
    name = program["name"]
    models = models_of(con, program)
    ops, llk = program_counts(con, program)
    body = tiles(
        [
            (url("p", name, "models"), "Models", len(models), ", ".join(m["model"] for m in models)),
            (url("p", name, "ops"), "TTNN ops", ops, "needed by the whole program"),
            (url("p", name, "llk"), "LLK functions", llk, "needed by the whole program"),
        ]
    )
    return page(name, [("Programs", "/"), (name, None)], body, f"Program on {program['platform']}")


def models_page(con, program):
    name = program["name"]
    rows = [
        [
            link(url("p", name, "m", m["model"]), m["model"]),
            m["stands_in_for"] or "",
            badge(m["status"]),
            "-" if m["status"] is None else f"{m['tests_passed']} of {m['tests_total']}",
            link(url("p", name, "m", m["model"], "ops"), m["ops"]),
            link(url("p", name, "m", m["model"], "llk"), m["llk"]),
        ]
        for m in models_of(con, program)
    ]
    body = table(["Model", "Stands in for", "Run", "Tests passed", "TTNN ops", "LLK functions"], rows, numeric=(4, 5))
    crumbs = [("Programs", "/"), (name, url("p", name)), ("Models", None)]
    return page("Models", crumbs, body, f"The models of program {name}, each run once on {program['platform']}")


def get_model(con, program, model):
    for m in models_of(con, program):
        if m["model"] == model:
            return m
    raise NotFound(f"program {program['name']!r} has no model named {model!r}")


def model_crumbs(program, model, last=None):
    name = program["name"]
    crumbs = [("Programs", "/"), (name, url("p", name)), ("Models", url("p", name, "models"))]
    if last:
        return crumbs + [(model, url("p", name, "m", model)), (last, None)]
    return crumbs + [(model, None)]


def model_page(con, program, m):
    name, model = program["name"], m["model"]
    body = tiles(
        [
            (url("p", name, "m", model, "ops"), "TTNN ops", m["ops"], "called by this model's run"),
            (url("p", name, "m", model, "llk"), "LLK functions", m["llk"], "in the kernels this model's run compiled"),
        ]
    )
    if m["status"] is None:
        run = [["Run", "not run"]]
    else:
        run = [
            ["Status", badge(m["status"])],
            ["Tests passed", f"{m['tests_passed']} of {m['tests_total']} ({m['tests_skipped']} skipped)"],
            ["Platform", program["platform"]],
            ["Commit", (m["commit_id"] or "")[:12]],
            ["Duration", f"{round(m['seconds'] / 60)} min"],
            ["Run files", m["dir"]],
        ]
    body += "<h2>Run</h2>" + table(["", ""], run, names=())
    return page(model, model_crumbs(program, model), body, m["stands_in_for"] or "")


def ops_page(con, program, m=None):
    name = program["name"]
    if m is None:  # the whole program
        rows = con.execute(
            """SELECT op, group_concat(model || ':' || configs), sum(calls) FROM program_op
                WHERE program = ? GROUP BY op ORDER BY op""",
            (name,),
        ).fetchall()
        cells = [[op, needed_by(program, models), calls] for op, models, calls in rows]
        body = run_note(models_of(con, program), "ops")
        body += table(["TTNN op", "Needed by (configurations)", "Calls"], cells, numeric=(2,))
        crumbs = [("Programs", "/"), (name, url("p", name)), ("TTNN ops", None)]
        sub = f"{len(rows)} ops needed by program {name}. In brackets: distinct argument sets in that model's run."
    else:
        rows = con.execute(
            "SELECT op, calls, configs FROM run_ttnn_op WHERE model = ? AND platform = ? ORDER BY op",
            (m["model"], program["platform"]),
        ).fetchall()
        body = run_note([m], "ops") + table(["TTNN op", "Calls", "Configurations"], rows, numeric=(1, 2))
        crumbs = model_crumbs(program, m["model"], "TTNN ops")
        sub = f"{len(rows)} ops called by model {m['model']}. Configurations: distinct argument sets."
    return page("TTNN ops", crumbs, body, sub)


def llk_page(con, program, m=None):
    name = program["name"]
    if m is None:  # the whole program
        rows = con.execute(
            """SELECT function, layer, group_concat(model || ':' || configs) FROM program_llk
                WHERE program = ? GROUP BY function ORDER BY function""",
            (name,),
        ).fetchall()
        cells = [(layer, [function, needed_by(program, models)]) for function, layer, models in rows]
        headers, numeric = ["LLK function", "Needed by (configurations)"], ()
        body = run_note(models_of(con, program), "llk")
        crumbs = [("Programs", "/"), (name, url("p", name)), ("LLK functions", None)]
        sub = f"{len(rows)} functions needed by program {name}. In brackets: distinct template-argument sets."
    else:
        rows = con.execute(
            """SELECT f.function, l.layer, f.kernels, f.configs FROM run_llk_function f
                 JOIN llk_function l ON l.name = f.function
                WHERE f.model = ? AND f.platform = ? ORDER BY f.function""",
            (m["model"], program["platform"]),
        ).fetchall()
        cells = [(layer, [function, kernels, configs]) for function, layer, kernels, configs in rows]
        headers, numeric = ["LLK function", "Kernels", "Configurations"], (1, 2)
        body = run_note([m], "llk")
        crumbs = model_crumbs(program, m["model"], "LLK functions")
        sub = (
            f"{len(rows)} functions in the kernels of model {m['model']}. "
            "Kernels: how many kernels use it. Configurations: distinct template-argument sets."
        )
    known = [layer for layer, _ in LAYERS]
    other = sorted({layer for layer, _ in cells if layer not in known})
    for layer, title in LAYERS + [(layer, layer) for layer in other]:
        group = [row for row_layer, row in cells if row_layer == layer]
        body += f"<h2>{e(title)}: {len(group)}</h2>" + table(headers, group, numeric=numeric)
    return page("LLK functions", crumbs, body, sub)


def route(con, path):
    parts = [unquote(p) for p in path.split("/") if p]
    if not parts:
        return programs_page(con)
    if parts[0] != "p" or len(parts) < 2:
        raise NotFound("no such page")
    program, rest = get_program(con, parts[1]), parts[2:]
    simple = {(): program_page, ("models",): models_page, ("ops",): ops_page, ("llk",): llk_page}
    if tuple(rest) in simple:
        return simple[tuple(rest)](con, program)
    if rest[0] == "m" and len(rest) in (2, 3):
        m = get_model(con, program, rest[1])
        if len(rest) == 2:
            return model_page(con, program, m)
        if rest[2] in ("ops", "llk"):
            return (ops_page if rest[2] == "ops" else llk_page)(con, program, m)
    raise NotFound("no such page")


# ----------------------------------------------------------------------- server


def make_handler(db_path):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                con = sqlite3.connect(f"file:{quote(str(db_path))}?mode=ro", uri=True)  # read-only
                con.row_factory = sqlite3.Row
                try:
                    status, body = 200, route(con, urlsplit(self.path).path)
                finally:
                    con.close()
            except NotFound as error:
                status, body = 404, page("Not found", [("Programs", "/")], f"<p>{e(error)}</p>")
            except sqlite3.Error as error:
                hint = "Write the database with: program_apis.py db"
                status, body = 500, page("Cannot read the database", [], f"<p>{e(error)}</p><p>{e(hint)}</p>")
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--db", default=str(HERE / "program_apis.sqlite"), help="the SQLite file written by: program_apis.py db"
    )
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this machine only)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if not Path(args.db).is_file():
        sys.exit(f"{args.db} does not exist. Write it first with: python3 {HERE / 'program_apis.py'} db")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(Path(args.db).resolve()))
    print(f"Serving {args.db} at http://{args.host}:{args.port}/ (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
