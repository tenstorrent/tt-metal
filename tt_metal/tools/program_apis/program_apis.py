#!/usr/bin/env python3
"""Which TTNN ops and LLK functions does a program need? Proof of idea, on mock data.

    program_apis.py run [--model M] [--platform P]   run each model once under both tools
    program_apis.py status                           what has been run, and how it went
    program_apis.py needs <program>                  the two lists a program needs
    program_apis.py who <name>                       which models and programs need an op or function
    program_apis.py diff <A> <B>                     what program A needs that program B does not
    program_apis.py db [file]                        write the tables to a SQLite file, for ad-hoc SQL

A program names its models (programs.json). A model is run once per platform:

    llk_api_analyzer --run  [ pytest <test> --trace-params ] ...

The op tracer (ttnn.operation_tracer, switched on by model_tracer's pytest
plugin) records the TTNN ops the run called; the LLK analyzer reads the kernels
the run compiled. Both end up in runs/<model>/<platform>/, and those files are
the source of truth. The tables are rebuilt from them on every query, and a
program's lists are a query: program -> models -> runs -> ops, functions.

Needs only the Python standard library. Run it from the repository root.
"""

import argparse
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUNS = HERE / "runs"
PYTHON = str(REPO / "python_env/bin/python")
LAYERS = "llk_core,llk_api,compute_api"
LAYER_ORDER = {"compute_api": 0, "llk_api": 1, "llk_core": 2}

SCHEMA = """
CREATE TABLE program          (name TEXT PRIMARY KEY, platform TEXT NOT NULL);
CREATE TABLE model            (name TEXT PRIMARY KEY, stands_in_for TEXT);
CREATE TABLE program_model    (program TEXT REFERENCES program, model TEXT REFERENCES model,
                               PRIMARY KEY (program, model));
CREATE TABLE run              (model TEXT REFERENCES model, platform TEXT, commit_id TEXT, status TEXT,
                               tests_total INT, tests_passed INT, tests_skipped INT, seconds INT, dir TEXT,
                               PRIMARY KEY (model, platform));
CREATE TABLE ttnn_op          (name TEXT PRIMARY KEY);
CREATE TABLE llk_function     (name TEXT PRIMARY KEY, layer TEXT);
CREATE TABLE run_ttnn_op      (model TEXT, platform TEXT, op TEXT REFERENCES ttnn_op, calls INT, configs INT,
                               PRIMARY KEY (model, platform, op),
                               FOREIGN KEY (model, platform) REFERENCES run);
CREATE TABLE run_llk_function (model TEXT, platform TEXT, function TEXT REFERENCES llk_function,
                               configs INT, kernels INT,
                               PRIMARY KEY (model, platform, function),
                               FOREIGN KEY (model, platform) REFERENCES run);

-- A program's lists are views, not stored rows.
CREATE VIEW program_op AS
  SELECT p.name AS program, o.op, o.model, o.calls, o.configs
    FROM program p JOIN program_model pm ON pm.program = p.name
    JOIN run_ttnn_op o ON o.model = pm.model AND o.platform = p.platform;
CREATE VIEW program_llk AS
  SELECT p.name AS program, f.function, l.layer, f.model, f.configs, f.kernels
    FROM program p JOIN program_model pm ON pm.program = p.name
    JOIN run_llk_function f ON f.model = pm.model AND f.platform = p.platform
    JOIN llk_function l ON l.name = f.function;
"""


def config():
    return json.loads((HERE / "programs.json").read_text())


# --------------------------------------------------------------------------- run


def run_env(cfg, name, platform_name):
    model, platform = cfg["models"][name], cfg["platforms"][platform_name]
    env = dict(os.environ)
    env.update(platform.get("env", {}))
    env.update(model.get("env", {}))
    env["TT_METAL_SIMULATOR"] = str(Path(platform["simulator"]).expanduser())
    env["TT_METAL_HOME"] = env["PYTHONPATH"] = str(REPO)
    env["TTNN_CONFIG_OVERRIDES"] = '{"enable_fast_runtime_mode": false}'  # fast mode skips the op tracer
    env["TT_DEVICE_LOCK_PATH"] = f"tt_device_{name}_{platform_name}.lock"  # lets two models run side by side
    return env


def collect_tests(model, env, log):
    """The ids of the tests that stand in for the model, as pytest selects them."""
    root = REPO / model["tests"]
    targets = [str(root / f) for f in model["only"]] if model.get("only") else [str(root)]
    # pytest.ini sets -vv; -qqq gets down to bare test ids
    cmd = [PYTHON, "-m", "pytest", "--collect-only", "-qqq"] + targets + model.get("pytest_args", [])
    out = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    log.write_text(out.stdout + out.stderr)
    return [line.strip() for line in out.stdout.splitlines() if line.startswith(model["tests"]) and "::" in line]


VOLATILE_KEYS = {"hash", "device_ids"}  # differ between runs of the same configuration
ADDRESS = re.compile(r" at 0x[0-9a-f]+")


def stable(value):
    """An op call's arguments with the run-to-run noise removed, so equal configurations compare equal."""
    if isinstance(value, dict):
        return {k: stable(v) for k, v in sorted(value.items()) if k not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [stable(v) for v in value]
    if isinstance(value, str):
        return ADDRESS.sub("", value)
    return value


def condense_ops(raw, out_file):
    """Turn the tracer's one-file-per-call output into one file: per op, its distinct configurations."""
    ops = {}
    for f in sorted(raw.glob("*/*/*.json")):
        if f.name == "_status.json":
            continue
        call = json.loads(f.read_text())
        config = json.dumps(stable({"args": call.get("args"), "kwargs": call.get("kwargs")}), sort_keys=True)
        op = ops.setdefault(call["operation_name"].replace("::", "."), {})
        op[config] = op.get(config, 0) + 1
    operations = {
        name: {
            "calls": sum(configs.values()),
            "configurations": [dict(json.loads(c), calls=n) for c, n in sorted(configs.items())],
        }
        for name, configs in sorted(ops.items())
    }
    out_file.write_text(json.dumps({"operations": operations}, indent=1) + "\n")


REASONS = [
    re.compile(r"^\[\d+\] ERROR: (.+)$", re.M),  # the simulator's last words
    re.compile(r"^E\s+info:\nE\s+(.+)$", re.M),  # TT_FATAL / TT_THROW message
    re.compile(r"^E\s+(\w*(?:Error|Exception)\b.*)$", re.M),
]


def outcome(rc, trace_dir, log):
    """How one test ended: passed, skipped, failed, timeout, or stopped (the process ended mid-test)."""
    statuses = [json.loads(f.read_text()).get("status") for f in trace_dir.glob("*/_status.json")]
    if rc == 137:
        result = "timeout"
    elif statuses and statuses[0] in ("passed", "failed", "skipped"):
        result = statuses[0]
    else:
        result = "passed" if rc == 0 else "stopped"
    if result in ("passed", "skipped", "timeout"):
        return result
    text = log.read_text(errors="replace")
    for pattern in REASONS:
        found = pattern.search(text)
        if found:
            return f"{result}: {found.group(1).strip()[:140]}"
    return result


def run_model(cfg, name, platform_name):
    # Runs the model on the platform, collecting the TTNN ops and LLK functions.
    model, platform = cfg["models"][name], cfg["platforms"][platform_name]
    out = RUNS / name / platform_name
    if out.exists():
        shutil.rmtree(out)  # no history: a re-run replaces the run
    (out / "logs").mkdir(parents=True)
    raw = out / "ops_raw"
    env = run_env(cfg, name, platform_name)
    tests = collect_tests(model, env, out / "collect.log")
    if not tests:
        sys.exit(f"{name}: pytest selected no tests, see {out / 'collect.log'}")
    timeout = platform.get("timeout_per_test_s", 300)
    q = shlex.quote

    # One pytest process per test: the simulator ends the process on a feature it
    # does not implement, and a hang inside it cannot be interrupted by pytest.
    lines = ["#!/usr/bin/env bash", f"cd {q(str(REPO))}", f": > {q(str(out / 'tests.tsv'))}"]
    for n, test in enumerate(tests):
        tag = f"{n:04d}"
        pytest = [PYTHON, "-m", "pytest", test, "-p", "model_tracer.tracer_pytest_plugin", "--trace-params"]
        pytest += ["--timeout=0", "-q"] + model.get("pytest_args", [])
        lines += [
            "start=$SECONDS",
            f"TTNN_OPERATION_TRACE_DIR={q(str(raw / tag))} timeout --signal=KILL {timeout} {shlex.join(pytest)}"
            f" > {q(str(out / 'logs' / (tag + '.log')))} 2>&1",
            f'printf "%s\\t%s\\t%s\\t%s\\n" {tag} $? $((SECONDS - start)) {q(test)} >> {q(str(out / "tests.tsv"))}',
        ]
    driver = out / "driver.sh"
    driver.write_text("\n".join(lines) + "\n")
    # Run the LLK analyzer:
    analyzer = [PYTHON, "-m", "tt_metal.tools.llk_api_analyzer", "--run", f"bash {q(str(driver))}"]
    analyzer += ["-l", LAYERS, "-f", "json", "-o", str(out / "llk.json")]

    print(f"== {name} on {platform_name}: {len(tests)} tests, logs in {out.relative_to(REPO)}/", flush=True)
    start = time.time()
    with open(out / "analyzer.log", "w") as log:
        rc = subprocess.run(analyzer, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode

    # Condense the ops from the TTNN operation tracer:
    condense_ops(raw, out / "ops.json")

    results = {}
    for tag, test_rc, _, test in (line.split("\t", 3) for line in (out / "tests.tsv").read_text().splitlines()):
        results[test] = outcome(int(test_rc), raw / tag, out / "logs" / (tag + ".log"))
    shutil.rmtree(raw, ignore_errors=True)
    not_ok = {t: results.get(t, "not run") for t in tests if results.get(t, "not run") not in ("passed", "skipped")}
    problems = {}
    for reason in not_ok.values():
        problems[reason] = problems.get(reason, 0) + 1
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    if rc or not (out / "llk.json").exists():
        status = "failed"
    else:
        status = "partial" if not_ok else "complete"
    run = {
        "model": name,
        "platform": platform_name,
        "commit": commit,
        "status": status,
        "tests_total": len(tests),
        "tests_passed": sum(1 for r in results.values() if r == "passed"),
        "tests_skipped": sum(1 for r in results.values() if r == "skipped"),
        "seconds": int(time.time() - start),
        "command": shlex.join(analyzer),
        "problems": problems,
        "not_ok": not_ok,
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(
        f"   {status}: {run['tests_passed']} of {run['tests_total']} tests passed, "
        f"{run['tests_skipped']} skipped, {run['seconds']} s",
        flush=True,
    )
    for reason, count in sorted(problems.items(), key=lambda item: -item[1]):
        print(f"   {count:4d}  {reason}", flush=True)


def cmd_run(args):
    cfg = config()
    todo = sorted({(m, p["platform"]) for p in cfg["programs"].values() for m in p["models"]})
    todo = [(m, p) for m, p in todo if args.model in (None, m) and args.platform in (None, p)]
    if not todo:
        sys.exit("nothing to run: no program uses that model on that platform")
    for model, platform in todo:
        run_model(cfg, model, platform)


# -------------------------------------------------------------------------- load


def load(path=":memory:"):
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    cfg = config()
    for name, m in cfg["models"].items():
        con.execute("INSERT INTO model VALUES (?, ?)", (name, m.get("stands_in_for")))
    for name, p in cfg["programs"].items():
        con.execute("INSERT INTO program VALUES (?, ?)", (name, p["platform"]))
        con.executemany("INSERT INTO program_model VALUES (?, ?)", [(name, m) for m in p["models"]])

    for run_file in sorted(RUNS.glob("*/*/run.json")):
        run = json.loads(run_file.read_text())
        key = (run["model"], run["platform"])
        if run["model"] not in cfg["models"]:
            continue  # a run left over from a model that is no longer in programs.json
        con.execute(
            "INSERT INTO run VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            key
            + (run["commit"], run["status"], run["tests_total"], run["tests_passed"], run["tests_skipped"])
            + (run["seconds"], str(run_file.parent.relative_to(REPO))),
        )

        ops_file = run_file.parent / "ops.json"
        if ops_file.exists():
            for name, op in json.loads(ops_file.read_text())["operations"].items():
                con.execute("INSERT OR IGNORE INTO ttnn_op VALUES (?)", (name,))
                con.execute(
                    "INSERT INTO run_ttnn_op VALUES (?, ?, ?, ?, ?)",
                    key + (name, op["calls"], len(op["configurations"])),
                )

        llk = run_file.parent / "llk.json"
        if llk.exists():
            functions = {}
            for api in json.loads(llk.read_text()).get("aggregated_apis", []):
                seen = functions.setdefault(api["name"], {"layer": api["layer"], "configs": 0, "kernels": set()})
                seen["configs"] += 1  # one aggregated entry per distinct set of template arguments
                seen["kernels"].update(api["kernels"])
            for name, f in functions.items():
                con.execute("INSERT OR IGNORE INTO llk_function VALUES (?, ?)", (name, f["layer"]))
                con.execute(
                    "INSERT INTO run_llk_function VALUES (?, ?, ?, ?, ?)",
                    key + (name, f["configs"], len(f["kernels"])),
                )
    con.commit()
    return con


# ------------------------------------------------------------------------ report queries


def table(headers, rows):
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip()
    print(line(headers))
    print(line(["-" * w for w in widths]))
    for r in rows:
        print(line(r))
    print()


def caveats(con, program):
    """Say so when a program's lists are built on a missing or partial run."""
    rows = con.execute(
        """SELECT pm.model, p.platform, r.status, r.tests_passed, r.tests_total, m.stands_in_for
             FROM program p JOIN program_model pm ON pm.program = p.name JOIN model m ON m.name = pm.model
             LEFT JOIN run r ON r.model = pm.model AND r.platform = p.platform
            WHERE p.name = ? ORDER BY 1""",
        (program,),
    ).fetchall()
    if not rows:
        sys.exit(f"no program named {program!r} in programs.json")
    print(f"Program {program} on {rows[0][1]}\n")
    table(
        ["Model", "Stands in for", "Run", "Tests passed"],
        [[m, s or "", st or "NOT RUN", f"{ok} of {tot}" if st else "-"] for m, _, st, ok, tot, s in rows],
    )
    if any(st != "complete" for _, _, st, *_ in rows):
        print(
            "NOTE: the lists below are incomplete, because not every test ran and passed (see: status).\n"
            "The op tracer records an op only after it returns, so an op called only by tests that\n"
            "did not finish is missing from the TTNN list. Its kernels were compiled before it ran,\n"
            "so its LLK functions are listed.\n"
        )


def cmd_status(args):
    con = load()
    rows = con.execute(
        """SELECT r.model, r.platform, r.status,
                  r.tests_passed || ' of ' || r.tests_total, r.tests_skipped, r.seconds, substr(r.commit_id, 1, 12),
                  (SELECT count(*) FROM run_ttnn_op o WHERE o.model = r.model AND o.platform = r.platform),
                  (SELECT count(*) FROM run_llk_function f WHERE f.model = r.model AND f.platform = r.platform)
             FROM run r ORDER BY 1, 2"""
    ).fetchall()
    headers = ["Model", "Platform", "Status", "Tests passed", "Skipped", "Seconds", "Commit"]
    table(headers + ["TTNN ops", "LLK functions"], rows)
    for run_file in sorted(RUNS.glob("*/*/run.json")):
        run = json.loads(run_file.read_text())
        if run["problems"]:
            print(
                f"{run['model']} on {run['platform']}: tests that did not pass (each named in {run_file.relative_to(REPO)})\n"
            )
            table(["Tests", "How they ended"], sorted(((n, r) for r, n in run["problems"].items()), reverse=True))


def cmd_needs(args):
    con = load()
    caveats(con, args.program)
    ops = con.execute(
        """SELECT op, group_concat(model || ' (' || configs || ')', ', '), sum(calls) FROM
             (SELECT * FROM program_op WHERE program = ? ORDER BY model) GROUP BY op ORDER BY op""",
        (args.program,),
    ).fetchall()
    print(f"TTNN ops: {len(ops)}\n")
    print("In brackets: the number of distinct configurations (argument sets) that model's run used.\n")
    table(["TTNN op", "Needed by (configurations)", "Calls"], ops)
    llk = con.execute(
        """SELECT function, layer, group_concat(model || ' (' || configs || ')', ', ') FROM
             (SELECT * FROM program_llk WHERE program = ? ORDER BY model) GROUP BY function""",
        (args.program,),
    ).fetchall()
    llk.sort(key=lambda r: (LAYER_ORDER.get(r[1], 9), r[0]))
    counts = {layer: sum(1 for r in llk if r[1] == layer) for layer in LAYER_ORDER}
    print("LLK functions: " + ", ".join(f"{n} {layer}" for layer, n in counts.items()) + "\n")
    print("In brackets: the number of distinct template-argument sets in that model's kernels.\n")
    table(["LLK function", "Layer", "Needed by (configurations)"], llk)


def cmd_who(args):
    con = load()
    found = False
    for kind, view, column in (("TTNN op", "program_op", "op"), ("LLK function", "program_llk", "function")):
        names = [r[0] for r in con.execute(f"SELECT DISTINCT {column} FROM {view} WHERE {column} = ?", (args.name,))]
        if not names:  # no exact match: try the name as a fragment
            pattern = "%" + args.name + "%"
            names = [
                r[0] for r in con.execute(f"SELECT DISTINCT {column} FROM {view} WHERE {column} LIKE ?", (pattern,))
            ]
        for name in sorted(names):
            found = True
            rows = con.execute(
                f"""SELECT model, group_concat(program, ', ') FROM
                      (SELECT DISTINCT model, program FROM {view} WHERE {column} = ? ORDER BY program)
                    GROUP BY model ORDER BY model""",
                (name,),
            ).fetchall()
            print(f"{kind} {name}\n")
            table(["Model", "Programs"], rows)
    if not found:
        print(f"nothing in any run matches {args.name!r}")


def cmd_diff(args):
    con = load()
    for program in (args.a, args.b):
        if not con.execute("SELECT 1 FROM program WHERE name = ?", (program,)).fetchone():
            sys.exit(f"no program named {program!r} in programs.json")
    print(f"What {args.a} needs that {args.b} does not\n")
    ops = con.execute(
        """SELECT op, group_concat(DISTINCT model) FROM program_op WHERE program = ?
              AND op NOT IN (SELECT op FROM program_op WHERE program = ?) GROUP BY op ORDER BY op""",
        (args.a, args.b),
    ).fetchall()
    print(f"TTNN ops: {len(ops)}\n")
    table(["TTNN op", "Because of"], ops)
    llk = con.execute(
        """SELECT function, layer, group_concat(DISTINCT model) FROM program_llk WHERE program = ?
              AND function NOT IN (SELECT function FROM program_llk WHERE program = ?) GROUP BY function""",
        (args.a, args.b),
    ).fetchall()
    llk.sort(key=lambda r: (LAYER_ORDER.get(r[1], 9), r[0]))
    print(f"LLK functions: {len(llk)}\n")
    table(["LLK function", "Layer", "Because of"], llk)


def cmd_db(args):
    path = Path(args.file)
    if path.exists():
        path.unlink()
    load(str(path)).close()
    print(f"wrote {path}; open it with any SQLite client. The tables and views are in SCHEMA at the top of this file.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--model")
    p.add_argument("--platform")
    p.set_defaults(func=cmd_run)
    sub.add_parser("status").set_defaults(func=cmd_status)
    p = sub.add_parser("needs")
    p.add_argument("program")
    p.set_defaults(func=cmd_needs)
    p = sub.add_parser("who")
    p.add_argument("name")
    p.set_defaults(func=cmd_who)
    p = sub.add_parser("diff")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_diff)
    p = sub.add_parser("db")
    p.add_argument("file", nargs="?", default=str(HERE / "program_apis.sqlite"))
    p.set_defaults(func=cmd_db)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
