# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F150: what a gate result was measured on (its stamp) and the results kept per stamp, so a gate never runs twice
on the same work.

A gate is one or more units: a fix job's segments of one source task each (F79), else the whole command. A unit's
stamp is the hash of its command as run, its source task's frozen block, the gate environment's BRINGUP_* / TT_*
variables, the content of every file a measurement can depend on (code_key: the tree as it is, committed or not, by
content, without the run's own records and the files that cannot change a measurement) and the goldens (goldens_key).
Every unit a gate runs is kept under runs/<run>/stamps/<unit>.json by stamp: verdict, metrics, side outputs. A unit
whose stamp has a PASS (rc 0, its metrics within the gate's limits) is not run again: its metrics and outputs are
restored ("reused: same code"). A FAIL or HANG is never reused; a changed stamp always runs.

F162: the code key is the tree a unit can depend on, not the whole tree: without the records and the orchestration
(SKIP), without another model's bring-up files and frozen tests (its bringup/ non-Python files, its tests/bringup/),
and with the spec counted without its owner waivers. A waiver changes only the units that read it (waiver_key):
the component test of the waived step, every swap test (a waiver reaches the block of the step, F158), a test
directory run whole; ladder, contract and profile units never read a waiver (only testing/component.py does).
"""

from __future__ import annotations

import fnmatch
import functools
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from models.demos.common.bringup.core.spec import GOLDEN_MIRROR_FILE

# F120: files that cannot change what a run measures (the orchestration, its docs and selftests, any markdown)
NO_MEASURE = tuple(
    f"models/demos/common/bringup/{p}"
    for p in (
        "orchestrator.py",
        "watch.py",
        "devjob.py",  # F238: starts a device command detached; measures nothing itself
        "core/hostmem.py",  # FIX.31: the host-memory pre-flight and its records decide whether a run starts, not what
        "core/runrec.py",  # FIX.31: files a safe-runner run's result in the stamp store
        "core/multigate.py",  # FIX.31: runs several tasks' pending units in one process (launch, not measurement)
        "core/isolation.py",  # F339: judges which changed lines the isolation units ran (after the runs)
        "testing/isolation_trace.py",  # F339 / F341: records which lines ran; no test reads it, no number changes
        "core/probe.py",  # F340: writes and judges a perf pick's probe record; no test reads it, no number changes
        "testing/settings_lint.py",  # F234: checks an agent's diff; no test or measurement reads it
        "testing/ops_lint.py",
        "overseer.py",
        "agents/*",
        "briefs/*",
        "skill/*",
        "selftest/*",
        "dev/*",
        "dashboard/*",
        "knowledge/*",
    )
) + ("*.md",)
RECORDS = (  # F105; F234: a seeded run's ledger (bringup/ledgers/<box>-<mode>/tasks.yaml) is a record too
    "*state.json",
    "*state_metrics.json",  # F253: the gate metrics beside state.json
    "*state.chunks/*",  # F265: the same records as chunk files (core/chunked.py)
    "*state_metrics.chunks/*",
    "*history_state.json",
    "*history_state.chunks/*",
    "*/results/*",
    "*BREADCRUMBS.md",
    "*supervision.md",
    "*bringup/tasks.yaml",
    "*bringup/ledgers/*/tasks.yaml",
)
SKIP = (
    RECORDS
    + NO_MEASURE
    + (
        "*bringup/overseer.yaml",  # notes and the fix queue
        "*bringup/approvals.yaml",  # F162: who approved what; no test reads it
        "*bringup/dashboard/*",
        "*bringup/ledgers/*/overseer.yaml",  # F189: the same files in a seeded run's ledger (F183)
        "*bringup/ledgers/*/approvals.yaml",
        "*bringup/ledgers/*/dashboard/*",
        "models/demos/common/bringup/core/stamps.py",
        "models/demos/common/bringup/core/verify.py",
        "models/demos/common/bringup/__main__.py",
        "models/demos/common/bringup/timing.py",
        "*__pycache__*",
    )
)
_SKIP = re.compile("|".join(fnmatch.translate(g) for g in SKIP))
ENV_PREFIXES = ("BRINGUP_", "TT_")
ENV_IGNORED = {  # where a gate files its results, not what it measures
    "BRINGUP_TASK",
    "BRINGUP_RECORD_TASK",
    "BRINGUP_RESULTS_DIR",
    "BRINGUP_SPEC",
    "BRINGUP_DASHBOARD",
    "BRINGUP_AGENT_CMD",
    "TT_DEVICE_TIMING_LOG",
    "BRINGUP_CPU_THREADS",  # F170 (audit item 12): how many CPU threads a job takes, not what it measures
    # FIX.31: where a run's kernels are cached and how it was launched, not what it measures (a gate run from a shell
    # carried TT_METAL_CACHE / TT_METAL_HOME, the orchestrator none: `gate --status` called every passed unit stale)
    "TT_METAL_CACHE",
    "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE",  # the safe runner's triage-on-hang command (names its pid)
    "BRINGUP_DEVJOB_DIR",
    "BRINGUP_BATCH",
    "BRINGUP_BATCH_CMD",
    "BRINGUP_BATCH_KEY",
    "BRINGUP_BATCH_LM_HEAD",
    "BRINGUP_BATCH_MAX_SEQ",
    "BRINGUP_BATCH_KEEP_GOING",
    "BRINGUP_BATCH_DRIVEN",  # F269: a driver runs what the process leaves to a fresh one
    "BRINGUP_UNIT_CMD",  # F270: the command a safe-runner run was launched from (its prefix is in the run's key)
    "BRINGUP_ONE_LOAD",  # F283: a second model load fails instead of a fresh process (launch policy)
    "BRINGUP_RESIDENT",  # F281: whether a resident runner may take the run, and the runner's own state dir
    "BRINGUP_RESIDENT_DIR",
    "BRINGUP_ISOLATION_TRACE",  # F339: which files the isolation tracer records (testing/isolation_trace.py)
}
ENV_IGNORED_PREFIXES = (
    "TT_METAL_JIT_SERVER",  # F170: where kernels compile (a JIT server or locally), not the result
    "BRINGUP_HOST_MEM_",  # FIX.31: the host-memory pre-flight's records and need (core/hostmem.py)
    "BRINGUP_RUNREC",  # FIX.31: the safe runner's run record (core/runrec.py)
)
KEEP = 8  # stamps kept per unit


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class GitError(RuntimeError):
    """F170: git failed while a stamp was taken; a gate must not go on with an empty file map (one constant key would
    reuse a PASS that never ran on this code)."""


def _git(repo: Path, *a, inp: str | None = None) -> str:
    r = subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, input=inp)
    if r.returncode != 0:  # F170: never an empty answer for a failed command (audit item 16)
        raise GitError(f"git {' '.join(a[:3])} failed in {repo} (rc {r.returncode}): {r.stderr.strip()[:300]}")
    return r.stdout


_MODEL_FILES = re.compile(r"models/demos/([^/]+)/(bringup|tests/bringup)/")


def _other_model(path: str, own: str | None) -> bool:
    """F162: another model's bring-up records and frozen tests (never imported by this model's units); its Python
    under bringup/ (hooks a prior-based bring-up may import) still counts."""
    m = _MODEL_FILES.match(path)
    if not m or own is None or m.group(1) == own:
        return False
    return m.group(2) == "tests/bringup" or not path.endswith(".py")


def spec_text(spec) -> str:
    """F162: the spec as its units read it, without the owner waivers (waiver_key stamps those per unit)."""
    import copy

    import yaml

    d = copy.deepcopy(spec.data)
    (d.get("tests") or {}).pop("waivers", None)
    (d.get("tests") or {}).pop("unit_waivers", None)  # F225: stamped per unit, like the step waivers
    (d.get("tests") or {}).pop("isolation_waivers", None)  # F339: judged after the runs; no unit reads it
    if d.get("tests") == {}:  # a spec whose tests section held only waivers reads as one without it
        d.pop("tests")
    return yaml.safe_dump(d, sort_keys=True)


def unit_waivers(spec, cmd: str) -> list[dict]:
    """F225: the owner's waivers of named failures of a unit's test (spec ``tests.unit_waivers``: {<test file stem>:
    {match: [regex, ...], why: "..."}}), for a frozen test with no limit of its own to waive (a contract test's
    check). [] when none names this unit's test."""
    w = (spec.get("tests.unit_waivers") or {}) if spec is not None else {}
    return [dict(v, test=k) for k, v in w.items() if re.search(rf"(^|[/\s]){re.escape(str(k))}(\.py|::|\s|$)", cmd)]


def waiver_key(spec, cmd: str) -> str:
    """F162: the owner waivers a unit's tests can read (testing/component.py only): a component test reads its step's
    waiver, a swap test or a whole test directory every waiver; other units none. '' when it reads none."""
    w = (spec.get("tests.waivers") or {}) if spec is not None else {}
    uw = unit_waivers(spec, cmd)  # F225: a unit waiver re-runs only its own unit
    if not w and not uw:
        return ""
    if "test_swap_" in cmd or re.search(r"tests/bringup/?(\s|$|['\"])", cmd):
        keep = w
    elif "test_c_" in cmd:
        keep = {k: v for k, v in w.items() if str(k).split(".")[-1] in cmd}
    else:
        keep = {}
    if uw:
        keep = dict(keep, _unit_waivers=uw)
    return sha16(json.dumps(keep, sort_keys=True, default=str)) if keep else ""


def _file_map(repo: Path, keep) -> dict:
    """{path: content hash} of the tree as it is (committed, changed and untracked files alike, a commit of the same
    content keeps the hash) for the paths ``keep(path)`` accepts."""
    files = {}
    for entry in _git(repo, "ls-tree", "-r", "-z", "HEAD").split("\0"):
        if "\t" in entry:
            meta, path = entry.split("\t", 1)
            if keep(path):
                files[path] = meta.split()[2]
    # F332: --no-renames, so a staged `git mv` lists its old path too (gone: dropped below) instead of keeping its HEAD hash
    changed = _git(repo, "diff", "HEAD", "--name-only", "--no-renames", "-z").split("\0")
    changed += _git(repo, "ls-files", "-o", "--exclude-standard", "-z").split("\0")
    changed = sorted({p for p in changed if p and keep(p)})
    plain = [p for p in changed if (repo / p).is_file()]
    shas = _git(repo, "hash-object", "--stdin-paths", inp="\n".join(plain) + "\n").split() if plain else []
    files.update(zip(plain, shas))
    for p in set(changed) - set(plain):  # a deleted file, or a submodule at another commit
        if (repo / p / ".git").exists():
            files[p] = _git(repo / p, "rev-parse", "HEAD").strip()
        else:
            # F319 (2026-12-02, DeepSeek-V4.1 CL.1): a deleted file is the same tree as an absent one; recording it as
            # "-" made a later commit of the deletion change the key, and CL.1's six passed units looked stale
            files.pop(p, None)
    return _without_marker(repo, files)


# F339: a model test's ``ISOLATION_TEST = ...`` line says which tests the gate traces (core/isolation.py); it changes no
# measurement, so the keys hash such a file without that line (marking a test re-runs nothing)
ISO_MARK = re.compile(rb"^ISOLATION_TEST[ \t]*=[^\n]*(\n|$)", re.M)
ISO_SPEC = "models/*test_*.py"


def _without_marker(repo: Path, files: dict, rev: str | None = None) -> dict:
    """``files`` with every marked test file's hash taken without its ISOLATION_TEST line (the git blob hash of the
    rest: the file's hash before it was marked). ``rev``: a commit's tree, else the working tree."""
    where = ([], [rev]) if rev else (["--untracked"], [])
    pattern = ["-E", "^ISOLATION_TEST[[:space:]]*="]
    cmd = ["git", "grep", "-l", *where[0], *pattern, *where[1], "--", ISO_SPEC]
    r = subprocess.run(cmd, cwd=repo, capture_output=True)
    if r.returncode not in (0, 1):
        raise GitError(f"git grep failed in {repo} (rc {r.returncode}): {r.stderr.decode(errors='replace')[:300]}")
    for p in r.stdout.decode(errors="replace").splitlines():
        p = p[len(rev) + 1 :] if rev and p.startswith(rev + ":") else p
        if p not in files:
            continue
        if rev:
            data = subprocess.run(["git", "show", f"{rev}:{p}"], cwd=repo, capture_output=True, check=True).stdout
        else:
            data = (Path(repo) / p).read_bytes()
        data = ISO_MARK.sub(b"", data)
        files[p] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return files


# FIX.31 (owner 2026-11-13: "bookkeeping eats the Galaxy"): the framework files that hold both what a run's process
# gets and the gate's bookkeeping are counted in the code key by their measuring part only. A unit's command and its
# environment are in its stamp already, so the code that composes them, chooses which runs share a process (the device
# side re-checks every load-time switch: testing/batch.shared_model), decides whether a run starts (host memory),
# reuses, reports, logs or files results is bookkeeping. Listed here, by name, is the BOOKKEEPING: everything else in
# these files (a new function too) counts, so an unlisted change always re-measures.
#   python: top-level definitions (functions, classes, assignments) by name; docstrings and comments never count
#   shell: functions by name, top-level sections by their `# --- <title> ---` header (a prefix of the title);
#          comment-only and blank lines never count
GATE_PY = "models/demos/common/bringup/core/gate.py"
BATCH_PY = "models/demos/common/bringup/core/batch.py"
SAFE_PYTEST_SH = "scripts/run_safe_pytest.sh"
SAFE_RUN_SH = "scripts/lib/tt_safe_run.sh"
BOOKKEEPING = {
    GATE_PY: (
        # verdicts, limits, reporting, the command's composition (stamped as the command), commits, the delta
        "OPS", "TRIAGE", "DEFAULT_TRAILER", "GateResult", "state_metrics", "measured_only", "check_metrics",
        "_segments", "_program", "COLLECT_ONLY", "_is_direct_pytest", "device_policy_errors",
        "_python_touches_device", "_uses_safe_runner", "run_name", "log_dir", "FULL_MODEL_STEPS", "step_command",
        "UNIT_TASK", "FOR_LOOP", "SAFE_RUN", "NO_VALUE_FLAGS", "unit_base", "split_segment", "segment_label",
        "TEST_RUN", "gate_units", "MODEL_LEVEL_TEST", "DETERMINISM_TEST", "DETERMINISM_METRIC", "MODEL_LEVEL_STEPS",
        "needs_determinism", "with_determinism", "gate_limits", "gate_command", "PROFILER_VARS",
        "DEVICE_PROFILER_VARS", "with_clean_wall", "gate_outputs", "outputs_in", "stage_paths", "BRINGUP_OPS",
        "_dirty_under", "_tracked", "_files_under", "format_paths", "_git_retry", "GENERATED", "_commit_files",
        "_stage", "git_commit", "commit_subject", "task_commit", "_merge_metrics", "unit_stamps", "unit_ok",
        "reusable", "INFRA_STOP", "NOT_RUN", "hostmem_file", "hostmem_key", "hostmem_env", "under_test_paths",
        "_kept", "_E_LINE", "waived_failures", "run_units", "_delta_rec", "unit_states", "progress_lines",
        "_verdicts", "delta_status", "run_gate", "run_units_only", "TOO_LARGE", "task_files_map", "task_files_key",
        "_hook_fixed", "_refused", "commit_only",
        # FIX.31
        "_lookup", "_restore_found", "_live_gate", "PRE_RUN", "_pre_rec", "_gates_log_dir", "_gates_log",
        "OWN_STAMP",  # F270
        "_run_group", "one_load", "one_load_errors",  # F281 / F283: launch (a resident runner or a process), refusal
    ),
    BATCH_PY: (
        # which units share a process (launch, F259 / FIX.29; the device side re-checks the switches) and its results
        "LOADS_METRIC", "GATE_LOADS_METRIC", "model_key", "gate_groups", "results_path", "load_results",
        # FIX.31
        "LAUNCH_FLAGS", "launch_form", "why_not", "_TEST_VALUES", "test_value", "normalized",
        # F269: the processes of a plan (a run needing another model goes to a fresh one)
        "DRIVEN_ENV", "unit_plan", "drive",
        # F281 / F283: the resident runner's submission, the one-load rule, per-run switches (which share a process)
        "_drive_resident", "ONE_LOAD_ENV", "_CALL_HOOKS", "_call_hooks", "call_vars", "_determinism_only",
        "one_load_errors", "write_plan",
    ),
    SAFE_PYTEST_SH: (
        "section:Profiler CSV reporting", "section:Total-run timer", "section:Host memory pre-flight",
        "section:Run record", "emit_profiler_csv", "section:A resident bring-up runner holds the device",
    ),
    SAFE_RUN_SH: (
        "_ttrun_say", "_ttrun_emit_device_timing", "ttrun_print_mode_banner", "_ttrun_warn_missing_ttexalens",
        "ttrun_dump_hang_logs", "ttrun_print_total_runtime", "ttrun_precompile_record",
        "ttrun_precompile_parse_result", "ttrun_runrec_begin", "ttrun_runrec_end",
    ),
}  # fmt: skip


def _py_measuring_hash(text: str, bookkeeping) -> str:
    """FIX.31: a Python file's measuring part: its top-level definitions not in ``bookkeeping``, by behaviour
    (semantic_py_hash: no docstrings, comments or formatting). A file that does not parse is hashed whole."""
    import ast

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return "text:" + sha16(text)
    skip = set(bookkeeping)

    def names(node) -> set:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return {node.name}
        if isinstance(node, ast.Assign):
            return {t.id for t in node.targets if isinstance(t, ast.Name)}
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            return {node.target.id}
        return set()

    tree.body = [n for n in tree.body if not (names(n) and names(n) <= skip)]
    return semantic_py_hash(ast.unparse(tree))


_SH_FUNC = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(\)\s*\{")
_SH_SECTION = re.compile(r"^# --- (.+?) ---\s*$")


def _sh_measuring_hash(text: str, bookkeeping) -> str:
    """FIX.31: a shell script's measuring part: without the functions and top-level sections named in
    ``bookkeeping`` (a section runs from its `# --- <title> ---` header to the next one), comment-only and blank
    lines."""
    funcs = {b for b in bookkeeping if not b.startswith("section:")}
    sections = tuple(b[len("section:") :] for b in bookkeeping if b.startswith("section:"))
    keep, section, in_func = [], "", None
    for line in text.splitlines():
        if in_func is not None:
            if in_func not in funcs:
                keep.append(line)
            if line.startswith("}"):
                in_func = None
            continue
        m = _SH_SECTION.match(line)
        if m:
            section = m.group(1)
            continue
        m = _SH_FUNC.match(line)
        if m:
            name = m.group(1)
            one_line = line.rstrip().endswith("}") and line.count("{") <= line.count("}")
            if name not in funcs:
                keep.append(line)
            if not one_line:
                in_func = name
            continue
        if section.startswith(sections) and sections:
            continue
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        keep.append(line)
    keep = [ln for ln in keep if ln.strip() and not ln.lstrip().startswith("#")]
    return "sh:" + sha16("\n".join(keep))


def measuring_hash(path: str, text: str) -> str | None:
    """FIX.31: the hash of a split file's measuring part, or None for a file counted whole."""
    if path not in BOOKKEEPING:
        return None
    if path.endswith(".py"):
        return _py_measuring_hash(text, BOOKKEEPING[path])
    return _sh_measuring_hash(text, BOOKKEEPING[path])


def _split(repo: Path, files: dict, read) -> dict:
    """The file map with every split file's hash replaced by its measuring part's (``read(path)``: its text)."""
    out = dict(files)
    for p in BOOKKEEPING:
        if p in out and out[p] != "-":
            try:
                out[p] = measuring_hash(p, read(p))
            except OSError:
                pass
    return out


def _with_spec(repo: Path, files: dict, spec) -> dict:
    """F162: without another model's bring-up files; the spec counted without its waivers."""
    if spec is None:
        return files
    own = Path(spec.model_dir).name
    files = {p: h for p, h in files.items() if not _other_model(p, own)}
    try:
        sp = str(Path(spec.path).resolve().relative_to(Path(repo).resolve()))
    except (TypeError, ValueError):  # a spec outside the repo: hashed whole
        sp = None
    if sp in files:
        files[sp] = sha16(spec_text(spec))
    elif spec.path is not None:
        files["<spec>"] = sha16(spec_text(spec))
    return files


def _key(files: dict) -> str:
    return sha16("\n".join(f"{p}\0{h}" for p, h in sorted(files.items())))


def code_key(repo: Path, spec=None) -> str:
    """The content of the tree a gate runs on: committed, changed and untracked files alike (a commit of the same
    content keeps the key), without SKIP; with the spec (F162) also without another model's bring-up files and with
    the spec file counted without its waivers. FIX.31: the split files (BOOKKEEPING) by their measuring part."""
    files = _file_map(repo, lambda p: not _SKIP.match(p))
    files = _split(repo, files, lambda p: (Path(repo) / p).read_text(errors="replace"))
    return _key(_with_spec(repo, files, spec))


# FIX.31: the code key as it was before the split (records made before FIX.31 carry it); code_aliases maps it
_LEGACY_NO_MEASURE = ("core/hostmem.py", "core/runrec.py", "core/multigate.py")
_LEGACY_SKIP = re.compile(
    "|".join(
        fnmatch.translate(g)
        for g in SKIP
        if g not in tuple(f"models/demos/common/bringup/{p}" for p in _LEGACY_NO_MEASURE)
    )
)


def _file_map_at(repo: Path, rev: str, keep) -> dict:
    """{path: blob sha} of commit ``rev`` (the committed tree only) for the paths ``keep(path)`` accepts."""
    files = {}
    for entry in _git(repo, "ls-tree", "-r", "-z", rev).split("\0"):
        if "\t" in entry:
            meta, path = entry.split("\t", 1)
            if keep(path):
                files[path] = meta.split()[2]
    return _without_marker(repo, files, rev)


def keys_at(repo: Path, rev: str, spec=None) -> tuple[str, str]:
    """FIX.31: (legacy code key, code key) of commit ``rev``'s tree: the same tree under the key before FIX.31 and
    under today's. Exact for a commit whose spec file is the one ``spec`` was loaded from (aliases checks that)."""
    legacy = _key(_with_spec(repo, _file_map_at(repo, rev, lambda p: not _LEGACY_SKIP.match(p)), spec))
    files = _file_map_at(repo, rev, lambda p: not _SKIP.match(p))
    files = _split(repo, files, lambda p: _git(repo, "show", f"{rev}:{p}"))
    return legacy, _key(_with_spec(repo, files, spec))


ALIASES = "code_aliases.json"


def ensure_aliases(run_dir: Path, repo: Path, spec=None, env: dict | None = None) -> dict:
    """FIX.31: the key aliases of a run's stamp store (runs/<run>/stamps/code_aliases.json): {"code": {legacy code key:
    code key}, "env": {legacy env key: env key}}. A record stamped before FIX.31 carries the legacy keys of the tree
    and environment it ran on; the same tree and environment have today's keys, so it is found under them. Computed
    from HEAD's tree (once per HEAD; only when the spec file is HEAD's) and from ``env`` (a real environment)."""
    p = Path(run_dir) / "stamps" / ALIASES
    try:
        data = json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        data = {}
    data.setdefault("code", {})
    data.setdefault("env", {})
    data.setdefault("heads", [])
    changed = False
    try:
        head = _git(repo, "rev-parse", "HEAD").strip()
    except GitError:
        head = None
    if head and head not in data["heads"]:
        spec_ok = True
        if spec is not None and spec.path is not None:
            try:
                sp = str(Path(spec.path).resolve().relative_to(Path(repo).resolve()))
                spec_ok = not _git(repo, "diff", "HEAD", "--name-only", "--", sp).strip()
            except (TypeError, ValueError):
                spec_ok = True
        if spec_ok:
            legacy, new = keys_at(repo, head, spec)
            if legacy != new:
                data["code"][legacy] = new
            data["heads"] = (data["heads"] + [head])[-50:]
            changed = True
    if env is not None:
        legacy, new = legacy_env_key(env), env_key(env)
        if legacy != new and data["env"].get(legacy) != new:
            data["env"][legacy] = new
            changed = True
    if changed:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        tmp.replace(p)
    return data


def add_code_alias(run_dir: Path, old: str, new: str, why: str, kind: str = "code") -> None:
    """F317 (2026-12-01, DeepSeek-V4.1 GE.1): a gate's commit runs the repo's pre-commit hooks (black, autoflake,
    clang-format), which may rewrite the files it commits; the committed tree then has another code key than the tree
    its units passed on, and every passed unit looked stale right after its own commit (GE.1's six units would have
    re-run, ~1.5 device-hours). The pre-commit key is recorded as an alias of the committed one (alias_sids)."""
    if not old or not new or old == new:
        return
    p = Path(run_dir) / "stamps" / ALIASES
    try:
        data = json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        data = {}
    data.setdefault(kind, {})[old] = new  # kind "code" (the stamp's tree key) or "under_test" (F169's key, F317)
    data.setdefault("commit_aliases", {})[old] = why
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    tmp.replace(p)


def alias_sids(st: dict, aliases: dict) -> list[str]:
    """FIX.31: the stamp ids a record of this unit made before FIX.31 would carry: the same command, frozen block,
    goldens and waivers, with a legacy code / env key that aliases to the stamp's (never another tree or env)."""
    codes = [k for k, v in (aliases.get("code") or {}).items() if v == st.get("code")]
    envs = [k for k, v in (aliases.get("env") or {}).items() if v == st.get("env")]
    out = []
    for c in [st.get("code")] + codes:
        for e in [st.get("env")] + envs:
            if (c, e) != (st.get("code"), st.get("env")):
                out.append(stamp_id(dict(st, code=c, env=e)))
    return out


# F169: the code under test: what an agent's change can alter in a unit's verdict. The overseer's edits (the spec,
# its waivers and timeouts, approvals, the framework, records, docs, knowledge, the skill) are not in it.
UNDER_TEST_ROOTS = ("ttnn/", "tt_metal/")
_NOT_CODE = re.compile(r".*(__pycache__/|\.md$)")


def semantic_py_hash(text: str) -> str:
    """F173: a Python file's hash without what cannot change behaviour: comments, formatting, docstrings, and a
    model Setting's explanation (`why`, the 3rd argument; core/model_settings.Setting). A file that does not parse is
    hashed as text (never a false reuse)."""
    import ast

    text = re.sub(ISO_MARK.pattern.decode(), "", text, flags=re.M)  # F339: the marker is no behaviour
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return "text:" + sha16(text)

    class _Strip(ast.NodeTransformer):
        def _body(self, node):
            self.generic_visit(node)
            b = getattr(node, "body", None)
            if (
                b
                and isinstance(b[0], ast.Expr)
                and isinstance(getattr(b[0], "value", None), ast.Constant)
                and isinstance(b[0].value.value, str)
            ):
                node.body = b[1:] or [ast.Pass()]
            return node

        visit_Module = visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _body

        def visit_Call(self, node):
            self.generic_visit(node)
            f = node.func
            if (isinstance(f, ast.Name) and f.id == "Setting") or (
                isinstance(f, ast.Attribute) and f.attr == "Setting"
            ):
                if len(node.args) >= 3:
                    node.args[2] = ast.Constant("")
                node.keywords = [k for k in node.keywords if k.arg != "why"]
            return node

    return "ast:" + sha16(ast.dump(_Strip().visit(tree), annotate_fields=False, include_attributes=False))


_TEST_FILE = re.compile(r"(^|.*/)test_[^/]*\.py$")


def _under_test_keep(repo: Path, spec, paths=(), tests=None):
    """(the model's own folder, keep(path)): the files under_test_key covers (F169, F349)."""
    try:
        own = str(Path(spec.model_dir).resolve().relative_to(Path(repo).resolve())).rstrip("/") + "/"
    except ValueError:  # a model outside the repo
        own = f"models/demos/{Path(spec.model_dir).name}/"
    extra = list(paths) + list(spec.get("paths.own") or [])  # the task's paths; the spec's own code dirs
    roots = UNDER_TEST_ROOTS + tuple(str(p).rstrip("/") for p in extra if p)

    def keep(p: str) -> bool:
        if _NOT_CODE.match(p) or _SKIP.match(p):
            return False
        if tests is not None and _TEST_FILE.match(p) and not _runs_test(p, tests):
            return False  # F349: a test module no gate unit runs cannot change what the units measured
        if p.startswith(own + "bringup/"):
            return p.endswith(".py")
        return p.startswith(own) or any(p == r or p.startswith(r if r.endswith("/") else r + "/") for r in roots)

    return own, keep


def under_test_files(repo: Path, spec, paths=(), tests=None) -> list[Path]:
    """F356: the files under_test_key covers (those on disk), and the goldens' records it hashes: what `gate
    --adopt-cut` checks by modification time when a cut run recorded no key."""
    _, keep = _under_test_keep(repo, spec, paths, tests)
    out = [Path(repo) / p for p in sorted(_file_map(repo, keep))]
    try:
        root = spec.golden_root
        if root.is_dir():
            out += [f for f in sorted(root.glob("*/*.json")) if f.name != GOLDEN_MIRROR_FILE]
    except Exception:  # a spec without golden paths
        pass
    return [f for f in out if f.is_file()]


def under_test_key(repo: Path, spec, paths=(), with_bytes: bool = False, tests=None):
    """F169: the content of the model's own code and tests (models/demos/<model>/ without its bring-up records: of
    bringup/ only the Python, e.g. hooks.py), the forks and ttnn / tt_metal (ttnn/, tt_metal/), the paths the task
    (and a fix job's gate tasks) may change, and the goldens. A passed unit stays passed for its task while this key is
    unchanged (gate --continue). with_bytes (F175): also the byte-for-byte key of the same files, which records made
    before F173 carry (an identical tree is the same code: they stay valid). tests (F349, owner 2026-12-07): the gate's
    test arguments (gate.gate_tests): a test module (test_*.py) none of them runs is left out, so editing another test
    file (a probe, a perf test) no longer makes every passed unit stale; helpers and conftest.py always count."""
    own, keep = _under_test_keep(repo, spec, paths, tests)
    files = _file_map(repo, keep)
    gk = goldens_key(spec)
    raw = sha16("\n".join(f"{p}\0{h}" for p, h in sorted(files.items())) + "\n" + gk)
    # F173: the model's own Python by behaviour, not bytes (a docstring / Setting-text edit re-ran 18 units)
    sem = {
        p: (
            semantic_py_hash((Path(repo) / p).read_text(errors="replace"))
            if p.endswith(".py") and p.startswith(own) and (Path(repo) / p).is_file()
            else h
        )
        for p, h in files.items()
    }
    key = sha16("\n".join(f"{p}\0{h}" for p, h in sorted(sem.items())) + "\n" + gk)
    return (key, raw) if with_bytes else key


def _runs_test(path: str, tests) -> bool:
    """F349: whether a gate's test arguments (files, folders, node ids) run the test module ``path``."""
    return any(path == t or path.startswith(t.rstrip("/") + "/") for t in tests)


def goldens_key(spec) -> str:
    """The goldens' own records (manifest with its content_hash, drift and floor files) under the spec's golden root."""
    try:
        root = spec.golden_root
    except Exception:  # a spec without golden paths
        return ""
    if not root.is_dir():
        return ""
    parts = [  # F260: not mirror.json (sizes and mtimes for the node-local mirror; a resync is not a new golden)
        f"{f.relative_to(root)}\0{hashlib.sha256(f.read_bytes()).hexdigest()}"
        for f in sorted(root.glob("*/*.json"))
        if f.name != GOLDEN_MIRROR_FILE
    ]
    return sha16("\n".join(parts)) if parts else ""


@functools.lru_cache(maxsize=1)
def settings_prefixes() -> tuple:
    """F220: every model's switch prefix (``Settings("DS41_", ...)`` in models/demos/<model>/tt/settings.py): a model
    switch set in the environment changes what a unit measures, so it is in the stamp like BRINGUP_ / TT_."""
    root = Path(__file__).resolve().parents[5]
    found = set()
    for f in root.glob("models/demos/*/tt/settings.py"):
        found.update(re.findall(r"""Settings\(\s*["']([A-Z0-9_]+)["']""", f.read_text(errors="ignore")))
    return tuple(sorted(found))


_REPO_ROOT = Path(__file__).resolve().parents[5]


def measuring_env(env: dict) -> dict:
    """FIX.31: the variables of ``env`` that can change what a run measures: BRINGUP_*, TT_* and the models' switch
    prefixes, without where results are filed, how the run was launched (a devjob, a gate, a batch, by hand) and where
    kernels are cached; TT_METAL_HOME only when it names another checkout (this one is what every run uses)."""
    prefixes = ENV_PREFIXES + settings_prefixes()
    keep = {
        k: v
        for k, v in env.items()
        if k.startswith(prefixes) and k not in ENV_IGNORED and not k.startswith(ENV_IGNORED_PREFIXES)
    }
    home = keep.get("TT_METAL_HOME")
    if home is not None and Path(home).resolve() == _REPO_ROOT.resolve():
        keep.pop("TT_METAL_HOME")
    return keep


def env_key(env: dict) -> str:
    return sha16(json.dumps(measuring_env(env), sort_keys=True))


# F270 (owner 2026-11-18: X.6's gate, SKIP_POS=32768..262144, reused a run at the default points): a test's own
# environment knob (SKIP_POS, HANGLOOP_*, P73_POSITIONS, ...) changes what it measures although it is none of the
# measuring prefixes. A run's environment (run_env) is the measuring env, every knob its test files name (a quoted
# upper-case name with an underscore, read from the environment: os.environ.get("SKIP_POS")) that is set, and every
# variable on its command line (its `VAR=value` prefix, whatever the name).
UNIT_CMD_ENV = "BRINGUP_UNIT_CMD"  # (in ENV_IGNORED)
_KNOB = re.compile(r"""["']([A-Z][A-Z0-9]*_[A-Z0-9_]*[A-Z0-9])["']""")
_TEST_WORD = re.compile(r"[\w./-]+")


def ignored_env(name: str) -> bool:
    return name in ENV_IGNORED or name.startswith(ENV_IGNORED_PREFIXES)


@functools.lru_cache(maxsize=512)
def _file_knobs(path: str, mtime_ns: int, size: int) -> frozenset:
    try:
        return frozenset(_KNOB.findall(Path(path).read_text(errors="ignore")))
    except OSError:
        return frozenset()


def knob_files(words, repo: Path | None = None) -> list[Path]:
    """F270: the test files a command / argument list names (a file, a node id's file, a directory's test_*.py)."""
    root = Path(repo) if repo is not None else _REPO_ROOT
    out = []
    for w in words:
        for tok in _TEST_WORD.findall(str(w).split("::", 1)[0]):
            p = Path(tok) if Path(tok).is_absolute() else root / tok
            if tok.endswith(".py") and p.is_file():
                out.append(p)
            elif "/" in tok and "test" in tok and p.is_dir():
                out += sorted(p.rglob("test_*.py"))[:200]
    return out


def knob_names(words, repo: Path | None = None) -> set:
    """F270: every environment name the test files of ``words`` mention (quoted upper-case with an underscore)."""
    found = set()
    for p in knob_files(words, repo):
        try:
            s = p.stat()
        except OSError:
            continue
        found |= _file_knobs(str(p), s.st_mtime_ns, s.st_size)
    return found


def run_env(env: dict, words=(), prefix: dict | None = None, repo: Path | None = None) -> dict:
    """F270: what a run measured on: measuring_env(env), the knobs its tests read that ``env`` sets, and every
    variable of its command-line prefix (whatever its name; never where results are filed: BRINGUP_TASK, ...)."""
    env = dict(env, **(prefix or {}))
    out = measuring_env(env)  # (TT_METAL_HOME only when it names another checkout, prefixed or not)
    measured = ENV_PREFIXES + settings_prefixes()  # (those count as measuring_env says)
    for k in knob_names(words, repo):
        if k in env and not ignored_env(k) and not k.startswith(measured):
            out[k] = env[k]
    for k, v in (prefix or {}).items():
        if not ignored_env(k) and k != "TT_METAL_HOME":
            out[k] = v
    return out


def unit_env_key(cmd: str, env: dict, repo: Path | None = None) -> str:
    """F270: a gate unit's environment key: its measuring env and the knobs its tests read (its command's own prefix
    is in its command hash)."""
    return sha16(json.dumps(run_env(env, cmd.split(), None, repo), sort_keys=True))


# FIX.31: the env key before measuring_env (records made before it carry it; env_aliases maps them)
_LEGACY_ENV_IGNORED = {
    "BRINGUP_TASK",
    "BRINGUP_RECORD_TASK",
    "BRINGUP_RESULTS_DIR",
    "BRINGUP_SPEC",
    "BRINGUP_DASHBOARD",
    "BRINGUP_AGENT_CMD",
    "TT_DEVICE_TIMING_LOG",
    "BRINGUP_CPU_THREADS",
    "BRINGUP_ISOLATION_TRACE",  # F339 (never measured: a key without it is the same environment)
}


def legacy_env_key(env: dict) -> str:
    prefixes = ENV_PREFIXES + settings_prefixes()
    keep = {
        k: v
        for k, v in env.items()
        if k.startswith(prefixes) and k not in _LEGACY_ENV_IGNORED and not k.startswith("TT_METAL_JIT_SERVER")
    }
    return sha16(json.dumps(keep, sort_keys=True))


def stamp(cmd: str, frozen, env: dict, code: str, goldens: str, waivers: str = "", repo: Path | None = None) -> dict:
    return {
        "cmd": sha16(cmd),  # (its `VAR=value` prefixes included)
        "frozen": sha16(json.dumps(frozen, sort_keys=True)),
        "env": unit_env_key(cmd, env, repo),  # F270: with the knobs its tests read
        "code": code,
        "goldens": goldens,
        "waivers": waivers,  # F162: only the owner waivers this unit's tests read
    }


def stamp_id(st: dict) -> str:
    return sha16(json.dumps(st, sort_keys=True))


def output_key(name: str, record_tid: str) -> str:
    """A gate output's name without its record task (FIX.5_profile.json -> _profile.json), so another gate restores it."""
    return name[len(record_tid) :] if name.startswith(f"{record_tid}_") else name


class Store:
    """runs/<run>/stamps/<unit>.json: {stamp id: record}; side outputs in runs/<run>/stamps/<unit>/<stamp id>/."""

    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir) / "stamps"

    def _index(self, unit: str) -> Path:
        return self.dir / f"{unit}.json"

    def aliases(self) -> dict:
        """FIX.31: the legacy key aliases of this store (ensure_aliases)."""
        p = self.dir / ALIASES
        try:
            return json.loads(p.read_text()) if p.exists() else {}
        except ValueError:
            return {}

    def records(self, unit: str) -> dict:
        p = self._index(unit)
        try:
            return json.loads(p.read_text()) if p.exists() else {}
        except ValueError:
            return {}

    def get(self, unit: str, sid: str) -> dict | None:
        """The unit's record for this stamp; F177: else the same test's record filed by another task (a unit is
        `<task>#<test>`: the identical command on the identical code, e.g. four picks sharing one frozen test set)."""
        rec = self.records(unit).get(sid)
        if rec is not None or "#" not in unit:
            return rec
        label = unit.split("#", 1)[1]
        for idx in sorted(self.dir.glob(f"*#{label}.json")) if self.dir.is_dir() else []:
            other = idx.stem
            if other != unit and sid in self.records(other):
                return dict(self.records(other)[sid], _from=other)
        return None

    def put(self, unit: str, sid: str, rec: dict, outputs: list[Path], record_tid: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        keep = self.dir / unit / sid
        shutil.rmtree(keep, ignore_errors=True)
        names = []
        for f in outputs:
            keep.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, keep / output_key(f.name, record_tid))
            names.append(output_key(f.name, record_tid))
        recs = self.records(unit)
        recs[sid] = dict(rec, outputs=names, t=rec.get("t") or time.strftime("%Y-%m-%dT%H:%M:%S"))
        for old in sorted(recs, key=lambda s: recs[s].get("t", ""))[:-KEEP]:
            recs.pop(old)
            shutil.rmtree(self.dir / unit / old, ignore_errors=True)
        tmp = self._index(unit).with_suffix(".tmp")
        tmp.write_text(json.dumps(recs, indent=1, sort_keys=True) + "\n")
        tmp.replace(self._index(unit))

    def restore(self, unit: str, sid: str, rec: dict, results_dir: Path, record_tid: str) -> None:
        for name in rec.get("outputs") or []:
            src = self.dir / rec.get("_from", unit) / sid / name
            if src.exists():
                shutil.copy2(src, results_dir / (f"{record_tid}{name}" if name.startswith("_") else name))


class Delta:
    """F169: a task's gate as units: runs/<run>/delta/<task>.json {unit: {verdict, under_test, cmd, env, sid, metrics,
    s, t}}. A unit with a PASS on the current code under test is kept (not run) when its task's gate runs again; a
    FAIL, a STOPPED (infrastructure: a timeout, a box error) or a never-run unit runs. A gate never restarts."""

    def __init__(self, run_dir: Path, tid: str):
        self.path = Path(run_dir) / "delta" / f"{tid}.json"

    def all(self) -> dict:
        try:
            return json.loads(self.path.read_text()) if self.path.exists() else {}
        except ValueError:
            return {}

    def get(self, unit: str) -> dict | None:
        return self.all().get(unit)

    def put(self, unit: str, rec: dict) -> None:
        data = self.all()
        data[unit] = dict(rec, t=rec.get("t") or time.strftime("%Y-%m-%dT%H:%M:%S"))
        self._write(data)

    def drop(self, units) -> list[str]:
        data = self.all()
        gone = [u for u in units if data.pop(u, None) is not None]
        self._write(data)
        return gone

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        tmp.replace(self.path)
