# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CL.1 (OWNER 2026-12-01: cleanup of the unused MoE paths and the prepared-program leftovers, both branches). CPU
only; the same file runs on both branches (model_bringup / model_bringup_batching).

1. Every module imports: each .py module under ROOTS is imported (in worker processes, a module a fresh try when a
   worker dies). tree_import_errors = modules that fail. A module whose import fails only because a third-party
   package that is not part of this repo is missing is listed with the package's name and not counted. Not imported
   (listed): conftest.py files, names that are not identifiers, files that open a device at module level and scripts
   that read their command line at module level.
2. No reference to the removed mechanisms in code (.py / .cpp / .hpp / .h / CMake / .sh code lines: comments and
   Python docstrings, docs, CHANGELOGs, ledger history and records do not count; a line main itself has in that file -
   the merge base with origin/main - does not count: callers main owns stay as main has them):
       prepared_program_refs_bt / _mb   prepared_program | prepare_program | run_prepared | prepared_generic_op
       dead_moe_refs_bt / _mb           combine_rf, moe_block_main(_ttnn), weighted_combine, moe_block_adapter,
                                        moe_block_main_adapter, tail_a2a
   _bt: this checkout's tracked and new files (what the gate commits); _mb: the dnijemcevic/model_bringup ref.
   Not counted, listed (KEPT_FORKS): moe_ag and unified_routed_expert_ffn, forks other models import (glm53_flash_d_p
   tt/experts_ag.py, tt/experts.py; gemma4_a4b_d_p, hy4_preview_d_p, mimo_v2_6_d_p, xing40_a4b_d_p), which the owner's
   rule keeps ("forks are deleted only if no other model imports them"). Not counted, listed (FRAMEWORK):
   models/demos/common/ - the bring-up framework, outside CL.1's paths (fork_capture's prepared-program runner names,
   a lint test's synthetic fork name).
3. Off model_bringup only: the model_bringup record of the cross-branch single request after its cleanup
   (cross_branch/mb_cl1_5120.json) is that branch's tip and equals its pre-cleanup record (mb_p9_5120.json) entry for
   entry: cl1_mb_mismatch (entries whose hashes differ, + 1 when the branch or HEAD is not the tip's),
   cl1_mb_compared.

    PYTHONPATH=$PWD scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/test_tree_imports.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from models.demos.common.bringup.core import metrics

BATCH_SHARED = False  # (no mesh, no model: CPU only; never inside a process that holds the mesh: an import may probe)
REPO = Path(__file__).resolve().parents[4]
SELF = "models/demos/deepseek_v41_flash_d_p/tests/test_tree_imports.py"  # (its own patterns are not references)
ROOTS = (
    "models/demos/moe_block",
    "models/demos/deepseek_v3_d_p",
    "models/demos/deepseek_v41_flash_d_p",
    "models/demos/common/bringup",
    "models/demos/glm53_flash_d_p",
    "ttnn/ttnn",
)
MB_REF = "dnijemcevic/model_bringup"
MAIN_REF = "origin/main"
MAIN_BASE = "d8954a394ca3fa81af6a028e829abff506603cfe"  # (the merge base of both branches with main, 2026-12-01)
PREPARED = r"prepared_program|prepare_program|run_prepared|prepared_generic_op"
DEAD = (
    r"\b(combine_rf|moe_block_main|moe_block_main_ttnn|weighted_combine|moe_block_adapter|moe_block_main_adapter|"
    r"tail_a2a)\b"
)
KEPT_FORKS = r"\b(moe_ag|unified_routed_expert_ffn)\b"  # (listed, not counted: other models import them)
FRAMEWORK = "models/demos/common/"  # (listed, not counted: outside CL.1's paths)
CODE = ("*.py", "*.cpp", "*.hpp", "*.h", "*.cmake", "*CMakeLists.txt", "*.sh")
NOT_CODE = re.compile(r"(CHANGELOG|/bringup/ledgers/|/bringup/results/|/knowledge/|BREADCRUMBS|\.md$|\.json$)")
REPO_PACKAGES = {"models", "ttnn", "tests", "tt_lib", "tracy", "infra", "tools", "scripts", "conftest"}
WORKERS = 16
DEVICE_OPEN = re.compile(r"^\S.*\b(open_mesh_device|open_device|manage_device|CreateDevice|CreateDevices)\(", re.M)
SCRIPT = re.compile(r"^[^\s#].*\bsys\.argv\[", re.M)  # (a script reading its command line at module level)
CROSS = Path(f"/scratch/{os.environ.get('USER', 'user')}/bringup/deepseek_v41_flash_d_p/cross_branch")

WORKER = r"""
import importlib, importlib.util, json, os, sys
# no hardware: an import must not probe the cluster (pytest skipif(is_blackhole()) and the like run at import); the
# probes answer from CL1_ARCH and a device count of 0, and a worker that still opens a device stops at once
import ttnn
arch = os.environ.get("CL1_ARCH", "blackhole")
ttnn._get_arch_name = lambda *a, **k: arch
for mod in (ttnn, getattr(ttnn, "_ttnn", None) and ttnn._ttnn.device, getattr(ttnn, "device", None)):
    if mod is None:
        continue
    for fn, val in (("get_arch_name", lambda *a, **k: arch), ("GetNumAvailableDevices", lambda *a, **k: 0),
                    ("GetNumPCIeDevices", lambda *a, **k: 0), ("get_num_devices", lambda *a, **k: 0),
                    ("get_num_pcie_devices", lambda *a, **k: 0), ("get_device_ids", lambda *a, **k: [])):
        if hasattr(mod, fn):
            try:
                setattr(mod, fn, val)
            except Exception:
                pass
cl = getattr(ttnn, "cluster", None)
if cl is not None and hasattr(cl, "get_cluster_type"):
    try:
        ct = getattr(cl.ClusterType, os.environ.get("CL1_CLUSTER", "BLACKHOLE_GALAXY"))
        cl.get_cluster_type = lambda *a, **k: ct
    except Exception:
        pass


def opened_device():
    for f in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{f}").startswith("/dev/tenstorrent"):
                return True
        except OSError:
            pass
    return False


out = []
prog = os.environ.get("CL1_PROGRESS")
todo = json.loads(open(sys.argv[1]).read())
sys.argv = [sys.argv[0]]  # (a module that reads its command line at import sees none)
for name in todo:
    if prog:
        with open(f"{prog}.{os.getpid()}", "a") as f:
            f.write(name + "\n")
    try:
        # a file a package already loaded under another name (ttnn.operations loads its submodules under bare names:
        # importing them again by the dotted name would register their ops twice) is imported
        spec = importlib.util.find_spec(name)
        origin = os.path.realpath(spec.origin) if spec is not None and spec.origin else None
        loaded = origin is not None and any(
            os.path.realpath(getattr(m, "__file__", "") or "") == origin for m in list(sys.modules.values())
        )
        if not loaded:
            importlib.import_module(name)
        out.append((name, None, None))
    except BaseException as e:  # noqa: BLE001
        miss = getattr(e, "name", None) if isinstance(e, ModuleNotFoundError) else None
        out.append((name, f"{type(e).__name__}: {str(e)[:300]}", miss))
    if opened_device():
        out[-1] = (name, "opened a device at import (stopped)", None)
        print("@@" + json.dumps(out[-1]), flush=True)
        os._exit(3)
    print("@@" + json.dumps(out[-1]), flush=True)
"""


def _git(*a, check=True) -> str:
    r = subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()[:400]}")
    return r.stdout


# ------------------------------------------------------------------------------------------------ 1. imports
def modules() -> tuple[list, list]:
    """(module names to import, [(file, why skipped)])."""
    files = _git("ls-files", "--cached", "--others", "--exclude-standard", "--", *ROOTS).split()
    names, skipped = [], []
    for f in sorted(set(files)):
        p = REPO / f
        if not f.endswith(".py") or not p.exists():
            continue
        stem = p.stem
        if stem == "conftest" or not all(part.isidentifier() for part in Path(f).with_suffix("").parts):
            skipped.append((f, "conftest / not an identifier"))
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError as e:
            skipped.append((f, f"unreadable {e}"))
            continue
        if DEVICE_OPEN.search(text):
            skipped.append((f, "opens a device at module level"))
            continue
        if SCRIPT.search(text):
            skipped.append((f, "a script: reads its command line at module level"))
            continue
        parts = list(Path(f).with_suffix("").parts)
        if parts[:2] == ["ttnn", "ttnn"]:
            parts = parts[1:]
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.append(".".join(parts))
    return names, skipped


def _run_worker(batch: list) -> list:
    env = dict(os.environ, PYTHONPATH=f"{REPO}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"))
    todo, results = list(batch), []
    while todo:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(todo, f)
        try:
            r = subprocess.run(
                [sys.executable, "-c", WORKER, f.name], cwd=REPO, env=env, capture_output=True, text=True, timeout=1800
            )
        finally:
            os.unlink(f.name)
        got = [json.loads(l[2:]) for l in r.stdout.splitlines() if l.startswith("@@")]
        results += got
        done = {g[0] for g in got}
        todo = [n for n in todo if n not in done]
        if todo:  # the worker died inside todo[0]
            results.append((todo[0], f"worker died (rc {r.returncode}): {r.stderr.strip()[-300:]}", None))
            todo = todo[1:]
    return results


def import_all(names: list) -> list:
    """[(module, error or None, missing package or None)]: the modules in WORKERS processes; a module that fails there
    is imported again alone in a fresh process (an import that depends on what another module did first is not the
    module's error), and that result counts."""
    chunks = [names[k::WORKERS] for k in range(WORKERS)]
    with ThreadPoolExecutor(WORKERS) as pool:
        res = [x for part in pool.map(_run_worker, chunks) for x in part]
        again = [n for n, e, _ in res if e and not e.startswith("opened a device")]
        alone = {x[0]: x for part in pool.map(_run_worker, [[n] for n in again]) for x in part}
    return [alone.get(r[0], r) for r in res]


def _third_party(miss: str | None) -> bool:
    return bool(miss) and miss.split(".")[0] not in REPO_PACKAGES and not (REPO / miss.split(".")[0]).exists()


# ------------------------------------------------------------------------------------------------ 2. references
def _base(ref: str | None) -> str:
    try:
        return _git("merge-base", ref or "HEAD", MAIN_REF).strip() or MAIN_BASE
    except RuntimeError:
        return MAIN_BASE


_MAIN_TEXT: dict = {}


def _in_main(base: str, f: str, line: str) -> bool:
    key = (base, f)
    if key not in _MAIN_TEXT:
        r = subprocess.run(["git", "show", f"{base}:{f}"], cwd=REPO, capture_output=True, text=True)
        _MAIN_TEXT[key] = set(l.strip() for l in r.stdout.splitlines()) if r.returncode == 0 else set()
    return line.strip() in _MAIN_TEXT[key]


def _code_lines(text: str, path: str) -> dict:
    """{line number: the line's code} - Python without comments and docstrings (tokenize), C / C++ without // and
    /* */ comments, CMake / shell without # comments."""
    if path.endswith(".py"):
        import io
        import tokenize

        code: dict = {}
        prev = tokenize.NEWLINE
        try:
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                docstring = tok.type == tokenize.STRING and prev in (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT)
                if tok.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE) and not docstring:
                    for n in range(tok.start[0], tok.end[0] + 1):
                        code[n] = code.get(n, "") + " " + tok.string
                if tok.type not in (tokenize.COMMENT, tokenize.NL):
                    prev = tok.type
        except (tokenize.TokenError, IndentationError, SyntaxError):
            return dict(enumerate(text.splitlines(), 1))
        return code
    if path.endswith((".cpp", ".hpp", ".h")):
        text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
        return {n: re.sub(r"//.*", "", l) for n, l in enumerate(text.splitlines(), 1)}
    return {n: re.sub(r"#.*", "", l) for n, l in enumerate(text.splitlines(), 1)}


def refs(pattern: str, ref: str | None) -> tuple[list, list]:
    """([(file, line)] of code lines matching ``pattern`` that main does not have, [(file, line)] of those under
    FRAMEWORK) (module docstring)."""
    base = _base(ref)
    args = ["grep", "-n", "-I"] + ([] if ref else ["--untracked"]) + ["-E", "-e", pattern] + ([ref] if ref else [])
    r = subprocess.run(["git", *args, "--", *CODE], cwd=REPO, capture_output=True, text=True)
    assert r.returncode in (0, 1), f"git grep: {r.stderr.strip()[:300]}"  # (1: no match)
    out = r.stdout
    hits, framework, texts = [], [], {}
    rx = re.compile(pattern)
    for l in out.splitlines():
        if ref and l.startswith(ref + ":"):
            l = l[len(ref) + 1 :]
        f, _, rest = l.partition(":")
        num, _, text = rest.partition(":")
        if NOT_CODE.search(f) or f == SELF or _in_main(base, f, text):
            continue
        if f not in texts:
            if ref:
                body = subprocess.run(["git", "show", f"{ref}:{f}"], cwd=REPO, capture_output=True, text=True).stdout
            else:
                body = (REPO / f).read_text(errors="replace") if (REPO / f).exists() else ""
            texts[f] = _code_lines(body, f)
        if not rx.search(texts[f].get(int(num), "")):
            continue  # (a comment or a docstring)
        (framework if f.startswith(FRAMEWORK) else hits).append((f, text.strip()[:160]))
    return hits, framework


# ------------------------------------------------------------------------------------------------ the test
def test_tree_imports():
    names, skipped = modules()
    res = import_all(names)
    errors = [(n, e) for n, e, miss in res if e and not _third_party(miss)]
    third = sorted({(n, miss) for n, e, miss in res if e and _third_party(miss)})
    print(
        f"TREE: {len(names)} modules imported, {len(errors)} errors, {len(third)} third-party missing, {len(skipped)} skipped"
    )
    for f, why in skipped:
        print(f"TREE skipped {f}: {why}")
    for n, miss in third:
        print(f"TREE third-party {n}: {miss}")
    for n, e in sorted(errors):
        print(f"TREE ERROR {n}: {e}")
    metrics.record("tree_import_errors", len(errors))
    metrics.record("tree_modules", len(names))

    branch = _git("rev-parse", "--abbrev-ref", "HEAD").strip()
    have_mb = _git("rev-parse", "--verify", "-q", MB_REF, check=False).strip()
    found = {}
    for tag, pat in (("prepared_program_refs", PREPARED), ("dead_moe_refs", DEAD)):
        for side, ref in (("bt", None), ("mb", MB_REF if have_mb else None)):
            if side == "mb" and not have_mb:
                continue
            hits, framework = refs(pat, ref)
            found[f"{tag}_{side}"] = hits
            metrics.record(f"{tag}_{side}", len(hits))
            print(f"REFS {tag}_{side} ({'working tree' if ref is None else ref}): {len(hits)}")
            for f, t in hits[:40]:
                print(f"REFS   {f}: {t}")
            for f, t in framework:
                print(f"REFS   (framework, not counted) {f}: {t}")
    for side, ref in (("bt", None), ("mb", MB_REF if have_mb else None)):
        if side == "bt" or have_mb:
            kept, _ = refs(KEPT_FORKS, ref)
            print(f"REFS kept forks other models import ({side}, not counted): {len(kept)} code lines")

    if branch != MB_REF:  # 3. the model_bringup record after its cleanup
        mismatch, compared = 0, 0
        cl1, p9 = CROSS / "mb_cl1_5120.json", CROSS / "mb_p9_5120.json"
        if not cl1.exists() or not p9.exists():
            print(f"CL1_MB: missing {cl1 if not cl1.exists() else p9}")
            mismatch = 1
        else:
            a, b = json.loads(cl1.read_text()), json.loads(p9.read_text())
            tip = _git("rev-parse", MB_REF).strip() if have_mb else ""
            if a.get("branch") != MB_REF or a.get("head") != tip:
                print(f"CL1_MB: record of {a.get('branch')} {a.get('head')}, the tip is {MB_REF} {tip}")
                mismatch += 1
            ea, eb = a.get("entries", {}), b.get("entries", {})
            bad = [k for k in eb if k not in ea or ea[k]["sha256"] != eb[k]["sha256"]]
            compared = sum(1 for k in eb if k in ea)
            mismatch += len(bad)
            print(
                f"CL1_MB: {cl1.name} ({a.get('branch')} {str(a.get('head'))[:12]}, chunk {a.get('chunk')}) vs {p9.name}: "
                f"{len(bad)} of {len(eb)} entries differ or are missing ({bad[:6]}); repeat mismatch "
                f"{len(a.get('repeat_mismatch', []))}"
            )
            mismatch += len(a.get("repeat_mismatch", []))
        metrics.record("cl1_mb_mismatch", mismatch)
        metrics.record("cl1_mb_compared", compared)

    assert not errors, f"{len(errors)} modules fail to import: {errors[:5]}"
    bad = {k: len(v) for k, v in found.items() if v}
    assert not bad, f"references left: {bad}"
