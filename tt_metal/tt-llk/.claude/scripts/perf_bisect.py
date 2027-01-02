# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Find the commit that made LLK perf unstable across CI cards.

The question is not "did this commit get slower". It is "does this commit give
the same numbers twice". So every measurement compares **two CI runs of the same
commit** against each other. Nothing is ever compared across commits, which is
why a month of CSV schema drift cannot confuse the result.

Each CI run lands on fresh ephemeral cards, so a point that disagrees between the
two runs is one the hardware does not reproduce. That is the signal.

    # one commit, two runs, report the fires
    perf_bisect.py measure 80ec10ab611

    # drive the whole search between a known-good and a known-bad commit
    perf_bisect.py bisect --good 80ec10ab611 --bad 143e28aa7a6

`measure` is idempotent per commit: results land in --state (default
`perf_bisect_state.json`) and are reused, so an interrupted bisect resumes
without re-measuring anything.

Requires `gh`, authenticated, with push access. Measuring a commit pushes a
`perf-bisect/<short-sha>` branch, because workflow_dispatch needs a ref. Use
the `cleanup` action to delete those when you are done.
"""

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import zipfile

REPO = "tenstorrent/tt-metal"
WORKFLOW = "llk-perf.yaml"
BRANCH_PREFIX = "perf-bisect/"

# The default rule of perf/regression_compare.py. The CI gates' own thresholds are
# in perf/gate_policy.json.
THRESHOLD = 0.02
MIN_CYCLES = 30.0

# Every perf-relevant path. A kernel's instruction placement can change from any
# of these, and the CI image is built from the tree, so the toolchain is covered
# by bisecting the tree itself.
PERF_PATHS = [
    "tt_metal/tt-llk",
    "tt_metal/hw/ckernels",
    "tt_metal/hw/inc",
    "tt_metal/hostdevcommon",
    "tt_metal/sfpi-info.sh",
    "tt_metal/sfpi-version",
]

# Below this, a difference between two commits is background, not a change.
MIN_SEPARATION = 50

POLL_SECONDS = 60
RUN_TIMEOUT_SECONDS = 3 * 60 * 60


def sh(*args, check=True, capture=True):
    r = subprocess.run(args, text=True, capture_output=capture)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)}\n{r.stderr or r.stdout}")
    return (r.stdout or "").strip()


def git(*args, **kw):
    return sh("git", *args, **kw)


def short(sha):
    return sha[:11]


# --- state ------------------------------------------------------------------


def load_state(path):
    p = pathlib.Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(path, state):
    pathlib.Path(path).write_text(json.dumps(state, indent=2, sort_keys=True))


# --- dispatching ------------------------------------------------------------


def dispatch_inputs(sha, arch="blackhole", sol=False):
    """The dispatch inputs this commit's workflow actually declares.

    The form has grown over time — `upload-to-warehouse` and `pipeline` are
    recent — so passing today's set to an older commit is rejected.
    """
    import yaml

    text = git("show", f"{sha}:.github/workflows/{WORKFLOW}")
    spec = yaml.safe_load(text)
    on = spec.get(True) or spec.get("on") or {}
    declared = set((on.get("workflow_dispatch") or {}).get("inputs") or {})

    wanted = {
        "architecture": arch,
        "speed-of-light": "true" if sol else "false",
        "upload-to-warehouse": "false",
        "pipeline": "",
    }
    return {k: v for k, v in wanted.items() if k in declared and v != ""}


RUNNER_SCRIPTS = [
    "tt_metal/tt-llk/tests/run_llk_perf_blackhole.sh",
    "tt_metal/tt-llk/tests/run_llk_perf_wormhole.sh",
]


PYTEST_INI = "tt_metal/tt-llk/tests/python_tests/pytest.ini"
PERF_CORE = "tt_metal/tt-llk/tests/python_tests/helpers/perf/core.py"
PROFILER = "tt_metal/tt-llk/tests/python_tests/helpers/profiler.py"
WIDE_SCHEMA = "tt_metal/tt-llk/tests/python_tests/helpers/perf/wide_schema.py"
LLK_PLUGIN = "tt_metal/tt-llk/tests/python_tests/helpers/llk_pytest_plugin.py"


def patch_maxschedchunk(body, value):
    """Set xdist's scheduling chunk, which decides each worker's test sequence."""
    import re

    new, n = re.subn(r"--maxschedchunk=\d+", f"--maxschedchunk={value}", body)
    if not n:
        raise RuntimeError("no --maxschedchunk in pytest.ini to patch")
    return new


def patch_stable_groups(sha, count, env):
    """Group every test by a stable hash of its node id, for --dist loadgroup.

    The call becomes the first line of the hook's body. Since #59022 the hook is
    a wrapper, and xdist reads the markers inside its `yield`, so a call placed
    after the `yield` would be too late: --dist loadgroup would silently schedule
    one test at a time instead.
    """
    import re

    helper = (
        "def _stable_xdist_groups(config, items):\n"
        '    """Assign every test to a group from a stable hash of its node id.\n'
        "\n"
        "    With --dist loadgroup a group is scheduled as one unit to one worker,\n"
        "    so every test in it has the same predecessors in every run. crc32 and\n"
        "    not hash(): each xdist worker is its own process and Python randomises\n"
        "    str hashing per process, so hash() would give the workers different\n"
        "    assignments and no determinism at all. The count matches the worker\n"
        "    count, so each worker takes exactly one group.\n"
        '    """\n'
        "    import zlib\n"
        "\n"
        '    count = int(os.environ.get("PERF_STABLE_GROUPS", "0"))\n'
        "    if count <= 0:\n"
        "        return\n"
        "    for item in items:\n"
        "        bucket = zlib.crc32(item.nodeid.encode()) % count\n"
        '        item.add_marker(pytest.mark.xdist_group(f"perfgrp{bucket}"))\n'
        "\n"
        "\n"
    )

    body = git("show", f"{sha}:{LLK_PLUGIN}")
    # The decorator is part of the match, so the helper lands above it.
    body, n = re.subn(
        r"^(?:@pytest\.hookimpl\([^\n]*\)\n)?"
        r"def pytest_collection_modifyitems\(config, items\):\n",
        lambda m: helper + m.group(0) + "    _stable_xdist_groups(config, items)\n",
        body,
        flags=re.MULTILINE,
    )
    if n != 1:
        raise RuntimeError(f"llk_pytest_plugin: {n} collection hooks found, not 1")

    # The defect this replaces was a definition with no call, which fails
    # silently. Check both halves, and that the marker is really applied.
    for needed in (
        "def _stable_xdist_groups(config, items):",
        "    _stable_xdist_groups(config, items)",
        "item.add_marker(pytest.mark.xdist_group(",
    ):
        if needed not in body:
            raise RuntimeError(f"stable-groups patch incomplete: missing {needed!r}")

    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        input=body,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    mode = git("ls-tree", sha, "--", LLK_PLUGIN).split()[0]
    subprocess.run(
        ["git", "update-index", "--cacheinfo", f"{mode},{blob},{LLK_PLUGIN}"],
        env=env,
        check=True,
        capture_output=True,
    )
    return f"stable_groups={count} (helper defined AND called)"


def patch_run_count(sha, count, env):
    """Measure each point `count` times and also record the minimum.

    Interference from neighbouring cores can only add cycles to a measurement,
    so min() over several executions is the aggregation that should survive it
    where mean() does not.

    Three edits across two files. core.run() takes its repeat count from the
    environment so the runner can set it without touching every call site;
    _stats_timings gains min() in BOTH the aggregation and the column names it
    builds by hand, which have to stay the same length or pandas raises.
    """
    edits = {
        PERF_CORE: [
            (
                "def run(self, perf_report: PerfReport, run_count=1):",
                "def run(self, perf_report: PerfReport, run_count=None):\n"
                '        run_count = run_count or int(os.environ.get("PERF_RUN_COUNT", "1"))',
            )
        ],
        PROFILER: [
            ('.agg(["mean", "std"])', '.agg(["mean", "std", "min"])'),
            ("for stat in (MEAN, STD)]", 'for stat in (MEAN, STD, "min")]'),
        ],
        # Rule 1 of the perf infra: a CSV column that is not in DB_SCHEMA is
        # dropped, and the run fails the schema gate. Declare the min() columns
        # at both sites that enumerate the timing statistics.
        WIDE_SCHEMA: [
            ("    for kind in (MEAN, STD)\n", '    for kind in (MEAN, STD, "min")\n'),
            (
                "    for base in (metric, stat_column(metric, MEAN), stat_column(metric, STD))",
                "    for base in (\n"
                "        metric,\n"
                "        stat_column(metric, MEAN),\n"
                "        stat_column(metric, STD),\n"
                '        stat_column(metric, "min"),\n'
                "    )",
            ),
        ],
    }

    for path, changes in edits.items():
        body = git("show", f"{sha}:{path}")
        for old, new in changes:
            if old not in body:
                raise RuntimeError(f"{path}: cannot find {old[:40]!r}")
            body = body.replace(old, new, 1)
        blob = subprocess.run(
            ["git", "hash-object", "-w", "--stdin"],
            input=body,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        mode = git("ls-tree", sha, "--", path).split()[0]
        subprocess.run(
            ["git", "update-index", "--cacheinfo", f"{mode},{blob},{path}"],
            env=env,
            check=True,
            capture_output=True,
        )
    return f"run_count={count}, min() recorded"


def patch_run_types(sha, names, env):
    """Measure only the named run types, e.g. `L1_TO_L1`, on a commit whose
    harness has no LLK_PERF_RUN_TYPES knob (patch_runner sets it on the others).

    The filter goes straight into PerfConfig: its run configs keep only the named
    types, and a test left with none is skipped rather than measured with an
    empty list.
    """
    wanted = sorted({n.strip() for n in names.split(",") if n.strip()})
    edits = [
        (
            "            for run_type in run_types\n        ]",
            f"            for run_type in run_types\n            if run_type.name in {set(wanted)!r}\n        ]",
        ),
        (
            "    def run(self, perf_report: PerfReport, run_count=1):\n",
            "    def run(self, perf_report: PerfReport, run_count=1):\n"
            "        if not self.run_configs:\n"
            f'            pytest.skip("bisect: none of {wanted} in this test")\n',
        ),
    ]
    body = git("show", f"{sha}:{PERF_CORE}")
    for old, new in edits:
        if body.count(old) != 1:
            raise RuntimeError(f"{PERF_CORE}: anchor not unique: {old[:40]!r}")
        body = body.replace(old, new, 1)
    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        input=body,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    mode = git("ls-tree", sha, "--", PERF_CORE).split()[0]
    subprocess.run(
        ["git", "update-index", "--cacheinfo", f"{mode},{blob},{PERF_CORE}"],
        env=env,
        check=True,
        capture_output=True,
    )
    return f"run_types={','.join(wanted)}"


def apply_commit_files(sha, apply_ref, env):
    """Put `apply_ref`'s version of the files it changed onto `sha`'s tree.

    A cherry-pick without the merge machinery, and safe because it refuses to
    guess: every file must be identical in `sha` and in `apply_ref`'s parent, so
    substituting the blob reproduces the change exactly. A file that moved
    underneath the change is reported rather than silently reverted.
    """
    parent = git("rev-parse", f"{apply_ref}^")
    files = [
        f for f in git("show", apply_ref, "--name-only", "--format=").split("\n") if f
    ]
    drifted = [
        f
        for f in files
        if git("rev-parse", f"{sha}:{f}") != git("rev-parse", f"{parent}:{f}")
    ]
    if drifted:
        raise RuntimeError(
            f"{short(apply_ref)} cannot be applied cleanly to {short(sha)}; these "
            f"files changed underneath it: {drifted}"
        )
    for f in files:
        blob = git("rev-parse", f"{apply_ref}:{f}")
        mode = git("ls-tree", apply_ref, "--", f).split()[0]
        subprocess.run(
            ["git", "update-index", "--cacheinfo", f"{mode},{blob},{f}"],
            env=env,
            check=True,
            capture_output=True,
        )
    return f"{len(files)} file(s) from {short(apply_ref)}"


def patch_runner(
    body,
    *,
    workers=None,
    test_filter=None,
    split_into=None,
    slice_group=1,
    run_count=None,
    dist=None,
    stable_groups=None,
    run_types=None,
):
    """Reshape one perf runner script for a controlled experiment.

    `workers` sets -n on both passes; 1 means a single xdist worker, so a single
    Tensix with no neighbours running concurrently. `test_filter` adds -k, and
    `split_into` replaces the shard split so group 1 is a small slice of what the
    filter selected — the other groups exit immediately, leaving exactly one card
    doing exactly one sequence.
    """
    import re

    if stable_groups is not None:
        # Set on the consumer invocation alone. Exported for the whole script it
        # would also group the producer, which builds ELFs on the CPU and never
        # touches a Tensix -- pure cost, no benefit.
        body = body.replace(
            "pytest $PYTEST_RUN_EXTRA",
            f"PERF_STABLE_GROUPS={stable_groups} pytest $PYTEST_RUN_EXTRA",
            1,
        )
        # xdist appends the group to the consumer's node ids, so the consumer
        # would find no recorded durations and split differently from the
        # producer. Without the file both passes split by the module cost table.
        body = body.replace(
            "mkdir -p perf_data",
            "export LLK_SPLIT_DURATIONS=\nmkdir -p perf_data",
            1,
        )
    if dist is not None:
        # LoadScheduling hands the next chunk to whoever is free, so the partition
        # moves with worker timing. A scope-based mode assigns whole files, and
        # with 12 modules over 15 workers each module starts on its own worker --
        # so a test's predecessors are the same in every run.
        # Consumer only, for the same reason.
        # Since #57015 the runner already passes `--dist loadgroup`. pytest keeps
        # the last --dist it sees, so an inserted one would lose: replace it.
        body, n = re.subn(
            r"--compile-consumer --dist \S+",
            f"--compile-consumer --dist {dist}",
            body,
            count=1,
        )
        if n == 0:
            body = body.replace(
                "--compile-consumer", f"--compile-consumer --dist {dist}", 1
            )
        if body.count("--dist ") != 1:
            raise RuntimeError(
                f"runner: expected one --dist after patching, got:\n{body}"
            )
    if run_count is not None:
        body = body.replace(
            "mkdir -p perf_data",
            f"export PERF_RUN_COUNT={run_count}\nmkdir -p perf_data",
            1,
        )
    if run_types is not None:
        # The workflow sets this too, so it has to be overridden here. Commits
        # without the knob ignore it and get patch_run_types instead.
        body = body.replace(
            "mkdir -p perf_data",
            f'export LLK_PERF_RUN_TYPES="{run_types}"\nmkdir -p perf_data',
            1,
        )
    if workers is not None:
        # Since #61361 the compile pass takes its count from $COMPILE_WORKERS.
        body, n = re.subn(r'-n (?:\d+|"\$COMPILE_WORKERS")', f"-n {workers}", body)
        if n != 2:
            raise RuntimeError(f"runner: expected -n on 2 passes, patched {n}")
    if test_filter is not None:
        body = body.replace(
            '-m "perf and not accuracy"',
            f'-m "perf and not accuracy" -k "{test_filter}"',
        )
        body = body.replace(
            '-m "$PYTEST_MARK_EXPR"',
            f'-m "$PYTEST_MARK_EXPR" -k "{test_filter}"',
        )
    if split_into is not None:
        body = body.replace(
            '--splits "$N_GROUPS" --group "$GROUP"',
            f"--splits {split_into} --group {slice_group}",
        )
        body = body.replace(
            '--perf-splits "$N_GROUPS" --perf-group "$GROUP"',
            f"--perf-splits {split_into} --perf-group {slice_group}",
        )
        marker = "mkdir -p perf_data"
        guard = (
            'if [ "${GROUP}" != "1" ]; then\n'
            '  echo "experiment: only group 1 measures; this group exits."\n'
            "  exit 0\n"
            "fi\n" + marker
        )
        body = body.replace(marker, guard, 1)
    return body


def force_non_sol(
    sha,
    maxschedchunk=None,
    apply_ref=None,
    runner_opts=None,
    run_count=None,
    sol=False,
):
    """A commit on top of `sha` whose perf runners measure with SoL off.

    Speed of light cannot be turned off from a dispatch on older commits: before
    2026-08-25 the runner hardcodes `--speed-of-light`, and the SPEED_OF_LIGHT
    env knob that today's input drives did not exist. Bisecting without this
    patch measures SoL at one end and non-SoL at the other, which is a mode
    change, not a code change.

    Returns ``(commit, {path: mechanism})``.
    """
    # One index per process: arms run in parallel, and a shared index lets one
    # arm's read-tree collide with another's.
    env = dict(
        os.environ,
        GIT_INDEX_FILE=os.path.abspath(f".perf_bisect_index.{os.getpid()}"),
    )
    if os.path.exists(env["GIT_INDEX_FILE"]):
        os.remove(env["GIT_INDEX_FILE"])
    subprocess.run(["git", "read-tree", sha], env=env, check=True, capture_output=True)

    how = {}
    stable_groups = runner_opts.get("stable_groups") if runner_opts else None
    if stable_groups:
        how["stable_groups"] = patch_stable_groups(sha, stable_groups, env)
    if run_count is None and runner_opts:
        run_count = runner_opts.get("run_count")
    if run_count is not None:
        how["run_count"] = patch_run_count(sha, run_count, env)
    run_types = runner_opts.get("run_types") if runner_opts else None
    if run_types and "LLK_PERF_RUN_TYPES" in git("show", f"{sha}:{PERF_CORE}"):
        how["run_types"] = f"LLK_PERF_RUN_TYPES={run_types}"
    elif run_types:
        if run_count is not None:
            raise RuntimeError("--run-types and --run-count both patch core.py")
        how["run_types"] = patch_run_types(sha, run_types, env)
    if apply_ref:
        how["apply"] = apply_commit_files(sha, apply_ref, env)
    if maxschedchunk is not None:
        body = git("show", f"{sha}:{PYTEST_INI}")
        patched = patch_maxschedchunk(body, maxschedchunk)
        r = subprocess.run(
            ["git", "hash-object", "-w", "--stdin"],
            input=patched,
            text=True,
            capture_output=True,
            check=True,
        )
        mode = git("ls-tree", sha, "--", PYTEST_INI).split()[0]
        subprocess.run(
            [
                "git",
                "update-index",
                "--cacheinfo",
                f"{mode},{r.stdout.strip()},{PYTEST_INI}",
            ],
            env=env,
            check=True,
            capture_output=True,
        )
        how[PYTEST_INI] = f"maxschedchunk={maxschedchunk}"

    for path in RUNNER_SCRIPTS:
        try:
            body = git("show", f"{sha}:{path}")
        except RuntimeError:
            continue  # the script postdates this commit
        if runner_opts:
            body = patch_runner(body, **runner_opts)
            how[path + ":runner"] = ", ".join(
                f"{k}={v}" for k, v in runner_opts.items() if v is not None
            )
        if sol:
            # Wanted ON: leave the runner's own setting alone and let the
            # dispatch input drive it. assert_sol() checks the data agrees.
            patched = body
            how[path] = "sol-kept"
        elif "SPEED_OF_LIGHT:-true" in body:
            patched = body.replace("SPEED_OF_LIGHT:-true", "SPEED_OF_LIGHT:-false")
            how[path] = "env-default"
        elif "--speed-of-light" in body:
            patched = body.replace(" --speed-of-light", "")
            how[path] = "flag-removed"
        elif runner_opts:
            patched = body
            how[path] = "sol-already-off"
        else:
            how[path] = "already-off"
            continue
        if not sol and "--speed-of-light" in patched.replace(
            "SPEED_OF_LIGHT_ARGS=(--speed-of-light)", ""
        ):
            raise RuntimeError(f"{path}: a --speed-of-light survived the patch")

        r = subprocess.run(
            ["git", "hash-object", "-w", "--stdin"],
            input=patched + ("" if body.endswith("\n") else ""),
            text=True,
            capture_output=True,
            check=True,
        )
        blob = r.stdout.strip()
        mode = git("ls-tree", sha, "--", path).split()[0]
        subprocess.run(
            ["git", "update-index", "--cacheinfo", f"{mode},{blob},{path}"],
            env=env,
            check=True,
            capture_output=True,
        )

    tree = subprocess.run(
        ["git", "write-tree"], env=env, check=True, capture_output=True, text=True
    ).stdout.strip()
    commit = subprocess.run(
        [
            "git",
            "commit-tree",
            tree,
            "-p",
            sha,
            "-m",
            "bisect: measure with speed of light off",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        # commit-tree needs an identity even for a throwaway commit
        # (the bisect branches are deleted by `cleanup`).
    ).stdout.strip()
    os.remove(env["GIT_INDEX_FILE"])
    return commit, how


def runner_opts_of(args):
    opts = {
        "workers": getattr(args, "workers", None),
        "test_filter": getattr(args, "test_filter", None),
        "split_into": getattr(args, "split_into", None),
        "run_count": getattr(args, "run_count", None),
        "dist": getattr(args, "dist", None),
        "stable_groups": getattr(args, "stable_groups", None),
        "run_types": getattr(args, "run_types", None),
    }
    if not any(v is not None for v in opts.values()):
        return None
    opts["slice_group"] = getattr(args, "slice_group", None) or 1
    return opts


def variant_key(sha, args):
    """Cache key. A variant must not overwrite the plain measurement of a commit."""
    key = short(sha)
    if getattr(args, "apply", None):
        key += f"+{short(git('rev-parse', args.apply))}"
    if getattr(args, "maxschedchunk", None) is not None:
        key += f"+chunk{args.maxschedchunk}"
    tag = getattr(args, "tag", None)
    if tag:
        key += f"+{tag}"
    if getattr(args, "sol", False):
        key += "+sol"
    arch = getattr(args, "arch", None)
    if arch and arch != "blackhole":
        key += f"+{arch[:2]}"
    for name, tag in (
        ("workers", "n"),
        ("split_into", "s"),
        ("slice_group", "g"),
        ("run_count", "rc"),
        ("dist", "d"),
        ("stable_groups", "sg"),
        ("run_types", "rt"),
        ("test_filter", "k"),
    ):
        v = getattr(args, name, None)
        if v is not None:
            v = str(v).replace("/", "_").replace(" ", "")[:20]
            key += f"+{tag}{v}"
    return key


def push_branch(
    sha,
    index,
    maxschedchunk=None,
    apply_ref=None,
    runner_opts=None,
    arch=None,
    tag=None,
    sol=False,
):
    """One branch per run, because the workflow cancels its own concurrency group.

    llk-perf.yaml sets `group: <workflow>-<arch>-<github.ref>` with
    cancel-in-progress. Two dispatches of the same commit on the same branch
    therefore share a group, and the second kills the first. Different branch,
    different group, and the two runs proceed in parallel.
    """
    suffix = "" if maxschedchunk is None else f"-c{maxschedchunk}"
    if sol:
        suffix += "-sol"
    if arch and arch != "blackhole":
        suffix = f"-{arch[:2]}{suffix}"
    if tag:
        suffix += f"-{tag}"
    if apply_ref:
        suffix = f"-{short(git('rev-parse', apply_ref))[:7]}{suffix}"
    if runner_opts:
        # Name the variant, or a single-core run overwrites the 15-worker one.
        for tag, key in (
            ("n", "workers"),
            ("s", "split_into"),
            ("g", "slice_group"),
            ("rc", "run_count"),
            ("d", "dist"),
            ("sg", "stable_groups"),
            ("rt", "run_types"),
        ):
            if runner_opts.get(key) is not None:
                suffix += f"-{tag}{runner_opts[key]}"
    branch = f"{BRANCH_PREFIX}{short(sha)}{suffix}-r{index}"
    head, _ = force_non_sol(sha, maxschedchunk, apply_ref, runner_opts, sol=sol)
    git("push", "--force", f"git@github.com:{REPO}.git", f"{head}:refs/heads/{branch}")
    return branch


def runs_on(branch):
    out = sh(
        "gh",
        "run",
        "list",
        "--repo",
        REPO,
        "--workflow",
        WORKFLOW,
        "--branch",
        branch,
        "--limit",
        "20",
        "--json",
        "databaseId,status,conclusion,createdAt",
    )
    return json.loads(out or "[]")


def start_runs(sha, count, args_ns=None):
    """Dispatch one run per branch and return their ids."""
    sol = bool(getattr(args_ns, "sol", False))
    inputs = dispatch_inputs(
        sha, getattr(args_ns, "arch", None) or "blackhole", sol=sol
    )
    print(f"  dispatch inputs: {inputs}")
    ids = []
    for i in range(1, count + 1):
        branch = push_branch(
            sha,
            i,
            getattr(args_ns, "maxschedchunk", None),
            getattr(args_ns, "apply", None),
            runner_opts_of(args_ns) if args_ns else None,
            getattr(args_ns, "arch", None) if args_ns else None,
            getattr(args_ns, "tag", None) if args_ns else None,
            sol,
        )
        before = {r["databaseId"] for r in runs_on(branch)}
        args = ["gh", "workflow", "run", WORKFLOW, "--repo", REPO, "--ref", branch]
        for k, v in inputs.items():
            args += ["-f", f"{k}={v}"]
        sh(*args)

        deadline = time.time() + 300
        while time.time() < deadline:
            new = [r for r in runs_on(branch) if r["databaseId"] not in before]
            if new:
                rid = new[0]["databaseId"]
                ids.append(rid)
                print(f"  run {i}/{count}: {rid} on {branch}")
                break
            time.sleep(10)
        else:
            raise RuntimeError(f"no run appeared for {branch}")
    return ids


def run_view(run_id, fields):
    """Ask GitHub about a run, tolerating a blip.

    A poll loop that dies on one i/o timeout throws away however many hours of
    card time are already in flight, so a transient failure returns None and the
    caller tries again on the next tick.
    """
    for attempt in range(4):
        try:
            return json.loads(
                sh("gh", "run", "view", str(run_id), "--repo", REPO, "--json", fields)
            )
        except RuntimeError as err:
            print(f"  (transient {attempt + 1}/4: {str(err).splitlines()[-1][:70]})")
            time.sleep(10)
    return None


def run_conclusion(run_id):
    info = run_view(run_id, "conclusion")
    return info["conclusion"] if info else None


def wait_for(run_ids):
    """Block until every run finishes. Returns {run_id: conclusion}.

    The conclusions come from the same observation that saw the run complete. An
    earlier version re-queried afterwards, and a transient failure on that second
    query read as "did not succeed" -- discarding two runs that had both passed.
    """
    conclusions = {}
    deadline = time.time() + RUN_TIMEOUT_SECONDS
    pending = set(run_ids)
    while pending and time.time() < deadline:
        for rid in sorted(pending):
            info = run_view(rid, "status,conclusion")
            if info and info["status"] == "completed":
                print(f"  run {rid}: {info['conclusion']}")
                conclusions[rid] = info["conclusion"]
                pending.discard(rid)
        if pending:
            time.sleep(POLL_SECONDS)
    if pending:
        raise RuntimeError(f"timed out waiting for {sorted(pending)}")
    return conclusions


# --- artifacts --------------------------------------------------------------


def fetch_perf_data(run_id, dest):
    """Download a run's perf artifacts, flattening the two layouts it may use.

    Before 2026-08-26 a shard published `perf_data-<arch>-<group>.zip`; after, a
    directory tree. Both end up as CSVs under `dest`.
    """
    dest = pathlib.Path(dest)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    # Downloading tens of MB over several artifacts is the longest network call
    # in a measurement, so it is the likeliest to blip -- and losing it discards
    # a run that already cost an hour of cards.
    for attempt in range(4):
        try:
            sh(
                "gh",
                "run",
                "download",
                str(run_id),
                "--repo",
                REPO,
                "--pattern",
                "perf-data-*",
                "-D",
                str(dest),
            )
            break
        except RuntimeError as err:
            if attempt == 3:
                raise
            print(
                f"  (download retry {attempt + 1}/3: {str(err).splitlines()[-1][:60]})"
            )
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True, exist_ok=True)
            time.sleep(15)

    for zpath in list(dest.rglob("*.zip")):
        with zipfile.ZipFile(zpath) as z:
            z.extractall(zpath.parent / zpath.stem)
        zpath.unlink()

    csvs = [p for p in dest.rglob("*.csv") if not p.name.endswith(".post.csv")]
    print(f"  run {run_id}: {len(csvs)} CSV(s)")
    return csvs


def assert_non_sol(*roots, sol=False):
    """Refuse to draw a verdict on runs that measured speed of light.

    The setting is recorded per row, so the data itself says what was measured.
    Reading it back is the only check that survives a workflow whose inputs mean
    something different at one end of the range than the other.
    """
    import pandas as pd

    # Side-channel CSVs an experiment may leave beside the perf data. They are
    # not perf reports and have no speed_of_light column.
    NOT_PERF = {"telemetry.csv", "diagnostic.csv"}
    seen = set()
    checked = 0
    for root in roots:
        for f in pathlib.Path(root).rglob("*.csv"):
            if f.name.endswith(".post.csv") or f.name in NOT_PERF:
                continue
            df = pd.read_csv(f, low_memory=False)
            if "speed_of_light" not in df.columns:
                raise RuntimeError(f"{f}: no speed_of_light column to check")
            seen.update(df["speed_of_light"].astype(str).unique())
            checked += 1
    if not checked:
        raise RuntimeError("no perf CSV carried a speed_of_light column to check")
    want = "True" if sol else "False"
    if seen != {want}:
        raise RuntimeError(
            f"runs measured speed_of_light={sorted(seen)}, expected {want} only. "
            "The requested speed-of-light mode did not take at this commit."
        )
    print(f"  speed_of_light: {want} in every row")


# --- the verdict ------------------------------------------------------------


def without_min_columns(root, dest):
    """Copy a side's CSVs without the min() columns --run-count adds.

    The compare knows mean() and std() only and would take min() for part of a
    point's identity, so every point whose min() moved would match nothing.
    """
    import pandas as pd

    shutil.rmtree(dest, ignore_errors=True)
    for f in pathlib.Path(root).rglob("*.csv"):
        out = dest / f.relative_to(root)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(f, low_memory=False)
        df.loc[:, ~df.columns.str.startswith("min(")].to_csv(out, index=False)
    return dest


def compare(module, left, right, out_dir):
    """Run the gate's own compare over every run type, fires broken out by type."""
    import pandas as pd

    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "report.md"
    points = out_dir / "report.points.csv"
    points.unlink(missing_ok=True)  # never read an earlier compare's points
    r = subprocess.run(
        [
            sys.executable,
            str(module),
            "--baseline",
            f"{left}/**/*.csv",
            "--current",
            f"{right}/**/*.csv",
            "--threshold",
            str(THRESHOLD),
            "--min-cycles",
            str(MIN_CYCLES),
            "--report",
            str(report),
        ],
        capture_output=True,
        text=True,
    )
    if not points.exists():
        raise RuntimeError(f"no points written:\n{(r.stderr or r.stdout)[-2000:]}")

    df = pd.read_csv(points, low_memory=False)
    fired = (df["delta_pct"].abs() > THRESHOLD * 100) & (
        df["delta_cycles"].abs() > MIN_CYCLES
    )
    by_type = {}
    for run_type, group in df.groupby("run_type"):
        mask = fired.loc[group.index]
        by_type[str(run_type)] = {
            "points": int(len(group)),
            "fires": int(mask.sum()),
        }
    return {"points": int(len(df)), "fires": int(fired.sum()), "by_run_type": by_type}


def compare_module(ref, work_dir="."):
    """The compare script, taken from one fixed ref so the rule never varies.

    Written under the work directory, never the tree, so a bisect run leaves no
    stray file next to the sources it is measuring. The script finds the schema
    catalog relative to itself, so both keep their places under tt-llk.
    """
    root = pathlib.Path(work_dir) / "compare_module"
    target = root / "perf/regression_compare.py"
    catalog = "tests/python_tests/helpers/perf/test_schemas.py"
    for p in (target, root / catalog):
        p.parent.mkdir(parents=True, exist_ok=True)
    try:
        (root / catalog).write_text(git("show", f"{ref}:tt_metal/tt-llk/{catalog}"))
    except RuntimeError:
        pass  # a ref from before the catalog has a script that does not read it
    for path in (
        "tt_metal/tt-llk/perf/regression_compare.py",
        "tt_metal/tt-llk/.claude/scripts/perf_regression_compare.py",
    ):
        try:
            target.write_text(git("show", f"{ref}:{path}"))
            return target
        except RuntimeError:
            continue
    raise RuntimeError(f"no compare module at {ref}")


# --- one commit -------------------------------------------------------------


# Jobs that say nothing about the measurement. "Report status" posts to Slack and
# fails whenever the bot token is missing, which turns a clean run red.
NON_MEASURING_JOBS = {"Report status", "LLK perf summary"}


def only_reporting_failed(run_id):
    """True when a run's only failing jobs are the ones that just report."""
    out = sh(
        "gh", "run", "view", str(run_id), "--repo", REPO, "--json", "jobs", check=False
    )
    try:
        jobs = json.loads(out or "{}").get("jobs", [])
    except json.JSONDecodeError:
        return False
    failed = [j["name"] for j in jobs if j.get("conclusion") == "failure"]
    if not failed:
        return False
    return all(name in NON_MEASURING_JOBS for name in failed)


def measure(sha, args, state):
    key = variant_key(sha, args)
    if key in state and not args.refresh:
        print(f"{key}: cached -> {state[key]['fires']} fires")
        return state[key]

    subject = git("log", "-1", "--format=%s", sha)[:70]
    print(
        f"\n=== {key}  {git('log', '-1', '--format=%ad', '--date=short', sha)}  {subject}"
    )

    # Before the dispatch: a bad --compare-ref must not cost two CI runs.
    module = compare_module(args.compare_ref, args.work_dir)

    run_ids = [int(r) for r in args.use_runs.split(",")] if args.use_runs else None
    if run_ids:
        print(f"  reusing run ids: {run_ids}")
    else:
        run_ids = start_runs(sha, args.runs, args)
    conclusions = wait_for(run_ids)

    bad = [
        r
        for r in run_ids
        if conclusions.get(r) != "success" and not only_reporting_failed(r)
    ]
    if bad:
        raise RuntimeError(
            f"run(s) {bad} did not succeed; a measurement needs two clean runs"
        )

    work = pathlib.Path(args.work_dir) / key.replace("+", "_")
    sides = []
    for i, rid in enumerate(run_ids[: args.runs]):
        side = work / f"run{i}"
        fetch_perf_data(rid, side)
        sides.append(side)

    assert_non_sol(*sides, sol=bool(getattr(args, "sol", False)))
    if getattr(args, "run_count", None) is not None:
        sides = [without_min_columns(s, work / f"{s.name}-no-min") for s in sides]
    result = compare(module, sides[0], sides[1], work / "compare")
    result.update(
        commit=sha,
        subject=subject,
        run_ids=run_ids,
        dispatch_inputs=dispatch_inputs(
            sha,
            getattr(args, "arch", None) or "blackhole",
            sol=bool(getattr(args, "sol", False)),
        ),
    )

    verdict = "UNSTABLE" if result["fires"] else "stable"
    print(f"  -> {verdict}: {result['fires']} fire(s) over {result['points']} points")
    for rt, v in sorted(result["by_run_type"].items()):
        if v["fires"]:
            print(f"       {rt}: {v['fires']} / {v['points']}")

    state[key] = result
    save_state(args.state, state)
    return result


# --- the search -------------------------------------------------------------


# The run types that were clean at the good endpoint: the full pipeline and the
# three stages measured in isolation. L1_CONGESTION is deliberately outside it —
# it fired 13 times at the good endpoint against L1_TO_L1's 0, so it is the
# background this search has to see past, not part of the signal.
CORE_RUN_TYPES = ("L1_TO_L1", "UNPACK_ISOLATE", "MATH_ISOLATE", "PACK_ISOLATE")


def resolve_signal(signal):
    """`core`, `total`, or a comma-separated list of run types."""
    if signal == "total":
        return None  # every run type
    if signal == "core":
        return CORE_RUN_TYPES
    return tuple(t.strip() for t in signal.split(",") if t.strip())


def signal_fires(result, signal):
    """Fires summed over the run types the search is tracking."""
    wanted = resolve_signal(signal)
    if wanted is None:
        return result["fires"]
    return sum(v["fires"] for k, v in result["by_run_type"].items() if k in wanted)


def candidates(good, bad):
    """Perf-relevant commits in (good, bad], oldest first."""
    out = git("rev-list", "--reverse", f"{good}..{bad}", "--", *PERF_PATHS)
    return out.split() if out else []


def bisect(args, state):
    commits = candidates(args.good, args.bad)
    print(f"{len(commits)} perf-relevant commit(s) between the endpoints")

    good_res = measure(args.good, args, state)
    bad_res = measure(args.bad, args, state)
    lo_fires = signal_fires(good_res, args.signal)
    hi_fires = signal_fires(bad_res, args.signal)
    tracked = resolve_signal(args.signal)
    print(f"\ntracking: {', '.join(tracked) if tracked else 'every run type'}")
    print(f"{args.signal} fires: good={lo_fires}  bad={hi_fires}")

    # A handful of fires is the background every commit carries; the change being
    # hunted is orders of magnitude larger. So the cut sits on a log scale between
    # the two endpoints rather than at "more than zero".
    if hi_fires < max(10 * (lo_fires + 1), MIN_SEPARATION):
        print(
            f"\nThe endpoints are not far enough apart on {args.signal} "
            f"({lo_fires} vs {hi_fires}). Nothing to bisect — pick a different "
            "signal, or endpoints that actually differ."
        )
        return
    threshold = max(int(((lo_fires + 1) * hi_fires) ** 0.5), MIN_SEPARATION // 2)
    print(f"calling a commit unstable at >= {threshold} {args.signal} fire(s)\n")

    lo, hi = 0, len(commits)  # instability entered in commits[lo:hi]
    while lo < hi:
        mid = (lo + hi) // 2
        res = measure(commits[mid], args, state)
        if signal_fires(res, args.signal) >= threshold:
            hi = mid
        else:
            lo = mid + 1
        print(f"  remaining window: {hi - lo} commit(s)")

    if lo >= len(commits):
        print("\nNo commit in the range reproduces it.")
        return
    culprit = commits[lo]
    print(f"\nFIRST UNSTABLE COMMIT: {short(culprit)}")
    print(git("log", "-1", "--format=%H%n%ad  %an%n%s", "--date=short", culprit))


def cleanup():
    """Delete the branches you pushed; other people bisect under the same prefix."""
    url = f"git@github.com:{REPO}.git"
    me = git("config", "user.email")
    others = 0
    for line in git("ls-remote", url, f"refs/heads/{BRANCH_PREFIX}*").splitlines():
        head, ref = line.split()
        # A head that is not in this clone was not pushed from it.
        if git("log", "-1", "--format=%ce", head, check=False) != me:
            others += 1
            continue
        git("push", url, "--delete", ref)
        print(f"  deleted {ref.removeprefix('refs/heads/')}")
    print(f"  left {others} branch(es) not committed by {me}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("measure", "bisect", "cleanup"))
    ap.add_argument("commit", nargs="?", help="commit, for `measure`")
    ap.add_argument("--good", help="last commit known to be stable")
    ap.add_argument("--bad", help="first commit known to be unstable")
    ap.add_argument("--runs", type=int, default=2, help="CI runs per commit")
    ap.add_argument("--state", default="perf_bisect_state.json")
    ap.add_argument("--work-dir", default="perf_bisect_work")
    ap.add_argument(
        "--compare-ref",
        default="origin/main",
        help="ref to take the compare module from; one fixed rule for every point",
    )
    ap.add_argument(
        "--use-runs",
        help="comma-separated run ids to use instead of dispatching, so a run "
        "that already happened is not wasted",
    )
    ap.add_argument(
        "--signal",
        default="core",
        help="which run types drive the search: 'core' (L1_TO_L1 plus the three "
        "isolate modes, all clean at the good endpoint), 'total' (adds "
        "L1_CONGESTION, which fires everywhere, on commits before #60571 "
        "removed it), or a comma-separated list",
    )
    ap.add_argument(
        "--workers",
        type=int,
        help="set -n on both perf passes. 1 gives a single xdist worker, so one "
        "Tensix with nothing running concurrently beside it — which separates "
        "cross-core interference from state carried between tests on one core",
    )
    ap.add_argument("--test-filter", help="pytest -k expression for both passes")
    ap.add_argument(
        "--split-into",
        type=int,
        help="replace the shard split; group 1 runs that slice and every other "
        "group exits, so one card runs one sequence",
    )
    ap.add_argument(
        "--tag",
        help="label this measurement, so the same configuration can be run "
        "more than once. It joins the cache key and the branch name, which is "
        "how repeats get their own result instead of a cache hit",
    )
    ap.add_argument(
        "--sol",
        action="store_true",
        help="measure WITH speed of light. The default forces it off, which is "
        "what a bisect needs; this is for asking whether a finding holds in the "
        "mode CI actually publishes",
    )
    ap.add_argument(
        "--stable-groups",
        type=int,
        help="assign every test to one of N groups by a stable hash of its node id, for use with --dist loadgroup. Set N to the worker count: each worker then takes exactly one group, so its sequence is fixed in every run, and the hash keeps the groups balanced where loadfile cannot",
    )
    ap.add_argument(
        "--dist",
        choices=("load", "loadscope", "loadfile", "loadgroup", "worksteal"),
        help="xdist distribution mode. Unset keeps the runner's own (`loadgroup` "
        "since #57015). `load` hands the next chunk to "
        "whichever worker is free, so which tests precede a measurement on a core "
        "shifts with timing; `loadfile` assigns whole files instead, which makes "
        "that sequence the same in every run",
    )
    ap.add_argument(
        "--run-count",
        type=int,
        help="measure each point this many times in one run and record min() beside mean(). Interference from neighbouring cores can only add cycles, so min is the aggregation that should survive it",
    )
    ap.add_argument(
        "--run-types",
        help="measure only these run types (comma list of PerfRunType names, "
        "e.g. L1_TO_L1). Set through LLK_PERF_RUN_TYPES, or patched into "
        "PerfConfig on commits that predate that knob",
    )
    ap.add_argument(
        "--arch",
        default="blackhole",
        choices=("blackhole", "wormhole"),
        help="which architecture to measure. Everything so far is Blackhole; #53763 measured Wormhole as noisier on a single card, so whether the chunk effect is arch-specific is an open question",
    )
    ap.add_argument(
        "--slice-group",
        type=int,
        help="which group of --split-into to measure (default 1). Group 2 of 20 "
        "straddles the matmul boundary, so it mixes modules — which a "
        "single-module slice cannot, and heterogeneity is what is under test",
    )
    ap.add_argument(
        "--apply",
        help="also apply this commit's changes (e.g. a fix PR's head) on top of "
        "the commit being measured, so a candidate fix is measured by exactly "
        "the same procedure as everything else",
    )
    ap.add_argument(
        "--maxschedchunk",
        type=int,
        help="also patch pytest.ini to this xdist scheduling chunk. #53642 raised "
        "it from 10 to 2000, which rewrote every test's predecessors on its core; "
        "restoring 10 tests whether the instability is scheduling order or the "
        "per-worker core mapping that landed in the same commit",
    )
    ap.add_argument("--refresh", action="store_true", help="re-measure cached commits")
    a = ap.parse_args(argv)

    if a.action == "cleanup":
        return cleanup()

    state = load_state(a.state)
    if a.action == "measure":
        if not a.commit:
            ap.error("measure needs a commit")
        measure(git("rev-parse", a.commit), a, state)
    else:
        if not (a.good and a.bad):
            ap.error("bisect needs --good and --bad")
        a.good, a.bad = git("rev-parse", a.good), git("rev-parse", a.bad)
        bisect(a, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
