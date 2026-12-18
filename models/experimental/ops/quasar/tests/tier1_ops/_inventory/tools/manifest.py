# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import yaml, shlex, re, os, glob, json, fnmatch, sys

ROOT = "/localdev/bbradel/tt-metal"
TTT = sys.argv[1]
OUT = sys.argv[2]
SKU_MESH = {
    "wh_n150": "1x1",
    "bh_p150": "1x1",
    "bh_p150b_civ2": "1x1",
    "wh_n300": "1x2",
    "bh_p300": "1x2",
    "wh_llmbox": "1x8|2x4",
    "wh_llmbox_perf": "1x8|2x4",
    "bh_quietbox_2": "1x4|2x2(4 BH chips)",
    "bh_qb2": "1x4|2x2",
    "wh_galaxy": "8x4",
    "wh_galaxy_perf": "8x4",
    "bh_galaxy": "8x4",
    "bh_sc1": "8x4 (multihost)",
    "bh_sc1_high_power": "8x4 (multihost)",
    "bh_sc4": "4 galaxies (multihost)",
    "bh_sc4_high_power": "4 galaxies (multihost)",
}
CLUSTERS = [
    ("ttt_compat_common", ["models/ttt_compat", "models/common", "tt-transformers:"]),
    ("llama3_70b_galaxy", ["models/demos/llama3_70b_galaxy"]),
    ("qwen36", ["models/demos/blackhole/qwen36"]),
    ("gemma4", ["models/demos/gemma4"]),
    ("gpt_oss", ["models/demos/gpt_oss"]),
    ("whisper", ["models/demos/audio/whisper"]),
    ("resnet50", ["models/demos/vision/classification/resnet50"]),
    ("z_image_turbo", ["models/demos/z_image_turbo"]),
    ("tt_dit", ["models/tt_dit"]),
    (
        "deepseek",
        [
            "models/demos/deepseek_v3",
            "models/demos/deepseek_v3_d_p",
            "models/demos/common/prefill",
            "models/experimental/kimi",
        ],
    ),
    ("glm53_flash", ["models/demos/glm53_flash"]),
    ("minimax_m3", ["models/demos/minimax_m3"]),
    ("smoke", ["tests/ttnn"]),
]


def cluster(p):
    for c, ps in CLUSTERS:
        if any(p.startswith(x) for x in ps):
            return c
    return "other"


def logical_lines(cmd):
    out, cur = [], ""
    for l in cmd.splitlines():
        s = l.rstrip()
        if s.endswith("\\"):
            cur += s[:-1] + " "
            continue
        cur += s
        out.append(cur)
        cur = ""
    if cur:
        out.append(cur)
    return out


def parse_pytest(line, env, is_ttt):
    try:
        toks = shlex.split(line, comments=True)
    except ValueError:
        toks = line.split()
    if not toks:
        return None
    # strip leading VAR=val assignments
    i = 0
    inline = {}
    while i < len(toks) and re.match(r"^[A-Z_][A-Z0-9_]*=", toks[i]):
        k, v = toks[i].split("=", 1)
        inline[k] = v
        i += 1
    toks = toks[i:]
    if not toks:
        return None
    idx = next((n for n, t in enumerate(toks) if t == "pytest" or t.endswith("run_tt_transformers_tests.sh")), None)
    if idx is None:
        return None
    toks = toks[idx:]
    r = {
        "inline_env": inline,
        "raw": line.strip(),
        "paths": [],
        "k": None,
        "m": None,
        "ignore": [],
        "ignore_glob": [],
        "deselect": [],
        "ttt": toks[0].endswith(".sh"),
    }
    j = 1
    while j < len(toks):
        t = toks[j]
        if t in ("-k", "-m"):
            r[t[1]] = toks[j + 1]
            j += 2
            continue
        if t.startswith("--ignore-glob"):
            r["ignore_glob"].append(t.split("=", 1)[1] if "=" in t else toks[j + 1])
            j += 1 if "=" in t else 2
            continue
        if t.startswith("--ignore"):
            r["ignore"].append(t.split("=", 1)[1] if "=" in t else toks[j + 1])
            j += 1 if "=" in t else 2
            continue
        if t == "--deselect":
            r["deselect"].append(toks[j + 1])
            j += 2
            continue
        if t in ("--timeout", "--tb", "-n", "--durations", "-p", "--junitxml"):
            j += 2
            continue
        if t.startswith("-") or t.startswith("$"):
            j += 1
            continue
        if t in ("pytest", "-m"):
            j += 1
            continue
        if "/" in t or t.endswith(".py"):
            r["paths"].append(t)
        j += 1
    return r if r["paths"] else None


def expand(r):
    base = TTT if r["ttt"] else ROOT
    files = []
    for p in r["paths"]:
        p_file = p.split("::")[0]
        full = os.path.join(base, p_file)
        cand = (
            sorted(glob.glob(full + "/**/test_*.py", recursive=True))
            if os.path.isdir(full)
            else sorted(glob.glob(full))
        )
        for f in cand:
            rel = os.path.relpath(f, base)
            if any(rel == os.path.normpath(x) or rel.startswith(os.path.normpath(x) + "/") for x in r["ignore"]):
                continue
            if any(
                fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(rel, g.lstrip("*/")) or fnmatch.fnmatch("x/" + rel, g)
                for g in r["ignore_glob"]
            ):
                continue
            files.append(
                ("tt-transformers:" if r["ttt"] else "") + rel + ("::" + p.split("::", 1)[1] if "::" in p else "")
            )
        if not cand:
            files.append("MISSING:" + p)
    return files


HOSTONLY_HINT = re.compile(
    r"(_host\.py|warm_cache_marker|import_alias|test_params\.py|test_spec_sampling_math|_torch_ref\.py)"
)
entries = []
for kind, f in (
    ("e2e", "tests/pipeline_reorg/models_e2e_tests.yaml"),
    ("unit", "tests/pipeline_reorg/models_unit_tests.yaml"),
):
    for e in yaml.safe_load(open(os.path.join(ROOT, f))):
        t1 = {s: c for s, c in (e.get("skus") or {}).items() if c.get("tier") == 1}
        if not t1:
            continue
        env = {}
        invs = []
        shvars = {"TT_METAL_HOME": ""}
        fns = set()
        for line in logical_lines(e["cmd"]):
            m = re.match(r'^\s*([A-Za-z_][A-Za-z0-9_]*)=("([^"]*)"|(\S+))\s*$', line)
            if m:
                shvars[m.group(1)] = re.sub(
                    r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?",
                    lambda mm: shvars.get(mm.group(1), mm.group(0)),
                    m.group(3) if m.group(3) is not None else m.group(4),
                ).lstrip("/")
            fm = re.match(r"^\s*([a-z_]+)\(\)\s*\{(.*)\}", line)
            if fm:
                if "pytest" in fm.group(2):
                    fns.add((fm.group(1), "pytest" if "$@" in fm.group(2).split("pytest", 1)[1] else None))
                continue
            for fn, _ in fns:
                if re.match(r"^\s*" + fn + r"\s", line) and "pytest" not in line:
                    line = re.sub(r"^\s*" + fn, "pytest", line, 1)
            line = re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", lambda mm: shvars.get(mm.group(1), mm.group(0)), line)
            line = line.replace('"/models/', '"models/').replace(" /models/", " models/")
            for m in re.finditer(r"export\s+((?:[A-Z_][A-Z0-9_]*=\S+\s*)+)", line):
                for kv in m.group(1).split():
                    k, v = kv.split("=", 1)
                    env[k] = v
            if line.strip().startswith("#"):
                continue
            r = parse_pytest(line, env, False)
            if r:
                r["files"] = expand(r)
                r["env"] = dict(env, **r.pop("inline_env"))
                invs.append(r)
        files = sorted({x for r in invs for x in r["files"]})
        entries.append(
            {
                "kind": kind,
                "name": e["name"],
                "model": e.get("model"),
                "skus": {s: SKU_MESH.get(s, "?") for s in t1},
                "env": env,
                "invocations": invs,
                "files": files,
                "clusters": sorted({cluster(x) for x in files}),
                "host_only_candidates": [x for x in files if HOSTONLY_HINT.search(x)],
            }
        )
json.dump(
    {
        "tt_transformers_checkout": TTT,
        "tt_transformers_ref": "b0d3e9861751848c7e58c56ff64f34abe2fc7de3",
        "entries": entries,
    },
    open(OUT, "w"),
    indent=1,
)
# summary
from collections import defaultdict

cl = defaultdict(set)
for e in entries:
    for r in e["invocations"]:
        for x in r["files"]:
            cl[cluster(x)].add(x)
for c, s in sorted(cl.items()):
    print(f"{c:22s} {len(s):4d} files")
print("entries", len(entries), "no-invocation:", [e["name"] for e in entries if not e["invocations"]])
print("MISSING:", sorted({x for e in entries for x in e["files"] if x.startswith("MISSING")}))
