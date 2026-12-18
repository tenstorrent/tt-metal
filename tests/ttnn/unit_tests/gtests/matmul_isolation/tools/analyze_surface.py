import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[6]
INCLUDE_ROOTS = [REPO, REPO / "ttnn/cpp", REPO / "ttnn"]
OWN_PREFIXES = (
    "ttnn/cpp/ttnn/operations/matmul",
    "ttnn/cpp/ttnn/kernel_lib",
    "ttnn/cpp/ttnn/operations/kernel_helper_functions",
)

rows = [json.loads(l) for l in open(sys.argv[1])]
built = [r for r in rows if r["status"] == "built"]
rejected = [r for r in rows if r["status"] == "rejected"]


def resolve(inc, here):
    for root in [here.parent] + INCLUDE_ROOTS:
        p = (root / inc).resolve()
        if p.is_file():
            return p
    return None


def own_sources(path):
    seen, todo = [], [(REPO / path).resolve()]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.append(p)
        for inc in re.findall(r'#include\s+"([^"]+)"', p.read_text(errors="ignore")):
            q = resolve(inc, p)
            if q and str(q.relative_to(REPO)).startswith(OWN_PREFIXES):
                todo.append(q)
    return seen


def tested_macros(text):
    names = set()
    for line in text.splitlines():
        m = re.match(r"\s*#\s*(ifdef|ifndef|if|elif)\b(.*)", line)
        if m:
            body = m.group(2)
            if m.group(1) in ("ifdef", "ifndef"):
                names.add(body.split()[0])
            else:
                names.update(re.findall(r"\b([A-Z_][A-Z0-9_]{2,})\b", body))
    names.discard("defined")
    return names


factory_defines = set()
for f in (REPO / "ttnn/cpp/ttnn/operations/matmul/device").rglob("*.cpp"):
    t = f.read_text(errors="ignore")
    factory_defines.update(re.findall(r'defines\s*\[\s*"([A-Z_][A-Z0-9_]*)"', t))
    factory_defines.update(re.findall(r'\{\s*"([A-Z_][A-Z0-9_]*)"\s*,', t))


this_factory_defines = set()
for f in [
    REPO / "ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_2d_program_factory.cpp",
    REPO / "ttnn/cpp/ttnn/operations/matmul/device/utilities/matmul_utilities.cpp",
]:
    t = f.read_text(errors="ignore")
    this_factory_defines.update(re.findall(r'defines\s*\[\s*"([A-Z_][A-Z0-9_]*)"', t))
    this_factory_defines.update(re.findall(r'\{\s*"([A-Z_][A-Z0-9_]*)"\s*,', t))


def is_flag(values):
    return set(values) <= {0, 1}


by_source = defaultdict(list)
for r in built:
    for k in r["kernels"]:
        by_source[k["source"]].append((r, k))

print(f"programs built {len(built)}, rejected {len(rejected)}")
for reason, n in Counter(
    re.sub(r"\(\d+, \d+\)", "(x, y)", r["reason"].split("TT_FATAL:")[-1])[:110] for r in rejected
).most_common():
    print(f"  rejected x{n}: {reason.strip()}")
print()

for source, items in sorted(by_source.items()):
    name = source.split("/")[-1]
    files = own_sources(source)
    text = "\n".join(p.read_text(errors="ignore") for p in files)
    macros = tested_macros(text)
    used_args = set(re.findall(r"args::([a-zA-Z_][a-zA-Z0-9_]*)", text))
    dfb_accessors = set(re.findall(r"dfb::([a-zA-Z_][a-zA-Z0-9_]*)", text))

    full, structural = set(), set()
    define_values = defaultdict(set)
    ct_values = defaultdict(set)
    hw_values = defaultdict(set)
    dfb_formats = defaultdict(set)
    rt_names = set()
    for _, k in items:
        flags = {a: v for a, v in k["ct_args"].items()}
        hw = json.dumps(k["hw"], sort_keys=True)
        dfbs = json.dumps(sorted((d["accessor"], d["endpoint"], d.get("format")) for d in k["dfbs"]))
        dfb_sizes = json.dumps(sorted((d["accessor"], d.get("entry_size"), d.get("num_entries")) for d in k["dfbs"]))
        full.add(json.dumps([k["defines"], flags, k["ct_array_args"], hw, dfbs, dfb_sizes], sort_keys=True))
        for d, v in k["defines"].items():
            define_values[d].add(v)
        for a, v in flags.items():
            ct_values[a].add(v)
        for hk, hv in k["hw"].items():
            hw_values[hk].add(json.dumps(hv, sort_keys=True))
        for d in k["dfbs"]:
            dfb_formats[d["accessor"]].add(d.get("format"))
        rt_names.update(k["rt_args"])
        rt_names.update(k["common_rt_args"])
    flag_args = {a for a, vs in ct_values.items() if is_flag(vs)}
    for _, k in items:
        s = [
            sorted(k["defines"].items()),
            sorted((a, v) for a, v in k["ct_args"].items() if a in flag_args),
            json.dumps(k["hw"], sort_keys=True),
            sorted((d["accessor"], d["endpoint"], d.get("format")) for d in k["dfbs"]),
        ]
        structural.add(json.dumps(s))

    kernel_ids = sorted({k["kernel"] for _, k in items})
    print(
        f"=== {name}  (kernel ids: {', '.join(kernel_ids)}; {len(items)} instances in {len({id(r) for r, _ in items})} programs)"
    )
    print(f"  distinct full configs: {len(full)}    distinct structural configs: {len(structural)}")
    settable = sorted(m for m in macros if m in factory_defines)
    unreached_defs = [m for m in settable if m not in define_values]
    print(
        f"  defines tested in kernel source that a matmul factory can set: {len(settable)}; reached: {len(settable) - len(unreached_defs)}"
    )
    gap = [m for m in unreached_defs if m in this_factory_defines]
    other = [m for m in unreached_defs if m not in this_factory_defines]
    if gap:
        print(f"    GAP (this factory can set, never did): {', '.join(gap)}")
    if other:
        print(f"    only other factories set: {', '.join(other)}")
    reached_defs = ", ".join(f"{d}={sorted(v)}" for d, v in sorted(define_values.items()) if not d.endswith("_type"))
    if reached_defs:
        print(f"    set: {reached_defs}")
    ct_used = used_args & set(ct_values)
    print(f"  compile-time args: {len(ct_values)} (flags {len(flag_args)})")
    stuck_flags = sorted(a for a in flag_args if len(ct_values[a]) == 1)
    if stuck_flags:
        print(
            f"    flags only ever {{one value}}: " + ", ".join(f"{a}={next(iter(ct_values[a]))}" for a in stuck_flags)
        )
    single_numeric = sorted(a for a in ct_values if a not in flag_args and len(ct_values[a]) == 1)
    if single_numeric:
        print(
            f"    numeric args with one value: " + ", ".join(f"{a}={next(iter(ct_values[a]))}" for a in single_numeric)
        )
    unbound = sorted(a for a in used_args if a not in ct_values and a not in rt_names)
    if unbound:
        print(
            f"    args:: names in source never passed by this factory (other factories / #if'd out): {', '.join(unbound)}"
        )
    print("  hw config values: " + "; ".join(f"{h}={len(v)}" for h, v in sorted(hw_values.items())))
    print(
        "  dfb formats: "
        + "; ".join(f"{a}={sorted(x for x in v if x is not None)}" for a, v in sorted(dfb_formats.items()))
    )
    print()
