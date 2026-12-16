#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Phase 4: merge per-cluster extractions, dedupe by kernel key, shrink, report.

    python3 merge.py            # reads $TIER1_OPS_DATA/extract/*.json + ../kernel_keys/*.py
                                # writes $TIER1_OPS_DATA/merged.json and ../TIER1_OPS.md
                                # (TIER1_OPS_DATA defaults to ~/tier1_ops_json/_inventory)
"""
import copy, glob, importlib.util, json, os, sys, collections, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
INV = os.path.dirname(HERE)
# The JSON data (extract/*.json in, merged.json out) is too large to commit; it lives outside the repo.
DATA = os.path.expanduser(os.environ.get("TIER1_OPS_DATA", "~/tier1_ops_json/_inventory"))
ALIASES = {"ttnn.mul": "ttnn.multiply", "ttnn.sub": "ttnn.subtract", "ttnn.div": "ttnn.divide"}


def load_key_modules():
    table = {}
    for path in sorted(glob.glob(os.path.join(INV, "kernel_keys", "*.py"))):
        name = os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(f"kk_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:
            print(f"WARN: cannot load kernel_keys/{name}.py", file=sys.stderr)
            traceback.print_exc()
            continue
        for op in getattr(mod, "OPS", []):
            table.setdefault(op, (name, mod))
    return table


def _walk(v, fn):
    if isinstance(v, dict):
        fn(v)
        for x in v.values():
            _walk(x, fn)
    elif isinstance(v, list):
        for x in v:
            _walk(x, fn)


def fallback_key(r):
    """Exact-ish signature without shapes for ops no family module covers."""
    parts = []

    def f(v):
        k = v.get("k")
        if k == "t":
            m = v.get("mem") or {}
            parts.append(("t", v.get("dtype"), v.get("layout"), m.get("layout"), m.get("buffer")))
        elif k == "cfg":
            parts.append(("cfg", v.get("kind")))
        elif k in ("lit", "dtype", "layout", "acts"):
            val = v.get("v")
            parts.append(
                (
                    k,
                    json.dumps(val, sort_keys=True)
                    if not isinstance(val, (int, float)) or isinstance(val, bool)
                    else "num",
                )
            )
        elif k == "mem":
            parts.append(("mem", v.get("layout"), v.get("buffer")))

    _walk([r.get("args", []), r.get("kwargs", {})], f)
    return ("UNKEYED",) + tuple(parts)


def numel(r):
    n = 0

    def f(v):
        nonlocal n
        if v.get("k") == "t" and all(isinstance(x, int) for x in v.get("shape", [])):
            p = 1
            for x in v["shape"]:
                p *= x
            n += p

    _walk(r.get("args", []), f)
    return n


def max_tensor(r):
    """Largest single tensor (elements, shape) over args + kwargs."""
    best = [0, None]

    def f(v):
        if v.get("k") == "t" and all(_is_int(x) for x in v.get("shape", [])):
            p = 1
            for x in v["shape"]:
                p *= x
            if p > best[0]:
                best[:] = [p, v["shape"]]

    _walk([r.get("args", []), r.get("kwargs", {})], f)
    return best


BIG_TENSOR = 1 << 20  # elements; ready cases above this are slow on tt-sim / the 2-core emulator


def normalize_grids(v):
    """Schema fix-up: shard grids written as "CxR" strings -> [[0, 0, C-1, R-1]]."""
    import re

    if isinstance(v, dict):
        sh = v.get("shard")
        if isinstance(sh, dict) and isinstance(sh.get("grid"), str):
            m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", sh["grid"])
            if m:
                sh["grid"] = [[0, 0, int(m.group(1)) - 1, int(m.group(2)) - 1]]
        for x in v.values():
            normalize_grids(x)
    elif isinstance(v, list):
        for x in v:
            normalize_grids(x)


# Ops that take a device and run nothing on it without one (creation ops build a host tensor; the
# prepare_* ops dereference it in to_device). Every tier-1 call site passes the mesh, but several
# extractions dropped it, so restore it as the runtime's "mesh_device" placeholder.
DEVICE_KWARG_OPS = {
    "ttnn.arange",
    "ttnn.full",
    "ttnn.zeros",
    "ttnn.ones",
    "ttnn.moreh_full",
    "ttnn.prepare_conv_weights",
    "ttnn.prepare_conv_bias",
    "ttnn.experimental.prepare_conv3d_weights",
    "ttnn.conv1d",
    "ttnn.conv2d",
}


def _is_device_placeholder(v):
    if not isinstance(v, dict):
        return False
    if v.get("k") == "device":
        return True
    val = v.get("v")
    return (
        v.get("k") == "lit"
        and isinstance(val, str)
        and (val in ("device", "mesh_device", "<mesh_device>") or val.startswith("MeshDevice["))
    )


def restore_device_kwarg(r):
    if r["op"] not in DEVICE_KWARG_OPS:
        return r
    kw = r.get("kwargs") if isinstance(r.get("kwargs"), dict) else {}
    if "device" in kw or any(_is_device_placeholder(v) for v in list(r.get("args") or []) + list(kw.values())):
        return r
    r["kwargs"] = dict(kw, device={"k": "lit", "v": "mesh_device"})
    r["notes"] = (r.get("notes") or "") + " | device=mesh_device restored (dropped by extraction)"
    return r


# mesh-axis kwargs of multi-device ops without a ccl block (KDA chronology ops, indexer_score_msa block-cyclic)
_SP_AXIS_KWARGS = ("sequence_parallel_axis", "block_cyclic_sp_axis")


def normalize_mesh_orientation(r):
    """User decision: mirrored meshes count as one. Put the op's axis on mesh dim 1:
    a collective on cluster_axis 0 of an [a, b] mesh is recorded as cluster_axis 1 of [b, a];
    an axis-less op on an [N, 1] column mesh becomes [1, N]. A multi-device op without a ccl block whose mesh axis is
    its sequence_parallel_axis / block_cyclic_sp_axis follows that axis the same way."""
    mesh = r.get("mesh") or {}
    shape = mesh.get("shape")
    if not (isinstance(shape, list) and len(shape) == 2 and all(isinstance(x, int) for x in shape)):
        return r
    ccl = r.get("ccl") if isinstance(r.get("ccl"), dict) else None
    axis = ccl.get("cluster_axis") if ccl else None
    if axis is None and r.get("multi_device"):
        for name in _SP_AXIS_KWARGS:
            sp = (r.get("kwargs") or {}).get(name)
            if isinstance(sp, dict) and sp.get("k") == "lit" and sp.get("v") in (0, 1):
                axis = sp["v"]
                break
    if axis == 0 or (axis is None and shape[1] == 1 and shape[0] > 1):
        mesh["shape"] = [shape[1], shape[0]]
        if axis == 0 and ccl:
            ccl["cluster_axis"] = 1
        for key in ("args", "kwargs"):
            for v in (r.get(key) or {}).values() if isinstance(r.get(key), dict) else (r.get(key) or []):
                if isinstance(v, dict) and v.get("k") == "lit" and v is (r.get("kwargs") or {}).get("cluster_axis"):
                    v["v"] = 1 if v.get("v") == 0 else v.get("v")
        if axis == 0:
            # the op's other mesh-axis kwargs follow the swap (the KDA ops' SP axis, the MSA indexer's block-cyclic
            # SP axis and its seq_shard_axes list)
            for name in _SP_AXIS_KWARGS:
                sp = (r.get("kwargs") or {}).get(name)
                if isinstance(sp, dict) and sp.get("k") == "lit" and sp.get("v") in (0, 1):
                    sp["v"] = 1 - sp["v"]
            axes = (r.get("kwargs") or {}).get("seq_shard_axes")
            if isinstance(axes, dict) and axes.get("k") == "lit" and isinstance(axes.get("v"), list):
                axes["v"] = [1 - a if a in (0, 1) else a for a in axes["v"]]
        r["notes"] = (r.get("notes") or "") + f" | mesh normalized from {shape} (axis {axis})"
    return r


# --- device-capacity check: mirrors _lib/graph_case.py (_check_shard_fits, _convert_cfg_field, build_config's
# CoreGrid, _resolve_list_literal, _resolve_placeholder's CoreRangeSet, _REQUIRED_CORES, _run_dram_prefetcher).
QUASAR_GRID = (8, 4)
DRAM_BANK_GRID = (8, 1)  # dram_grid_size() the dry-run stub reports; DRAM shard grids are checked against it
_CFG_RANGE_FIELDS = ("sub_core_grids", "hop_cores", "allowed_worker_cores", "core_grid")
_REQUIRED_CORES_KWARG = {"ttnn.experimental.nlp_concat_heads_decode": "num_heads"}


def _ranges_out(ranges, gx, gy):
    try:
        return any(int(r[2]) >= gx or int(r[3]) >= gy for r in ranges)
    except (TypeError, ValueError, IndexError):
        return False


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def grid_violations(case, gx=QUASAR_GRID[0], gy=QUASAR_GRID[1]):
    """Every core-grid source the runtime capacity-checks that names a core outside a gx x gy grid."""
    import re

    crs = re.compile(r"\((\d+)\s*,\s*(\d+)\)\s*-\s*\((\d+)\s*,\s*(\d+)\)")
    out = []

    def mem_check(mem, where):
        shard = mem.get("shard") if isinstance(mem, dict) else None
        if not isinstance(shard, dict):
            return
        if mem.get("buffer") == "DRAM":
            grid = shard.get("grid")
            if isinstance(grid, list) and grid and isinstance(grid[0], list) and _ranges_out(grid, *DRAM_BANK_GRID):
                out.append(f"{where}: DRAM shard grid {grid} beyond {DRAM_BANK_GRID[0]}x{DRAM_BANK_GRID[1]} banks")
            return
        grid = shard.get("grid")
        if isinstance(grid, list) and grid and isinstance(grid[0], list):
            if _ranges_out(grid, gx, gy):
                out.append(f"{where}: L1 shard grid {grid}")
        elif grid is None and _is_int(shard.get("cores")) and shard["cores"] > gx * gy:
            out.append(f"{where}: L1 shard needs {shard['cores']} cores")

    def visit(v, name, where):
        if isinstance(v, list):
            for i, x in enumerate(v):
                visit(x, name, f"{where}[{i}]")
            return
        if not isinstance(v, dict):
            return
        k = v.get("k")
        if k == "t":
            mem_check(v.get("mem"), where)
        elif k == "tlist":
            visit(v.get("v", v.get("tensors", [])), name, where)
        elif k == "mem":
            mem_check(v, where)
        elif k == "cfg":
            fields = v.get("fields") or {}
            kind = v.get("kind")
            if kind == "CoreGrid" and (
                _is_int(fields.get("x")) and fields["x"] > gx or _is_int(fields.get("y")) and fields["y"] > gy
            ):
                out.append(f"{where}: CoreGrid {fields.get('x')}x{fields.get('y')}")
            for fn, f in fields.items():
                if (
                    (fn.endswith("grid_size") or fn == "compute_with_storage_grid_size")
                    and isinstance(f, list)
                    and len(f) == 2
                ):
                    if all(_is_int(x) for x in f) and (f[0] > gx or f[1] > gy):
                        out.append(f"{where}: {kind}.{fn} {f}")
                elif (
                    fn in _CFG_RANGE_FIELDS
                    and isinstance(f, list)
                    and f
                    and isinstance(f[0], list)
                    and _ranges_out(f, gx, gy)
                ):
                    out.append(f"{where}: {kind}.{fn} {f}")
                elif isinstance(f, (dict, list)):
                    visit(f, fn, f"{where}.{fn}")
        elif k == "lit":
            val = v.get("v")
            if isinstance(val, list):
                if name == "sub_core_grids" and val and isinstance(val[0], list) and _ranges_out(val, gx, gy):
                    out.append(f"{where}: sub_core_grids {val}")
                elif (
                    name == "core_grid"
                    and len(val) == 2
                    and all(_is_int(x) for x in val)
                    and (val[0] > gx or val[1] > gy)
                ):
                    out.append(f"{where}: core_grid {val}")
                elif (
                    name.endswith("core_grid_offset")
                    and len(val) == 2
                    and all(_is_int(x) for x in val)
                    and (val[0] >= gx or val[1] >= gy)
                ):
                    out.append(f"{where}: {name} {val}")
            elif isinstance(val, str) and val.startswith("CoreRangeSet"):
                rs = [[int(g) for g in m.groups()] for m in crs.finditer(val)]
                if rs and _ranges_out(rs, gx, gy):
                    out.append(f"{where}: {val[:60]}")
        else:
            for fn, x in v.items():
                visit(x, fn if isinstance(fn, str) else name, f"{where}.{fn}")

    for i, a in enumerate(case.get("args") or []):
        visit(a, str(i), f"arg{i}")
    for n, a in (case.get("kwargs") or {}).items():
        visit(a, n, n)
    kw = _REQUIRED_CORES_KWARG.get(case.get("op"))
    if kw:
        lit = (case.get("kwargs") or {}).get(kw)
        n = lit.get("v") if isinstance(lit, dict) and lit.get("k") == "lit" else None
        if _is_int(n) and n > gx * gy:
            out.append(f"{kw}={n} needs {n} cores")
    setup = case.get("prefetch_setup")
    if isinstance(setup, dict):
        cores = list(setup.get("sender_cores") or []) + [
            c for g in setup.get("receiver_cores_per_sender") or [] for c in g
        ]
        if any(int(c[0]) >= gx or int(c[1]) >= gy for c in cores):
            out.append("prefetch_setup cores")
    return out


def main():
    table = load_key_modules()
    records, skipped = [], []
    excluded = collections.Counter()
    for path in sorted(glob.glob(os.path.join(DATA, "extract", "*.json"))):
        d = json.load(open(path))
        cl = d.get("cluster") or os.path.splitext(os.path.basename(path))[0]
        for r in d["records"]:
            if cl == "tt_dit" and "(approx; encoders/transformer.py)" in (r.get("notes") or ""):
                excluded["tt_dit approx encoder (superseded by tt_dit_encoders)"] += 1
                continue
            if (r.get("notes") or "").startswith("AST sweep of call site"):
                excluded[cl] += 1  # shapeless call-site scan; awaiting a traced replacement
                continue
            r = copy.deepcopy(r)
            normalize_grids(r)
            normalize_mesh_orientation(r)
            r["op"] = ALIASES.get(r["op"], r["op"])
            restore_device_kwarg(r)
            r["cluster"] = cl
            records.append(r)
        for s in d.get("skipped", []):
            skipped.append(dict(s, cluster=cl))

    groups = collections.OrderedDict()
    errors = collections.Counter()
    for r in records:
        fam, mod = table.get(r["op"], (None, None))
        try:
            key = tuple(mod.kernel_key(r)) if mod else fallback_key(r)
        except Exception as e:
            errors[(r["op"], type(e).__name__, str(e)[:80])] += 1
            key = ("KEY_ERROR",) + fallback_key(r)[1:]
        gk = (r["op"], bool(r.get("multi_device")), json.dumps(key, default=str))
        groups.setdefault(gk, []).append((fam, mod, r))

    cases = []
    for (op, multi, key), members in groups.items():
        fam, mod, _ = members[0]
        # representative: the smallest resolved member (records with leftover "expr" values sort last, so a
        # hand-authored resolved record wins over a smaller-looking unresolved one)
        rep = sorted(
            members,
            key=lambda m: (
                m[2].get("confidence") == "unresolved",
                '"k": "expr"' in json.dumps([m[2].get("args"), m[2].get("kwargs")]),
                numel(m[2]),
            ),
        )[0][2]
        shrunk = rep
        if mod is not None:
            try:
                shrunk = mod.shrink(rep)
            except Exception as e:
                shrunk = copy.deepcopy(rep)
                shrunk["notes"] = (shrunk.get("notes") or "") + f" | shrink error: {type(e).__name__}: {e}"
        if shrunk is not rep:
            shrunk = normalize_mesh_orientation(shrunk)
        bfp_left = "BFLOAT8_B" in json.dumps(shrunk) or "BFLOAT4_B" in json.dumps(shrunk)
        if bfp_left:
            # Safety net: Quasar has no block-float. Anything a family module left untouched
            # (unresolved / un-shrinkable records, output specs) becomes BFLOAT16.
            shrunk = json.loads(
                json.dumps(shrunk).replace('"BFLOAT8_B"', '"BFLOAT16"').replace('"BFLOAT4_B"', '"BFLOAT16"')
            )
            shrunk["notes"] = (shrunk.get("notes") or "") + " | merge: leftover block-float -> BFLOAT16"
        shrunk = dict(shrunk, op=shrunk.get("op", op))
        cases.append(
            {
                "grid_violations": grid_violations(shrunk),
                "bfp_remaining": bfp_left,
                "key_changed_by_dtype": bool(shrunk.get("key_changed_by_dtype")),
                "op": op,
                "multi_device": multi,
                "family": fam,
                "kernel_key": json.loads(key),
                "case": shrunk,
                "original": rep,
                "merged_count": len(members),
                "models": sorted({m for _, _, r in members for m in r.get("models", [])}),
                "clusters": sorted({r["cluster"] for _, _, r in members}),
                "sources": sorted(
                    {s.strip() for _, _, r in members for s in str(r.get("source", "")).split(";") if s.strip()}
                ),
                "confidence": sorted({r.get("confidence") for _, _, r in members}),
            }
        )

    def _unresolved(c):
        return "UNRESOLVED" in json.dumps(c["kernel_key"]) or '"k": "expr"' in json.dumps(c["case"])

    resolved_ops = {c["op"] for c in cases if not _unresolved(c)}
    for c in cases:
        if not _unresolved(c):
            c["status"] = "ready"
        elif c["op"] in resolved_ops:
            c["status"] = "unresolved_covered"  # same op has resolved cases; not generated, listed for review
        else:
            c["status"] = "needs_shapes"  # no resolved case of this op; hand-author in Phase 5
    json.dump(
        {"cases": cases, "skipped": skipped, "key_errors": [list(k) + [v] for k, v in errors.items()]},
        open(os.path.join(DATA, "merged.json"), "w"),
        indent=1,
        default=str,
    )
    write_report(records, cases, skipped, errors, excluded)


def write_report(records, cases, skipped, errors, excluded):
    by_op = collections.defaultdict(list)
    for c in cases:
        by_op[c["op"]].append(c)
    clusters = sorted({r["cluster"] for r in records})
    L = ["# Tier-1 ops coverage report (generated by _inventory/tools/merge.py)", ""]
    L.append(f"- extracted records: {len(records)} from {len(clusters)} cluster files")
    if excluded:
        L.append(f"- EXCLUDED shapeless call-site-scan records (need tracing): {dict(excluded)}")
    L.append(
        f"- distinct ops: {len(by_op)}; merged cases: {len(cases)} "
        f"(single-device {sum(not c['multi_device'] for c in cases)}, multi-device {sum(c['multi_device'] for c in cases)})"
    )
    unkeyed = sorted({c["op"] for c in cases if c["family"] is None})
    st = collections.Counter(c["status"] for c in cases)
    L.append(
        f"- case status: ready {st['ready']}, unresolved-but-op-covered {st['unresolved_covered']}, needs hand-authored shapes {st['needs_shapes']}"
    )
    L.append(f"- ops with no kernel-key family yet (exact-signature dedupe only): {len(unkeyed)}")
    L.append(f"- key errors: {sum(errors.values())}")
    L.append(
        f"- cases where the merge safety net replaced leftover block-float with BFLOAT16: {sum(c['bfp_remaining'] for c in cases)}"
    )
    L.append(
        f"- cases whose shrink could not fit the 8x4 Quasar grid (kept original): {sum('cannot fit 8x4' in (c['case'].get('notes') or '') for c in cases)}"
    )
    over = [c for c in cases if c["status"] == "ready" and c["grid_violations"]]
    L.append(
        f"- ready cases naming cores outside the {QUASAR_GRID[0]}x{QUASAR_GRID[1]} Quasar grid (runtime capacity skip): {len(over)}"
    )
    L.append(
        f"- cases whose kernel path changed because bfp is unavailable on Quasar: {sum(c['key_changed_by_dtype'] for c in cases)}"
    )
    big = sorted(((max_tensor(c["case"]), c) for c in cases if c["status"] == "ready"), key=lambda x: -x[0][0])
    big = [(m, c) for m, c in big if m[0] > BIG_TENSOR]
    L.append(
        f"- ready cases whose largest tensor is > {BIG_TENSOR // (1 << 20)}M elements: {len(big)}"
        + (
            ""
            if not big
            else ": "
            + "; ".join(f"`{c['op']}` {m[1]} ({m[0] / 1e6:.1f}M)" for m, c in big[:12])
            + (" ..." if len(big) > 12 else "")
        )
    )
    L += ["", "## op x cluster (number of merged cases the cluster contributes to)", ""]
    L.append("| op | family | cases | " + " | ".join(clusters) + " |")
    L.append("|---|---|---:|" + "---:|" * len(clusters))
    for op in sorted(by_op):
        cs = by_op[op]
        cnt = [sum(cl in c["clusters"] for c in cs) for cl in clusters]
        L.append(
            f"| `{op}` | {cs[0]['family'] or '—'} | {len(cs)} | " + " | ".join(str(x) if x else "" for x in cnt) + " |"
        )
    L += [
        "",
        f"## ready cases outside the {QUASAR_GRID[0]}x{QUASAR_GRID[1]} grid (will capacity-skip; fix the shrinker)",
        "",
    ]
    L += [
        f"- `{c['op']}` key={json.dumps(c['kernel_key'])[:100]}: {'; '.join(c['grid_violations'])[:200]}" for c in over
    ]
    L += ["", "## needs hand-authored shapes (no resolved case of the op)", ""]
    L += [
        f"- `{c['op']}` ({', '.join(c['clusters'])}): {(c['case'].get('notes') or '')[:140]}"
        for c in cases
        if c["status"] == "needs_shapes"
    ]
    L += ["", "## unresolved cases not generated (op covered by resolved cases)", ""]
    L += [
        f"- `{c['op']}` key={json.dumps(c['kernel_key'])[:120]}" for c in cases if c["status"] == "unresolved_covered"
    ]
    L += ["", "## unkeyed ops", ""] + [f"- `{o}`" for o in unkeyed]
    if errors:
        L += ["", "## key errors", ""] + [f"- {k}: {v}" for k, v in errors.items()]
    L += ["", "## skipped (not generated)", ""]
    sk = collections.Counter((s.get("op"), s.get("cluster")) for s in skipped)
    L += [f"- `{op}` ({cl}): {n}" for (op, cl), n in sorted(sk.items(), key=str)]
    open(os.path.join(INV, "TIER1_OPS.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:14]))


if __name__ == "__main__":
    main()
