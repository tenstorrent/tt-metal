#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Checks of the hardware contract (tensix_state.yaml, tensix_rules.yaml) on their own.

Self-contained: it needs PyYAML only, and nothing from any software layer, so the hw/ folder can be copied into
another repository as it is.

  structure    every field has regs or kind: program; every action has instruction, requires; every requires item a
               value; every reference names a field of the state (with a valid instance)
  functions    every function is defined, its definition parses, it calls only defined functions with the right
               number of arguments, and it evaluates for every format (formats table)
  names        every name in an expression is an operand, a parameter, a format, a function or a known constant
  neutral      no software-layer names (library functions, init/uninit, compute API) outside `evidence`
  citations    with --isa <tt-isa-documentation checkout>: every `isa` names an existing page and section heading

Usage:
  python3 hw/tools/check_hw.py [--isa ~/tt-isa-documentation] [hw/]
Exit status 1 if any check fails.
"""

import argparse
import ast
import re
import sys
from pathlib import Path

import yaml

HW = Path(__file__).resolve().parent.parent
REF = re.compile(r"^(unpack|math|pack)\.(\w+)(?:\[(\w+)\])?$")
OPERANDS = {"srcA", "srcB", "out"}
CONSTANTS = {"int8", "int16", "fp16", "bf16", "tf32", "True", "False"}
BUILTINS = {"fmt_code": 1, "st": 1}
# names a hardware file must not use: functions and layers of a software stack
SOFTWARE = re.compile(
    r"\b_?llk_\w*|\bckernel\w*|\bcompute_kernel\w*|\bhw_startup\b|\b\w+_(?:init|uninit)\b|\btt_metal\b|\bttnn\b",
    re.I,
)


def parse_sig(sig):
    m = re.match(r"^(\w+)\(([\w, ]*)\)$", sig)
    if not m:
        return None
    return m.group(1), [p.strip() for p in m.group(2).split(",") if p.strip()]


def split_if(text):
    """'X if C' with no else at the top level: (X, C), else None."""
    toks = re.split(r"(\(|\)|\bif\b|\belse\b)", text)
    depth, pos, has_else = 0, None, False
    for i, t in enumerate(toks):
        if t == "(":
            depth += 1
        elif t == ")":
            depth -= 1
        elif t == "if" and depth == 0 and pos is None:
            pos = i
        elif t == "else" and depth == 0:
            has_else = True
    if pos is None or has_else:
        return None
    return "".join(toks[:pos]).strip(), "".join(toks[pos + 1 :]).strip()


def exprs_of(text):
    s = str(text).strip()
    c = split_if(s)
    return list(c) if c else [s]


class Eval:
    """A concrete evaluator, only to check that every function computes for every format."""

    def __init__(self, funcs, formats):
        self.funcs, self.formats = funcs, formats

    def call(self, name, args):
        if name == "fmt_code":
            return self.formats[args[0]]["code"]
        params, body = self.funcs[name]
        return self.ev(ast.parse(body, mode="eval").body, dict(zip(params, args)))

    def ev(self, n, env):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return env.get(n.id, n.id)
        if isinstance(n, ast.Tuple):
            return tuple(self.ev(e, env) for e in n.elts)
        if isinstance(n, ast.Call):
            return self.call(ast.unparse(n.func), [self.ev(a, env) for a in n.args])
        if isinstance(n, ast.BinOp):
            a, b = self.ev(n.left, env), self.ev(n.right, env)
            return (
                {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}.get(type(n.op))
                if not isinstance(n.op, (ast.FloorDiv, ast.Mod))
                else (a // b if isinstance(n.op, ast.FloorDiv) else a % b)
            )
        if isinstance(n, ast.BoolOp):
            vs = [self.ev(v, env) for v in n.values]
            return all(vs) if isinstance(n.op, ast.And) else any(vs)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            return not self.ev(n.operand, env)
        if isinstance(n, ast.IfExp):
            return (
                self.ev(n.body, env) if self.ev(n.test, env) else self.ev(n.orelse, env)
            )
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            a, b, op = self.ev(n.left, env), self.ev(n.comparators[0], env), n.ops[0]
            if isinstance(op, ast.In):
                return a in b
            if isinstance(op, ast.NotIn):  # codespell:ignore notin
                return a not in b
            return {
                ast.Eq: a == b,
                ast.NotEq: a != b,
                ast.Lt: a < b,
                ast.LtE: a <= b,
                ast.Gt: a > b,
                ast.GtE: a >= b,
            }[type(op)]
        raise ValueError(f"cannot evaluate {ast.unparse(n)}")


def headings(page):
    """Section headings of a markdown page, outside code blocks, without the #s."""
    out, code = set(), False
    for line in page.read_text().splitlines():
        if line.startswith("```"):
            code = not code
        elif not code and line.startswith("#"):
            out.add(line.lstrip("#").strip())
    return out


def check(hw_dir, isa_dir):
    errors, notes = [], []
    state_doc = yaml.safe_load(open(hw_dir / "tensix_state.yaml"))
    rules = yaml.safe_load(open(hw_dir / "tensix_rules.yaml"))
    state = state_doc["state"]
    formats = rules["formats"]

    # structure: the state
    for unit, fields in state.items():
        for name, f in fields.items():
            if f.get("kind") != "program" and "regs" not in f:
                errors.append(f"state {unit}.{name}: neither regs nor kind: program")
            for k in ("meaning", "read_by"):
                if k not in f:
                    errors.append(f"state {unit}.{name}: no `{k}`")

    def check_ref(where, ref):
        m = REF.match(ref)
        if not m or m.group(2) not in state.get(m.group(1), {}):
            errors.append(f"{where}: {ref} is not a field of the state")
            return
        f = state[m.group(1)][m.group(2)]
        insts = (
            list(f["regs"])
            if isinstance(f.get("regs"), dict)
            else f.get("instances", [])
        )
        i = m.group(3)
        if i and i not in insts:
            errors.append(
                f"{where}: {ref}: {i} is not an instance ({', '.join(insts) or 'none'})"
            )
        if not i and f.get("instances"):
            errors.append(f"{where}: {ref} needs an instance ({', '.join(insts)})")

    # functions
    funcs = {}
    for sig, f in rules.get("functions", {}).items():
        p = parse_sig(sig)
        if not p:
            errors.append(f"function {sig}: not of the form name(a, b)")
            continue
        funcs[p[0]] = (p[1], str(f["def"]))
    arity = {**BUILTINS, **{n: len(ps) for n, (ps, _) in funcs.items()}}

    def check_expr(where, text, bound):
        for e in exprs_of(text):
            try:
                tree = ast.parse(e, mode="eval")
            except SyntaxError as ex:
                errors.append(f"{where}: does not parse: {e!r} ({ex.msg})")
                continue
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    name = ast.unparse(n.func)
                    if name not in arity:
                        errors.append(f"{where}: calls {name}, which is not defined")
                    elif arity[name] != len(n.args):
                        errors.append(
                            f"{where}: {name} takes {arity[name]} arguments, given {len(n.args)}"
                        )
                    if name == "st":
                        if not (n.args and isinstance(n.args[0], ast.Constant)):
                            errors.append(f"{where}: st() takes a field name in quotes")
                        else:
                            check_ref(where, n.args[0].value)
                elif isinstance(n, ast.Name) and n.id not in arity:
                    if not (n.id in bound or n.id in formats or n.id in CONSTANTS):
                        errors.append(f"{where}: unknown name {n.id}")

    for name, (params, body) in funcs.items():
        check_expr(f"function {name}", body, set(params))
    ev = Eval(funcs, formats)
    for name, (params, body) in funcs.items():
        if len(params) > 2:
            continue
        for args in (
            [(f,) for f in formats]
            if len(params) == 1
            else [(a, b) for a in formats for b in formats]
        ):
            try:
                ev.call(name, list(args))
            except Exception as ex:  # noqa: BLE001
                errors.append(f"function {name}{args}: does not evaluate: {ex}")
                break

    # actions
    for aname, a in rules.get("actions", {}).items():
        where = f"action {aname}"
        for k in ("instruction", "requires", "operands"):
            if k not in a:
                errors.append(f"{where}: no `{k}`")
        bound = set(a.get("operands", [])) | set(a.get("params", {}))
        unknown_ops = set(a.get("operands", [])) - OPERANDS
        if unknown_ops:
            errors.append(
                f"{where}: operands must be among srcA, srcB, out: {', '.join(sorted(unknown_ops))}"
            )
        for i, lg in enumerate(a.get("legal", [])):
            check_expr(f"{where} legal[{i}]", lg["expr"], bound)
        for ref, item in a.get("requires", {}).items():
            check_ref(f"{where} requires", ref)
            if not isinstance(item, dict) or "value" not in item:
                errors.append(f"{where}: requires {ref} has no value")
                continue
            check_expr(f"{where} requires {ref}", item["value"], bound)

    # neutral: no software-layer names outside `evidence`
    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "evidence":
                    continue
                walk(k, path)
                walk(v, f"{path}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")
        elif isinstance(x, str):
            m = SOFTWARE.search(x)
            if m:
                errors.append(
                    f"{path}: names a software layer ({m.group(0)!r}); hw/ states hardware only"
                )

    walk(state_doc, "tensix_state.yaml")
    walk(rules, "tensix_rules.yaml")

    # ordering rules (optional file)
    opath = hw_dir / "tensix_ordering.yaml"
    ordering = yaml.safe_load(open(opath)) if opath.exists() else {"rules": {}}
    for rid, r in (ordering.get("rules") or {}).items():
        for k in ("first", "then", "rule", "level", "else", "isa"):
            if k not in r:
                errors.append(f"ordering {rid}: no `{k}`")
        if r.get("level") not in ("MUST", "SHOULD"):
            errors.append(f"ordering {rid}: level must be MUST or SHOULD")
        if r.get("threads", "same") not in ("same", "across"):
            errors.append(f"ordering {rid}: threads must be same or across")
    walk(ordering, "tensix_ordering.yaml")

    # NoC, RISCV ordering and Ethernet rules (optional file)
    npath = hw_dir / "noc.yaml"
    noc = yaml.safe_load(open(npath)) if npath.exists() else {"rules": {}}
    for rid, r in (noc.get("rules") or {}).items():
        for k in ("about", "rule", "level", "else", "isa"):
            if k not in r:
                errors.append(f"noc {rid}: no `{k}`")
        if r.get("level") not in ("MUST", "SHOULD"):
            errors.append(f"noc {rid}: level must be MUST or SHOULD")
    walk(noc, "noc.yaml")

    # the register map (generated): every register a state field names is in it
    rpath = hw_dir / "tensix_registers.yaml"
    if rpath.exists():
        known = set((yaml.safe_load(open(rpath)) or {}).get("fields", {}))

        def names(r):
            if isinstance(r, str):
                yield r
            elif isinstance(r, list):
                for x in r:
                    yield from names(x)
            elif isinstance(r, dict):
                for x in r.values():
                    yield from names(x)

        for unit, fields in state.items():
            for fname, f in fields.items():
                for reg in names(f.get("regs")):
                    if reg not in known:
                        errors.append(
                            f"state {unit}.{fname}: register {reg} is not in tensix_registers.yaml"
                        )

    # the instruction catalogue (generated): every page and section it cites exists
    ipath = hw_dir / "tensix_instructions.yaml"
    catalogue = (
        (yaml.safe_load(open(ipath)) or {}).get("instructions", {})
        if ipath.exists()
        else {}
    )

    # citations
    cites = []

    def collect(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "isa" and isinstance(v, str) and "§" in v:
                    cites.append((path, v))
                else:
                    collect(v, f"{path}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                collect(v, f"{path}[{i}]")

    collect(state_doc, "tensix_state.yaml")
    collect(rules, "tensix_rules.yaml")
    collect(ordering, "tensix_ordering.yaml")
    collect(noc, "noc.yaml")
    for iname, e in catalogue.items():
        for c in e.get("constraints", []):
            if c.get("section"):
                cites.append(
                    (
                        f"tensix_instructions.yaml {iname}",
                        f'{e["isa"]} § "{c["section"]}"',
                    )
                )
    uncited = [
        f"{u}.{n}" for u, fs in state.items() for n, f in fs.items() if not f.get("isa")
    ]
    if uncited:
        notes.append(
            f"{len(uncited)} state fields cite no ISA section: {', '.join(uncited)}"
        )
    if isa_dir is None:
        notes.append(f"{len(cites)} ISA citations not resolved (pass --isa)")
    else:
        bad = 0
        for path, c in cites:
            m = re.match(r"^(\S+\.md) § \"(.+)\"$", c)
            if not m:
                errors.append(
                    f"{path}: citation not of the form 'page.md § \"Heading\"': {c}"
                )
                bad += 1
                continue
            page = m.group(1)
            p = isa_dir / (
                page if page.startswith("WormholeB0/") else f"BlackholeA0/{page}"
            )
            if not p.exists():
                errors.append(f"{path}: no page {page}")
                bad += 1
            elif m.group(2) not in headings(p):
                errors.append(f'{path}: {page} has no section "{m.group(2)}"')
                bad += 1
        notes.append(f"{len(cites) - bad} of {len(cites)} ISA citations resolve")

    for e in errors:
        print(f"  ERROR {e}")
    for n in notes:
        print(f"  note  {n}")
    n_fields = sum(len(v) for v in state.values())
    n_req = sum(len(a.get("requires", {})) for a in rules.get("actions", {}).values())
    print(
        f"check-hw: {len(errors)} errors; {n_fields} state fields, {len(funcs)} functions, "
        f"{len(rules.get('actions', {}))} actions with {n_req} requirements, {len(rules.get('provisional', []))} provisional, "
        f"{len(ordering.get('rules') or {})} ordering rules, {len(noc.get('rules') or {})} NoC/RISCV/Ethernet rules, "
        f"{len(catalogue)} catalogued instructions"
    )
    return not errors


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("hw", nargs="?", default=str(HW))
    ap.add_argument(
        "--isa", help="a tt-isa-documentation checkout, to resolve citations"
    )
    a = ap.parse_args()
    ok = check(Path(a.hw), Path(a.isa).expanduser() if a.isa else None)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
