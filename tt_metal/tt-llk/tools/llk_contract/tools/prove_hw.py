#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""prove-hw: the LLK contract against the hardware contract (hw/), with Z3, for every format.

The LLK contract says what each entry point leaves in the state; the hardware contract (hw/tensix_rules.yaml)
says what each instruction needs in the state to do its job. llk_bindings.yaml says, per execute, which hardware
actions the code issues (`issues`), with their parameters and the condition under which it issues them. For each:

  - the state before the execute is the one configure and the operation's init leave (as in `establish`);
  - every `legal` condition of the action is checked: HOLDS, or ONLY WHEN with a counterexample (operands or
    parameters for which the instruction is undefined or unsupported); the requirements are then proved for the
    legal cases only;
  - every requirement of the action is PROVED, FAILS (with a counterexample), or NOT STATED: the LLK contract says
    nothing about that field (the LLK may set it, but the contract does not say so, or relies on kernel start).

It also proves, for every format, that each LLK function with a `hw` entry equals the hardware quantity it stands for
(canonical_z_stride(f) == src_face_bytes(f)).

Usage, from the folder above tools/:
  python3 tools/prove_hw.py contract/llk_contract.yaml
"""

import ast
import sys
from pathlib import Path

import z3

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from contract_tool import canon_val, load  # noqa: E402
from contract_z3 import (  # noqa: E402
    FMT,
    F,
    Run,
    Sym,
    Untranslatable,
    check,
    to_bool,
    to_val,
    tr,
    translate,
)

BOOL_KERNEL = ("fp32_dest_acc", "fpu_srnd", "pack_srnd", "unpack_to_dest")  # one-bit kernel settings
COMMON = (
    "Float16_b",
    "Float32",
    "Bfp8_b",
    "Bfp4_b",
    "Float16",
)  # tried first, for a readable counterexample


def check_common(sym, formula):
    """None if it holds; else a counterexample, with common formats where one exists."""
    ce = check(sym, formula)
    if ce is None:
        return None
    fmts = [v for v in sym.vars.values() if v.sort() == FMT[0].sort()]
    s2 = Sym()
    s2.vars, s2.domain = sym.vars, sym.domain + [
        z3.Or([v == F[x] for x in COMMON]) for v in fmts
    ]
    ce2 = check(s2, formula)
    return ce2 if ce2 is not None else f"{ce} (common formats are fine)"


def expr(text, env):
    return tr(ast.parse(str(text), mode="eval").body, env)


def prove_functions(c):
    print(
        "functions   the LLK's own functions against the hardware quantities they stand for"
    )
    fails = 0
    for name, (params, _, entry) in c["llk_functions"].items():
        if "hw" not in entry:
            continue
        sym = Sym()
        env = {p: sym.var(f"{p}", "fmt") for p in params}
        f = to_val(expr(f"{name}({', '.join(params)})", env)) == to_val(
            expr(entry["hw"], env)
        )
        ce = check(sym, f)
        print(
            f"  {name} == {entry['hw']:<24} {'PROVED for every format' if ce is None else 'FAILS when ' + ce}"
        )
        fails += ce is not None
    return fails


def prove_hw(c):
    rules = c["hw_rules"]["actions"]
    totals = {"PROVED": 0, "FAILS": 0, "NOT STATED": 0}
    print(
        "\nexecutes    configure, B.init, then each hardware action B.execute issues (hw/tensix_rules.yaml)"
    )
    for name, op in c["operations"].items():
        en = op.get("execute")
        if not en or not en.get("issues"):
            continue
        sym = Sym()
        r = Run(c, sym)
        r.call("configure", "hw_configure", "configure")
        if "init" in op:
            r.call(name, "init", f"{name}.init")
        env = {**r.env(name), "__state__": r.state}
        for k in BOOL_KERNEL:
            v = r.kernel.get_attr(k)
            sym.domain.append(z3.Or(v == 0, v == 1))
        print(f"\n  {name}.execute")
        # every legal condition of every action it issues, each under its own `when`: the operands it can be used with
        legal_all = []
        for issue in en["issues"]:
            aenv = dict(env)
            for p, v in (issue.get("with") or {}).items():
                aenv[p] = expr(canon_val(op, v), env)
            when = (
                to_bool(expr(canon_val(op, issue["when"]), env))
                if issue.get("when")
                else z3.BoolVal(True)
            )
            for lg in rules[issue["action"]].get("legal", []):
                legal_all.append(z3.Implies(when, to_bool(expr(lg["expr"], aenv))))
        for issue in en["issues"]:
            act = rules[issue["action"]]
            aenv = dict(env)
            for p, v in (issue.get("with") or {}).items():
                aenv[p] = expr(canon_val(op, v), env)
            when = (
                to_bool(expr(canon_val(op, issue["when"]), env))
                if issue.get("when")
                else z3.BoolVal(True)
            )
            print(
                f"    {issue['action']} ({act['instruction']})"
                + (f", when {issue['when']}" if issue.get("when") else "")
            )
            for lg in act.get("legal", []):
                cond = to_bool(expr(lg["expr"], aenv))
                ce = check_common(sym, z3.Implies(when, cond))
                print(
                    f"      legal      {lg['expr']}: "
                    + ("HOLDS" if ce is None else f"assumed; not when {ce}")
                )
            assume = z3.And(when, *legal_all)
            for ref, item in act["requires"].items():
                try:
                    cond, want = translate(item["value"], aenv)
                except Untranslatable as e:
                    print(f"      NOT STATED {ref}: {e}")
                    totals["NOT STATED"] += 1
                    continue
                if ref not in r.state:
                    print(
                        f"      NOT STATED {ref} = {item['value']}: neither configure nor {name}.init says what it holds"
                    )
                    totals["NOT STATED"] += 1
                    continue
                ce = check_common(
                    sym, z3.Implies(z3.And(assume, cond), r.state[ref] == want)
                )
                if ce is None:
                    totals["PROVED"] += 1
                    print(f"      PROVED     {ref} = {item['value']}")
                else:
                    totals["FAILS"] += 1
                    print(
                        f"      FAILS      {ref} = {item['value']}: not when {ce}; set by {r.setter[ref]}"
                    )
    return totals


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    c = load(sys.argv[1])
    print(
        "prove-hw: the LLK contract against the hardware contract, every format, tile shape and parameter\n"
    )
    f = prove_functions(c)
    t = prove_hw(c)
    print(
        f"\nprove-hw: {t['PROVED']} hardware requirements proved, {t['FAILS']} fail, {t['NOT STATED']} not stated by the LLK contract; "
        f"{f} LLK functions differ from the hardware"
    )


if __name__ == "__main__":
    main()
