#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""contract-alloy: search every short call sequence for one that breaks a requirement, with Alloy.

Z3 (contract_z3.py) proves fixed patterns of calls (establish, restore, after, between) for every format. This tool
does the other half: for one kernel (the formats on each unpacker, the output, the kernel settings: a scenario
file), it searches every call sequence up to a length, and every supported parameter value of every operation, for
one in which an entry point is called with a field it requires not holding. The two meet in the middle: Z3 covers
all data for a few shapes of sequence, Alloy all sequences up to a length for one kernel's data.

A sequence is one a kernel may write under the programming model:
  - it starts with configure, and configure is not called again;
  - an execute (or uninit) of an operation follows that operation's init, and on every unit (unpack, math, pack)
    that init sets, no other operation's init came in between (each thread runs the init of what it executes);
  - an operation whose uninit the compute API exposes (tilize_uninit, reduce_uninit ...) calls it before another
    operation's init on a unit its own init set;
  - reconfigures may come anywhere after configure.
Within these rules nothing else is assumed: other operations' executes and uninits, and reconfigures, may come
between an init and its execute, as they can in a real kernel.

Values are computed for the scenario's operands as check-sequence computes them (contract_values.py). A value the
evaluator cannot compute is undecided and never counts as broken. A field an entry point may change is unknown
afterwards, and a requirement on an unknown field counts as broken.

Commands, from the folder above tools/:
  search  CONTRACT SCENARIO [--steps N]          breadth-first search in Python: every shortest breaking sequence,
                                                 one per (entry point, field); the reference for the Alloy run
  alloy   CONTRACT SCENARIO OUTDIR [--steps N]   writes OUTDIR/<scenario>.als, the same search as an Alloy model
                                                 (one `run` per entry point that has requirements), and
                                                 OUTDIR/AlloyRun.java, which runs every command and prints each
                                                 sequence found. Needs Java 17+ and the Alloy 6 jar:
      javac -cp alloy.jar -d OUTDIR OUTDIR/AlloyRun.java
      java -cp alloy.jar:OUTDIR AlloyRun OUTDIR/<scenario>.als
"""

import argparse
import itertools
import re
import sys
from collections import deque
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from contract_tool import ENTRIES, canon_ref, canon_val, load  # noqa: E402
from contract_values import (  # noqa: E402
    UNCHANGED,
    Params,
    Unknown,
    evaluate,
    fmt_value,
)

UNSET, ANY = "<nothing set it>", "<left unknown>"


# ------------------------------------------------------------------------------- the model, for one kernel
def variants(op, narrow=None):
    """Every combination of the operation's supported parameter values ({} when it lists none). `narrow`, from
    the scenario, replaces the values of some parameters, to keep the search small."""
    sup = op.get("supports") or {}
    params = {**(sup.get("params") or {}), **(narrow or {})}
    names = sorted(params)
    out = []
    for combo in itertools.product(*(params[n] for n in names)):
        v = dict(zip(names, combo))
        if any(
            all(v.get(k) == x for k, x in ex.items()) for ex in sup.get("except", [])
        ):
            continue
        out.append(v)
    return out or [{}]


def variant_name(op_name, v):
    if not v:
        return op_name
    return (
        op_name
        + "["
        + ",".join(f"{k}={str(x).lower()}" for k, x in sorted(v.items()))
        + "]"
    )


def instantiate(c, scenario):
    """The entry points of every operation variant, with values computed for the scenario.

    Returns (entries, start): entries is a list of dicts
      name, op, variant, entry, units (units its init sets; for an init only), req {ref: value}, ens {ref: value},
      any {refs}, undecided {ref: text} (requirements that cannot be computed)
    and start is the state at kernel start {ref: value}.
    """
    kernel = scenario.get("kernel", {})
    operands = scenario.get("operands", {})

    def value(text, params):
        env = {**operands, "op": Params(params), "kernel": kernel}
        try:
            v = evaluate(text, env)
        except (Unknown, SyntaxError, KeyError, TypeError):
            return None
        return v if v is UNCHANGED else fmt_value(v)

    start = {}
    for ref, val in (c.get("kernel_start") or {}).get("assumes", {}).items():
        v = value(val, {})
        if v is not None and v is not UNCHANGED:
            start[ref] = v
    entries = []
    narrow = scenario.get("params") or {}
    for op_name, op in c["operations"].items():
        for v in variants(op, narrow.get(op_name)):
            # an operand combination the operation does not support (supports.unsupported) is left out
            if any(
                value(canon_val(op, e), v) in (True, 1, "1", "True")
                for e in (op.get("supports") or {}).get("unsupported", [])
            ):
                continue
            init_units = {
                canon_ref(op, r).split(".")[0]
                for r in ((op.get("init") or {}).get("ensures") or {})
            }
            for e in ENTRIES:
                en = op.get(e)
                if not en:
                    continue
                d = {
                    "needs_uninit": bool((op.get("uninit") or {}).get("compute_api")),
                    "name": f"{variant_name(op_name, v)}.{e}",
                    "op": op_name,
                    "variant": variant_name(op_name, v),
                    "entry": e,
                    "units": init_units if e == "init" else set(),
                    "req": {},
                    "ens": {},
                    "any": set(),
                    "undecided": {},
                }
                for r, val in (en.get("requires") or {}).items():
                    ref, x = canon_ref(op, r), value(canon_val(op, val), v)
                    if x is None:
                        d["undecided"][ref] = str(val)
                    elif x is not UNCHANGED:
                        d["req"][ref] = x
                for r, val in (en.get("ensures") or {}).items():
                    ref, x = canon_ref(op, r), value(canon_val(op, val), v)
                    if x is None:
                        d["any"].add(ref)  # cannot be computed: unknown afterwards
                    elif x is not UNCHANGED:
                        d["ens"][ref] = x
                d["any"] |= {canon_ref(op, r) for r in en.get("may_change") or []}
                entries.append(d)
    return entries, start


# ------------------------------------------------------------------------------- the programming-model rules
def allowed(e, last_init, inited, configured):
    """May entry point e come next? last_init: unit -> variant whose init ran last on it; inited: variants
    whose init has run since configure."""
    if e["entry"] == "hw_configure":
        return not configured
    if not configured:
        return False
    if e["entry"] == "init":  # an earlier operation that needs its uninit has called it
        return not any(
            p != e["variant"]
            and INIT_OF[p]["needs_uninit"]
            and INIT_OF[p]["units"] & e["units"]
            for p in inited
        )
    if e["entry"] in ("execute", "uninit"):
        own = INIT_OF.get(e["variant"])
        if own is None:
            return True
        if e["variant"] not in inited:
            return False
        return all(last_init.get(u) == e["variant"] for u in own["units"])
    return True


ENTRY_INDEX = {}
INIT_OF = {}


def step(state, e):
    s = dict(state)
    s.update(e["ens"])
    for r in e["any"]:
        s[r] = ANY
    return s


def broken(state, e):
    """The fields e requires that do not hold: [(ref, want, have)]."""
    out = []
    for ref, want in e["req"].items():
        have = state.get(ref, UNSET)
        if have != want:
            out.append((ref, want, have))
    return out


# ------------------------------------------------------------------------------- search in Python (reference)
def search(entries, start, steps, collect=None):
    """Breadth-first over sequences up to `steps` calls: the shortest sequence breaking each (entry point, field).
    With `collect` (a dict), every state reached after configure is recorded in it, state -> shortest sequence."""
    ENTRY_INDEX.clear()
    INIT_OF.clear()
    for e in entries:
        ENTRY_INDEX.setdefault(e["variant"], []).append(e)
        if e["entry"] == "init":
            INIT_OF[e["variant"]] = e
    first = (frozenset(start.items()), frozenset(), frozenset(), False)
    seen = {first}
    queue = deque([(first, ())])
    found = {}
    while queue:
        (st, li, ini, conf), seq = queue.popleft()
        if len(seq) >= steps:
            continue
        state, last_init, inited = dict(st), dict(li), set(ini)
        for e in entries:
            if not allowed(e, last_init, inited, conf):
                continue
            for ref, want, have in broken(state, e):
                key = (e["name"], ref)
                if key not in found:
                    found[key] = (seq + (e["name"],), want, have)
            ns = step(state, e)
            nl, ni = dict(last_init), set(inited)
            if e["entry"] == "init":
                for u in e["units"]:
                    nl[u] = e["variant"]
                ni.add(e["variant"])
            if e["entry"] == "uninit":
                ni.discard(e["variant"])
            key = (
                frozenset(ns.items()),
                frozenset(nl.items()),
                frozenset(ni),
                conf or e["entry"] == "hw_configure",
            )
            if key not in seen:
                seen.add(key)
                queue.append((key, seq + (e["name"],)))
                if collect is not None and key[3]:
                    collect.setdefault(key[0], seq + (e["name"],))
    return found, len(seen)


# ------------------------------------------------------------------------------- two kernels in a row
def cross_kernel(c, entries, start, steps1, steps2):
    """State that crosses a kernel boundary.

    Firmware does not reset the configuration between kernels (tt-1xx/trisc.cc initializes it once; the kernel loop
    writes no configuration), and each kernel's own data is initialized again when it starts (trisck.cc: do_crt1),
    so the LLK's software copies (llk_state fields marked `software`) start afresh. A kernel boundary therefore
    keeps every hardware field, forgets the software fields, and the next kernel starts with configure again.

    Kernel 1 is every sequence of up to `steps1` calls (configure included); its end states, cut down to the fields
    configure does not set (only those can carry over), are the possible starts of kernel 2. Kernel 2 is searched
    from each of them for up to `steps2` calls. Reported: the (entry point, field) pairs broken in kernel 2 that the
    single-kernel search from the clean kernel start, up to `steps2` calls, does not break.
    Returns (new, carried, n_starts): new {(entry, ref): (seq1, seq2, want, have)}, carried {ref: set of values}."""
    software = {
        f"{unit}.{name}"
        for unit, fields in (c.get("llk_state") or {}).items()
        for name, d in (fields or {}).items()
        if isinstance(d, dict) and d.get("software")
    }
    cfg = [e for e in entries if e["entry"] == "hw_configure"]
    reset_by_cfg = set.intersection(*(set(e["ens"]) for e in cfg)) if cfg else set()
    ends = {}
    search(entries, start, steps1, collect=ends)
    starts = {}  # carried part of the state -> the kernel-1 sequence that leaves it (shortest)
    for st, seq in ends.items():
        carried = frozenset(
            (r, v)
            for r, v in st
            if r not in software and r not in reset_by_cfg and start.get(r, UNSET) != v
        )
        if carried not in starts or len(seq) < len(starts[carried]):
            starts[carried] = seq
    base, _ = search(entries, start, steps2)
    new, carried_vals = {}, {}
    for carried, seq1 in sorted(starts.items(), key=lambda x: len(x[1])):
        if not carried:
            continue
        for r, v in carried:
            carried_vals.setdefault(r, set()).add(v)
        s2 = {r: v for r, v in start.items() if r not in software}
        s2.update(dict(carried))
        found, _ = search(entries, s2, steps2)
        for key, (seq2, want, have) in found.items():
            if key in base or key in new:
                continue
            new[key] = (seq1, seq2, want, have)
    return new, carried_vals, len(starts)


# ------------------------------------------------------------------------------- the Alloy model
def ident(prefix, text, table):
    if text not in table:
        base = re.sub(r"\W+", "_", text).strip("_")[:60] or "v"
        table[text] = f"{prefix}{len(table)}_{base}"
    return table[text]


def emit_alloy(entries, start, steps, scenario_name):
    fields, vals, ents = {}, {}, {}
    for e in entries:
        for r in list(e["req"]) + list(e["ens"]) + list(e["any"]):
            ident("F", r, fields)
        for x in list(e["req"].values()) + list(e["ens"].values()):
            ident("V", x, vals)
        ident("E", e["name"], ents)
    for r, x in start.items():
        ident("F", r, fields)
        ident("V", x, vals)
    v_unset, v_any = ident("V", UNSET, vals), ident("V", ANY, vals)
    variants_ = {}
    for e in entries:
        ident("O", e["variant"], variants_)
    units = sorted({u for e in entries for u in e["units"]})

    L = []
    w = L.append
    w(f"module llk_contract_{re.sub(r'\W+', '_', scenario_name)}")
    w("")
    w("/*")
    w(
        " * Generated by tools/contract_alloy.py from contract/llk_contract.yaml for one kernel"
    )
    w(f" * (examples/scenarios/{scenario_name}.yaml). Do not edit: regenerate.")
    w(" *")
    w(
        " * A Step is one call of an LLK entry point. `val` is the state after it. The facts are the programming"
    )
    w(
        " * model (configure first and once; an execute or uninit follows its own operation's init, with no other"
    )
    w(
        " * init on the units that init sets in between) and the meaning of each entry point (ensures, may_change,"
    )
    w(
        " * everything else unchanged). Each `run` asks for a sequence that ends in a call of one entry point with a"
    )
    w(" * field it requires not holding.")
    w(" */")
    w("")
    w("open util/ordering[Step]")
    w("")
    w(
        "abstract sig Field { dom: set Val }  // the values the field can hold in this kernel"
    )
    w("abstract sig Val {}")
    w("abstract sig Unit {}")
    w(
        "abstract sig Variant { initUnits: set Unit }  // the units the variant's init sets"
    )
    w("abstract sig Kind {}")
    w("one sig Configure, Init, Execute, Uninit, Reconfigure extends Kind {}")
    w("abstract sig Entry {")
    w("  kind: one Kind,")
    w("  variant: one Variant,")
    w("  units: set Unit,              // for an init: the units it sets")
    w("  req: Field -> lone Val,       // what it requires when called")
    w("  ens: Field -> lone Val,       // what it ensures on return")
    w("  anyv: set Field               // what it may leave with any value")
    w("}")
    w("")
    for u in units:
        w(f"one sig U_{u} extends Unit {{}}")
    for r, n in fields.items():
        w(f"one sig {n} extends Field {{}}  // {r}")
    for x, n in vals.items():
        w(f"one sig {n} extends Val {{}}  // {x}")
    for x, n in variants_.items():
        w(f"one sig {n} extends Variant {{}}  // {x}")
    kind = {
        "hw_configure": "Configure",
        "init": "Init",
        "execute": "Execute",
        "uninit": "Uninit",
        "reconfigure": "Reconfigure",
    }
    for e in entries:
        n = ents[e["name"]]
        w(f"one sig {n} extends Entry {{}}  // {e['name']}")
    w("")
    w("fact entries {")
    for e in entries:
        n = ents[e["name"]]

        def rel(d):
            return (
                " + ".join(f"{fields[r]}->{vals[x]}" for r, x in sorted(d.items()))
                or "none->none"
            )

        w(
            f"  {n}.kind = {kind[e['entry']]} and {n}.variant = {variants_[e['variant']]}"
        )
        w(
            f"  {n}.units = "
            + (" + ".join(f"U_{u}" for u in sorted(e["units"])) or "none")
        )
        w(f"  {n}.req = {rel(e['req'])}")
        w(f"  {n}.ens = {rel(e['ens'])}")
        w(
            f"  {n}.anyv = "
            + (" + ".join(fields[r] for r in sorted(e["any"])) or "none")
        )
    w("}")
    w("")
    dom = {}
    for r, x in start.items():
        dom.setdefault(r, set()).add(x)
    for e in entries:
        for r, x in list(e["req"].items()) + list(e["ens"].items()):
            dom.setdefault(r, set()).add(x)
    w("fact domains {")
    for r, n in fields.items():
        xs = sorted(vals[x] for x in dom.get(r, set())) + [v_unset, v_any]
        w(f"  {n}.dom = " + " + ".join(xs))
    for x, n in variants_.items():
        us = sorted(
            next(
                (
                    e["units"]
                    for e in entries
                    if e["variant"] == x and e["entry"] == "init"
                ),
                set(),
            )
        )
        w(f"  {n}.initUnits = " + (" + ".join(f"U_{u}" for u in us) or "none"))
    w("}")
    w("")
    need = sorted(
        variants_[x]
        for x in variants_
        if any(e["variant"] == x and e["needs_uninit"] for e in entries)
    )
    w(
        "// Operations whose uninit the compute API exposes: called before another operation's init on their units."
    )
    w("fun needsUninit: set Variant { " + (" + ".join(need) or "none") + " }")
    w("")
    w(
        "// The state at kernel start: the kernel-start assumptions; nothing has set any other field."
    )
    w("fun startVal: Field -> one Val {")
    st = (
        " + ".join(f"{fields[r]}->{vals[x]}" for r, x in sorted(start.items()))
        or "none->none"
    )
    w(
        f"  ({st}) + ((Field - ({' + '.join(fields[r] for r in sorted(start)) or 'none'})) -> {v_unset})"
    )
    w("}")
    w("")
    w("sig Step {")
    w("  call: one Entry,")
    w("  val: Field -> one Val,        // the state after this call")
    w("  lastInit: Unit -> lone Variant, // per unit, the variant whose init ran last")
    w(
        "  inited: set Variant           // variants whose init has run (and not their uninit)"
    )
    w("}")
    w("")
    w(
        "fun valBefore[s: Step]: Field -> one Val { s = first => startVal else s.prev.val }"
    )
    w(
        "fun lastBefore[s: Step]: Unit -> lone Variant { s = first => none -> none else s.prev.lastInit }"
    )
    w("fun initedBefore[s: Step]: set Variant { s = first => none else s.prev.inited }")
    w("")
    w("fact meaning {")
    w("  all s: Step, f: Field | s.val[f] in f.dom")
    w("  all s: Step | let e = s.call | {")
    w(
        f"    all f: Field | s.val[f] = (f in e.anyv => {v_any} else (f in e.ens.Val => e.ens[f] else valBefore[s][f]))"
    )
    w(
        "    s.lastInit = (e.kind = Init => (lastBefore[s] ++ (e.units -> e.variant)) else lastBefore[s])"
    )
    w("    s.inited = (e.kind = Init => initedBefore[s] + e.variant")
    w(
        "               else (e.kind = Uninit => initedBefore[s] - e.variant else initedBefore[s]))"
    )
    w("  }")
    w("}")
    w("")
    w("fact programmingModel {")
    w("  first.call.kind = Configure")
    w("  all s: Step - first | s.call.kind != Configure")
    w("  all s: Step | s.call.kind = Init =>")
    w(
        "    no p: (initedBefore[s] & needsUninit) - s.call.variant | some (p.initUnits & s.call.variant.initUnits)"
    )
    w("  all s: Step | s.call.kind in Execute + Uninit => {")
    w("    let own = { i: Entry | i.kind = Init and i.variant = s.call.variant } |")
    w(
        "      some own => (s.call.variant in initedBefore[s] and all u: own.units | lastBefore[s][u] = s.call.variant)"
    )
    w("  }")
    w("}")
    w("")
    w("// The fields entry point e requires that do not hold before step s.")
    w(
        "fun broken[s: Step]: set Field { { f: s.call.req.Val | valBefore[s][f] != s.call.req[f] } }"
    )
    w("")
    for e in entries:
        if not e["req"]:
            continue
        n = ents[e["name"]]
        w(f"// {e['name']}")
        w(
            f"run breaks_{n} {{ last.call = {n} and some broken[last] }} for {steps} Step"
        )
    w("")
    w(
        "// Every short sequence keeps every requirement: holds only if no run above finds a sequence."
    )
    w(f"check noneBreaks {{ all s: Step | no broken[s] }} for {steps} Step")
    return (
        "\n".join(L) + "\n",
        {v: k for k, v in fields.items()},
        {v: k for k, v in vals.items()},
        ents,
    )


JAVA = r"""
// Generated by tools/contract_alloy.py. Runs every command of an Alloy model and prints, for each sequence found,
// its calls and the requirements the last call finds broken. Uses the Alloy 6 API (org.alloytools.alloy.dist.jar).
//   javac -cp alloy.jar -d OUTDIR OUTDIR/AlloyRun.java
//   java -cp alloy.jar:OUTDIR AlloyRun OUTDIR/<scenario>.als
import edu.mit.csail.sdg.alloy4.A4Reporter;
import edu.mit.csail.sdg.ast.Command;
import edu.mit.csail.sdg.ast.Expr;
import edu.mit.csail.sdg.ast.Module;
import edu.mit.csail.sdg.parser.CompUtil;
import edu.mit.csail.sdg.translator.A4Options;
import edu.mit.csail.sdg.translator.A4Solution;
import edu.mit.csail.sdg.translator.A4Tuple;
import edu.mit.csail.sdg.translator.A4TupleSet;
import edu.mit.csail.sdg.translator.TranslateAlloyToKodkod;
import java.util.*;

public class AlloyRun {
    static String name(String atom) { return atom.replaceAll("\\$\\d+$", ""); }

    static List<String[]> tuples(A4Solution sol, Module world, String expr) throws Exception {
        Expr e = CompUtil.parseOneExpression_fromString(world, expr);
        List<String[]> out = new ArrayList<>();
        for (A4Tuple t : (A4TupleSet) sol.eval(e)) {
            String[] row = new String[t.arity()];
            for (int i = 0; i < t.arity(); i++) row[i] = name(t.atom(i));
            out.add(row);
        }
        return out;
    }

    public static void main(String[] args) throws Exception {
        A4Reporter rep = new A4Reporter();
        Module world = CompUtil.parseEverything_fromFile(rep, null, args[0]);
        A4Options opt = new A4Options();
        opt.solver = A4Options.SatSolver.SAT4J;
        int found = 0, runs = 0;
        for (Command cmd : world.getAllCommands()) {
            A4Solution sol = TranslateAlloyToKodkod.execute_command(rep, world.getAllReachableSigs(), cmd, opt);
            if (cmd.check) {
                System.out.println((sol.satisfiable() ? "COUNTEREXAMPLE " : "HOLDS ") + cmd.label);
                continue;
            }
            runs++;
            if (!sol.satisfiable()) continue;
            found++;
            System.out.println("FOUND " + cmd.label);
            // the steps in order: Step atoms sorted by their position in util/ordering
            List<String[]> next = tuples(sol, world, "next");
            List<String[]> firstL = tuples(sol, world, "first");
            Map<String, String> succ = new HashMap<>();
            for (String[] t : next) succ.put(t[0], t[1]);
            Map<String, String> call = new HashMap<>();
            for (String[] t : tuples(sol, world, "Step <: call")) call.put(t[0], t[1]);
            int i = 1;
            for (String s = firstL.isEmpty() ? null : firstL.get(0)[0]; s != null; s = succ.get(s), i++)
                System.out.println("  " + i + ". " + call.get(s));
            for (String[] t : tuples(sol, world, "broken[last]"))
                System.out.println("  broken: " + t[0]);
        }
        System.out.println("alloy: " + found + " of " + runs + " entry points can be called with a requirement broken");
    }
}
"""


def legend(fields_by_id, vals_by_id, ents):
    """Readable names for the Alloy atoms, printed next to the model."""
    rows = [f"{k} = {v}" for k, v in sorted(fields_by_id.items())]
    rows += [f"{k} = {v}" for k, v in sorted(vals_by_id.items())]
    rows += [f"{v} = {k}" for k, v in sorted(ents.items(), key=lambda x: x[1])]
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["search", "alloy", "cross"])
    ap.add_argument("contract")
    ap.add_argument("scenario")
    ap.add_argument("outdir", nargs="?")
    ap.add_argument(
        "--steps",
        type=int,
        default=5,
        help="the longest sequence, configure included (default 5)",
    )
    ap.add_argument(
        "--steps1",
        type=int,
        default=4,
        help="cross: the longest first kernel, configure included (default 4)",
    )
    a = ap.parse_args()
    c = load(a.contract)
    scen = yaml.safe_load(open(a.scenario))
    sname = Path(a.scenario).stem
    entries, start = instantiate(c, scen)
    if a.cmd == "cross":
        steps2 = a.steps if a.steps != 5 else 3
        new, carried, nstarts = cross_kernel(c, entries, start, a.steps1, steps2)
        print(
            f"contract-alloy cross: {sname}, kernel 1 up to {a.steps1} calls, kernel 2 up to {steps2} calls; "
            f"hardware state kept, software state reset, kernel 2 starts with configure"
        )
        print(f"\n  fields configure does not set that kernel 1 can leave changed ({nstarts - 1} distinct carried states):")
        for r in sorted(carried):
            print(f"    {r}: kernel start {start.get(r, UNSET)}, can be left at {', '.join(sorted(map(str, carried[r])))}")
        by_entry = {}
        for (ename, ref), row in sorted(new.items()):
            by_entry.setdefault(ename, []).append((ref,) + row)
        for ename, rows in by_entry.items():
            print(f"\n  {ename}")
            for ref, seq1, seq2, want, have in rows:
                print(f"    {ref} = {want}: is {have}")
                print(f"      kernel 1: {' ; '.join(seq1)}")
                print(f"      kernel 2: {' ; '.join(seq2)}")
        print(
            f"\ncontract-alloy cross: {len(by_entry)} entry points, {len(new)} (entry point, field) pairs broken only "
            f"after an earlier kernel; {len(carried)} fields carry over"
        )
        return
    if a.cmd == "search":
        found, nstates = search(entries, start, a.steps)
        print(
            f"contract-alloy search: {sname}, {len(entries)} entry points of "
            f"{len({e['variant'] for e in entries})} operation variants, up to {a.steps} calls"
        )
        by_entry = {}
        for (ename, ref), (seq, want, have) in sorted(
            found.items(), key=lambda x: (len(x[1][0]), x[0])
        ):
            by_entry.setdefault(ename, []).append((ref, seq, want, have))
        for ename, rows in by_entry.items():
            print(f"\n  {ename}")
            for ref, seq, want, have in rows:
                print(f"    {ref} = {want}: is {have}")
                print(f"      after {' ; '.join(seq)}")
        print(
            f"\ncontract-alloy search: {len(by_entry)} entry points can be called with a requirement broken, "
            f"{len(found)} (entry point, field) pairs; {nstates} states visited"
        )
        return
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    als, fby, vby, ents = emit_alloy(entries, start, a.steps, sname)
    (out / f"{sname}.als").write_text(als)
    (out / f"{sname}.legend.txt").write_text(legend(fby, vby, ents))
    (out / "AlloyRun.java").write_text(JAVA.lstrip())
    print(
        f"contract-alloy: wrote {out / (sname + '.als')} ({len(entries)} entry points, {a.steps} steps)"
    )


if __name__ == "__main__":
    main()
