#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""hw-guide: the hardware contract as one Markdown page, for a person or an agent writing Tensix code.

For each instruction: what it is used for, the operand formats it is legal for, what it needs in the configuration
when it executes (with the registers to write), and the ordering rules that involve it. Then every ordering rule,
and every state field with its registers. Generated from tensix_state.yaml, tensix_rules.yaml and
tensix_ordering.yaml; it adds nothing to them. PyYAML only.

Usage:
  python3 hw/tools/hw_guide.py [HW_DIR] [--out FILE]
"""

import argparse
import re
from pathlib import Path

import yaml

HW = Path(__file__).resolve().parent.parent


def regs_text(f, inst=None):
    r = f.get("regs")
    if isinstance(r, dict) and inst in r:
        r = r[inst]
    if r is None:
        return (
            f"(program: {f.get('meaning', '')})" if f.get("kind") == "program" else ""
        )
    if isinstance(r, dict):
        return "; ".join(
            f"{k}: {', '.join(v) if isinstance(v, list) else v}" for k, v in r.items()
        )
    return ", ".join(r) if isinstance(r, list) else str(r)


def field_of(state, ref):
    m = re.match(r"^(\w+)\.(\w+)(?:\[(\w+)\])?$", ref)
    return state.get(m.group(1), {}).get(m.group(2), {}) if m else {}


def cell(x):
    return str(x).replace("|", "\\|").replace("\n", " ")


UNIT_WORDS = {  # which unit an instruction runs in, as the ordering rules name it
    "Matrix Unit": {
        "MVMUL",
        "ELWADD",
        "ELWSUB",
        "ELWMUL",
        "GMPOOL",
        "GAPOOL",
        "MOVA2D",
        "MOVB2D",
        "MOVD2A",
        "MOVD2B",
        "MOVB2A",
        "ZEROACC",
    },
    "Vector Unit": {"SFPLOAD", "SFPSTORE"},
}


def mentions(rule, instr):
    text = f"{rule['first']} {rule['then']}"
    words = set(re.findall(r"[A-Z][A-Z0-9_]{2,}", text))
    mine = set(re.findall(r"[A-Z][A-Z0-9_]{2,}", instr))
    if words & mine:
        return True
    return any(u in text and mine & ins for u, ins in UNIT_WORDS.items())


def guide(hw_dir, core=False):
    st = yaml.safe_load(open(hw_dir / "tensix_state.yaml"))
    rules = yaml.safe_load(open(hw_dir / "tensix_rules.yaml"))
    op = hw_dir / "tensix_ordering.yaml"
    ordering = (yaml.safe_load(open(op)) or {}).get("rules", {}) if op.exists() else {}
    state = st["state"]
    npath = hw_dir / "noc.yaml"
    noc = (yaml.safe_load(open(npath)) or {}).get("rules", {}) if npath.exists() else {}
    ipath = hw_dir / "tensix_instructions.yaml"
    catalogue = (
        (yaml.safe_load(open(ipath)) or {}).get("instructions", {})
        if ipath.exists()
        else {}
    )
    rpath = hw_dir / "tensix_registers.yaml"
    regmap = (
        (yaml.safe_load(open(rpath)) or {}).get("fields", {}) if rpath.exists() else {}
    )
    out = [
        "# Tensix hardware contract (Blackhole): a guide for writing Tensix code",
        "",
        f"Generated from `hw/` ({st['contract'].get('isa', '')}). Every rule cites the ISA documentation; "
        "nothing here names software. Use it as a checklist: before an instruction executes, every field in its "
        "table must hold the value given (MUST), and the ordering rules that involve it must be kept.",
        "",
        "Values: `X if C` means X when C holds and anything otherwise; `st('unit.Field')` is the value that field "
        "holds at the time; `srcA`, `srcB`, `out` are the operands (`format.l1` in L1, `format.unpacked` in the "
        "source register, `format.dest` in Dst). Each field names the registers (`cfg_defines.h`) that hold it.",
        "",
        "Contents: (1) the instructions with hand-written requirements; (2) ordering rules on one core; (3) NoC, RISCV "
        "memory-ordering and Ethernet rules; (4) every instruction of the ISA, extracted: its summary, the "
        "configuration it reads, what the ISA marks unsupported or undefined, and its scheduling rules; (5) the "
        "state fields. A register word index (as in a raw configuration write) is looked up in "
        "`hw/tensix_registers.yaml` (`by_word`); a name in `fields` gives `[space, word, shift, mask]`.",
        "",
        "## Instructions with requirements",
        "",
    ]
    for name, a in rules.get("actions", {}).items():
        out += [
            f"### {a['instruction']}: `{name}`",
            "",
            " ".join(str(a.get("description", "")).split()),
            "",
        ]
        if a.get("params"):
            out += [
                "Parameters: "
                + "; ".join(f"`{k}`: {v}" for k, v in a["params"].items()),
                "",
            ]
        for lg in a.get("legal", []):
            out.append(
                f"- Legal only when `{lg['expr']}`"
                + (f": {lg['why']}" if lg.get("why") else "")
            )
        if a.get("legal"):
            out.append("")
        rows = []
        for ref, item in a.get("requires", {}).items():
            f = field_of(state, ref)
            inst = ref[ref.index("[") + 1 : -1] if ref.endswith("]") else None
            rows.append(
                f"| `{ref}` | `{cell(item['value'])}` | {item.get('level', 'MUST')} | "
                f"{cell(regs_text(f, inst))} | {cell(item.get('why', f.get('meaning', '')))} |"
            )
        out += [
            "| Field | Must hold | Level | Registers | Why |",
            "| --- | --- | --- | --- | --- |",
            *rows,
            "",
        ]
        rel = [rid for rid, r in ordering.items() if mentions(r, a["instruction"])]
        if rel:
            out += [
                "Ordering rules: " + ", ".join(f"[{r}](#{r.lower()})" for r in rel),
                "",
            ]
    out += ["## Ordering rules", ""]
    for rid, r in ordering.items():
        out += [
            f"### {rid}",
            "",
            f"- **First:** {r['first']}",
            f"- **Then:** {r['then']}"
            + (" (on another thread)" if r.get("threads") == "across" else ""),
            f"- **{r['level']}:** {r['rule']}",
            f"- **Otherwise:** {r['else']}",
            f"- ISA: {r['isa']}",
            "",
        ]
    if noc:
        out += ["## NoC, RISCV memory ordering and Ethernet", ""]
        for rid, r in noc.items():
            out += [
                f"### {rid}",
                "",
                f"- **About:** {r['about']}",
                f"- **{r['level']}:** {r['rule']}",
                f"- **Otherwise:** {r['else']}",
                f"- ISA: {r['isa']}",
                "",
            ]
    if catalogue and not core:
        kinds = {
            "UnsupportedFunctionality": "UNSUPPORTED (do not rely on it)",
            "UndefinedBehavior": "UNDEFINED (never do it)",
            "NonContractualBehavior": "NON-CONTRACTUAL (silicon does it today; not guaranteed)",
        }
        out += [
            "## Every instruction, from the ISA",
            "",
            "Extracted mechanically from each instruction page; `when` is the enclosing condition in the page's "
            "functional model. Where an instruction also appears above, the requirements above come first.",
            "",
        ]
        for iname, e in catalogue.items():
            out += [f"### {iname}" + (" (concept)" if e.get("concept") else ""), ""]
            out.append(
                f"{e.get('summary', '')}"
                + (f" Unit: {e['unit']}." if e.get("unit") else "")
            )
            out.append("")
            if e.get("reads"):
                rs = []
                for r in e["reads"]:
                    m = regmap.get(r) or regmap.get(r + "_Base")
                    rs.append(f"`{r}`" + (f" ({m[0]} word {m[1]})" if m else ""))
                out += ["Reads configuration: " + ", ".join(rs), ""]
            for c in e.get("constraints", []):
                txt = c.get("note") or c.get("code", "")
                out.append(
                    f"- {kinds[c['kind']]}"
                    + (f" when `{c['when']}`" if c.get("when") else "")
                    + (f": {txt}" if txt else "")
                    + f" ({c.get('section', '')})"
                )
            if e.get("constraints"):
                out.append("")
            for para in e.get("scheduling", []):
                out.append(f"- Scheduling: {para}")
            if e.get("scheduling"):
                out.append("")
            if e.get("model"):
                out += [
                    "Functional model (from the ISA):",
                    "",
                    "```c",
                    e["model"],
                    "```",
                    "",
                ]
            out += [f"ISA: {e['isa']}", ""]
    out += [
        "## State",
        "",
        "| Field | Registers | Read by | Meaning |",
        "| --- | --- | --- | --- |",
    ]
    for unit, fields in state.items():
        for fname, f in fields.items():
            out.append(
                f"| `{unit}.{fname}` | {cell(regs_text(f))} | {cell(f.get('read_by', ''))} | {cell(f.get('meaning', ''))} |"
            )
    prov = rules.get("provisional", [])
    if prov:
        out += ["", "## Not established by the ISA documentation (SHOULD)", ""]
        for p in prov:
            out.append(
                f"- **{p['id']}** {' '.join(str(p['rule']).split())} ({p['status']})"
            )
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("hw", nargs="?", default=str(HW))
    ap.add_argument("--out", help="write here instead of printing")
    ap.add_argument(
        "--core",
        action="store_true",
        help="leave out the extracted catalogue of every instruction (a shorter page)",
    )
    a = ap.parse_args()
    text = guide(Path(a.hw), a.core)
    if a.out:
        Path(a.out).write_text(text)
        print(f"hw-guide: wrote {a.out} ({len(text.splitlines())} lines)")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
