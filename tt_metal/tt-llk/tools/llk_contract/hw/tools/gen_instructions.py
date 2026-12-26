#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gen-instructions: a catalogue of every Tensix instruction, from tt-isa-documentation, as hw/tensix_instructions.yaml.

For each instruction page (the Blackhole page where it has its own, otherwise the Wormhole page it defers to):
  summary      the page's summary sentence
  unit         the backend execution unit
  reads        configuration fields its functional model reads (ConfigState, ThreadConfig, Config)
  constraints  every case the functional model or the prose marks UnsupportedFunctionality, UndefinedBehavior
               or NonContractualBehavior: the enclosing conditions of the model, the comment or sentence that goes
               with it, and the section it is in
  scheduling   the paragraphs of the page's "Instruction scheduling" section
  isa          the page, for citations
This is a mechanical extract, so that no instruction is left without an entry; the hand-written files
(tensix_rules.yaml, tensix_ordering.yaml) say more for the instructions they cover. Regenerate it when the
documentation changes, and compare: a changed constraint is a change to check.

Usage:
  python3 hw/tools/gen_instructions.py path/to/tt-isa-documentation [--out hw/tensix_instructions.yaml]
"""

import argparse
import re
import subprocess
from pathlib import Path

import yaml

HW = Path(__file__).resolve().parent.parent
KIND = re.compile(
    r"\b(UnsupportedFunctionality|UndefinedBehavior|NonContractualBehavior)\b"
)
READS = re.compile(
    r"\b(?:ConfigState|Config(?:\[[^\]]*\])?|ThreadConfig\[[^\]]*\])\.(?:THCON_SEC\[[^\]]*\]\.|UNP\[[^\]]*\]\.)?(\w+)"
)
CONCEPTS = {  # pages that describe state or a unit rather than one instruction
    "Dst",
    "SrcASrcB",
    "LReg",
    "RWCs",
    "ADCs",
    "MOPExpander",
    "MatrixUnit",
    "MatrixUnitArithmetic",
    "VectorUnit",
    "ScalarUnit",
    "SyncUnit",
    "MiscellaneousUnit",
    "ConfigurationUnit",
    "BackendConfiguration",
    "WaitGate",
    "REG2FLOP_Configuration",
}
NOT_INSTRUCTIONS = {"README", "FloatBitPatterns"}


def page_for(isa, name):
    b = isa / "BlackholeA0/TensixTile/TensixCoprocessor" / f"{name}.md"
    if b.exists() and len(b.read_text().splitlines()) > 5:
        return b, f"TensixTile/TensixCoprocessor/{name}.md"
    w = isa / "WormholeB0/TensixTile/TensixCoprocessor" / f"{name}.md"
    return (
        (w, f"WormholeB0/TensixTile/TensixCoprocessor/{name}.md")
        if w.exists()
        else (None, None)
    )


def clean(s):
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)  # links to their text
    return " ".join(s.replace("`", "").split())


def scan(text):
    lines = text.split("\n")
    sec, sections = "", []
    for line in lines:
        m = re.match(r"^#{1,6} (.+)$", line)
        if m:
            sec = m.group(1).strip()  # as written: citations name the heading exactly
        sections.append(sec)
    found, reads = [], []
    incode, stack, depth = False, [], 0
    for i, line in enumerate(lines):
        if line.startswith("```"):
            incode, stack, depth = not incode, [], 0
            continue
        if incode:
            code = line.split("//")[0]
            reads += READS.findall(code)
            m = re.match(r"\s*(\}?\s*else\s+)?if\s*\((.*)\)\s*\{?\s*$", code)
            m2 = re.match(r"\s*\}?\s*else\s*\{\s*$", code)
            k = KIND.search(line)
            if k:
                note = line.split("//", 1)[1].strip() if "//" in line else ""
                when = [c for _, c in stack]
                if m:  # the condition is on this line
                    when.append(m.group(2))
                ctx = [ln.strip() for ln in lines[max(0, i - 2) : i + 1] if ln.strip()]
                found.append(
                    {
                        "kind": k.group(1),
                        "when": " and ".join(f"({c})" for c in when) or "",
                        "note": clean(note),
                        "code": " ".join(ctx)[:300],
                        "section": sections[i],
                    }
                )
            if m:
                if m.group(1) and stack:
                    stack.pop()
                stack.append((depth, m.group(2)))
            elif m2 and stack:
                d, c = stack.pop()
                stack.append((d, f"not ({c})"))
            depth += code.count("{") - code.count("}")
            while stack and stack[-1][0] >= depth and not (m or m2):
                stack.pop()
        else:
            k = KIND.search(line)
            if k:
                sents = re.split(r"(?<=[.!?])\s+(?=[A-Z`(])", line)
                hit = [s for s in sents if KIND.search(s)]
                found.append(
                    {
                        "kind": k.group(1),
                        "when": "",
                        "note": clean(hit[0] if hit else line)[:600],
                        "section": sections[i],
                    }
                )
    sched, insched = [], False
    for line in lines:
        if re.match(r"^## ", line):
            insched = line.strip() == "## Instruction scheduling"
            continue
        if insched and line.strip() and not line.startswith("```"):
            sched.append(clean(re.sub(r"^>\s*(\[!\w+\])?\s*", "", line)))
    model, inmodel, incode2 = [], False, False
    for line in lines:
        if re.match(r"^## ", line):
            inmodel = line.strip() == "## Functional model"
            continue
        if inmodel and line.startswith("```"):
            incode2 = not incode2
            continue
        if inmodel and incode2 and line.strip():
            model.append(line.rstrip())
    summ = re.search(r"\*\*Summary:\*\*[ \t]*(.+)", text) or re.search(
        r"^# .+\n\n((?!\*\*)[^\n#].+)", text
    )
    unit = re.search(r"\*\*Backend execution unit:\*\*\s*(.+)", text)
    title = re.match(r"^# (.+)$", lines[0])
    return {
        "title": clean(title.group(1)) if title else "",
        "summary": (
            clean(summ.group(1)) if summ and not summ.group(1).startswith("**") else ""
        )
        or (clean(title.group(1)) if title else ""),
        "unit": clean(unit.group(1)) if unit else "",
        "reads": sorted(set(reads)),
        "constraints": found,
        "scheduling": [
            s for s in sched if s and s not in ("[!CAUTION]", "[!WARNING]", "[!NOTE]")
        ],
        "model": model,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("isa")
    ap.add_argument("--out", default=str(HW / "tensix_instructions.yaml"))
    a = ap.parse_args()
    isa = Path(a.isa).expanduser()
    names = sorted(
        {
            p.stem
            for d in ("WormholeB0", "BlackholeA0")
            for p in (isa / d / "TensixTile/TensixCoprocessor").glob("*.md")
        }
        - NOT_INSTRUCTIONS
    )
    try:
        rev = subprocess.run(
            ["git", "-C", str(isa), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError:
        rev = ""
    entries = {}
    for n in names:
        path, cite = page_for(isa, n)
        if not path:
            continue
        e = scan(path.read_text())
        e["isa"] = cite
        # the functional model itself only where the page says nothing else an implementer must keep
        model = e.pop("model")
        if not e["constraints"] and not e["scheduling"] and model:
            e["model"] = "\n".join(model[:40])
        if n in CONCEPTS:
            e["concept"] = True
        entries[n] = e
    doc = {
        "contract": {
            "name": "Tensix instructions",
            "arch": "blackhole",
            "isa": f"tt-isa-documentation {rev}",
            "generated_by": "hw/tools/gen_instructions.py; do not edit, regenerate",
        },
        "instructions": entries,
    }
    head = (
        "# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC\n# SPDX-License-Identifier: Apache-2.0\n\n"
        "# Tensix instruction catalogue, Blackhole: every instruction page of tt-isa-documentation, extracted.\n"
        "# constraints: what the page marks UnsupportedFunctionality (do not rely on it), UndefinedBehavior (never do\n"
        "# it) or NonContractualBehavior (silicon does it today, not guaranteed); `when` is the enclosing condition in\n"
        "# the functional model. scheduling: the page's instruction-scheduling rules. reads: configuration fields the\n"
        "# functional model reads (see tensix_registers.yaml for their words).\n\n"
    )
    Path(a.out).write_text(
        head + yaml.safe_dump(doc, sort_keys=False, width=120, allow_unicode=True)
    )
    n_c = sum(len(e["constraints"]) for e in entries.values())
    n_s = sum(len(e["scheduling"]) for e in entries.values())
    print(
        f"gen-instructions: {len(entries)} instructions, {n_c} constraints, {n_s} scheduling rules -> {a.out}"
    )


if __name__ == "__main__":
    main()
