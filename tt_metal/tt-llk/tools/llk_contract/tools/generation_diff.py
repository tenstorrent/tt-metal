#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""generation-diff: how much of the Blackhole hardware contract carries over to another Tensix generation.

The claim of the two-layer split is that the hardware layer (hw/) is what changes from one generation to the next, and the LLK
contract above it is what stays. This tool measures the first half for Wormhole B0, without writing a Wormhole hw/:

  fields        each of the 70 state fields: are its registers in the target's cfg_defines.h, at the same bit
                position and width (only the word address differs, which the generated register map absorbs), with
                another width, or missing?
  formats       the data formats hw/ names, against the target's DataFormat enum (tensix_types.h)
  requirements  each requirement and legality condition of each action that cites the ISA: does the cited section
                of the (shared) WormholeB0 page say anything about Blackhole near the field? Most pages are written
                for Wormhole and mark where Blackhole differs ("On Blackhole ...", `TTArchitecture == Blackhole`), so
                a section with no such mark within three lines of a line naming the field (its registers, or their
                field names) carries over as written, and one with it needs reading. This is a heuristic on text, not
                a reading: it finds where to look. A requirement on a field the target lacks does not carry over.

The second half, how much of the LLK contract carries over, is measured by running check-code against the target's
LLK with LLK_ARCH=wormhole_b0 (see the README).

Usage, from the folder above tools/:
  python3 tools/generation_diff.py TT_METAL ISA_DOC [--arch wormhole_b0] [--md docs/generation_wormhole.md]
"""

import argparse
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
HW = HERE.parent / "hw"
CFG = {
    "blackhole": "tt_metal/hw/inc/internal/tt-1xx/blackhole/cfg_defines.h",
    "wormhole_b0": "tt_metal/hw/inc/internal/tt-1xx/wormhole/wormhole_b0_defines/cfg_defines.h",
}
TYPES = {
    "blackhole": "tt_metal/hw/inc/internal/tt-1xx/blackhole/tensix_types.h",
    "wormhole_b0": "tt_metal/hw/inc/internal/tt-1xx/wormhole/wormhole_b0_defines/tensix_types.h",
}
REF = re.compile(r"^(\w+)\.(\w+)(?:\[(\w+)\])?$")
CITE = re.compile(r"^'?(.+?\.md)(?:\s*§\s*\"(.+)\")?'?$")


def regs_of(text):
    """name -> (word address, shift, mask) for every field of cfg_defines.h."""
    out = {}
    for m in re.finditer(r"#define\s+(\w+?)_ADDR32\s+(\d+)", text):
        out.setdefault(m.group(1), [None, None, None])[0] = int(m.group(2))
    for m in re.finditer(r"#define\s+(\w+?)_SHAMT\s+(\d+)", text):
        out.setdefault(m.group(1), [None, None, None])[1] = int(m.group(2))
    for m in re.finditer(r"#define\s+(\w+?)_MASK\s+(0x[0-9a-fA-F]+|\d+)", text):
        out.setdefault(m.group(1), [None, None, None])[2] = int(m.group(2), 0)
    return {k: tuple(v) for k, v in out.items()}


def flat(x):
    if isinstance(x, str):
        return [x]
    if isinstance(x, list):
        return [y for z in x for y in flat(z)]
    if isinstance(x, dict):
        return [y for z in x.values() for y in flat(z)]
    return []


def section(isa, cite):
    """The text of a cited section (heading to the next heading of the same or a higher level), or None."""
    m = CITE.match(cite.strip())
    if not m:
        return None
    path = m.group(1)
    page = isa / path if path.startswith(("WormholeB0/", "BlackholeA0/")) else isa / "BlackholeA0" / path
    if not page.exists():
        return None
    lines = page.read_text().splitlines()
    if not m.group(2):
        return "\n".join(lines)
    want = m.group(2).strip()
    out, level, code = [], None, False
    for ln in lines:
        if ln.startswith("```"):
            code = not code
        if not code and ln.startswith("#"):
            lv = len(ln) - len(ln.lstrip("#"))
            if level is not None and lv <= level:
                break
            if level is None and ln.lstrip("#").strip() == want:
                level = lv
                continue
        if level is not None:
            out.append(ln)
    return "\n".join(out) if level is not None else None


GENERIC = {"Enable", "Base", "mask", "select", "enable", "Phase", "address", "data", "format"}


def tokens(state, fref):
    """Names by which an ISA page may mention a field: its registers and their field parts (heuristic)."""
    if not fref:
        return set()
    unit, name = fref.split(".")
    f = state.get(unit, {}).get(name, {})
    out = {name}
    for r in flat(f.get("regs") or []):
        parts = r.split("_")
        out.add(r)
        for k in (1, 2, 3, 4):
            t = "_".join(parts[-k:])
            if len(t) >= 6 and t not in GENERIC:
                out.add(t)
    return out


def near(text, toks, window=3):
    """Is a line that mentions Blackhole within `window` lines of a line that names the field? (paragraphs are
    single lines in these pages, so a paragraph that mentions both counts)"""
    lines = text.splitlines()
    bh = [i for i, ln in enumerate(lines) if "Blackhole" in ln]
    named = [i for i, ln in enumerate(lines) if any(t in ln for t in toks)]
    return any(abs(i - j) <= window for i in bh for j in named)


def formats_of(text):
    m = re.search(r"enum\s+class\s+DataFormat\b[^{]*\{(.*?)\}", text, re.S) or re.search(
        r"enum\s+DataFormat\b[^{]*\{(.*?)\}", text, re.S
    )
    body = m.group(1) if m else ""
    return {
        n: int(v, 0)
        for n, v in re.findall(r"\b(\w+)\s*=\s*(0x[0-9a-fA-F]+|\d+)", re.sub(r"//.*", "", body))
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tt_metal")
    ap.add_argument("isa")
    ap.add_argument("--arch", default="wormhole_b0")
    ap.add_argument("--md")
    a = ap.parse_args()
    tm, isa = Path(a.tt_metal), Path(a.isa)
    src, dst = regs_of((tm / CFG["blackhole"]).read_text()), regs_of((tm / CFG[a.arch]).read_text())
    state = yaml.safe_load(open(HW / "tensix_state.yaml"))["state"]
    rules = yaml.safe_load(open(HW / "tensix_rules.yaml"))

    # fields
    field_status, field_note = {}, {}
    for unit, fields in state.items():
        for name, f in fields.items():
            ref = f"{unit}.{name}"
            if f.get("kind") == "program" or not f.get("regs"):
                field_status[ref], field_note[ref] = "program", "not a register (MOP, replay, ADDR_MOD, counter)"
                continue
            worst, notes = "same", []
            for r in flat(f["regs"]):
                if r not in dst:
                    worst = "missing"
                    notes.append(f"`{r}` not in the target")
                    continue
                (aw, sh, mk), (aw2, sh2, mk2) = src.get(r, (None,) * 3), dst[r]
                if (sh, mk) != (sh2, mk2):
                    if worst != "missing":
                        worst = "width"
                    notes.append(
                        f"`{r}`: bits {sh}+{bin(mk >> sh).count('1') if mk and sh is not None else '?'} -> "
                        f"{sh2}+{bin(mk2 >> sh2).count('1') if mk2 and sh2 is not None else '?'}"
                    )
                elif aw != aw2 and worst == "same":
                    worst = "renumbered"
            field_status[ref], field_note[ref] = worst, "; ".join(notes)
    counts = {}
    for s in field_status.values():
        counts[s] = counts.get(s, 0) + 1

    # formats
    fsrc = formats_of((tm / TYPES["blackhole"]).read_text())
    fdst = formats_of((tm / TYPES[a.arch]).read_text())
    fmt_rows = []
    for name, d in rules["formats"].items():
        code = d.get("code") if isinstance(d, dict) else None
        v = fdst.get(name)
        fmt_rows.append((name, code, v is not None and (v & 0xF) == code, v))

    # requirements
    req_rows = []
    for aname, act in rules["actions"].items():
        items = [(f"requires {k}", v) for k, v in (act.get("requires") or {}).items()]
        items += [(f"legal {i}", v) for i, v in enumerate(act.get("legal") or [])]
        for what, v in items:
            ref = what.split(" ", 1)[1]
            m = REF.match(ref)
            fref = f"{m.group(1)}.{m.group(2)}" if m else None
            cite = v.get("isa") if isinstance(v, dict) else None
            if fref and field_status.get(fref) == "missing":
                status = "field missing"
            elif fref and field_status.get(fref) == "width":
                status = "field has another width: check the value fits"
            elif not cite:
                status = "no citation (a job requirement, `why`)"
            else:
                text = section(isa, cite)
                if text is None:
                    status = "citation not found"
                elif "Blackhole" not in text:
                    status = "carries over as cited"
                elif near(text, tokens(state, fref)):
                    status = "Blackhole-specific text on this field: read it"
                else:
                    status = "carries over (Blackhole mentioned elsewhere in the section)"
            req_rows.append((aname, what, fref, status, cite or ""))
    rc = {}
    for r in req_rows:
        rc[r[3]] = rc.get(r[3], 0) + 1

    n_fields = len(field_status)
    reqs = [r for r in req_rows if r[1].startswith("requires")]
    summary = (
        f"generation-diff: Blackhole -> {a.arch}: {n_fields} fields: "
        + ", ".join(f"{counts.get(k, 0)} {k}" for k in ("same", "renumbered", "width", "missing", "program"))
        + f"; {len(req_rows)} requirements and legality conditions ({len(reqs)} requirements): "
        + ", ".join(f"{v} {k}" for k, v in sorted(rc.items(), key=lambda x: -x[1]))
        + f"; formats: {sum(1 for r in fmt_rows if r[2])} of {len(fmt_rows)} in the target's DataFormat with the same code"
    )
    print(summary)
    if a.md:
        L = [
            f"# What carries over from Blackhole to {a.arch} (generated by tools/generation_diff.py)",
            "",
            summary.replace("generation-diff: ", ""),
            "",
            "Fields: `same` = same register, bit position and width at the same word address; `renumbered` = same "
            "bit position and width, another word address (the generated register map absorbs it); `width` = the "
            "field is narrower or wider or at another bit position; `missing` = a register the target does not have; "
            "`program` = not a register.",
            "",
            "## Fields that do not carry over unchanged",
            "",
            "| Field | Status | Detail |",
            "| --- | --- | --- |",
        ]
        L += [
            f"| `{k}` | {s} | {field_note[k]} |"
            for k, s in sorted(field_status.items())
            if s in ("width", "missing")
        ]
        L += ["", "## Requirements and legality conditions", "", "| Action | Item | Status | Citation |", "| --- | --- | --- | --- |"]
        L += [
            f"| {an} | {w} | {st} | {c.replace('|', '/')} |"
            for an, w, f, st, c in req_rows
            if st != "carries over as cited"
        ]
        L += ["", f"The other {rc.get('carries over as cited', 0)} carry over as cited.", ""]
        L += ["## Formats", "", "| hw/ name | hw/ code | target DataFormat value | carries over |", "| --- | --- | --- | --- |"]
        L += [f"| {n} | {c} | {v if v is not None else 'not defined'} | {'yes' if ok else '**no**'} |" for n, c, ok, v in fmt_rows]
        Path(a.md).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
