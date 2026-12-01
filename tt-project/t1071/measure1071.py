#!/usr/bin/env python3
"""t1071: the timing table of the two blx04 jobs of drive_t1071.py (arms before and after), host only.

  measure1071.py [<out folder, default /home/smarton/fasth3/data/t1071/out>] [<sha12, default a851b7656b8b>]

Reads <out>/<sha12>-before/results.jsonl and <out>/<sha12>-after/results.jsonl and writes <out>/<sha12>-table.json
and -table.md. Per block: the first clip against the mean of the block's later clips (steady), whole clip and by
section, with the programs the first clip added; the bytes of a block's clips against each other and across the arms;
the extra warm clip of arm after (seconds, programs, DRAM); one steady clip split into sections and forwards, with
the residue named. A missing arm or block is named, never filled in.
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1071/out")
SHA = sys.argv[2] if len(sys.argv) > 2 else "a851b7656b8b"
SECTIONS = ("encoder", "vae_encode", "denoising", "audio", "vae")
TARGET_S = 3.7  # the 10 s clip's target


def rows(arm):
    path = OUT / f"{SHA}-{arm}" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def mean(values):
    values = list(values)
    return round(sum(values) / len(values), 3) if values else None


def used(rec):
    dram = rec.get("dram") or {}
    if "total_bytes_allocated_per_bank" not in dram:
        return None
    return dram["total_bytes_allocated_per_bank"] * dram.get("num_banks", 1)


def block(recs, name):
    clips = [r for r in recs if r["block"] == name]
    if not clips:
        return None
    first, later = clips[0], clips[1:]
    steady = {"wall_s": mean(r["wall_s"] for r in later),
              **{s: mean(r["sections_s"].get(s, 0.0) for r in later) for s in SECTIONS}}
    out = {"clips": len(clips), "prompt_tokens": first["prompt_tokens"], "presentation_tokens": first["presentation_tokens"],
           "encoder_bucket": first.get("encoder_bucket"), "packed_rows": first["packed_rows"], "rung": first["rung"],
           "as_planned": all(r.get("as_planned") for r in clips), "job": first.get("job"),
           "first": {"wall_s": first["wall_s"], **{s: first["sections_s"].get(s, 0.0) for s in SECTIONS}},
           "first_programs_added": first["programs_after"] - first["programs_before"],
           "first_cache_misses": first.get("cache_misses"), "first_step_s": first["step_s"],
           "later_programs_added": [r["programs_after"] - r["programs_before"] for r in later],
           "steady": steady, "steady_step_s": [mean(col) for col in zip(*(r["step_s"] for r in later))],
           "same_bytes_in_block": len({(r["frames_sha256"], r["audio_sha256"]) for r in clips}) == 1,
           "frames_sha256": first["frames_sha256"], "audio_sha256": first["audio_sha256"],
           "reused": any(r.get("reused") for r in clips), "load1": [r.get("load1") for r in clips],
           "mem_avail_gb": [r.get("mem_avail_gb") for r in clips], "dram_used_after_first": used(first)}
    if later:
        out["stall_s"] = {"wall_s": round(first["wall_s"] - steady["wall_s"], 3),
                          **{s: round(first["sections_s"].get(s, 0.0) - steady[s], 3) for s in SECTIONS}}
        n = out["first_programs_added"]
        out["stall_s_a_program"] = round(out["stall_s"]["wall_s"] / n, 3) if n else None
    return out


def main():
    table = {"head": SHA, "arms": {}, "missing": []}
    for arm in ("before", "after"):
        recs = rows(arm)
        if not recs:
            table["missing"].append(arm)
            continue
        names = list(dict.fromkeys(r["block"] for r in recs))
        setup = OUT / f"{SHA}-{arm}" / "setup.json"
        table["arms"][arm] = {"blocks": {name: block(recs, name) for name in names},
                              "setup": json.loads(setup.read_text()) if setup.exists() else None,
                              "ended": "done" if (OUT / f"{SHA}-{arm}" / "done").exists() else "not done"}
    before, after = (table["arms"].get(arm, {}).get("blocks", {}) for arm in ("before", "after"))
    table["same_bytes_across_arms"] = {
        name: (before[name]["frames_sha256"], before[name]["audio_sha256"])
        == (after[name]["frames_sha256"], after[name]["audio_sha256"])
        for name in before if name in after}
    if "fix" in after:
        recs = rows("after")
        at = next(i for i, r in enumerate(recs) if r["block"] == "fix")
        fix, prev = recs[at], recs[at - 1] if at else None
        ref = (after.get("len") or {}).get("steady", {}).get("wall_s")  # the same bucket and rung, steady
        a, b = used(fix), used(prev) if prev else None
        table["fix_clip"] = {"wall_s": fix["wall_s"], "sections_s": fix["sections_s"],
                             "programs_added": fix["programs_after"] - fix["programs_before"],
                             "cache_misses": fix.get("cache_misses"),
                             "over_a_steady_clip_s": round(fix["wall_s"] - ref, 3) if ref else None,
                             "dram_added_bytes": a - b if a is not None and b is not None else None,
                             "dram_after": fix.get("dram")}
    # one steady clip, split: sections + what no section holds = the clip; forwards + set-up = the denoising section
    for arm, blocks in (("before", before), ("after", after)):
        ref = (blocks.get("rung") or {})
        if ref.get("steady", {}).get("wall_s"):
            s, steps = ref["steady"], ref["steady_step_s"]
            table.setdefault("reconcile", {})[arm] = {
                "block": "rung", "wall_s": s["wall_s"], **{name: s[name] for name in SECTIONS},
                "outside_sections_s": round(s["wall_s"] - sum(s[name] for name in SECTIONS), 3),
                "forwards_s": steps, "denoise_setup_and_tail_s": round(s["denoising"] - sum(steps), 3),
                "gap_to_target_s": round(s["wall_s"] - TARGET_S, 3), "target_s": TARGET_S}
    (OUT / f"{SHA}-table.json").write_text(json.dumps(table, indent=1) + "\n")
    md = [f"t1071 timing on {SHA} (blx04, 10 s, 1344x768, start + last frame, 4 forwards, Mystic 0.25, serving's ladder)", "",
          "| arm | block | tokens | bucket | rung | first s | steady s | stall s | enc | denoise | programs | s/program | "
          "bytes same in block | as planned | job |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, data in table["arms"].items():
        for name, b in data["blocks"].items():
            stall = b.get("stall_s") or {}
            md.append(f"| {arm} | {name} | {b['prompt_tokens']} | {b['encoder_bucket']} | {b['rung']} | {b['first']['wall_s']} "
                      f"| {b['steady']['wall_s']} | {stall.get('wall_s')} | {stall.get('encoder')} | {stall.get('denoising')} "
                      f"| {b['first_programs_added']} | {b.get('stall_s_a_program')} | {b['same_bytes_in_block']} "
                      f"| {b['as_planned']} | {b['job']} |")
    md += ["", f"same bytes across arms: {json.dumps(table['same_bytes_across_arms'])}",
           f"fix clip (arm after): {json.dumps(table.get('fix_clip'))}", f"reconcile: {json.dumps(table.get('reconcile'))}",
           f"missing arms: {table['missing'] or 'none'}"]
    (OUT / f"{SHA}-table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
