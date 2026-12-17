"""Task 2077: the short table for the chat message and the notes, from summary.json and table.json of table2077.py.
Usage: python -I msg2077.py [cal|rest|flash|all]   (prints plain-text lines; no verdict: measures only)."""
import json
import re
import sys
from pathlib import Path

O = Path("/home/smarton/fasth3/private/t2077-sound-scores")


def short(v):
    """'2.99 (2.73 to 3.22)' -> '2.99 [2.73-3.22]'; '-' stays."""
    m = re.match(r"^(-?[\d.]+) \((-?[\d.]+) to (-?[\d.]+)\)$", v)
    return f"{m.group(1)} [{m.group(2)}..{m.group(3)}]" if m else v


def mean(v):
    return v.split(" ")[0]


def summary_lines(which):
    out = []
    for e in json.loads((O / "summary.json").read_text())["by_model_and_scene"]:
        cal = e["calibration"] == "yes"
        flash = e["model_or_arm"].startswith(("Flash", "EXTRA"))
        if (which == "cal" and not cal) or (which == "rest" and (cal or flash)) or (which == "flash" and not flash):
            continue
        spk = mean(e["spk"])
        spk = "-" if spk == "-" else (spk if e["spk_given"] == "yes" else f"({spk})")
        sync = "no track" if e["tracks"].startswith("0/") else (
            "not run" if e["tracks"] == "-" else f"{short(e['lse_d'])} / {short(e['lse_c'])}")
        out.append(f"{e['model_or_arm']}, {e['scene']} (n={e['n']}): {mean(e['lufs'])} | {e['floor']} | {short(e['dnsmos_ovr'])} | "
                   f"{short(e['nisqa_mos'])} | {spk} | {sync}")
    return out


def flash_rows():
    out = []
    for r in json.loads((O / "table.json").read_text())["rows"]:
        if not r["model_or_arm"].startswith(("Flash", "EXTRA")):
            continue
        spk = r.get("spk_cos")
        spk = f"{spk:.3f}" if spk is not None else f"({r['spk_cos_not_given']:.3f})"
        sync = "no track" if r.get("lse_d") is None else f"{r['lse_d']:.2f} / {r['lse_c']:.2f}"
        out.append(f"{r['model_or_arm']}, s{r['seed']}: {r['lufs']:.1f} | {r['peak_dbfs']:.1f} dBFS, {r['at_or_over_full_scale']} at full scale, "
                   f"{r['over_1.0']} over | {r['noise_floor_dbfs']:.1f} | {r['dnsmos_sig']:.2f} {r['dnsmos_bak']:.2f} {r['dnsmos_ovr']:.2f} | "
                   f"{r['nisqa_mos']:.2f} | {spk} | {sync}")
    return out


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    if w in ("cal", "rest", "flash"):
        print("\n".join(summary_lines(w)))
    elif w == "rows":
        print("\n".join(flash_rows()))
    else:
        for k in ("cal", "rest", "flash"):
            print(f"== {k}")
            print("\n".join(summary_lines(k)))
        print("== rows")
        print("\n".join(flash_rows()))
