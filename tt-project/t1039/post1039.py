#!/usr/bin/env python3
"""t1039: the mechanical part of the LCM-against-Euler table. CPU only; run it as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python post1039.py numbers <sha12> <label>`.
  numbers  copy the label's clips (with sound) into /home/smarton/fasth3/private/lcm-sampler/ as
           <arm>-<forwards>f_ex<case>_s<seed>.mp4, measure each new one with /home/smarton/chat-run/floor.py (read in
           place; floor.jsonl), and rewrite times.json from the jobs' results.jsonl. Prints a `ROWS: ...` line: the
           pairs new in this call and the running count per step count (the chain's note after each job).
A clip already in floor.jsonl is skipped, so a rerun resumes. floor25 is only compared between clips of one pixel size
and export preset: every clip here is 1344x768 from the pipeline's own preset, and a pair shares its starting noise.
"""
import json, re, shutil, statistics, subprocess, sys
from pathlib import Path

OUT = Path("/home/smarton/fasth3/data/t1039/out")
DEST = Path("/home/smarton/fasth3/private/lcm-sampler")
FLOOR = "/home/smarton/chat-run/floor.py"
ARM = {
    ("v1t", "eu"): "v1t-euler",
    ("v1t", "lcm"): "v1t-lcm",
    ("mystic", "eu"): "mystic-euler",
    ("mystic", "lcm"): "mystic-lcm",
    ("v1tsol", "lcm"): "v1t-lcm-sol",
    ("mysticsol", "lcm"): "mystic-lcm-sol",
    ("v1tdefault", "auto"): "v1t-default",
}
NAME = re.compile(r"^([a-z0-9]+)_f(\d+)_(eu|lcm|auto)_ex(\d+)_s(\d+)$")


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def stem_of(name):
    label, forwards, smp, case, seed = NAME.match(name).groups()
    return f"{ARM[label, smp]}-{forwards}f_ex{case}_s{seed}"


def times():
    """dest stem -> the render record of the clip on disk (the last one without an error), every label."""
    res = {}
    for folder in sorted(OUT.glob("*-*")):
        for r in rows(folder / "results.jsonl"):
            if (
                "error" in r
                or r.get("warm_up")
                or not NAME.match(r["name"])
                or not (folder / f"{r['name']}.mp4").exists()
            ):
                continue
            res[stem_of(r["name"])] = {
                k: r.get(k)
                for k in (
                    "name",
                    "label",
                    "job",
                    "case",
                    "seed",
                    "forwards",
                    "sampler_set",
                    "sampler_ran",
                    "sol_schedule",
                    "render_s",
                    "to_denoise_s",
                    "step_s",
                    "sections_s",
                    "export_s",
                    "noise_sha256",
                    "video_sigmas",
                    "audio_sigmas",
                    "video_shift",
                    "audio_shift",
                    "host",
                )
            } | {"tree": folder.name.split("-")[0]}
    return res


def numbers(sha, label):
    src = OUT / f"{sha}-{label}"
    DEST.mkdir(parents=True, exist_ok=True)
    have = {r["clip"] for r in rows(DEST / "floor.jsonl")}
    new = []
    for clip in sorted(src.glob("*.mp4")):
        m = NAME.match(clip.stem)
        if not m or m.group(1) != label:
            continue
        stem = stem_of(clip.stem)
        dest = DEST / f"{stem}.mp4"
        if not dest.exists() or dest.stat().st_size != clip.stat().st_size:
            shutil.copy2(clip, dest)
        if stem in have:
            continue
        out = subprocess.run([sys.executable, FLOOR, str(dest)], capture_output=True, text=True, check=True).stdout
        f = json.loads(out.strip().splitlines()[-1])
        rec = {
            "clip": stem,
            "arm": ARM[label, m.group(3)],
            "forwards": int(m.group(2)),
            "case": m.group(4),
            "seed": int(m.group(5)),
            "floor10": f["floor10"],
            "floor25": f["floor25"],
            "floor50": f["floor50"],
            "src": str(clip),
            "tree": sha,
        }
        with (DEST / "floor.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        new.append(rec)
    t = times()
    (DEST / "times.json").write_text(json.dumps(t, indent=1) + "\n")
    floor = {r["clip"]: r for r in rows(DEST / "floor.jsonl")}
    model = {"v1t": "v1t", "v1tsol": "v1t", "v1tdefault": "v1t", "mystic": "mystic", "mysticsol": "mystic"}[label]
    parts = []
    # the pairs this call completed: Euler against LCM (dense labels), or LCM dense against LCM Sol (Sol labels)
    a, b = (f"{model}-lcm", f"{model}-lcm-sol") if label.endswith("sol") else (f"{model}-euler", f"{model}-lcm")
    names = {a: "Euler", b: "LCM"} if not label.endswith("sol") else {a: "LCM dense", b: "LCM Sol"}
    if label == "v1tdefault":
        a, b, names = "v1t-lcm", "v1t-default", {"v1t-lcm": "LCM measured", "v1t-default": "default path"}
    fresh = sorted({(r["forwards"], r["seed"], r["case"]) for r in new})
    for fw, seed, case in fresh:
        ka, kb = f"{a}-{fw}f_ex{case}_s{seed}", f"{b}-{fw}f_ex{case}_s{seed}"
        if ka in floor and kb in floor:
            ra, rb = t.get(ka, {}).get("render_s"), t.get(kb, {}).get("render_s")
            parts.append(
                f"{fw}f case {case} seed {seed}: {names[a]} {floor[ka]['floor25']:.3f} ({ra} s), "
                f"{names[b]} {floor[kb]['floor25']:.3f} ({rb} s)"
            )
    tally = []
    for fw in sorted({r["forwards"] for r in floor.values()}):
        pairs = [
            (floor[k]["floor25"], floor[k.replace(a + "-", b + "-", 1)]["floor25"])
            for k in floor
            if k.startswith(f"{a}-{fw}f_") and k.replace(a + "-", b + "-", 1) in floor
        ]
        if pairs:
            lower = sum(y < x for x, y in pairs)
            tally.append(
                f"{fw} forwards so far: {names[b]} lower in {lower} of {len(pairs)} pairs, mean floor25 "
                f"{names[a]} {statistics.mean(x for x, _ in pairs):.3f}, {names[b]} {statistics.mean(y for _, y in pairs):.3f}"
            )
    print(
        f"ROWS: floor25 (lower = calmer background), {model} file, 10 s 1344x768, same noise per pair. "
        + ("; ".join(parts) if parts else f"{len(new)} new clips, no new complete pair")
        + ". "
        + "; ".join(tally)
    )


if __name__ == "__main__":
    {"numbers": numbers}[sys.argv[1]](*sys.argv[2:])
