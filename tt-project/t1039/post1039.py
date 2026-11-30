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


def switch(sha):
    """Label v1tswitch: the landing head's two clips (switch unset, switch = lcm) beside the measured Euler and LCM
    clips of the same case, seed and step count. The clips stay in the job's folder; switch_<sha>.json has the rows."""
    src, t, out = OUT / f"{sha}-v1tswitch", json.loads((DEST / "times.json").read_text()), {}
    floor = {r["clip"]: r["floor25"] for r in rows(DEST / "floor.jsonl")}
    ran = {r["name"]: r for r in rows(src / "results.jsonl") if "error" not in r}
    parts = []
    for smp, want, ref in (("auto", "euler", "v1t-euler-8f_ex1_s42"), ("lcm", "lcm", "v1t-lcm-8f_ex1_s42")):
        name = f"v1tswitch_f8_{smp}_ex1_s42"
        clip, r = src / f"{name}.mp4", ran[name]
        f25 = json.loads(
            subprocess.run([sys.executable, FLOOR, str(clip)], capture_output=True, text=True, check=True)
            .stdout.strip()
            .splitlines()[-1]
        )["floor25"]
        psnr = {}
        for other in ("v1t-euler-8f_ex1_s42", "v1t-lcm-8f_ex1_s42"):
            err = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "info",
                    "-i",
                    str(clip),
                    "-i",
                    str(DEST / f"{other}.mp4"),
                    "-lavfi",
                    "psnr",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
            ).stderr
            psnr[other] = float(re.search(r"average:([0-9.]+|inf)", err).group(1))
        out[name] = {
            "sampler_ran": r["sampler_ran"],
            "sampler_wanted": want,
            "same_noise": r["noise_sha256"] == t[ref]["noise_sha256"],
            "floor25": f25,
            "floor25_measured": floor[ref],
            "floor25_within_5pct": abs(f25 - floor[ref]) <= 0.05 * floor[ref],
            "psnr_db": psnr,
            "render_s": r["render_s"],
            "render_s_measured": t[ref]["render_s"],
        }
        o = out[name]
        parts.append(
            f"switch {'unset' if smp == 'auto' else '=lcm'}: ran {o['sampler_ran']}, same noise as the measured "
            f"{want} clip {'yes' if o['same_noise'] else 'NO'}, floor25 {f25:.3f} against {floor[ref]:.3f} "
            f"({'within' if o['floor25_within_5pct'] else 'NOT within'} 5%), frame PSNR {psnr[ref]:.1f} dB to it "
            f"({psnr[[k for k in psnr if k != ref][0]]:.1f} dB to the other sampler's clip), render {r['render_s']} s "
            f"against {t[ref]['render_s']} s"
        )
    ok = all(
        o["sampler_ran"] == o["sampler_wanted"] and o["same_noise"] and o["floor25_within_5pct"] for o in out.values()
    )
    (DEST / f"switch_{sha}.json").write_text(json.dumps({"tree": sha, "ok": ok, "clips": out}, indent=1) + "\n")
    print(
        f"ROWS: landing head {sha}, v1t file, case 1 seed 42, 8 forwards. "
        + "; ".join(parts)
        + f". Switch check: {'pass' if ok else 'FAIL'}"
    )


def numbers(sha, label):
    if label == "v1tswitch":
        return switch(sha)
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
