#!/usr/bin/env python3
"""rows1783.py: FastH3 task 1783: the seconds table of jobs sv1 and sv2 from their records (no device, no clip opened).
Prints markdown; `rows1783.py > /home/smarton/fasth3/data/split-voice/rows/SECONDS.md`."""
import json
import statistics as st

O = "/home/smarton/fasth3/data/split-voice/out"
ARMS = [("sv1", "f2r2-2p-s", "B", "served file, 2 + 2 plain"), ("sv1", "f2r2-2p-va-s", "A", "served file, 2 + 2, man's voice"),
        ("sv1", "f4-eu-va-s", "C", "served file, one pass 4 (Euler), man's voice"),
        ("sv1", "f2r2-2p-vb-s", "A-w", "served file, 2 + 2, woman's voice"),
        ("sv2", "f6-eu-va-s", "D0", "card file, one pass 6 (Euler), man's voice"),
        ("sv2", "f2r2-2p-va-s", "D1", "card file, 2 + 2, man's voice"), ("sv2", "f3r2-2p-va-s", "D2", "card file, 3 + 2, man's voice"),
        ("sv2", "f4r2-2p-va-s", "D3", "card file, 4 + 2, man's voice")]  # fmt: skip


def load(lab):
    return [json.loads(x) for x in open(f"{O}/{lab}/results.jsonl")]


def main():
    recs = {lab: load(lab) for lab in ("sv1", "sv2")}
    print(
        "# Task 1783: seconds per clip, jobs sv1 (served file) and sv2 (card file) on yyz2-d30u08, 14:00-14:11 PST 12-13\n"
    )
    print(
        "10 s clip, 1344x768, hedgehog start + last pictures, same start noise per seed in every arm; the first clip of each"
    )
    print("arm in a process is a warm-up and is not timed. load = the host's 1-minute load at the clip's start.\n")
    print(
        "| arm | what | seed | clip s | load | prompt | pictures | ref | small fwd | upscale | full fwd | between | sound dec | video dec | rest | rows |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    means, noise = {}, {}
    for lab, key, arm, what in ARMS:
        got = []
        for r in recs[lab]:
            t = r["token"]
            if f"-{key}" not in t or r.get("warm_up_clip"):
                continue
            s = r["stages"]
            low, ref = s.get("lowres_forward_s") or [], s.get("refine_forward_s") or s.get("forward_s") or []
            if not low:
                ref = s.get("forward_s") or []
            f = lambda v: "+".join(f"{x:.2f}" for x in v) if v else "-"
            mark = " (load 20 or over)" if r["load1"] >= 20 else ""
            print(f"| {arm} | {what} | {r['seed']} | {r['call_s']:.2f}{mark} | {r['load1']:.1f} | {s['prompt_encode_s']:.2f} | "
                  f"{s['picture_encode_s']:.2f} | {(s.get('reference_prepare_s') or 0) + (s.get('reference_encode_s') or 0):.2f} | {f(low)} | "
                  f"{s.get('upscale_s') or 0:.2f} | {f(ref)} | {s['between_forwards_s']:.2f} | {s['audio_decode_s']:.2f} | "
                  f"{s['vae_decode_s']:.2f} | {s['rest_s']:.2f} | {r['rows']} |")  # fmt: skip
            got.append(r)
            noise.setdefault(r["seed"], {})[arm] = json.dumps(r["noise_sha256"], sort_keys=True)
        if got:
            means[arm] = (st.mean(x["call_s"] for x in got), got)
    print("\n## Means of the timed clips and the split (seconds)\n")
    print("| arm | clips | clip s | prompt | pictures + ref | forwards | upscale | between | decodes | rest | sum |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, (m, got) in means.items():
        g = lambda fn: st.mean(fn(x["stages"]) for x in got)
        parts = [g(lambda s: s["prompt_encode_s"]), g(lambda s: s["picture_encode_s"] + (s.get("reference_prepare_s") or 0) + (s.get("reference_encode_s") or 0)),
                 g(lambda s: sum(s["forward_s"])), g(lambda s: s.get("upscale_s") or 0), g(lambda s: s["between_forwards_s"]),
                 g(lambda s: s["audio_decode_s"] + s["vae_decode_s"]), g(lambda s: s["rest_s"])]  # fmt: skip
        print(f"| {arm} | {len(got)} | {m:.2f} | " + " | ".join(f"{p:.2f}" for p in parts) + f" | {sum(parts):.2f} |")
    if "A" in means and "B" in means:
        d = means["A"][0] - means["B"][0]
        print(
            f"\nA minus B: {d:+.2f} s (rule line 2: within 0.40 s). A minus C: {means['A'][0] - means['C'][0]:+.2f} s. "
            f"Gap of A to 8.0 s: {means['A'][0] - 8.0:+.2f} s; of B: {means['B'][0] - 8.0:+.2f} s."
        )
    print("\n## Start noise per seed\n")
    for seed, d in sorted(noise.items()):
        same = len(set(d.values()))
        print(f"- seed {seed}: {len(d)} arms, {same} distinct noise record(s): {sorted(d)}")
        if same > 1:
            by = {}
            for a, v in d.items():
                by.setdefault(v, []).append(a)
            for v, arms in by.items():
                print(f"  - {arms}: {v[:150]}")


if __name__ == "__main__":
    main()
