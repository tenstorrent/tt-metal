"""t863: where the audio latents of the Sol arms part from dense, what the Sol pre-pass kept exact, and the clip time.

CPU only. Reads the device job's files under /home/smarton/fasth3/data/t863/out/v1 (<arm>/<prompt>_s<seed>.lat.npz,
<arm>/cold_*.lat.npz, probe/<arm>.npz, <arm>/results.jsonl) and writes latent863.json beside audio863.json.

Latents: per denoise step the target audio rows after the step, [8, rows, channels]. The velocity of step i is
(after - before) / coef[i] (the scheduler's own update, next = sample + coef * model_output), computed here.
Mask probe (cold eager gen only): share of heads that keep a (Q block, K block) pair exact, per probed step and
layer; blocks are 64 tokens inside each of the 8 shards, grouped here by the tokens they hold:
prefix (text and keyframes), audio, video.

Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t863/latent863.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audio863 import OUT  # noqa: E402

CLIPS = OUT / "out" / "v1"
ARMS = ["dense", "card13", "d3", "ns"]
SEEDS = (0, 1)
PART = 1e-3  # relative distance to dense above which the latents count as parted
GROUPS = ("prefix", "audio", "video")


def load(arm, prompt, seed, cold=False):
    path = CLIPS / arm / f"{'cold_' if cold else ''}{prompt}_s{seed}.lat.npz"
    if not path.exists():
        return None
    z = np.load(path)
    steps = z["audio_steps"].astype(np.float64)
    if steps.ndim != 3:
        return None
    n, c = steps.shape[1], steps.shape[2]
    a0 = z["audio0"].astype(np.float64).reshape(-1, c)[-n:]
    return dict(a0=a0, steps=steps, final=z["audio_final"].astype(np.float64), video=z["video_final"].astype(np.float32),
                coef=z["coef"].astype(np.float64).reshape(-1), sigma=z["sigma"].tolist(), meta=json.loads(str(z["meta"])))


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def cos(a, b):
    return float((a * b).sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def contrast_db(x):
    """Loud rows against quiet rows of one latent or velocity [rows, channels]: 99th over 10th percentile of row RMS."""
    r = np.sqrt((x**2).mean(axis=1))
    return float(20.0 * np.log10(max(np.percentile(r, 99), 1e-30) / max(np.percentile(r, 10), 1e-30)))


def velocities(z):
    xs = [z["a0"]] + list(z["steps"])
    k = min(len(z["coef"]), len(xs) - 1)
    return [(xs[i + 1] - xs[i]) / z["coef"][i] for i in range(k)]


def shape(z):
    """Per step numbers of one clip's own audio latents."""
    v = velocities(z)
    return dict(
        std=[float(x.std(axis=0).mean()) for x in z["steps"]],  # mean over channels of the std over rows
        rms=[float(np.sqrt((x**2).mean())) for x in z["steps"]],
        contrast_db=[contrast_db(x) for x in z["steps"]],
        v_rms=[float(np.sqrt((x**2).mean())) for x in v],
        v_contrast_db=[contrast_db(x) for x in v],
    )


def against(a, d):
    """Arm a against dense d of the same prompt and seed, per step."""
    va, vd = velocities(a), velocities(d)
    out = dict(
        noise_equal=bool(np.array_equal(a["a0"], d["a0"])),
        rel=[rel(x, y) for x, y in zip(a["steps"], d["steps"])],
        cos=[cos(x, y) for x, y in zip(a["steps"], d["steps"])],
        equal=[bool(np.array_equal(x, y)) for x, y in zip(a["steps"], d["steps"])],
        v_rel=[rel(x, y) for x, y in zip(va, vd)],
        v_cos=[cos(x, y) for x, y in zip(va, vd)],
        v_rms_ratio=[float(np.sqrt((x**2).mean()) / np.sqrt((y**2).mean())) for x, y in zip(va, vd)],
        std_ratio=[float(x.std(axis=0).mean() / y.std(axis=0).mean()) for x, y in zip(a["steps"], d["steps"])],
        contrast_d=[contrast_db(x) - contrast_db(y) for x, y in zip(a["steps"], d["steps"])],
        v_contrast_d=[contrast_db(x) - contrast_db(y) for x, y in zip(va, vd)],
        final_channel_std_ratio=(a["steps"][-1].std(axis=0) / np.maximum(d["steps"][-1].std(axis=0), 1e-30)).round(4).tolist(),
        video_rel=rel(a["video"].astype(np.float64), d["video"].astype(np.float64)),
    )
    parted = [i + 1 for i, r in enumerate(out["rel"]) if r > PART]
    out["first_parted_step"] = parted[0] if parted else None
    return out


def probe(arm):
    path = CLIPS / "probe" / f"{arm}.npz"
    if not path.exists():
        return None
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    geo, req = meta["geo"], meta["sol_req"]
    mean, lengths = z["mean"].astype(np.float64), z["lengths"].astype(np.float64)
    sink, n = req["sink_tokens"], geo["logical_n"]
    a_lo = sink - meta["audio_rows"]
    bounds = dict(prefix=(0, a_lo), audio=(a_lo, sink), video=(sink, n))
    start = np.array([s * geo["rows"] + b * geo["block"] for s in range(geo["shards"]) for b in range(geo["nb"])], dtype=np.float64)
    end = start + lengths
    w = {g: np.clip(np.minimum(end, hi) - np.maximum(start, lo), 0, None) for g, (lo, hi) in bounds.items()}  # tokens of a group per block
    full = (lengths >= geo["block"]).astype(np.float64)  # only full blocks can be exact
    reads = []
    for i in range(mean.shape[0]):
        share = {}
        for q in GROUPS:
            for k in GROUPS:
                wk = w[k] * full
                den = w[q].sum() * wk.sum()
                share[f"{q}>{k}"] = float(w[q] @ mean[i] @ wk / den) if den else None
            den = w[q].sum() * (lengths * full).sum()
            share[f"{q}>all"] = float(w[q] @ mean[i] @ (lengths * full) / den) if den else None
        den = lengths.sum() * (lengths * full).sum()
        share["all>all"] = float(lengths @ mean[i] @ (lengths * full) / den)
        reads.append(dict(step=meta["steps"][i], layer=meta["layers"][i], reused=meta["reused"][i], lo=meta["lo"][i], hi=meta["hi"][i], share=share))
    steps = {}
    for s in sorted({r["step"] for r in reads}):
        rs = [r for r in reads if r["step"] == s]
        steps[str(s)] = {k: dict(mean=float(np.mean([r["share"][k] for r in rs])), min=float(min(r["share"][k] for r in rs)), max=float(max(r["share"][k] for r in rs)))
                         for k in rs[0]["share"] if rs[0]["share"][k] is not None}
        steps[str(s)]["layers"] = len(rs)
        steps[str(s)]["reused"] = sum(r["reused"] for r in rs)
    return dict(
        arm=arm, sol=meta["sol"], geo=geo, sol_req=req, audio_rows=meta["audio_rows"], bounds=bounds, tokens={g: float(w[g].sum()) for g in GROUPS},
        blocks=dict(total=int(len(lengths)), full=int(full.sum())), calls=meta["calls"], stride=meta["stride"], error=meta["error"],
        spent_s=meta["spent_s"], first_read_s=meta["first_read_s"], reads=reads, steps=steps,
    )


def timing(arm, only=None):
    """Clip time of an arm's timed gens; `only` keeps one prompt (the same clip in every arm)."""
    path = CLIPS / arm / "results.jsonl"
    if not path.exists():
        return None
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip() and (only is None or json.loads(line)["prompt"] == only)]
    timed = [r for r in recs if r["kind"] == "timed"]
    cold = [r for r in recs if r["kind"] == "cold"]
    if not timed:
        return dict(timed=0, cold=[dict(prompt=r["prompt"], seed=r["seed"], wall_s=r["wall_s"], probe_s=r["probe_s"]) for r in cold])
    mean = lambda k: float(np.mean([r[k] for r in timed]))
    steps = np.array([r["step_ms"] for r in timed])
    parts = dict(to_denoise_s=mean("to_denoise_s"), steps_s=float(steps.sum(axis=1).mean() / 1e3), denoise_tail_s=mean("denoise_tail_s"),
                 decode_s=mean("decode_s"), hook_s=mean("hook_s"))
    return dict(
        timed=len(timed), wall_s=mean("wall_s"), wall_min=float(min(r["wall_s"] for r in timed)), wall_max=float(max(r["wall_s"] for r in timed)),
        step_ms=np.median(steps, axis=0).round(1).tolist(), step_ms_min=steps.min(axis=0).round(1).tolist(), step_ms_max=steps.max(axis=0).round(1).tolist(),
        **parts, residue_s=mean("wall_s") - sum(parts.values()), without_hook_s=mean("wall_s") - parts["hook_s"],
        errors=sorted({e for r in recs for e in r.get("errors", [])}), jobs=sorted({str(r.get("job")) for r in recs}),
        cold=[dict(prompt=r["prompt"], seed=r["seed"], wall_s=r["wall_s"], probe_s=r["probe_s"]) for r in cold],
        by_clip=[dict(prompt=r["prompt"], seed=r["seed"], wall_s=r["wall_s"], step_ms=r["step_ms"]) for r in timed],
        # gens with a step far over the arm's median for that step (a program compiled inside the clip): the seconds over the median
        slow=[dict(prompt=r["prompt"], seed=r["seed"], wall_s=r["wall_s"], steps=[i + 1 for i in np.flatnonzero(row > 1.5 * med).tolist()], over_s=float((row - med)[row > 1.5 * med].sum() / 1e3))
              for r, row in zip(timed, steps) for med in [np.median(steps, axis=0)] if (row > 1.5 * med).any()],
    )


def main():
    prompts = list(json.loads((HERE / "prompts.json").read_text()))
    clips, pairs, cold = {}, [], []
    for prompt in prompts:
        for seed in SEEDS:
            dense = load("dense", prompt, seed)
            for arm in ARMS:
                z = dense if arm == "dense" else load(arm, prompt, seed)
                if z is None:
                    continue
                key = f"{arm}_{prompt}_s{seed}"
                clips[key] = dict(arm=arm, prompt=prompt, seed=seed, rows=int(z["steps"].shape[1]), channels=int(z["steps"].shape[2]), coef=z["coef"].tolist(),
                                  sigma=z["sigma"], final_is_last_step=rel(z["final"].reshape(z["steps"][-1].shape), z["steps"][-1]) if z["final"].size == z["steps"][-1].size else None,
                                  **shape(z))
                if arm != "dense" and dense is not None:
                    pairs.append(dict(id=key, arm=arm, prompt=prompt, seed=seed, **against(z, dense)))
                c = load(arm, prompt, seed, cold=True)
                if c is not None:  # the eager gen of the same clip against the traced one
                    cold.append(dict(id=key, arm=arm, rel=[rel(x, y) for x, y in zip(c["steps"], z["steps"])], noise_equal=bool(np.array_equal(c["a0"], z["a0"]))))
    summary = {}
    for arm in ARMS[1:]:
        ps = [p for p in pairs if p["arm"] == arm]
        if not ps:
            continue
        col = lambda k: np.array([p[k] for p in ps]).mean(axis=0).round(5).tolist()
        summary[arm] = dict(pairs=len(ps), first_parted_step=sorted({p["first_parted_step"] for p in ps}, key=lambda v: (v is None, v)),
                            rel=col("rel"), cos=col("cos"), v_rel=col("v_rel"), v_cos=col("v_cos"), v_rms_ratio=col("v_rms_ratio"), std_ratio=col("std_ratio"),
                            contrast_d=col("contrast_d"), v_contrast_d=col("v_contrast_d"), video_rel=float(np.mean([p["video_rel"] for p in ps])),
                            equal_steps=[int(sum(p["equal"][i] for p in ps)) for i in range(len(ps[0]["equal"]))])
        summary[arm]["by"] = {}
        for name, sel in (("sound events (fox)", lambda p: p["prompt"] == "fox"), ("speech and music", lambda p: p["prompt"] != "fox")):
            part = [p for p in ps if sel(p)]
            if part:
                fcol = lambda k: np.array([p[k] for p in part]).mean(axis=0).round(5).tolist()
                summary[arm]["by"][name] = dict(
                    pairs=len(part), first_parted_step=sorted({p["first_parted_step"] for p in part}, key=lambda v: (v is None, v)),
                    equal_steps=[int(sum(p["equal"][i] for p in part)) for i in range(len(part[0]["equal"]))],
                    std_min=np.array([p["std_ratio"] for p in part]).min(axis=0).round(5).tolist(), std_max=np.array([p["std_ratio"] for p in part]).max(axis=0).round(5).tolist(),
                    **{k: fcol(k) for k in ("rel", "v_rel", "v_rms_ratio", "std_ratio", "contrast_d", "v_contrast_d")})
    out = dict(part_threshold=PART, clips=clips, pairs=pairs, cold=cold, summary=summary,
               probe={a: p for a in ARMS[1:] if (p := probe(a))}, timing={a: t for a in ARMS if (t := timing(a, "fox"))}, timing_all={a: t for a in ARMS if (t := timing(a))})
    tmp = OUT / "latent863.json.tmp"
    tmp.write_text(json.dumps(out, indent=0))
    tmp.rename(OUT / "latent863.json")

    r3 = lambda xs: " ".join(f"{x:8.4f}" for x in xs)
    for p in pairs:
        print(f"{p['id']:18s} parts at step {p['first_parted_step']} noise_equal {p['noise_equal']} rel {r3(p['rel'])}")
        print(f"{'':18s} v_rms ratio {r3(p['v_rms_ratio'])} | std ratio {r3(p['std_ratio'])}")
        print(f"{'':18s} contrast d {r3(p['contrast_d'])} | video rel {p['video_rel']:.4f}")
    for c in cold:
        print(f"cold vs traced {c['id']:18s} noise_equal {c['noise_equal']} rel {r3(c['rel'])}")
    for arm, p in out["probe"].items():
        print(f"probe {arm}: sol {p['sol']} calls {p['calls']} stride {p['stride']} error {p['error']} spent {p['spent_s']:.1f} s tokens {p['tokens']} blocks {p['blocks']}")
        for s, v in p["steps"].items():
            print(f"  step {s} ({v['layers']} layers, {v['reused']} reused): " + ", ".join(f"{k} {v[k]['mean']:.3f} [{v[k]['min']:.3f}-{v[k]['max']:.3f}]" for k in v if k not in ("layers", "reused")))
    for arm, t in [(a, t) for a, t in out["timing"].items()] + [(a + " (all prompts)", t) for a, t in out["timing_all"].items()]:
        if t["timed"]:
            print(f"time {arm}: {t['timed']} timed, wall {t['wall_s']:.3f} s ({t['wall_min']:.3f}-{t['wall_max']:.3f}) = to_denoise {t['to_denoise_s']:.3f} + steps {t['steps_s']:.3f} + tail {t['denoise_tail_s']:.3f} "
                  f"+ decode {t['decode_s']:.3f} + hook {t['hook_s']:.3f} + residue {t['residue_s']:.3f}; step ms {t['step_ms']}; errors {t['errors']}")
        print(f"  cold {arm}: {t['cold']}; slow {t.get('slow')}")


if __name__ == "__main__":
    main()
