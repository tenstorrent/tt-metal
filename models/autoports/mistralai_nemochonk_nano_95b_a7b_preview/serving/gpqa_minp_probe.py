#!/usr/bin/env python3
"""min_p bound on GPQA-style prompts (graduate-level multiple choice, long reasoning), served with both mistral parsers.

  pass 1 (device): card recipe temperature 1.0 / top_p 1.0 / min_p 0.005, top_k unset -> device-sampled
         (supports_device_min_p_unset_top_k); the adapter's on-device counters give, per draw, whether >= 32 tokens
         passed min_p (stats minp_unbounded_draws / minp_bound_may_bite).
  pass 2 (host): the same prompts with min_p 0 (host-sampled by design), the adapter's NEMOCHONK_MINP_PROBE rows give
         the number of min_p=0.005 survivors and the min_p probability mass beyond rank 32 on the real logits.

usage: gpqa_minp_probe.py PORT STATS.json PROBE.jsonl OUT.json [max_tokens]
The prompts are written for this probe in the GPQA format; they are not GPQA items.
"""
import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp

MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
QUESTIONS = [
    ("A spin-1/2 particle is in a uniform magnetic field along z. At t=0 its spin points along +x. Which observable "
     "oscillates in time with angular frequency equal to the Larmor frequency?",
     ["<S_z>", "<S_x>", "<S_z^2>", "the total energy"]),
    ("Which reagent sequence converts cyclohexanone into caprolactam?",
     ["NH2OH then H2SO4 (Beckmann rearrangement)", "mCPBA then NH3", "NaBH4 then HCN", "LiAlH4 then PCl5"]),
    ("A diploid population is in Hardy-Weinberg equilibrium with a recessive allele frequency of 0.2. What fraction of "
     "phenotypically dominant individuals are carriers?", ["1/3", "0.32", "0.16", "2/3"]),
    ("A star's spectrum shows the hydrogen Balmer lines at their maximum strength. Its approximate effective "
     "temperature is", ["about 10,000 K", "about 3,500 K", "about 5,800 K", "about 30,000 K"]),
    ("In a Diels-Alder reaction between cyclopentadiene and maleic anhydride at low temperature, the major product is",
     ["the endo adduct", "the exo adduct", "a 1:1 mixture", "no reaction occurs"]),
    ("For an ideal gas undergoing a reversible adiabatic expansion, which quantity stays constant?",
     ["the entropy", "the temperature", "the internal energy", "the enthalpy"]),
]


def prompt(q, opts):
    letters = "ABCD"
    body = "\n".join(f"{letters[i]}) {o}" for i, o in enumerate(opts))
    return (f"{q}\n\n{body}\n\nThink step by step, then give the final answer as 'Answer: <letter>'.")


async def one(s, port, msgs, sampling, max_tokens):
    body = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens, "reasoning_effort": "high", **sampling}
    async with s.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                      timeout=aiohttp.ClientTimeout(total=1800)) as r:
        d = await r.json()
        if r.status != 200:
            return {"error": d}
        c = d["choices"][0]
        return {"finish": c.get("finish_reason"), "tokens": d["usage"]["completion_tokens"],
                "content": (c["message"].get("content") or "")[-200:]}


async def run(port, sampling, max_tokens):
    async with aiohttp.ClientSession() as s:
        return await asyncio.gather(*[one(s, port, [{"role": "user", "content": prompt(q, o)}], sampling, max_tokens)
                                      for q, o in QUESTIONS])


def stats(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def main():
    port, stats_path, probe_path, out = sys.argv[1:5]
    max_tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 768
    rec = {}
    for name, sampling in (("device_card", {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}),
                           ("host_probe", {"temperature": 1.0, "top_p": 1.0, "min_p": 0.0})):
        a = stats(stats_path)
        n_probe = sum(1 for _ in open(probe_path)) if Path(probe_path).exists() else 0
        t = time.time()
        res = asyncio.run(run(port, sampling, max_tokens))
        time.sleep(1.0)
        b = stats(stats_path)
        d = {k: b.get(k, 0) - a.get(k, 0) for k in ("decode_steps", "host_sampled", "device_sampled",
                                                    "device_grammar_steps", "prefill_host", "prefill_device",
                                                    "minp_unbounded_draws", "minp_bound_may_bite")}
        r = {"sampling": sampling, "seconds": round(time.time() - t, 1), "stats_delta": d, "outputs": res}
        if name == "host_probe" and Path(probe_path).exists():
            rows = [json.loads(l) for l in open(probe_path)][n_probe:]
            if rows:
                surv = sorted(x["survivors"] for x in rows)
                mb = sorted(x["minp_mass_beyond"] for x in rows)
                fb = sorted(x["full_mass_beyond"] for x in rows)
                q = lambda v, f: v[int(f * (len(v) - 1))]  # noqa: E731
                r["probe"] = {"rows": len(rows), "survivors_gt32": sum(x > 32 for x in surv),
                              "survivors_ge32": sum(x >= 32 for x in surv), "survivors_median": q(surv, 0.5),
                              "survivors_p99": q(surv, 0.99), "survivors_max": surv[-1],
                              "minp_mass_beyond32_mean": sum(mb) / len(mb), "minp_mass_beyond32_max": mb[-1],
                              "full_mass_beyond32_mean": sum(fb) / len(fb), "full_mass_beyond32_p99": q(fb, 0.99),
                              "full_mass_beyond32_max": fb[-1]}
        rec[name] = r
        print(f"[gpqa_minp] {name}: {json.dumps({k: v for k, v in r.items() if k != 'outputs'})}", flush=True)
    Path(out).write_text(json.dumps(rec, indent=1))
    dev = rec["device_card"]["stats_delta"]
    ok = dev["host_sampled"] == 0 and dev["prefill_host"] == 0 and dev["minp_unbounded_draws"] > 0 and \
        all("error" not in x for v in rec.values() for x in v["outputs"])
    print(f"[gpqa_minp] device draws watched {dev['minp_unbounded_draws']}, bound may bite in "
          f"{dev['minp_bound_may_bite']}; {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
