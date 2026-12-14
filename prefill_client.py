# SPDX-License-Identifier: Apache-2.0
"""Test device prefill with a fixed prompt length and per-request seeds."""
import json
import random
import sys
import urllib.request
from pathlib import Path

model = sys.argv[1]
vocab = 128256 if "Llama" in model else 151936
marker = Path("/tmp/ttnn-prefill-probe")
target = marker.with_suffix(".result")
rng = random.Random(421)
cases = [(None, 1.0), (32, 1.0), (65, 0.95), (0, 0.9), (0, 1.0), (64, 0.95)]
try:
    for k, p in cases:
        for i in range(3):
            prompt = [rng.randrange(1000, 30000) for _ in range(128)]
            params = dict(model=model, prompt=prompt, add_special_tokens=False, max_tokens=1, seed=100+i,
                          temperature=1.0, top_p=p, return_token_ids=True, ignore_eos=True)
            if k is not None:
                params["top_k"] = k
            marker.write_text(f"{65 if k is None else k} {p} {vocab}")
            for rep in range(2):
                target.unlink(missing_ok=True)
                req = urllib.request.Request("http://localhost:8000/v1/completions", data=json.dumps(params).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=100) as response:
                    [token] = json.load(response)["choices"][0]["token_ids"]
                assert target.is_file() and token == int(target.read_text()), "First token failed verification"
                if rep:
                    assert token == first, "Seeded repeat failed"
                first = token
        print("PASS prefill", model, k, p, "6 first draws and 3 repeats", flush=True)
finally:
    marker.unlink(missing_ok=True)
    target.unlink(missing_ok=True)
