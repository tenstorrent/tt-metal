# SPDX-License-Identifier: Apache-2.0
"""Check a live --standin engine against the random model on CPU."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import torch

from .standin import Generator


def expected(prompt, count):
    model = Generator(mesh_device=None, model_path=None, max_batch_size=1, max_seq_len=len(prompt) + count)
    pages = (len(prompt) + count + 31) // 32
    table = torch.arange(1, pages + 1).view(1, pages)
    cache = model.allocate_kv_cache(pages + 1, 32)
    tokens = torch.tensor(prompt)
    output = []
    for _ in range(count):
        scores = model._forward(model.slots[0], tokens, table[0], cache, True)
        tokens = scores.argmax().view(1) + model.FIRST
        output.append(tokens.item())
    return output


def probe(base):
    torch.set_num_threads(1)
    with urlopen(base + "/v1/models", timeout=10) as response:
        name = json.load(response)["data"][0]["id"]
    assert name == "nemochonk-standin", name

    def complete(prompt, count, **params):
        data = dict(model=name, prompt=prompt, max_tokens=count, return_token_ids=True, **params)
        request = Request(
            base + "/v1/completions", data=json.dumps(data).encode(), headers={"Content-Type": "application/json"}
        )
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
        choice = result["choices"][0]
        assert choice["prompt_token_ids"] == prompt and len(choice["token_ids"]) == count, choice
        return choice["token_ids"]

    def one(i):
        prompt = [1] + [1234 + i] * (30 + i * 33)
        count = 23 + i * 4
        time.sleep(i * 0.005)
        got = complete(prompt, count, temperature=0, min_p=0)
        want = expected(prompt, count)
        assert got == want, (i, got, want)

    one(0)
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(one, range(10)))
    prompt = [1, 3200, 4567]
    for policy in ({"top_k": 16, "min_p": 0}, {"min_p": 0.005}):
        repeats = [complete(prompt, 48, seed=2**60 + 1, temperature=1, **policy) for _ in range(2)]
        assert repeats[0] == repeats[1], repeats
    assert complete(prompt, 48) != complete(prompt, 48)
    # The min_p=1 distribution keeps only maxima, unique on these rows.
    assert complete(prompt, 48, temperature=1, min_p=1) == expected(prompt, 48)
    print("Stand-in passed greedy, concurrent, chunked, large seed and unseeded checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8187)
    probe(f"http://127.0.0.1:{parser.parse_args().port}")
