# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the adapter with known recurrent outputs independent of TT execution."""

import argparse
import concurrent.futures
from types import SimpleNamespace

import requests
import torch

from .standin import StandinForCausalLM, ToyRecurrence


def local():
    config = SimpleNamespace(hidden_size=2688, vocab_size=131072, num_hidden_layers=52)
    adapter = StandinForCausalLM.initialize_vllm_model(config, SimpleNamespace(shape=(1, 4)), 4, 1048576)
    cache = adapter.allocate_kv_cache((8193, 1, 128, 128), None, 6)
    adapter.warmup_model_prefill(cache, False, False)
    adapter.warmup_model_decode(cache, False, False)
    table = torch.tensor([[1], [2], [3], [4]], dtype=torch.int32)
    expected = ToyRecurrence(4)
    expected.allocate_cache(8193, 128)
    x = torch.tensor([[1, 2, 8], [3, 4, 5]], dtype=torch.int32)
    adapter.prefill_forward(x, [0, 0], [2, 1], table, cache, [2, 3])
    got = adapter.prefill_forward(x.flip(0), [1, 2], [3, 3], table[:2].flip(0), cache, [3, 2])
    for i in range(2):
        assert torch.equal(got[1 - i, 0], expected.prefill(x[i], 0, i, table[i]))
    y = torch.tensor([[6]], dtype=torch.int32)
    got = adapter.decode_forward(y, torch.tensor([3]), table[:1], cache, slot_remap=[2, 3, 0, 1])
    assert torch.equal(got[0, 0], expected.prefill(y[0], 3, 0, table[0]))
    adapter.release_request(0)
    adapter.prefill_forward(x[:1], [0], [1], table, cache, [0])
    got = adapter.decode_forward(y.expand(4, 1), torch.tensor([3, 1, -1, -1]), table, cache, slot_remap=[1, 0, 2, 3])
    assert torch.equal(got[0, 0], expected.prefill(y[0], 3, 1, table[1]))
    assert torch.equal(got[1, 0], expected.prefill(torch.tensor([1, 6]), 0, 0, table[0]))
    adapter.release_persistent_capture()
    print("Local recurrence, reversed chunk order, sparse slots, permutation, padding and slot reuse passed")


def served():
    api = "http://127.0.0.1:8394/v1"
    name = "cascade-standin"
    assert requests.get(f"{api}/models", timeout=10).json()["data"][0]["id"] == name
    weights = ToyRecurrence(1).weights.tolist()

    def check(i):
        prompt = [100 + ((j + 17 * i) % 199) for j in range(4200 if i == 0 else i * 7 + 1)]
        body = dict(
            model=name,
            prompt=prompt,
            temperature=0,
            return_token_ids=True,
            max_tokens=7 + i,
            ignore_eos=True,
            add_special_tokens=False,
        )
        response = requests.post(f"{api}/completions", json=body, timeout=90)
        response.raise_for_status()
        tokens = response.json()["choices"][0]["token_ids"]
        state = 0
        for token in prompt:
            state = weights[state][token % 256]
        expected = []
        for _ in range(body["max_tokens"]):
            expected.append(1000 + state)
            state = weights[state][expected[-1] % 256]
        assert tokens == expected, (i, tokens, expected)
        return len(tokens)

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        count = sum(pool.map(check, range(10)))
    print(f"All {count} stand-in output tokens matched independent recurrence over 10 concurrent requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--served", action="store_true")
    torch.set_num_threads(2)
    (served if parser.parse_args().served else local)()
