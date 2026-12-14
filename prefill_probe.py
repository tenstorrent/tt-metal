# SPDX-License-Identifier: Apache-2.0
"""CI validation only. Check the last position of an uncached 128-token prefill."""
from pathlib import Path
import runpy

import torch
import ttnn

oracle = runpy.run_path("tests/ttnn/unit_tests/operations/reduce/test_full_vocab_sampling.py")


def check(sampler, logits, tokens):
    expected = Path("/tmp/ttnn-prefill-probe")
    if not expected.exists():
        return
    k, p, vocab = map(float, expected.read_text().split())
    k, vocab = int(k), int(vocab)
    state = sampler.state
    assert not state.short
    i = 31
    assert sampler.k[i] == k or (k == 0 and sampler.k[i] in (-1, 0, vocab))
    assert abs(sampler.p[i] - p) < 1e-6 and sampler.temperature[i] == 1
    shards = [ttnn.to_torch(x).reshape(32, -1)[i] for x in ttnn.get_device_tensors(logits)]
    scores = torch.cat(shards)[:vocab].bfloat16()
    assert len(scores) == vocab
    pages = [ttnn.to_torch(x).reshape(-1, 16)[i].long() % 2**32 for x in ttnn.get_device_tensors(state.controls)]
    assert all(torch.equal(x, pages[0]) for x in pages)
    assert int(pages[0][5]) == 1 and int(pages[0][13]) == 0
    u = oracle["_draw"](int(pages[0][4]), 0)
    want = oracle["_expected"](scores, (k, p, 1, 0), u)
    replicas = [int(ttnn.to_torch(x).flatten()[i]) for x in ttnn.get_device_tensors(tokens)]
    assert len(replicas) == len(shards) and all(t == want for t in replicas)
    expected.with_suffix(".result").write_text(str(want))
    print("FP64_FIRST_OK", k, p, len(shards), flush=True)
