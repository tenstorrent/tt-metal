# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU head-only precision controls on recorded 1M final residuals."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn.functional import linear

from .bfp import quantizer, self_test
from .compare import compare
from .goldens import Checkpoint, NemotronHRMSNorm


def bf(t):
    return t.bfloat16().float()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    start = time.monotonic()
    model = Checkpoint(args.weights)
    gold = torch.load(args.golden, weights_only=True, mmap=True)
    n, vocab = gold["logits"].shape
    assert len(gold["tokens"]) == 1048576 and (n, vocab) == (385, 131072)
    assert torch.equal(gold["positions"], torch.arange(1048576 - n, 1048576))
    x = torch.load(args.residual, weights_only=True, mmap=True)[-n:]
    assert tuple(x.shape) == (n, 2688) and x.dtype == torch.float32 and x.isfinite().all()
    norm = NemotronHRMSNorm(model.config.hidden_size, model.config.layer_norm_epsilon)
    norm.load_state_dict({"weight": model.weight("backbone.norm_f.weight")})
    x = norm(x)
    w = model.weight("lm_head.weight")
    for tile in w.split(2048):
        assert torch.equal(tile, bf(tile))

    def record(tag, z):
        metrics = compare(z, gold, aggregate=True)
        print(json.dumps(dict(tag=tag, elapsed=time.monotonic() - start, **metrics)), flush=True)

    output = linear(x, w)
    if args.check_teacher:
        torch.testing.assert_close(output, gold["logits"], rtol=0, atol=0)
    record("fp32", output)
    record("fp32_pack20", bf(output - 20) + 20)
    rounded = bf(x)
    output = linear(rounded, w)
    record("bf16_norm", output)
    record("bf16_raw", bf(output))
    record("bf16_center20", bf(output - 20) + 20)
    quantize = quantizer(args.threads)
    self_test(quantize)
    packed = quantize(w)
    output = linear(rounded, packed)
    record("bfp8_center20", bf(output - 20) + 20)
    # Each TP rank stores the first 64 tile columns in the original format.
    packed.view(4, 32768, -1)[:, :2048].copy_(w.view(4, 32768, -1)[:, :2048])
    output = linear(rounded, packed)
    record("mixed", output)
    record("mixed_raw", bf(output))
    record("mixed_center20", bf(output - 20) + 20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("residual", type=Path)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--check-teacher", action="store_true")
    run(p.parse_args())
