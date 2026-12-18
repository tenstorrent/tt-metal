# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Build CPU fixtures before taking the mesh lock. Use only a trusted local checkpoint."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import bfp_round
from models.demos.deepseek_v41_flash_d_p.reference.ngram import EngramHasher
from models.demos.deepseek_v41_flash_d_p.reference.weights import Checkpoint, EngramTable

N = 5120
CASES = [("first", 0, N), ("resume", 145408, N), ("continue", 150528, 3000), ("repeat", 0, N)]


def save(x, path):
    tmp = path.with_suffix(".tmp")
    torch.save(x, tmp)
    tmp.replace(path)


@torch.inference_mode()
def prepare():
    root, cache = Path(os.environ["W"]), Path(os.environ["C"])
    sys.path.insert(0, str(root / "inference"))
    from engram import EngramLayout, NgramHashState

    cfg = json.loads((root / "config.json").read_text())["text_config"]
    cfg.update(engram_pad_id=cfg["engram_pad_token_id"], max_batch_size=1, max_seq_len=160000)
    args = SimpleNamespace(**cfg)
    tok = AutoTokenizer.from_pretrained(root)
    ref = NgramHashState(args, EngramLayout.from_args(args), tok)
    h = EngramHasher.build(cfg, tok)
    save(vars(h), cache / "hash.pt")
    ids = torch.tensor(json.loads(Path(os.environ["TOKENS"]).read_text())["token_ids"]).flatten().long()[:160000]
    hashes = ref(ids[None], 0)[0]
    ck = Checkpoint(str(root))
    for li, i in enumerate(h.layer_ids):
        table = EngramTable(ck, i)
        weight = ck.weight(f"layers.{i}.engram.wkv.weight").T.contiguous()
        print(i, weight.shape, flush=True)
        assert weight.shape == (6144, 25600)
        for block in weight.split(256):
            block.copy_(bfp_round(block, 7))
        save(weight, cache / f"w{i}.pt")
        for name, start, valid in CASES:
            x = ids[start : start + valid].clone()
            target = hashes[start : start + valid, li]
            if name == "repeat":
                x.fill_(ids[0])
                target = ref(x[None], 0)[0, :, li]
            tail = h.new_tail() if start == 0 else h.token_map[ids[start - 3 : start]]
            assert torch.equal(h.hashes(x, i, tail)[0], target)
            print(i, name, "hash OK", flush=True)
            rows = bfp_round(table.rows(target).reshape(valid, -1), 7)
            pad = torch.nn.functional.pad
            save(
                dict(
                    ids=pad(x, (0, N - valid), value=-1),
                    tail=tail,
                    rows=pad(rows, (0, 0, 0, N - valid)).bfloat16(),
                    indices=target.clone(),
                ),
                cache / f"{name}{i}.pt",
            )
            if name == "first":
                save((rows @ weight).bfloat16(), cache / f"y{i}.pt")
            print(i, name, "saved", flush=True)


if __name__ == "__main__":
    prepare()
