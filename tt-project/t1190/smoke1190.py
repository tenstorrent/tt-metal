"""t1190: a seconds-long check of force1190.part.py's force_passes on two tiny blocks of the authors' class with made-up
'device' rows (the bf16 block's own output plus noise). Proves the hooks, the bf16 arm, the files and the json run
before the hour-long run starts; it measures nothing. argv: the part file, a scratch folder."""
import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

torch.set_grad_enabled(False)
torch.manual_seed(0)
part, scratch = Path(sys.argv[1]), Path(sys.argv[2])
src, out, keep = scratch / "dumps", scratch / "out", scratch / "keep"
for folder in (src, out, keep):
    folder.mkdir(parents=True, exist_ok=True)
H, heads, dh, tdim, n, nb = 64, 4, 16, 32, 40, 2
blocks = torch.nn.ModuleList(MiniMaxH3TransformerBlock(H, heads, dh, 4 * H, tdim, 1e-5, 1e-5) for _ in range(nb))
for p in blocks.parameters():
    p.copy_(p.to(torch.bfloat16).float())
temb_auth = torch.randn(1, tdim)
temb_dev = (temb_auth + 0.05 * torch.randn(1, tdim))
torch.save({"linear_2": temb_dev.reshape(1, 1, 1, tdim)}, scratch / "emb.pt")
index = torch.tensor([0] * 24 + [1] * 8 + [2] * 8)
rope = (torch.randn(n, 8).cos(), torch.randn(n, 8).sin())
x0 = torch.randn(n, H).to(torch.bfloat16).float()
rows = x0
torch.save(torch.cat([x0, torch.zeros(24, H)]), src / "in.all.pt")
for k, block in enumerate(blocks):
    b16 = copy.deepcopy(block).to(torch.bfloat16)
    tabs = [t.index_select(0, index) for t in b16.adaln_proj(temb_dev)]
    x16 = rows.to(torch.bfloat16)[None]
    n1 = b16.norm1(x16) * (1.0 + tabs[1]) + tabs[0]
    h1 = x16 + tabs[2] * b16.attn(n1, rope, None)
    n2 = b16.norm2(h1) * (1.0 + tabs[4]) + tabs[3]
    o = h1 + tabs[5] * b16.ff(n2)
    if k == 0:
        for name, value in (("n1", n1), ("h1", h1), ("n2", n2)):
            torch.save(value[0].float(), src / f"b{k:02d}.{name}.pt")
    rows = o[0].float()
    torch.save(rows, src / f"b{k:02d}.pt")


class Transformer:
    transformer_blocks = blocks


transformer = Transformer()


def _forward(*args, **kwargs):
    hidden = x0[None] + 0.01 * torch.randn(1, n, H)
    for block in blocks:
        hidden = block(hidden, temb_auth, index, rope)
    return hidden


def say(text):
    print(text, flush=True)


def progress(**row):
    pass


a = argparse.Namespace(force=str(src), left_temb=str(scratch / "emb.pt"), left_keep=str(keep), left_check="0,1")
exec(compile(part.read_text(), str(part), "exec"))
kwargs = {"position_ids": torch.zeros(n, 3), "video_indices": torch.arange(0, 24), "audio_indices": torch.arange(24, 32),
          "text_indices": torch.arange(32, 40)}
head = force_passes((), kwargs)  # noqa: F821
report = json.loads((out / "left.json").read_text())
assert report["complete"] and len(report["blocks"]) == nb and "00" in report["stages"], report.keys()
assert torch.equal(head[0], torch.load(src / "b01.pt", weights_only=True))
for row in report["blocks"]:
    for kind in ("video", "audio", "text"):
        # the made-up device IS the bf16 block: D equals A and the direct figure is 0
        assert abs(row["own"]["D"][kind]["rel"] - row["own"]["A"][kind]["rel"]) < 1e-9, row["own"]
        assert row["own"]["direct"][kind]["rel"] == 0.0, row["own"]["direct"]
stage = report["stages"]["00"]
for op in ("norm1", "attention", "norm2", "ff"):
    for kind in ("video", "audio", "text"):
        assert stage[op]["direct"][kind]["rel"] == 0.0, (op, stage[op]["direct"])
assert stage["bf16_arm_dtypes"] == ["torch.bfloat16"], stage["bf16_arm_dtypes"]
assert report["block0_weights_bf16_exact"]["all"]
assert sorted(p.name for p in keep.iterdir()) == ["b00.ops.pt", "tab00.pt", "tab01.pt"], sorted(p.name for p in keep.iterdir())
print("temb", report["temb"])
print("block 0 own D", report["blocks"][0]["own"]["D"]["video"], "A", report["blocks"][0]["own"]["A"]["video"])
print("block 0 check (authors' temb)", report["check"]["00"]["video"])
print("stage 00 whole block from ops", stage["whole_block_from_ops_fp32"]["video"])
print("SMOKE OK")
