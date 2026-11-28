#!/usr/bin/env python3
"""t923 (CPU, no device; merge790.py with 4 threads): FastH3's dense-datafree adapter merged into the base H3 transformer, saved as one file.

The merge is the pipeline's own `MiniMaxH3TurboPipeline._read_safetensors` (same order, same rounding seed), so
the file holds exactly the state dict a cold load would build. A device job that reads it (T923_MERGED in
test_t923_drive.py) skips the base load and merge, which took 330 s of blx04 jobs 745 and 755.

usage: python3 -I merge923.py <models tree> <ttnn dir> <tools dir> <base model dir> <adapter> <out.safetensors>
"""
import hashlib
import os
import sys
import time
from pathlib import Path

TREE, TTNN, TOOLS, BASE, LORA, OUT = sys.argv[1:7]
sys.path[:0] = [TREE, TTNN, TOOLS]

import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("T923_THREADS", "4")))

from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as base  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as turbo  # noqa: E402


def say(text):
    print(f"[merge923] {time.strftime('%T')} {text}", flush=True)


pipe = object.__new__(turbo.MiniMaxH3TurboPipeline)
pipe.weights_dir = Path(BASE)
pipe.transformer_subfolder = "transformer"
pipe.lora_path = Path(LORA)
pipe.lora_strength = 1.0
with safe_open(LORA, framework="pt", device="cpu") as handle:
    pipe.hyperflow = turbo.MiniMaxH3HyperFlow.from_adapter_metadata(
        handle.metadata(), video_shift=12.0, audio_shift=3.0
    )
assert pipe.hyperflow is None, "this adapter carries a HyperFlow contract: the merge would skip host keys"
digest = turbo._file_digest(pipe.lora_path)

t0 = time.time()
_base_read = base.MiniMaxH3Pipeline._read_safetensors


def timed_read(self, subfolder):
    state = _base_read(self, subfolder)
    say(f"base load {time.time() - t0:.0f} s, {len(state)} tensors")
    return state


base.MiniMaxH3Pipeline._read_safetensors = timed_read
state = pipe._read_safetensors("transformer")
t1 = time.time()
say(f"load and merge {t1 - t0:.0f} s, merged {pipe.merged_targets} targets")
part = OUT + ".part"
save_file(
    state,
    part,
    metadata={"adapter_sha256": digest, "merged_targets": str(pipe.merged_targets), "lora_strength": "1.0"},
)
os.replace(part, OUT)
t2 = time.time()
say(f"saved {os.path.getsize(OUT) / 2**30:.1f} G in {t2 - t1:.0f} s")
sha = hashlib.sha256()
with open(OUT, "rb") as f:
    while chunk := f.read(1 << 24):
        sha.update(chunk)
Path(OUT + ".sha256").write_text(f"{sha.hexdigest()}  {os.path.basename(OUT)}\n")
say(f"sha256 {sha.hexdigest()} in {time.time() - t2:.0f} s; MERGE923_DONE")
