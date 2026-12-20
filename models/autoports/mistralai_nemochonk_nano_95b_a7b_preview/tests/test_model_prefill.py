"""Whole-model prefill on the QB2 (ttnn-op prefill path through every block), no fp32 golden (see REPORT).

Modes (argv[1]):
  prep   build all weights (fills the disk caches), report free DRAM per chip after load
  run    prep + checks: full prefill [0,T) slot 0 vs chunked [0,a)+[a,T) slot 1 (logits agreement),
         then 1-token prefill continuation (greedy) printing the text, timings per call
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_model_prefill run
"""
import os
import sys
import time

import torch

import ttnn

from ..tt import ckpt
from ..tt.common import close_mesh, dram_free_bytes, heartbeat, open_mesh
from ..tt.model import NemoChonk

TEXT = (
    "The water cycle describes how water evaporates from oceans and lakes, condenses into clouds, and falls back "
    "to the surface as rain or snow, where rivers carry it back to the sea. In Python, a function that returns "
    "the sum of a list of numbers can be written as follows:\n\ndef total(xs):\n    s = 0\n    for x in xs:\n"
)


def tok():
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    return MistralTokenizer.from_file(os.path.join(ckpt.CKPT, "tekken.json")).instruct_tokenizer.tokenizer


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    layers = None
    if os.environ.get("NEMO_LAYERS"):
        layers = {int(x) for x in os.environ["NEMO_LAYERS"].split(",")}
    mesh = open_mesh()
    try:
        free0 = dram_free_bytes(mesh)
        t0 = time.time()
        with heartbeat("weights"):
            m = NemoChonk(mesh, max_slots=2, layers=layers)
        free1 = dram_free_bytes(mesh)
        print(f"weights {time.time() - t0:.0f}s; DRAM free/chip before {free0 / 2**30:.2f} GiB after {free1 / 2**30:.2f} "
              f"GiB (weights {(free0 - free1) / 2**30:.2f} GiB/chip)", flush=True)
        if mode == "prep":
            return
        m.allocate_caches(num_kv_blocks=64, block_size=128)
        print(f"DRAM free/chip after caches {dram_free_bytes(mesh) / 2**30:.2f} GiB", flush=True)
        t = tok()
        # NEMO_REPEAT=n: the text n times (n=28 gives ~3.6K tokens: past the 2048-key top-k, so the prefill selection runs;
        # the slot holds 32 pages of 128 = 4096 tokens)
        ids = torch.tensor(t.encode(TEXT * int(os.environ.get("NEMO_REPEAT", "1")), bos=True, eos=False))[:4000]
        T = len(ids)
        pt = torch.arange(32, dtype=torch.int32)
        pt1 = torch.arange(32, 64, dtype=torch.int32)
        # full prefill, slot 0, pages 0..
        t1 = time.time()
        h = m.prefill_row(ids, 0, 0, pt)
        lg_full = m.logits_host(h)
        ttnn.synchronize_device(mesh)
        tf = time.time() - t1
        t1 = time.time()
        h = m.prefill_row(ids, 0, 0, pt)
        lg_full2 = m.logits_host(h)
        tf2 = time.time() - t1
        print(f"full prefill T={T}: {tf:.2f}s (first), {tf2:.2f}s (warm); repeat top1 equal "
              f"{lg_full.argmax().item() == lg_full2.argmax().item()} maxdiff {(lg_full - lg_full2).abs().max():.3g}",
              flush=True)
        top = torch.topk(lg_full.float(), 5)
        print("top5 next:", [(t.decode([int(i)]), round(float(v), 2)) for v, i in zip(top.values, top.indices)], flush=True)
        # chunked prefill in slot 1 (other pages)
        a = int(os.environ.get("NEMO_SPLIT", "64"))
        m.prefill_row(ids[:a], 0, 1, pt1, want_hidden=False)
        h = m.prefill_row(ids, a, 1, pt1)
        lg_ch = m.logits_host(h)
        p, q = torch.log_softmax(lg_full.float(), -1), torch.log_softmax(lg_ch.float(), -1)
        kl = float((p.exp() * (p - q)).sum())
        print(f"chunked [0,{a})+[{a},{T}) vs full: top1 equal {lg_full.argmax().item() == lg_ch.argmax().item()} "
              f"KL {kl:.3g} maxdiff {(lg_full - lg_ch).abs().max():.3g}", flush=True)
        # greedy continuation by 1-token prefill chunks (slot 0)
        n_new = int(os.environ.get("NEMO_NEW", "12"))
        seq = ids.tolist()
        nxt = int(lg_full.argmax())
        times = []
        for _ in range(n_new):
            seq.append(nxt)
            t1 = time.time()
            h = m.prefill_row(torch.tensor(seq), len(seq) - 1, 0, pt)
            lg = m.logits_host(h)
            times.append(time.time() - t1)
            nxt = int(lg.argmax())
        print("greedy continuation:", repr(t.decode(seq[T:])), flush=True)
        print(f"1-token prefill step {sum(times[1:]) / max(1, len(times) - 1) * 1000:.0f} ms", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
