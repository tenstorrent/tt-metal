"""Generator in serving order, under the trace allocation tracker: allocate caches, capture the decode traces, then
prefill + decode, a second prefill at another length + decode, a chunked prefill + decode.
Run with TT_METAL_TRACE_ALLOC_TRACKING=1 (and TT_METAL_TRACE_ALLOC_TRACEBACKS=1 for allocation stacks/referrers).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_generator_trace [B]"""
import os
import sys
import time

import torch

from ..tt import ckpt
from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tk = MistralTokenizer.from_file(os.path.join(ckpt.CKPT, "tekken.json")).instruct_tokenizer.tokenizer
    mesh = open_mesh()
    try:
        with heartbeat("generator"):
            g = NemoGenerator(mesh, max_batch=B, max_seq_len=65536)
            nb = 256
            g.allocate_caches(nb)
            g.prepare_traces()
        pt = torch.arange(0, 64, dtype=torch.int32)
        prompts = ["The water cycle describes how water evaporates from oceans and lakes, condenses into clouds, and",
                   "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n" * 9]
        for i, p in enumerate(prompts):
            ids = tk.encode(p, bos=True, eos=False)
            t = time.time()
            out, st = g.generate(ids, 16, page_table_row=pt, slot=0)
            print(f"RES gen{i} len {len(ids)}: {tk.decode(out)!r} ttft {st['ttft_s']:.3f}s decode "
                  f"{st['decode_ms_per_step']:.2f} ms/step (wall {time.time() - t:.1f}s)", flush=True)
        print("RES stats", dict(g.stats), flush=True)
        print("RES generator trace order PASS", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
