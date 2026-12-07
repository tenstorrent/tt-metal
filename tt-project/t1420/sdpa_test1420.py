#!/usr/bin/env python3
"""Task 1420: is attention over chunks of the query rows the same arithmetic as torch's one call?

Reads `chunked_sdpa` out of ref1420.py as written (ast, nothing re-typed) and runs it on random tensors in the
transformer's head layout (56 heads x 128), directly and through diffusers' own dispatch (backend "native", the one
the reference run uses), against torch's scaled_dot_product_attention in one call.

Run: fasth3-cpu <venv-ref>/bin/python -I sdpa_test1420.py ref1420.py
"""
import ast
import json
import sys
from pathlib import Path

import torch

torch.set_num_threads(4)
torch.set_grad_enabled(False)
source = Path(sys.argv[1]).read_text()
node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "chunked_sdpa")
original = torch.nn.functional.scaled_dot_product_attention
scope = dict(torch=torch, _sdpa=original, SDPA_LIMIT=64 << 20, sdpa_seen={})
exec(compile(ast.get_source_segment(source, node), "chunked_sdpa", "exec"), scope)
chunked = scope["chunked_sdpa"]

rows = []
generator = torch.Generator().manual_seed(1420)
for n_q, n_k in ((1536, 1536), (1100, 3072)):
    q, k, v = (torch.randn((1, 56, n, 128), generator=generator) for n in (n_q, n_k, n_k))
    q = q * 3  # peaked scores, as trained attention has
    whole = original(q, k, v)
    part = chunked(q, k, v)
    assert scope["sdpa_seen"], "the chunked path was not taken"
    diff = (part - whole).abs()
    rows.append(dict(path="direct", query=list(q.shape), key=list(k.shape), chunk_rows=list(scope["sdpa_seen"])[-1][2],
                     max_abs_difference=diff.max().item(), mean_abs_difference=diff.mean().item(),
                     output_abs_mean=whole.abs().mean().item(), share_bit_equal=(part == whole).float().mean().item()))

# through diffusers' dispatch, with torch's function swapped as ref1420.py swaps it
from diffusers.models.attention_dispatch import dispatch_attention_fn  # noqa: E402

q, k, v = (torch.randn((1, n, 56, 128), generator=generator) for n in (1536, 1536, 1536))  # (batch, tokens, heads, dim)
whole = dispatch_attention_fn(q, k, v, backend="native")
scope["sdpa_seen"].clear()
torch.nn.functional.scaled_dot_product_attention = chunked
part = dispatch_attention_fn(q, k, v, backend="native")
torch.nn.functional.scaled_dot_product_attention = original
assert scope["sdpa_seen"], "diffusers' native backend did not reach the swapped function"
diff = (part - whole).abs()
rows.append(dict(path="diffusers dispatch, backend native", query=list(q.shape), key=list(k.shape),
                 chunk_rows=list(scope["sdpa_seen"])[-1][2], max_abs_difference=diff.max().item(),
                 mean_abs_difference=diff.mean().item(), output_abs_mean=whole.abs().mean().item(),
                 share_bit_equal=(part == whole).float().mean().item()))

# a call with a mask must go to torch unchanged
mask = torch.ones((1536, 1536), dtype=torch.bool)
scope["sdpa_seen"].clear()
q, k, v = (torch.randn((1, 56, 1536, 128), generator=generator) for _ in range(3))
assert torch.equal(chunked(q, k, v, attn_mask=mask), original(q, k, v, attn_mask=mask)) and not scope["sdpa_seen"]
for row in rows:
    print("SDPA " + json.dumps(row))
print(f"torch {torch.__version__}; masked call passed through unchanged")
