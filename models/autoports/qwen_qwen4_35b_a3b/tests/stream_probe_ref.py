# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (no ttnn): fp32 reference residual stream per layer and stage at the last K positions of the 32K `long` prompt,
for tests/stream_probe.py (where the prefill-built and decode-built streams separate).
  PYTHONPATH=<tt-metal> OMP_NUM_THREADS=4 nice -n 19 ref_env/bin/python .../tests/stream_probe_ref.py OUT.pt [K] [THREADS]
OUT: {L: {stage: [K, W]}}, stages: in (after the previous layer; PLE layer: after the PLE), attn_x (attn GR output),
mid (after the attention / GDN inject), mlp_x (mlp GR output), out (after the MoE inject); positions P - K .. P - 1."""
import sys
import time

import torch

from models.autoports.qwen_qwen4_35b_a3b.reference import model as M
from models.autoports.qwen_qwen4_35b_a3b.reference import texts
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint

OUT = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 16
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
P, CH = 32768, 8192
ids, _ = texts.long_chat(P, 0)
ids = torch.tensor(ids)
assert len(ids) == P
ck, cfg = Checkpoint(), M.Cfg()
table, head = ck.ngram_table(), M.Head(cfg, ck)
stream, t0, res = head.embed_stream(ids), time.time(), {}
cuts = list(range(0, P - K, CH)) + [P - K, P]
for L in range(cfg.num_layers):
    W, st, outs = ck.layer(L), {}, []
    for s, e in zip(cuts[:-1], cuts[1:]):
        rec = {} if e == P else None
        outs.append(M.run_layer(cfg, L, W, stream[s:e], ids[s:e], s, st, table, rec=rec))
    stream = torch.cat(outs)
    res[L] = dict(in_=rec.get("stream_after_ple", rec["stream_in"]), attn_x=rec["attn_gr"]["x"], mid=rec["stream_mid"],
                  mlp_x=rec["mlp_gr"]["x"], out=rec["stream_out"])  # fmt: skip
    res[L] = {k.rstrip("_"): v.float().clone() for k, v in res[L].items()}
    del outs, W, st, rec
    torch.save(dict(K=K, P=P, layers=res), OUT)
    print(f"layer {L} {cfg.layer_types[L]} {time.time() - t0:.0f}s", flush=True)
