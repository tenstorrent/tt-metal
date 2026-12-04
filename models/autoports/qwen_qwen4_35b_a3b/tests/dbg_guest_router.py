# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""debug: test_mk_layer with the router's selection results printed per step (top-8 weights / shared gate on the
leader vs the softmax / sigmoid of the device's own router logits). Same CLI as test_mk_layer, e.g.
  QMK_GUEST_ROUTER=1 python -m models.autoports.qwen_qwen4_35b_a3b.tests.dbg_guest_router --layer 2 --B 1 --steps 1 --tiny
"""

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests import test_mk_layer as L
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import moe_stage as MS

_orig = L.topk_result


def _topk_dbg(m, B, chip=0):
    ids, wts, sg = _orig(m, B, chip)
    lg = MS.router_logits(m, B, chip).double()
    rows = min(B, 2)
    d = (lg[:B] - lg[0:1]).abs().amax(-1)  # identical-input rows: logits row r vs row 0
    print(f"DBG logits rows vs row 0 (max|diff|): {[f'{float(v):.3g}' for v in d]}", flush=True)
    print(f"DBG logits: nan {int(lg.isnan().sum())} inf {int(lg.isinf().sum())} max|v| "
          f"{float(lg.nan_to_num().abs().max()):.4g}", flush=True)  # fmt: skip
    for r in range(rows):
        v = lg[r, torch.as_tensor(ids[r]).long()]
        ref_w = torch.softmax(v, -1)
        print(f"DBG row {r}: ids {list(map(int, ids[r]))}\n  wts {[f'{float(x):.4g}' for x in wts[r]]}\n"
              f"  ref {[f'{float(x):.4g}' for x in ref_w]}\n  sg {float(sg[r]):.4g} ref "
              f"{float(torch.sigmoid(lg[r, 256])):.4g}", flush=True)  # fmt: skip
    for c in range(len(m.cores)):  # every router core's tbuf copy (the leader gathers, the feed multicasts)
        i2, w2, s2 = MS.unpack_topk(MS.read_l1(m.tbuf, chip).reshape(len(m.cores), -1)[c], B)
        print(f"DBG tbuf core {c} {m.cores[c]}: ids0 {list(map(int, i2[0]))} w0 nan {int(torch.as_tensor(w2).isnan().sum())}"
              f" w0[0] {float(w2[0][0]):.4g} sg0 {float(s2[0]):.4g}", flush=True)  # fmt: skip
    return ids, wts, sg


L.topk_result = _topk_dbg

if __name__ == "__main__":
    L.main()
