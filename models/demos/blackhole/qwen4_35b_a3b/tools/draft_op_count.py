# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: count the ttnn calls of ONE round of the stock-op draft (``ttnn/draft/dflash2.py``) per method and per op, on the simulator (same op sequence as on a chip; counts do not
depend on the shapes). Writes JSON for ``draft_cost_table.py``:

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_count -t 1200 -- $PY models/demos/blackhole/qwen4_35b_a3b/tools/draft_op_count.py OUT.json [LAYERS [FUSED]]

FUSED = comma list of ``dflash2f.FusedOpts`` fields or ``all``: counts ``DraftFused`` instead (each fused-op launch counts as one program, ``fused_*`` names).
"""

import collections
import json
import sys
import tempfile

import torch

import models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 as D
import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG as CFG0
from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import PROGRAM
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft

LAUNCH = (
    "matmul",
    "multiply",
    "add",
    "rms_norm",
    "softmax",
    "silu",
    "typecast",
    "transpose",
    "permute",
    "concat",
    "slice",
    "embedding",
    "topk",
    "to_layout",
    "fused_dyn_conv",
    "fused_draft_ring",
    "fused_head_shuffle",
    "fused_sdpa",
    "addcmul",
    "scaled_dot_product_attention",
)
VIEW = ("reshape",)


class Counting:
    """Proxy for the ttnn module inside dflash2: every call of an op in LAUNCH / VIEW is counted under the calling method of dflash2.py."""

    def __init__(self, mod):
        self._m, self.counts = mod, collections.Counter()

    def __getattr__(self, name):
        obj = getattr(self._m, name)
        if name in LAUNCH + VIEW and callable(obj):

            def f(*a, **k):
                fr = sys._getframe(1)
                self.counts[(fr.f_code.co_name, name)] += 1
                return obj(*a, **k)

            return f
        return obj


def count_fused_ops(cnt):
    """Count the launches of the fused ops (one generic_op program each) under the calling method, like the ttnn proxy does."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_ring import DraftRingWrite
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.dyn_conv import DynConv
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.head_shuffle import HeadShuffle

    for cls, meth, name in (
        (DynConv, "apply", "fused_dyn_conv"),
        (DraftRingWrite, "write", "fused_draft_ring"),
        (HeadShuffle, "split", "fused_head_shuffle"),
        (HeadShuffle, "merge", "fused_head_shuffle"),
    ):
        orig = getattr(cls, meth)

        def w(self, *a, _o=orig, _n=name, **k):
            cnt.counts[(sys._getframe(1).f_code.co_name, _n)] += 1
            return _o(self, *a, **k)

        setattr(cls, meth, w)
    sdpa = ttnn.transformer.scaled_dot_product_attention

    def w_sdpa(*a, **k):
        cnt.counts[(sys._getframe(1).f_code.co_name, "scaled_dot_product_attention")] += 1
        return sdpa(*a, **k)

    ttnn.transformer.scaled_dot_product_attention = w_sdpa


def main(out, layers=2, fused=""):
    import dataclasses

    CFG = dataclasses.replace(CFG0, layers=int(layers))
    B, K = 4, 7
    d = synth_draft(tempfile.mkdtemp(), CFG, seed=1, base_config=str(PROGRAM / "g0/draft/config.json"))
    g = torch.Generator().manual_seed(2)
    embed = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
    head = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
    dev = ttnn.open_device(device_id=0)
    cnt = Counting(ttnn)
    mk, kw = D.DraftTT, {}
    if fused:
        import models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f as F

        fields = F.FusedOpts.__dataclass_fields__
        want = set(fields) if fused == "all" else set(fused.split(","))
        assert want <= set(fields), f"unknown fused ops {want - set(fields)}"
        mk, kw = F.DraftFused, dict(opts=F.FusedOpts(**{f: f in want for f in fields}))
        F.ttnn = cnt
        count_fused_ops(cnt)
    tt = mk(dev, shard_weights(load_raw(d), CFG, 1, 0), CFG, lanes=B, embed=embed, lm_head_shard=head, **kw)
    D.ttnn = cnt  # the module's ttnn name only; the proxy forwards everything else
    p = [20, 50, 100, 140]
    T = D.build_tables(CFG, B, p, p, 4)
    taps = tt.up(torch.randn(1, 1, B * LANE_ROWS, CFG.ntaps * CFG.hidden).to(torch.bfloat16))
    tt.append(taps, T)
    app = dict(cnt.counts)
    cnt.counts.clear()
    blk = torch.full((B * LANE_ROWS,), CFG.mask_id, dtype=torch.long)
    hid = tt.block(blk, T)
    blkc = dict(cnt.counts)
    cnt.counts.clear()
    tt.propose_device(hid, [5, 6, 7, 8], K)
    sel = dict(cnt.counts)
    ttnn.close_device(dev)
    fmt = lambda c: {f"{k[0]}.{k[1]}": v for k, v in sorted(c.items())}
    json.dump(
        dict(layers=CFG.layers, fused=fused, append=fmt(app), block=fmt(blkc), selector=fmt(sel)),
        open(out, "w"),
        indent=1,
    )
    for name, c in (("append", app), ("block", blkc), ("selector", sel)):
        print(
            name,
            "launch programs",
            sum(v for k, v in c.items() if k[1] in LAUNCH),
            "views",
            sum(v for k, v in c.items() if k[1] in VIEW),
        )
    print("layers in the counted run:", CFG.layers)


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:4])
