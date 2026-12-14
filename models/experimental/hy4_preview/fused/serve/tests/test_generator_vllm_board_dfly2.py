# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tencent/Hy4 with the DFly2 drafter on the device behind ``vllm serve``, on the host (no device, no vLLM server):
the engine the plugin loads (generator_vllm_board.HYV4BoardEngine = BoardEngine) over the stand-in
scripted_pool.ScriptedPoolModel in its DFly2 form (``drafts_on_device``: the pass makes a block's drafts, blocks of
up to 7 rows, a block carries no drafts; BoardEngine asserts R3 with its own Validity on every block), driven by the
plugin's serving loop.

  test_dfly2_blocks_the_same_through_both_paths   the request script of test_generator_vllm_board.py through the
        loop's own thread (server.py's form) and through ServingLoop.serve_step (vLLM's): the same device operations
        argument for argument, every request the model's own greedy tokens (exact verify), blocks wider than two rows
        and accepted drafts in the run
  test_the_vllm_class_builds_the_dfly2_form      HYV4BoardEngine.initialize_vllm_model with HY4_VLLM_MODEL_ARGS of
        agentx/serve_hy4_vllm.sh's stand-in form: drafts_on_device, max_block 7, the walk; the loop the plugin builds
        over it takes the DFly2 terms (dfly2, block_max 7, accept hy4_s4, rule short) by default
  test_a_prompt_forced_block                     the stand-in's forced block: walk.py forced_result's rule
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from models.experimental.hy4_preview.fused.serve.config import ServeConfig
from models.experimental.hy4_preview.fused.serve.scripted_pool import ScriptedPoolModel, expected, pool_token
from models.experimental.hy4_preview.fused.serve.tests import test_generator_vllm_board as G

FRAME = G.FRAME
DFLY_FORM = {**G.FORM, "block_max": 7, "dfly2": True, "accept": "hy4_s4", "block_rule": "short"}


class DflyRecorded(G.Recorded):
    """test_generator_vllm_board.Recorded over the stand-in in its DFly2 form."""

    def __init__(self, clock, grid=512, eos_at=None):
        model = ScriptedPoolModel(max_positions=4 * FRAME, pool_frames=96, drafts_on_device=True, prefill_grid=grid)
        G.BoardEngine.__init__(self, model, clock=False)
        self.vclock, self.ops = clock, []

    def decode_blocks(self, blocks, ahead=False):
        self._op(
            "blocks",
            tuple((b.start, tuple(b.rows), b.position, b.token, tuple(b.drafts), b.want, b.src) for b in blocks),
        )
        return G.BoardEngine.decode_blocks(self, blocks)


clock = G.clock  # (the fixture)


def test_dfly2_blocks_the_same_through_both_paths(clock, monkeypatch):
    monkeypatch.setattr(G, "Recorded", DflyRecorded)
    items = G.script()
    cfg = ServeConfig.load(**DFLY_FORM)
    a = G.run_loop(items, cfg, clock)
    clock.t = 0.0
    b = G.run_vllm(items, cfg, clock)
    right = {i: expected(p, m) for i, (_, p, m) in enumerate(items)}
    assert a.texts == right and b.texts == right, "a committed token is not the model's own greedy token"
    assert set(b.reasons.values()) == {"length"}
    assert len(a.ops) == len(b.ops), (len(a.ops), len(b.ops))
    for n, (x, y) in enumerate(zip(a.ops, b.ops)):
        assert x == y, f"device operation {n}: the loop {x[:3]} .. the vLLM path {y[:3]} .."
    passes = [op[1] for op in b.ops if op[0] == "blocks"]
    widths = [len(rows) for p in passes for _, rows, *_ in p]
    assert max(widths) > 2 and max(widths) <= 7, sorted(set(widths))
    assert all(not drafts for p in passes for *_, drafts, _, _ in p), "a block carried drafts in the DFly2 form"
    s = b.stats
    assert s["drafts_on_device"] is True and s["dfly2"] is True and s["block_max"] == 7
    took = sum(c * int(k.split(":")[1]) for k, c in s["blocks_drafts_accepted"].items())
    assert took > 0, s["blocks_drafts_accepted"]
    v = s["vllm"]
    assert v["errors"] == 0 and v["live"] == 0 and v["arrivals"] == len(items)
    committed = sum(len(t) for t in b.texts.values())
    print(
        f"\nHY4_VDFLY {len(b.ops)} device operations, {len(passes)} decode passes, blocks by rows "
        f"{s['blocks_by_rows']}, drafts accepted {took}, {committed} tokens committed, engine steps {b.steps}"
    )


def test_the_vllm_class_builds_the_dfly2_form(monkeypatch):
    from models.experimental.hy4_preview.fused.serve.generator_vllm import MODEL_ARGS_ENV, MODEL_ENV
    from models.experimental.hy4_preview.fused.serve.generator_vllm_board import HYV4BoardEngine

    from vllm_tt_plugin.hy4.vllm_loop import SERVE_ENV, ServingLoop

    monkeypatch.setenv(MODEL_ENV, "models.experimental.hy4_preview.fused.serve.scripted_pool:ScriptedPoolModel")
    args = {"layers": 78, "check_every": 4096, "shard_tables": True, "pass_clock": False, "sync_before_read": False,
            "prefill_grid": 512, "spin_wait": False, "pass_base_ms": 27.2, "pass_row_ms": 0.5,
            "drafts_on_device": True, "block_max": 7, "pool_frames": 32}  # fmt: skip
    monkeypatch.setenv(MODEL_ARGS_ENV, json.dumps(args))
    monkeypatch.delenv(SERVE_ENV, raising=False)
    engine = HYV4BoardEngine.initialize_vllm_model(None, None, 64, 131072)
    assert engine.drafts_on_device and engine.walk and engine.validity is not None
    assert engine.max_block == 7 and engine.block_max == 7 and engine.max_context == 131072
    loop = ServingLoop.for_engine(engine, max_seq_len=131072, max_batch_size=64)
    cfg = loop.cfg
    assert cfg.dfly2 and cfg.block_max == 7 and cfg.accept == "hy4_s4" and cfg.block_rule == "short"
    assert loop.sched.block_max == 7 and loop.sched._dfly
    loop.release_persistent_capture()


def test_a_prompt_forced_block(expect_error):
    m = ScriptedPoolModel(max_positions=FRAME, pool_frames=4, drafts_on_device=True)
    m.set_tables([[0]] + [[] for _ in range(7)])
    m.pool[0][:10] = np.arange(1000, 1010)
    b = SimpleNamespace(rows=(0, 1, 2), token=1010, position=10, drafts=(), forced=(1011, 1012), want=2, src=-1)
    m.set_tables([[0], [0], [0]] + [[] for _ in range(5)])
    ((a, tokens, drafts),) = m.decode_blocks([b])
    history = list(range(1000, 1013))
    assert a == 2 and drafts == () and tokens == (1011, 1012, pool_token(history))
    with expect_error(AssertionError, "Block.drafts is empty"):
        m.decode_blocks([SimpleNamespace(rows=(0, 1), token=1, position=13, drafts=(5,), forced=(), want=1)])
