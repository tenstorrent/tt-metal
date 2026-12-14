# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests for the Hy4 DFly2 drafter reference (``reference/hy4/dfly.py``) and the image-input reference
(``reference/hy4/vision.py``).

* math properties on random tiny weights (always run): a draft block is causal (a block of W gives the rows of a
  longer block), history order does not matter, the M-RoPE angles of a text-only prompt are the one-axis angles,
  the position-grid resampling is PyTorch's ``interpolate(scale_factor=(g + 0.1) / 128)``, the 3-axis positions of
  an image prompt follow transformers' docstring rule;
* the stamped goldens under ``$HY4_GOLDEN_ROOT_HY4`` (default ``/mnt/hy4_nvme0/hy4-golden``) recomputed from their
  stored inputs with the checkpoint (``$HY4_HF_MODEL``, default ``/mnt/hy4_nvme0/Hy4``): skipped when either is
  absent.
"""

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from models.demos.deepseek_v3_d_p.reference.hy4 import vision as V
from models.demos.deepseek_v3_d_p.reference.hy4.dfly import DFlyDims, Hy4DFlyReference, TargetState, accepted_drafts
from models.demos.deepseek_v3_d_p.reference.hy4.model import rope_cos_sin

GOLDEN_ROOT = Path(os.environ.get("HY4_GOLDEN_ROOT_HY4", "/mnt/hy4_nvme0/hy4-golden"))
MODEL_DIR = Path(os.environ.get("HY4_HF_MODEL", "/mnt/hy4_nvme0/Hy4"))
REVISION = "d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d"
DFLY_GOLDENS = sorted((GOLDEN_ROOT / "dfly").glob("hy4_dfly_L78_*_W7.pt")) if (GOLDEN_ROOT / "dfly").is_dir() else []
IMAGE_GOLDENS = (
    sorted(p.parent for p in (GOLDEN_ROOT / "image").glob("*/metadata.json"))
    if (GOLDEN_ROOT / "image").is_dir()
    else []
)
HAVE_CKPT = (MODEL_DIR / "config.json").is_file() and json.loads((MODEL_DIR / "config.json").read_text()).get(
    "model_type"
) == "hy_v4_vl"


# ------------------------------------------------------------------------------------------- tiny DFly
TINY = DFlyDims(
    hidden_size=64,
    num_heads=4,
    q_lora_rank=32,
    kv_lora_rank=16,
    qk_nope_head_dim=12,
    qk_rope_head_dim=8,
    v_head_dim=10,
    vocab_size=97,
    num_layers=2,
    block_size=5,
    mask_token_id=7,
    target_kv_layers=(3, 5),
    target_index_layer=(3, 5),
    target_index_topk=16,
)


def _tiny_weights(d: DFlyDims, seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)

    def r(*shape, s=0.2):
        return torch.randn(*shape, generator=g) * s

    D, H = d.hidden_size, d.num_heads
    w = {"embed": r(d.vocab_size, D, s=1.0), "lm_head": r(d.vocab_size, D)}
    for i in range(d.num_layers):
        p = f"{i}."
        w.update(
            {
                p + "input_layernorm.weight": 1 + r(D, s=0.1),
                p + "post_attention_layernorm.weight": 1 + r(D, s=0.1),
                p + "self_attn.q_a_proj.weight": r(d.q_lora_rank, D),
                p + "self_attn.q_a_layernorm.weight": 1 + r(d.q_lora_rank, s=0.1),
                p + "self_attn.q_b_proj.weight": r(H * d.qk_head_dim, d.q_lora_rank),
                p + "self_attn.kv_a_proj_with_mqa.weight": r(d.kv_lora_rank + d.qk_rope_head_dim, D),
                p + "self_attn.kv_a_layernorm.weight": 1 + r(d.kv_lora_rank, s=0.1),
                p + "self_attn.kv_b_proj.weight": r(H * (d.qk_nope_head_dim + d.v_head_dim), d.kv_lora_rank),
                p + "self_attn.o_proj.weight": r(D, H * d.v_head_dim),
                p + "self_attn.linear_gate.weight": r(H * d.v_head_dim, D),
                p + "self_attn.learnable_sink_param": r(H, s=1.0),
                p + "mlp.gate_proj.weight": r(3 * D, D),
                p + "mlp.up_proj.weight": r(3 * D, D),
                p + "mlp.down_proj.weight": r(D, 3 * D),
            }
        )
    w.update(
        {
            "mtp_fusion.enorm.weight": 1 + r(D, s=0.1),
            "mtp_fusion.hnorm.weight": 1 + r(D, s=0.1),
            "mtp_fusion.eh_proj.weight": r(D, 2 * D),
            "mtp_fusion.gate": r(D, s=1.0),
            "hidden_correction.hidden_norm.weight": 1 + r(D, s=0.1),
            "hidden_correction.embed_norm.weight": 1 + r(D, s=0.1),
            "hidden_correction.gate_proj.weight": r(D, 2 * D),
            "hidden_correction.up_proj.weight": r(D, 2 * D),
            "hidden_correction.down_proj.weight": r(D, D),
            "final_norm.weight": 1 + r(D, s=0.1),
        }
    )
    return w


def _tiny_state(d: DFlyDims, anchor=40, seed=1) -> TargetState:
    g = torch.Generator().manual_seed(seed)
    pos = [torch.randperm(anchor, generator=g)[: d.target_index_topk].sort().values for _ in range(d.num_layers)]
    kv = [torch.randn(p.numel(), d.kv_lora_rank + d.qk_rope_head_dim, generator=g) for p in pos]
    return TargetState(
        bonus=11, anchor=anchor, hidden=torch.randn(d.hidden_size, generator=g), history_positions=pos, history_kvpe=kv
    )


def test_dfly_block_is_causal():
    ref = Hy4DFlyReference(_tiny_weights(TINY), TINY)
    st = _tiny_state(TINY)
    long, short = ref.draft(st, 5), ref.draft(st, 3)
    torch.testing.assert_close(short.hidden, long.hidden[:3], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(short.logits, long.logits[:2], rtol=1e-5, atol=1e-5)
    assert torch.equal(short.drafts, long.drafts[:2])
    for a, b in zip(short.block_kvpe, long.block_kvpe):
        torch.testing.assert_close(a, b[:3], rtol=1e-5, atol=1e-5)


def test_dfly_history_order_does_not_matter():
    ref = Hy4DFlyReference(_tiny_weights(TINY), TINY)
    st = _tiny_state(TINY)
    perm = [torch.randperm(p.numel(), generator=torch.Generator().manual_seed(5)) for p in st.history_positions]
    st2 = TargetState(
        st.bonus,
        st.anchor,
        st.hidden,
        [p[q] for p, q in zip(st.history_positions, perm)],
        [k[q] for k, q in zip(st.history_kvpe, perm)],
    )
    torch.testing.assert_close(ref.draft(st2).logits, ref.draft(st).logits, rtol=1e-5, atol=1e-5)


def test_dfly_block_inputs():
    ref = Hy4DFlyReference(_tiny_weights(TINY), TINY)
    r = ref.draft(_tiny_state(TINY, anchor=40))
    assert r.input_ids.tolist() == [11] + [TINY.mask_token_id] * 4
    assert r.positions.tolist() == list(range(40, 45))
    assert r.drafts.shape == (4,) and r.logits.shape == (4, TINY.vocab_size)
    assert accepted_drafts([1, 2, 3], [1, 2, 4]) == 2 and accepted_drafts([1, 2], [1]) == 1


def test_dfly_official_check_fails_on_a_differing_draft():
    from models.demos.deepseek_v3_d_p.reference.hy4.dfly_official_check import exit_status

    row = {"drafts_equal": True, "logits_max_abs_diff": 1e-4}
    assert exit_status({"goldens": {"a": [row, row], "b": [row]}}) == 0
    assert exit_status({"goldens": {"a": [row], "b": [dict(row, drafts_equal=False)]}}) == 1
    assert exit_status({"goldens": {}}) == 1  # nothing checked is not a pass


def test_dfly_acceptance_mean_counts_complete_steps_only():
    from models.demos.deepseek_v3_d_p.reference.hy4.dfly import acceptance_summary

    steps = [
        {"accepted": 2, "target_tokens_complete": True},
        {"accepted": 4, "target_tokens_complete": True},
        {"accepted": 0, "target_tokens_complete": False},  # the golden ends inside this block: a lower bound
    ]
    a = acceptance_summary(steps)
    assert a == {"per_step": [2, 4, 0], "complete": 2, "truncated": 1, "mean_complete": 3.0}
    assert acceptance_summary(steps[2:])["mean_complete"] is None


def test_dfly_golden_refuses_a_decode_golden_of_another_checkpoint(expect_error):
    """The decode golden's model record (hf_harness.model_meta, checkpoint.CheckpointInfo.stamp()) against the
    drafter's checkpoint (reference/hy4 Hy4Checkpoint.stamp())."""
    from models.demos.deepseek_v3_d_p.reference.hy4.dfly import check_same_checkpoint

    hy4 = {
        "model_family": "hy4",
        "model_type": "hy_v4_vl",
        "precision": "bf16",
        "index_total_size": 10,
        "revision": "a",
    }
    record = {"family": "hy4", "name": "tencent/Hy4", "revision": "a", "fingerprint": "f"}
    check_same_checkpoint({"model": record}, hy4)
    check_same_checkpoint({"model": dict(record, revision=None)}, hy4)  # a revision not recorded
    check_same_checkpoint({"model": record}, dict(hy4, revision=None))
    preview = {"family": "preview", "name": "tencent/Hy4-preview", "revision": "a", "fingerprint": "g"}
    with expect_error(ValueError, "another checkpoint"):
        check_same_checkpoint({"model": preview}, hy4)
    with expect_error(ValueError, "another checkpoint"):
        check_same_checkpoint({"model": dict(record, revision="b")}, hy4)
    with expect_error(ValueError, "no model record"):
        check_same_checkpoint({"stamp": {"checkpoint": {"model_family": "hy4"}}}, hy4)  # (the stamp before the record)


def test_dfly_history_must_precede_anchor(expect_error):
    ref = Hy4DFlyReference(_tiny_weights(TINY), TINY)
    st = _tiny_state(TINY, anchor=40)
    st.history_positions[0] = torch.tensor([3, 40])
    st.history_kvpe[0] = st.history_kvpe[0][:2]
    with expect_error(AssertionError, "precede the anchor"):
        ref.draft(st)


# ------------------------------------------------------------------------------------------- vision math
def test_interpolate_pos_is_torch_bilinear_with_the_given_scale():
    table = torch.randn(1 + V.POS_EDGE**2, 8, generator=torch.Generator().manual_seed(0))
    grid = table[1:].reshape(1, V.POS_EDGE, V.POS_EDGE, 8).permute(0, 3, 1, 2)
    for gh, gw in ((4, 6), (12, 16), (128, 128), (128, 64), (64, 128), (127, 128), (130, 64)):
        want = F.interpolate(
            grid, scale_factor=((gh + 0.1) / V.POS_EDGE, (gw + 0.1) / V.POS_EDGE), mode="bilinear", align_corners=False
        )
        assert want.shape[-2:] == (gh, gw)
        torch.testing.assert_close(
            V.interpolate_pos(table, gh, gw), want.permute(0, 2, 3, 1).reshape(gh * gw, 8), rtol=1e-4, atol=1e-4
        )


def test_preprocess_patch_layout(expect_error):
    img = V.synthetic_image("gradient")
    pv, grid = V.preprocess(img)
    assert grid == (1, 4, 6) and pv.shape == (24, 768)
    x = (img.permute(2, 0, 1).float() / 255 - 0.5) / 0.5
    # patch (row 1, col 2): pixels [16:32, 32:48], channel-major
    torch.testing.assert_close(pv[1 * 6 + 2], x[:, 16:32, 32:48].reshape(-1))
    with expect_error(ValueError, "resize on the host"):
        V.preprocess(torch.zeros(100, 100, 3, dtype=torch.uint8))  # smart_resize would change it
    assert V.smart_resize(192, 256) == (192, 256) and V.smart_resize(100, 100) == (96, 96)


def test_mrope_positions_image_rule():
    # [text x 3][image 2 x 2 merged -> 2 rows of 3][text x 2]
    types = torch.tensor([0, 0, 0] + [1] * 6 + [0, 0])
    pos, delta = V.mrope_positions(types, [(1, 4, 4)])
    assert pos[0].tolist() == [0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7]
    assert pos[1].tolist() == [0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7]
    assert pos[2].tolist() == [0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7]
    assert delta == 8 - 11


def test_mrope_text_only_is_one_axis_rope():
    S = 50
    cos, sin = V.mrope_cos_sin(torch.arange(S).view(1, -1).expand(3, -1))
    c1, s1 = rope_cos_sin(torch.arange(S), 64, 1e7)
    torch.testing.assert_close(cos, c1, rtol=0, atol=0)
    torch.testing.assert_close(sin, s1, rtol=0, atol=0)
    axis = V.mrope_axis_of_frequency()
    assert axis.tolist().count(0) == 12 and axis.tolist().count(1) == 10 and axis.tolist().count(2) == 10
    assert axis[30:].tolist() == [0, 0] and axis[1:30:3].eq(1).all() and axis[2:30:3].eq(2).all()


# ------------------------------------------------------------------------------------------- goldens
def _stamp_ok(stamp: dict):
    ck = stamp["checkpoint"]
    assert ck["repo_id"] == "tencent/Hy4" and ck["revision"] == REVISION and ck["model_type"] == "hy_v4_vl"
    assert ck["index_total_size"] == 1548929595126
    assert stamp["reference"]["code_commit"]


@pytest.fixture(scope="module")
def dfly_ref():
    from models.demos.deepseek_v3_d_p.reference.hy4.checkpoint import Hy4Checkpoint
    from models.demos.deepseek_v3_d_p.reference.hy4.dfly import load_dfly_weights

    ckpt = Hy4Checkpoint(MODEL_DIR)
    dims = DFlyDims.from_config_json(ckpt.raw_config)
    return Hy4DFlyReference(load_dfly_weights(ckpt, dims), dims)


@pytest.mark.skipif(not DFLY_GOLDENS, reason="no DFly2 golden under $HY4_GOLDEN_ROOT_HY4/dfly")
@pytest.mark.parametrize("path", DFLY_GOLDENS, ids=lambda p: p.name)
def test_dfly_golden_layout(path):
    g = torch.load(path, weights_only=False)
    m = g["meta"]
    assert m["format"] == "hy4_dfly_golden_v1" and m["block_size"] == 7
    _stamp_ok(m["stamp"])
    for r in g["steps"]:
        A = r["anchor"]
        assert r["input_ids"].tolist() == [r["bonus"]] + [120009] * 6 and r["positions"].tolist() == list(
            range(A, A + 7)
        )
        assert int(g["input_ids"][A]) == r["bonus"]
        assert len(r["history_positions"]) == 5 and all(int(p.max()) < A for p in r["history_positions"])
        assert all(k.shape == (p.numel(), 576) for p, k in zip(r["history_positions"], r["history_kvpe"]))
        assert r["logits"].shape == (6, 120832) and r["drafts"].tolist() == r["logits"].argmax(-1).tolist()
        assert r["accepted"] == accepted_drafts(r["drafts"], r["target_tokens"])


@pytest.mark.skipif(not (DFLY_GOLDENS and HAVE_CKPT), reason="needs the DFly2 goldens and the Hy4 checkpoint")
@pytest.mark.parametrize("path", DFLY_GOLDENS, ids=lambda p: p.name)
def test_dfly_reference_reproduces_golden(path, dfly_ref):
    g = torch.load(path, weights_only=False)
    for r in g["steps"][:3]:
        st = TargetState(
            r["bonus"], r["anchor"], r["target_hidden"], [p.long() for p in r["history_positions"]], r["history_kvpe"]
        )
        out = dfly_ref.draft(st, 7)
        assert torch.equal(out.drafts, r["drafts"])
        torch.testing.assert_close(out.logits, r["logits"], rtol=0, atol=1e-3)
        torch.testing.assert_close(out.hidden, r["hidden"], rtol=0, atol=1e-4)
        for a, b in zip(out.block_kvpe, r["block_kvpe"]):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-4)


@pytest.mark.skipif(not IMAGE_GOLDENS, reason="no image golden under $HY4_GOLDEN_ROOT_HY4/image")
@pytest.mark.parametrize("path", IMAGE_GOLDENS, ids=lambda p: p.name)
def test_image_golden_layout_and_official_check(path):
    from safetensors import safe_open

    m = json.loads((path / "metadata.json").read_text())
    _stamp_ok(m["stamp"])
    c = m["official_check"]
    assert c["position_ids_equal"] and c["rope_delta"]["ours"] == c["rope_delta"]["official"]
    assert c["image_tokens"]["count"] == c["image_tokens"]["expected"]
    for key in ("pixel_values", "vit_out", "image_embeds", "inputs_embeds", "layer0_streams"):
        assert c[key]["rel_fro"] < 1e-4, (key, c[key])
    for name in ("vision", "prompt", "layer0"):
        with safe_open(str(path / f"{name}.safetensors"), "pt") as f:
            _stamp_ok(json.loads(f.metadata()["hy4_golden_stamp"]))


@pytest.mark.skipif(not (IMAGE_GOLDENS and HAVE_CKPT), reason="needs the image goldens and the Hy4 checkpoint")
@pytest.mark.parametrize("path", IMAGE_GOLDENS, ids=lambda p: p.name)
def test_vision_reference_reproduces_golden(path):
    from safetensors.torch import load_file

    from models.demos.deepseek_v3_d_p.reference.hy4.checkpoint import Hy4Checkpoint
    from models.demos.deepseek_v3_d_p.reference.hy4.model import Hy4PrefillReference
    from models.demos.deepseek_v3_d_p.reference.hy4.vision_golden import _Sink

    vis, pr, l0 = (load_file(str(path / f"{n}.safetensors")) for n in ("vision", "prompt", "layer0"))
    pv, grid = V.preprocess(vis["image_u8"])
    assert grid == tuple(vis["grid_thw"].tolist())
    torch.testing.assert_close(pv, vis["pixel_values"], rtol=0, atol=0)
    ckpt = Hy4Checkpoint(MODEL_DIR)
    w = V.vit_weights(ckpt)
    out, _ = V.vit_forward(w, pv, grid)
    torch.testing.assert_close(out, vis["vit_out"], rtol=1e-4, atol=1e-2)
    rows = V.perceive(w, out, grid)
    torch.testing.assert_close(rows, vis["image_embeds"], rtol=1e-4, atol=1e-4)
    pos, delta = V.mrope_positions(pr["mm_token_type_ids"], [grid])
    assert torch.equal(pos, pr["position_ids"]) and delta == int(pr["rope_delta"])
    x0 = V.scatter_image_rows(
        ckpt.get("model.embed_tokens.weight", torch.float32)[pr["input_ids"]], pr["input_ids"], rows
    )
    torch.testing.assert_close(x0, pr["inputs_embeds"], rtol=1e-4, atol=1e-4)
    cos, sin = V.mrope_cos_sin(pos)
    torch.testing.assert_close(cos, pr["rope_cos"], rtol=0, atol=0)
    sink = _Sink()
    Hy4PrefillReference(ckpt, prefetch=False).run(
        pr["input_ids"], sink, num_layers=1, inputs_embeds=pr["inputs_embeds"], rope=(pr["rope_cos"], pr["rope_sin"])
    )
    torch.testing.assert_close(sink.layers[0]["streams"], l0["streams"], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sink.layers[0]["kvpe"], l0["kvpe"], rtol=1e-4, atol=1e-4)
    assert torch.equal(sink.layers[0]["topk"], l0["topk"])


@pytest.mark.skipif(
    not any((p / "prefill" / "metadata.json").is_file() for p in IMAGE_GOLDENS), reason="no image prefill trace"
)
def test_image_prefill_trace():
    from models.demos.deepseek_v3_d_p.reference.hy4.golden import load_rows

    for path in IMAGE_GOLDENS:
        t = path / "prefill"
        if not (t / "metadata.json").is_file():
            continue
        m = json.loads((t / "metadata.json").read_text())
        assert m["complete"] and m["layers_written"] == list(range(78))
        _stamp_ok(m["stamp"])
        S = m["prompt_tokens"]
        assert load_rows(t, "kv_cache/layer_77", "kv_post_transform_layer_77").shape == (S, 576)
        result = json.loads((path / "prefill_result.json").read_text())
        assert m["next_token_id"] == result["next_token"]
