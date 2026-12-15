# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the image-prompt path of the Hy4 prefill stack (#68940; tt/hy4/image_input.py, the M-RoPE table of
tt/mla/rope.py ``indexed_cos_sin_host``, the layer-0 row upload of tt/runners/input_prep.py), against the image
goldens of #68937 (``hy4-golden/image/{shapes,gradient}``, HY4_IMAGE_GOLDEN to move them):

* the 3-axis positions and the rope delta the engine computes equal the golden's;
* the M-RoPE angles: the engine's gather rule on the reference's one-axis table equals the golden's angles bit for
  bit; the device's table (fp32 one-axis table gathered, before the BF16 upload) is within fp32 angle rounding of
  them;
* a text-only prompt: the table with positions None, or with one-axis positions through the gather, equals the
  table of the old code (the same steps inline) bit for bit;
* the first-layer input the engine builds (checkpoint embedding + visual rows) equals the golden's
  ``inputs_embeds`` (needs the checkpoint, HY4_HF_MODEL / /mnt/hy4_nvme0/Hy4);
* the layer-0 row upload places each row where the ids path places its id.

Imports ttnn (rope.py, input_prep.py) but opens no device.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

GOLDEN = Path(os.environ.get("HY4_IMAGE_GOLDEN", "/mnt/hy4_nvme0/hy4-golden/image"))
CKPT = Path(os.environ.get("HY4_HF_MODEL") or "/mnt/hy4_nvme0/Hy4")
KINDS = ["shapes", "gradient"]
SP, CHUNK, MAX_SEQ = 8, 4096, 8192  # the 4K/8K board layout: table rows = MAX_SEQ + CHUNK (tail slack)


def golden(kind: str):
    from safetensors.torch import load_file

    d = GOLDEN / kind
    if not (d / "prompt.safetensors").is_file():
        pytest.skip(f"no image golden at {d}")
    return load_file(str(d / "prompt.safetensors")), load_file(str(d / "vision.safetensors"))


def image_prompt(kind: str):
    from models.demos.deepseek_v3_d_p.tt.hy4.image_input import ImagePrompt

    prompt, vis = golden(kind)
    return ImagePrompt.from_rows(prompt["input_ids"], [vis["grid_thw"].tolist()], vis["image_embeds"]), prompt, vis


def hf_config():
    from models.demos.deepseek_v3_d_p.reference.hy4_config import hy4_hf_config

    return hy4_hf_config(max_seq=MAX_SEQ)


def old_indexed_table(cfg):
    """RotarySetup.get_rope_tensors_indexed's host steps, as before #68940 (copied, not imported)."""
    from models.demos.deepseek_v3_d_p.tt.mla.rope import get_cos_sin_matrix
    from models.demos.deepseek_v3_d_p.tt.mla.utils import block_cyclic_reorder

    rows = MAX_SEQ + CHUNK
    cos, sin = get_cos_sin_matrix(cfg, num_positions=rows)
    cos, sin = cos[..., :rows, :], sin[..., :rows, :]
    return (
        block_cyclic_reorder(cos, CHUNK // SP, SP, seq_dim=2),
        block_cyclic_reorder(sin, CHUNK // SP, SP, seq_dim=2),
    )


@pytest.mark.parametrize("kind", KINDS)
def test_positions_equal_golden(kind):
    image, prompt, vis = image_prompt(kind)
    assert torch.equal(image.position_ids, prompt["position_ids"])
    assert image.rope_delta == int(prompt["rope_delta"])
    assert torch.equal(image.image_mask.to(torch.int32), prompt["mm_token_type_ids"])
    # the whole table: the prompt's positions, then sequence index + delta (the decode rule)
    S = image.num_tokens
    pos = image.rope_positions(MAX_SEQ + CHUNK)
    assert torch.equal(pos[:, :S], prompt["position_ids"])
    assert torch.equal(pos[:, S:], (torch.arange(S, MAX_SEQ + CHUNK) + image.rope_delta).expand(3, -1))
    # the first decode position is S + delta on every axis = one past the prompt's largest position
    assert int(pos[0, S]) == int(prompt["position_ids"].max()) + 1


@pytest.mark.parametrize("kind", KINDS)
def test_gather_rule_equals_golden_angles_exactly(kind):
    """The gather from a one-axis table is the reference's M-RoPE: on the reference's own one-axis angles (fp64
    angle, rounded once) it gives the golden's cos/sin bit for bit."""
    from models.demos.deepseek_v3_d_p.reference.hy4.model import rope_cos_sin
    from models.demos.deepseek_v3_d_p.tt.hy4.image_input import mrope_gather

    image, prompt, _ = image_prompt(kind)
    S = image.num_tokens
    cos1, sin1 = rope_cos_sin(torch.arange(S), 64, 1e7)  # [S, 32]
    # device layout: interleaved duplicated pairs
    cos_i = torch.stack((cos1, cos1), -1).flatten(-2)
    sin_i = torch.stack((sin1, sin1), -1).flatten(-2)
    cos, sin = mrope_gather(cos_i, sin_i, image.position_ids, interleave=True)
    assert torch.equal(cos[:, 0::2], prompt["rope_cos"]) and torch.equal(cos[:, 1::2], prompt["rope_cos"])
    assert torch.equal(sin[:, 0::2], prompt["rope_sin"]) and torch.equal(sin[:, 1::2], prompt["rope_sin"])
    # half-split layout too
    cos_h, sin_h = mrope_gather(torch.cat((cos1, cos1), -1), torch.cat((sin1, sin1), -1), image.position_ids, False)
    assert torch.equal(cos_h[:, :32], prompt["rope_cos"]) and torch.equal(sin_h[:, 32:], prompt["rope_sin"])


@pytest.mark.parametrize("kind", KINDS)
def test_device_table_angles(kind):
    """The device's table for the image prompt (indexed_cos_sin_host, undone block-cyclic) against the golden's
    angles: within fp32 angle rounding (the one-axis table builds the angle in fp32, as the text path always has)."""
    from models.demos.deepseek_v3_d_p.tt.hy4.image_input import freq_axis
    from models.demos.deepseek_v3_d_p.tt.mla.rope import get_cos_sin_matrix, indexed_cos_sin_host
    from models.demos.deepseek_v3_d_p.tt.mla.utils import block_cyclic_reorder

    image, prompt, _ = image_prompt(kind)
    cfg = hf_config()
    S, rows = image.num_tokens, MAX_SEQ + CHUNK
    pos = image.rope_positions(rows)
    cos_d, sin_d = indexed_cos_sin_host(cfg, SP, MAX_SEQ, CHUNK, True, positions=pos)
    # undo the reorder: reorder an index column the same way
    order = block_cyclic_reorder(torch.arange(rows, dtype=torch.float64).view(1, 1, rows, 1), CHUNK // SP, SP, 2)
    order = order.flatten().long()
    nat_cos = torch.empty_like(cos_d)
    nat_sin = torch.empty_like(sin_d)
    nat_cos[..., order, :], nat_sin[..., order, :] = cos_d, sin_d
    c, s = nat_cos[0, 0, :S], nat_sin[0, 0, :S]
    assert torch.equal(c[:, 0::2], c[:, 1::2]) and torch.equal(s[:, 0::2], s[:, 1::2])
    err = max(
        float((c[:, 0::2] - prompt["rope_cos"]).abs().max()), float((s[:, 0::2] - prompt["rope_sin"]).abs().max())
    )
    assert err < 2e-5, err
    # every element is the one-axis table's value at that frequency's axis position, bit for bit
    cos1, sin1 = get_cos_sin_matrix(cfg, num_positions=rows)
    axis_pos = pos[freq_axis(64)]  # [32, rows]: per frequency, its axis's positions
    for j in range(32):
        p = axis_pos[j, :S]
        assert torch.equal(c[:, 2 * j], cos1[0, 0, p, 2 * j]) and torch.equal(s[:, 2 * j], sin1[0, 0, p, 2 * j])
    # past the prompt: one-axis angles of i + delta
    tail = torch.arange(S, S + 64)
    assert torch.equal(nat_cos[0, 0, tail], cos1[0, 0, tail + image.rope_delta])
    # in BF16 (what the device holds)
    bf = (c[:, 0::2].bfloat16() != prompt["rope_cos"].bfloat16()).sum() + (
        s[:, 0::2].bfloat16() != prompt["rope_sin"].bfloat16()
    ).sum()
    print(f"{kind}: device table vs golden angles max abs {err:.2e}, BF16 values differing {int(bf)} of {2 * S * 32}")


def test_text_only_table_unchanged():
    """A text prompt: no positions (the build's table) and one-axis positions through the gather both equal the old
    code's table bit for bit."""
    from models.demos.deepseek_v3_d_p.tt.hy4.image_input import ImagePrompt, table_positions, text_positions
    from models.demos.deepseek_v3_d_p.tt.mla.rope import indexed_cos_sin_host

    cfg = hf_config()
    old_cos, old_sin = old_indexed_table(cfg)
    cos, sin = indexed_cos_sin_host(cfg, SP, MAX_SEQ, CHUNK, True)
    assert torch.equal(cos, old_cos) and torch.equal(sin, old_sin)
    rows = MAX_SEQ + CHUNK
    cos, sin = indexed_cos_sin_host(cfg, SP, MAX_SEQ, CHUNK, True, positions=text_positions(rows))
    assert torch.equal(cos, old_cos) and torch.equal(sin, old_sin)
    # a text prompt through ImagePrompt: no image rows, positions arange, delta 0 -> the same table
    ids = torch.tensor([120000, 13251, 120001, 59785, 287, 62])
    text = ImagePrompt.from_rows(ids, [], torch.zeros(0, 6144))
    assert text.rope_delta == 0 and torch.equal(text.position_ids, text_positions(6))
    assert torch.equal(text.rope_positions(rows), table_positions(text_positions(6), 0, rows))
    cos, sin = indexed_cos_sin_host(cfg, SP, MAX_SEQ, CHUNK, True, positions=text.rope_positions(rows))
    assert torch.equal(cos, old_cos) and torch.equal(sin, old_sin)


@pytest.mark.parametrize("kind", KINDS)
def test_first_layer_input_equals_golden(kind):
    from models.demos.deepseek_v3_d_p.tt.hy4.image_input import EmbeddingRows

    if not (CKPT / "config.json").is_file():
        pytest.skip(f"no checkpoint at {CKPT}")
    image, prompt, _ = image_prompt(kind)
    embed = EmbeddingRows(CKPT)
    x0 = image.layer0_input(embed)
    assert torch.equal(x0, prompt["inputs_embeds"])
    # one 4,096-row chunk as the engine uploads it: the prompt, then zero rows
    rows = image.chunk_rows(0, image.num_tokens, embed, CHUNK)
    assert (
        rows.shape == (CHUNK, 6144) and torch.equal(rows[: image.num_tokens], x0) and not rows[image.num_tokens :].any()
    )
    # padded as the ids path pads (id 0 = prefill_bridge.PAD_ID): its embedding row
    rows = image.chunk_rows(0, image.num_tokens, embed, CHUNK, pad_id=0)
    assert torch.equal(rows[: image.num_tokens], x0)
    assert torch.equal(rows[image.num_tokens :], embed(torch.zeros(CHUNK - image.num_tokens, dtype=torch.long)).float())
    # a chunk that starts inside the image takes the right visual rows
    a = int(image.image_mask.nonzero()[3])
    part = image.chunk_rows(a, image.num_tokens, embed, 0)
    assert torch.equal(part, x0[a:])
    # text rows are the BF16 table's values, which the device embedding gathers
    text = ~image.image_mask
    assert torch.equal(x0[text].bfloat16().float(), x0[text])


def test_row_upload_layout_matches_ids():
    """embedded_rows_host puts row p where prepare_prefill_input_tensor puts id p: chunk-aligned and rotated."""
    from models.demos.deepseek_v3_d_p.tt.runners import input_prep as ip

    n = CHUNK
    for start in (0, CHUNK, 4 * CHUNK, 1000, CHUNK + 32 * 5):
        rows = torch.arange(start, start + n, dtype=torch.float32).view(n, 1).expand(n, 3)
        block = ip.embedded_rows_host(rows, SP, chunk_start=start)
        assert block.shape == (SP, 1, n // SP, 3)
        ids = torch.arange(start, start + n)
        if start % n:
            ids = ids[ip._rotation_index(start, SP, n // SP)]
        assert torch.equal(block[..., 0].flatten().long(), ids)
        assert torch.equal(block[..., 0], block[..., 2])


@pytest.mark.skipif(os.environ.get("HY4_IMAGE_VIT_TEST", "0") != "1", reason="HY4_IMAGE_VIT_TEST=1 runs the host ViT")
def test_host_vit_rows():
    """The engine's host ViT + adapter path (ImagePrompt.from_pixels) gives the golden's rows (gradient image)."""
    from models.demos.deepseek_v3_d_p.reference.hy4 import vision as V
    from models.demos.deepseek_v3_d_p.reference.hy4.checkpoint import Hy4Checkpoint
    from models.demos.deepseek_v3_d_p.tt.hy4.image_input import ImagePrompt

    prompt, vis = golden("gradient")
    w = V.vit_weights(Hy4Checkpoint(CKPT))
    image = ImagePrompt.from_pixels(prompt["input_ids"], [vis["pixel_values"]], [vis["grid_thw"].tolist()], w)
    rel = float((image.image_rows - vis["image_embeds"]).norm() / vis["image_embeds"].norm())
    assert rel < 1e-5, rel
    assert torch.equal(image.position_ids, prompt["position_ids"])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("max_seq", [MAX_SEQ, 131072])
def test_window_write_equals_whole_table(kind, max_seq):
    """The rope table written only in the prompt's windows (set_rope_positions(windows=)): each window's block, SP-
    sharded, is what the whole-table write puts at that window's local rows of every SP chip, bit for bit; every
    other row of the whole M-RoPE table differs from the one-axis table only past the prompt (the decode rule)."""
    from models.demos.deepseek_v3_d_p.tt.mla.rope import indexed_cos_sin_host, indexed_cos_sin_windows_host

    image, _, _ = image_prompt(kind)
    from models.demos.deepseek_v3_d_p.reference.hy4_config import hy4_hf_config

    cfg = hy4_hf_config(max_seq=max_seq)
    rows = max_seq + CHUNK
    pos = image.rope_positions(rows)
    windows = image.rope_windows(CHUNK)
    first = int(torch.nonzero(image.image_mask)[0])
    assert windows == list(range(first // CHUNK, -(-image.num_tokens // CHUNK))) == [0], windows
    whole = indexed_cos_sin_host(cfg, SP, max_seq, CHUNK, True, positions=pos)
    one = indexed_cos_sin_host(cfg, SP, max_seq, CHUNK, True)
    blocks = indexed_cos_sin_windows_host(cfg, max_seq, CHUNK, True, windows, positions=pos)
    local, cl = rows // SP, CHUNK // SP
    for w, block in zip(windows, blocks):
        for full, part in zip(whole, block):
            assert part.shape == (1, 1, CHUNK, 64)
            for c in range(SP):  # the SP shard of the block: chip c's rows of the window
                got = part[..., c * cl : (c + 1) * cl, :]
                want = full[..., c * local + w * cl : c * local + (w + 1) * cl, :]
                assert torch.equal(got, want), (w, c)
    # outside the windows the passes of this prompt read nothing that differs
    inside = torch.zeros(rows, dtype=torch.bool)
    for c in range(SP):
        for w in windows:
            inside[c * local + w * cl : c * local + (w + 1) * cl] = True
    for full, base in zip(whole, one):
        assert not torch.equal(full[..., ~inside, :], base[..., ~inside, :])  # (the tail past the prompt moves)
    # one-axis window blocks = the build's table there (the warm-up write and the restore)
    b0 = indexed_cos_sin_windows_host(cfg, max_seq, CHUNK, True, [0])[0]
    for base, part in zip(one, b0):
        for c in range(SP):
            assert torch.equal(part[..., c * cl : (c + 1) * cl, :], base[..., c * local : c * local + cl, :])


def test_rope_windows_rule():
    """rope_windows: from the first image row's window to the prompt's last window; none for a text prompt."""
    from models.demos.deepseek_v3_d_p.tt.hy4.image_input import IMAGE_TOKEN_ID, ImagePrompt

    def prompt(n, at, m):
        ids = torch.full((n,), 13251)
        ids[at : at + m] = IMAGE_TOKEN_ID
        return ImagePrompt(ids, ids == IMAGE_TOKEN_ID, torch.zeros(m, 8), torch.zeros(3, n, dtype=torch.int64), -1)

    assert prompt(96, 18, 54).rope_windows(4096) == [0]
    assert prompt(9000, 5000, 100).rope_windows(4096) == [1, 2]
    assert prompt(9000, 100, 100).rope_windows(4096) == [0, 1, 2]
    assert prompt(4096, 4000, 96).rope_windows(4096) == [0]
    text = ImagePrompt.from_rows(torch.tensor([120000, 13251]), [], torch.zeros(0, 6144))
    assert text.rope_windows(4096) == []


def test_window_write_puts_back_another_prompts_windows():
    """set_rope_positions(positions, windows=): windows an earlier prompt left holding its angles are put back to the
    one-axis values first (prompt A writes window 0, prompt B windows [1, 2]: B's rows in window 0 must not read A's
    angles), and a whole-table write is put back whole. The device writes are recorded, not run."""
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer

    calls = []
    rope = SimpleNamespace(
        write_rope_windows_indexed=lambda table, windows, positions, **kw: calls.append(
            ("windows", list(windows), None if positions is None else positions)
        ),
        write_rope_tensors_indexed=lambda table, positions, **kw: calls.append(("whole", None, positions)),
    )
    m = TtPrefillTransformer.__new__(TtPrefillTransformer)
    m.indexed_rope, m.rope_setup, m._indexed_rope_args = object(), rope, {}
    m.rope_positions_set, m._rope_dirty_windows = False, set()
    m.set_rope_positions("A", windows=[0])
    assert calls == [("windows", [0], "A")] and m._rope_dirty_windows == {0}
    calls.clear()
    m.set_rope_positions("B", windows=[1, 2])
    assert calls == [("windows", [0], None), ("windows", [1, 2], "B")] and m._rope_dirty_windows == {1, 2}
    calls.clear()
    m.set_rope_positions("C", windows=[2])  # a window it writes itself is not put back first
    assert calls == [("windows", [1], None), ("windows", [2], "C")] and m._rope_dirty_windows == {2}
    calls.clear()
    m.set_rope_positions(None)  # the prompt's windows back
    assert calls == [("windows", [2], None)] and m._rope_dirty_windows == set()
    calls.clear()
    m.set_rope_positions("W")  # a whole table, then windows: the whole table back first
    m.set_rope_positions("D", windows=[1])
    assert calls == [("whole", None, "W"), ("whole", None, None), ("windows", [1], "D")]
    assert not m.rope_positions_set and m._rope_dirty_windows == {1}


def test_trace_controller_regions(expect_error):
    """SubDeviceTraceController.replay picks a named region's variant by ``regions``, an unnamed one by ``variant``."""
    from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController as C

    named = {"input:ids": [], "input:rows": []}
    assert C._variant_name(named, None, {"input": "rows"}) == "input:rows"
    assert C._variant_name(named, "generate", {"input": "ids"}) == "input:ids"
    assert C._variant_name({"generate": [], "provided": []}, "provided", {"input": "rows"}) == "provided"
    with expect_error(AssertionError, "the capture recorded"):
        C._variant_name(named, None, {})
