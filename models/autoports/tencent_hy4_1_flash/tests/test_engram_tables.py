# SPDX-License-Identifier: Apache-2.0
"""Host only: packed engram tables against HF's fp8 round trip, and the C++ lookup against the fp32 reference (row ids,
row bytes, normalised vectors), pad ids at the start of a sequence and unmapped ids included.
PYTHONPATH=. nice -n 10 python -m pytest --noconftest models/autoports/tencent_hy4_1_flash/tests/test_engram_tables.py
(--noconftest: the repository conftest imports ttnn, which opens the boards; this test needs no device)"""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from safetensors import safe_open

from models.autoports.tencent_hy4_1_flash.ref import hy_ref
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E

ROOT = "/home/ttuser/bringup-hy41-opus56"
HF_SRC = f"{ROOT}/ref/transformers-pr/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py"
GOLD = f"{ROOT}/work/goldens"
TEXTS = ("agentic", "code", "reason")
torch.set_num_threads(4)


@pytest.fixture(scope="module")
def tables():
    t = E.Tables(ram=False, populate=False, keep_warm=0)
    yield t
    t.close()


@pytest.fixture(scope="module")
def ref():
    return hy_ref.load_cfg(), hy_ref.Checkpoint()


def padded(ids, pad):
    return np.concatenate([[pad, pad], np.asarray(ids, np.int32)])


def f32(bits):
    return torch.from_numpy(bits.astype(np.int32) << 16).view(torch.float32)


def test_packed_tables_equal_hf_round_trip():
    script = os.path.join(os.path.dirname(E.__file__), "check_tables.py")
    r = subprocess.run([sys.executable, script, hy_ref.SNAP, E.TABLES, HF_SRC, "20000"], capture_output=True, text=True)
    print(r.stdout, r.stderr)
    assert r.returncode == 0 and r.stdout.count("values differing 0 ") == 4


@pytest.mark.parametrize("text", TEXTS)
def test_rows(tables, ref, text):
    cfg, ck = ref
    ids = np.load(f"{GOLD}/{text}/tokens.npy").astype(np.int32)[:1000]
    ids = np.concatenate([ids, [120802, 120817, 120818, 120831, 5, 120002, 7]])  # around the end of the vocabulary map
    tok = padded(ids, tables.pad)
    got, raw, one = tables.row_ids(tok), tables.raw(tok), tables.tiles(tok, 1)
    for i, l in enumerate(tables.layers):
        p = f"model.layers.{l}.engram_layer."
        want = hy_ref.engram_rows(cfg, torch.from_numpy(ids).long(), l, ck.raw(p + "lookup_table"))
        assert (torch.from_numpy(got[:, i]) == want).all()
        e = hy_ref.fp8_round_trip(ck.rows(p + "multi_head_embedding.embedding.weight", want.flatten()).float())
        b = raw[i].reshape(-1, 98)
        scale = f32(b[:, 96:].copy().view(np.uint16)).clamp(min=1e-12) / 448
        dec = torch.from_numpy(b[:, :96].copy()).view(torch.float8_e4m3fn).float() * scale
        assert (dec == e).all()
        w = torch.stack([ck.raw(p + f"lookup_per_head_norms.{h}.weight").float() for h in range(16)])
        v = hy_ref.rms(e.view(-1, 16, 96), w, torch.finfo(torch.float32).eps).flatten(1).to(torch.bfloat16).float()
        g = f32(one[i].reshape(len(ids), 1536))
        # bf16 of values that differ in the last fp32 bits: equal, but for a rare rounding tie
        assert ((g - v).abs() <= v.abs() * 2**-7).all() and (g != v).float().mean() < 1e-3
        for h in (16, 32):
            t = f32(tables.tiles(tok, h)[i]).view(-1, 48, h // 16, 2, 16, 16).permute(0, 2, 4, 1, 3, 5).reshape(-1, 1536)
            assert (t[: len(ids)] == g).all() and (t[len(ids) :] == 0).all()


@pytest.mark.parametrize("text,layer", [(t, l) for t in TEXTS for l in (1, 11)])
def test_golden_vectors(tables, text, layer):
    ids = np.load(f"{GOLD}/{text}/tokens.npy")
    with safe_open(f"{GOLD}/{text}/stage_{layer:02d}.safetensors", "pt") as f:
        v, r = f.get_tensor("engram_vec").float(), f.get_tensor("engram_row_ids")
    i = tables.layers.index(layer)
    tok = padded(ids, tables.pad)
    assert (torch.from_numpy(tables.row_ids(tok)[:, i]) == r).all()
    g = f32(tables.tiles(tok, 1)[i].reshape(len(ids), 1536))
    err = float((g - v).norm() / v.norm())
    print(text, layer, "relative error of the bf16 vectors", err)
    assert err < 2.5e-3  # bf16 rounding: 2^-9 / sqrt(3) ... 2^-9
