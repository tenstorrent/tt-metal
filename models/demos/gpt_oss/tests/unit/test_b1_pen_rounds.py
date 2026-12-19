# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""B1_PEN on real batch-1 rounds of gpt-oss-20b (QuietBox 2): eager DFlash rounds, alternating the 8-row verify
and the 4-row one (DFLASH_B1_V4), on a repetitive prompt. Host reference: the verify rows' final normed hidden states
(the rescore's input) x the BF8-quantized LM head (the rescore's weights) = full BF8 logits.
1. no penalties, the merge without B1_PEN: every committed row's argmax == the host logits' argmax (near ties aside);
2. B1_PEN attached, penalty word 0: every round's result bit-identical to 1.;
3. penalties (presence, frequency, repetition): every committed row up to the first flagged one: argmax == the argmax
   of vLLM's penalties (penalty.reference) on the full host logits (near ties aside); a flagged round continues from
   the host reference token (the serve re-runs it on a lane round).
Needs the model paths (HF_MODEL, TT_CACHE_PATH, DFLASH_DRAFT_PATH); DFLASH_SAMPLE, DFLASH_SAMPLE_LEV and
DFLASH_B1_V4 stay at their defaults (on).

    pytest models/demos/gpt_oss/tests/unit/test_b1_pen_rounds.py -s
"""

import os
import struct

import pytest
import torch

import ttnn
from models.demos.gpt_oss.demo.dflash_demo import build_dflash, parametrize_dflash_mesh
from models.demos.gpt_oss.tt.dflash.penalty import LanePenalties, reference
from models.demos.gpt_oss.tt.dflash.verify import split_flag

ROUNDS = int(os.environ.get("B1PEN_ROUNDS", "40"))
CONFIGS = [(0.5, 0.5, 1.1), (0.0, 2.0, 1.0), (2.0, 0.0, 1.0), (0.0, 0.0, 2.0)]
PROMPTS = ["Write the word apple 300 times, separated by spaces.", "List every part of a refrigerator, one per line."]
SLOT = 0
TIE = 2**-7  # (relative: the device rescore rounds its dot products to BF16 keys)


def _read(t):
    v = [ttnn.to_torch(d).reshape(-1).long().tolist() for d in ttnn.get_device_tensors(t)]
    v = [[x & 0xFFFFFFFF for x in a] for a in v]
    assert all(x == v[0] for x in v[1:]), "devices disagree"
    return v[0]


def _key_val(k):
    k = k - (1 << 32) if k >= 1 << 31 else k
    b = (k ^ 0x7FFF if k < 0 else k) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", b << 16))[0]


def _rows_x(x, M, H):
    """the rescore's input (device 0: TILE layout, the row-tile layout of rows_to_rowtile) -> [M, H] float"""
    m = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float()
    m = m.reshape(32, -1)
    pages = m.shape[-1] // 32
    flat = m.reshape(2, 16, pages, 2, 16).permute(2, 0, 3, 1, 4).reshape(-1)
    n = -(-H // 32)
    return flat[: n * 2 * M * 16].reshape(n, 2, M, 16).permute(2, 0, 1, 3).reshape(M, n * 32)[:, :H]


class _Ref:
    """host BF8 LM head (the rescore's quantization: TILE blocks of the [hidden, vd] per-device slices)"""

    def __init__(self, vd, ndev):
        from models.demos.gpt_oss.tt.dflash.lm_head import _hf_lm_head

        w = _hf_lm_head().float()  # [vocab, hidden]
        parts = []
        for d in range(ndev):
            wd = torch.zeros(w.shape[1], vd)
            hi = min((d + 1) * vd, w.shape[0])
            wd[:, : hi - d * vd] = w[d * vd : hi].transpose(0, 1)
            q = ttnn.from_torch(wd, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            parts.append(ttnn.to_torch(q).float())
        self.w = torch.cat(parts, dim=1)  # [hidden, V]

    def logits(self, x):
        return x.float() @ self.w


def _ok(ref, got):
    """got == argmax(ref) or a near tie"""
    a = int(torch.argmax(ref))
    if a == got:
        return True, 0.0
    d = float(ref[a] - ref[got])
    return d <= abs(float(ref[a])) * TIE, d


@parametrize_dflash_mesh()
@pytest.mark.timeout(7200)
def test_b1_pen_rounds(mesh_device, device_params):
    assert os.environ.get("DFLASH_SAMPLE", "1") == "1" and os.environ.get("DFLASH_B1_V4", "1") == "1"
    mesh = mesh_device
    runner, tok = build_dflash(mesh, 4096)
    v, v4, draft = runner.verify, runner.verify4, runner.draft
    H = runner.model.hf_config.hidden_size
    cap = {}

    def hook(lr, M, name):
        base = type(lr)

        def call(self, lists1, x, w, lists):
            cap[name] = _rows_x(x, M, H)
            return base.__call__(self, lists1, x, w, lists)

        lr.__class__ = type("Cap" + base.__name__, (base,), {"__call__": call})

    hook(v.rescore, v.M, "v")
    hook(v4.rescore, 4, "v4")
    ref = _Ref(v.vd, mesh.get_num_devices())
    pen = LanePenalties(mesh, v.vd)
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def params(word):
        w = v.argmax_gather.param_words([(0, 0.0, 1, 1.0)])
        if v.argmax_gather.pen is not None:
            w[4] = word
        h = ttnn.from_torch(torch.tensor(w, dtype=torch.int32).reshape(1, 1, 1, 8), dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)  # fmt: skip
        for ver in (v, v4):
            ttnn.copy_host_to_device_tensor(h, ver.argmax_gather.params)

    def prompt_ids(text):
        s = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
        ids = tok.encode(s, add_special_tokens=False)
        return list(getattr(ids, "ids", ids))

    def run(prompt, prm, word, log):
        """ROUNDS eager rounds -> (per-round results, stats)"""
        first = runner.prefill(prompt)
        runner.set_draft_window(1024)
        L = len(prompt)
        ids = list(prompt) + [first]
        if prm is not None:
            pen.set_params(SLOT, *prm)
            pen.write_rows(SLOT, prompt, ids[L:], anchor=(len(ids) - 1, ids[-1]))
        params(word)
        st = dict(rounds=0, rows=0, flags=0, ties=0, max_tie=0.0, kdiff=0.0, frow=[])
        results = []
        resync = True
        for i in range(ROUNDS):
            start = len(ids) - 1
            if resync:
                draft.set_draft_inputs(ids[-1], start)
                v.set_positions(start)
                resync = False
            four = i % 2 == 1
            runner.fused.forward()
            if four:
                runner._zero_pad4()
                v4.forward()
                ver, M, x = v4, 4, None
            else:
                v.forward()
                ver, M = v, 8
            x = cap["v4" if four else "v"]
            raw = _read(ver.result)
            results.append(raw)
            res, f = split_flag(raw)
            block, best = res[:M], res[M : 2 * M]
            assert block[0] == ids[-1], (i, block[0], ids[-1])
            # the device's keys vs the host logits on the listed candidates (x extraction / quantization check)
            lists = [ttnn.to_torch(d).reshape(-1).long() for d in ttnn.get_device_tensors(ver.lists)]
            lg = ref.logits(x)
            for d, l in enumerate(lists[:1]):
                K = l.numel() // (2 * M)
                l = l.reshape(K, M, 2)
                for r in range(M):
                    c = int(l[0, r, 1]) & 0xFFFF
                    st["kdiff"] = max(
                        st["kdiff"], abs(_key_val(int(l[0, r, 0]) & 0xFFFFFFFF) - float(lg[r, d * v.vd + c]))
                    )
            k = 0
            while k + 1 < M and block[1 + k] == best[k]:
                k += 1
            last = k if f is None else f
            for r in range(last + 1):
                if f is not None and r == f:
                    break
                rr = lg[r] if prm is None else reference(lg[r], prompt, ids[L:], block[1 : r + 1], *prm)
                ok, d = _ok(rr, best[r])
                assert ok, (log, i, r, best[r], int(torch.argmax(rr)), d)
                st["rows"] += 1
                if d > 0:
                    st["ties"] += 1
                    st["max_tie"] = max(st["max_tie"], d)
            st["rounds"] += 1
            if f is None:
                ids += block[1 : k + 1] + [best[k]]
                runner.fused.context()
            else:
                assert prm is not None, (log, i, "flag without penalties")
                st["flags"] += 1
                st["frow"].append(f)
                rr = reference(lg[f], prompt, ids[L:], block[1 : f + 1], *prm)
                ids += block[1 : f + 1] + [int(torch.argmax(rr))]
                runner.fused.context()
                pen.write_rows(SLOT, prompt, ids[L:], anchor=(len(ids) - 1, ids[-1]))
                resync = True
            if set(ids[L:]) & runner.eos_ids:
                break
        st["text"] = tok.decode(ids[L:])[:160]
        print(f"{log}: {st}")
        return results, st

    P = [prompt_ids(t) for t in PROMPTS]
    # 1. the merge without B1_PEN
    base = [run(p, None, 0, f"plain p{j}")[0] for j, p in enumerate(P)]
    # 2. B1_PEN attached, word 0: bit-identical
    v.attach_pen(pen)
    v4.attach_pen(pen)
    for j, p in enumerate(P):
        got, _ = run(p, None, 0, f"word0 p{j}")
        assert got == base[j], f"prompt {j}: word 0 differs from the plain merge"
    # 3. penalties
    tot = dict(rounds=0, rows=0, flags=0)
    for prm in CONFIGS:
        for j, p in enumerate(P):
            _, st = run(p, prm, SLOT + 1, f"pen {prm} p{j}")
            for key in tot:
                tot[key] += st[key]
    print(f"penalised: {tot}, flagged rounds {tot['flags'] / max(1, tot['rounds']):.3f}")
