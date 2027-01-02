# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""A prompt with images through the serving entry (runtime.prefill_chunk with media_refs), layers 0-2 of the scaled model,
against the CPU reference with DeepSeek's rules for image tokens. Two chunks; one image crosses the boundary.
Each layer's output error must stay near the error of the same prompt without images, and dropping the router's image
bias must be visible (the control).

IMAGE_VALUES: stored values (files, comma-separated) to use for the images instead of random rows."""

import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.common.prefill.prefill_chunk import MediaRef
from models.demos.deepseek_v41_flash.multimodal import format as image_format
from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import DS41Reference
from models.demos.deepseek_v41_flash_d_p.reference.ngram import IMAGE_TOKEN_ID

S = spec()
pytestmark = device_timeout(S)
LAYERS = [0, 1, 2]
COMPARED = [0, 1]  # (the last served layer computes its KV only)


class Reader:
    def __init__(self, values):
        self.values = values

    def fetch_batch(self, requests):
        return [memoryview(self.values[r[0]]) for r in requests]

    def close(self):
        pass


class ImageReference(DS41Reference):
    """The CPU reference with the images' rows as embeddings and gate.bias_vl at their positions."""

    rows = None  # [S, H] of the whole prompt, used where the id is the image token
    at = 0

    def embed(self, tokens):
        e = super().embed(tokens)
        self.image = tokens == IMAGE_TOKEN_ID
        if self.rows is not None:
            e[self.image] = self.rows[self.at : self.at + len(tokens)][self.image].float()
        return e

    def _route(self, layer, x):
        w = self.w[layer]
        scores = F.softplus(x.float() @ w["ffn.gate.weight"].T).sqrt()
        vl = self.ck.weight(f"layers.{layer}.ffn.gate.bias_vl", torch.float32)
        bias = torch.where(self.image[:, None], vl, w["ffn.gate.bias"].float())
        idx = (scores + bias).topk(self.cfg.topk_experts, dim=-1)[1]
        wts = scores.gather(1, idx)
        wts = wts / (wts.sum(dim=-1, keepdim=True) + 1e-20) * self.cfg.route_scale
        return torch.zeros_like(scores).scatter_(1, idx, wts)


def _values(ref, g):
    files = [p for p in os.environ.get("IMAGE_VALUES", "").split(",") if p]
    if files:
        return [bytearray(open(p, "rb").read()) for p in files]
    out = []
    for h, w in ((10, 15), (17, 25)):
        n = h * (w + 1) + 2
        buf = bytearray(image_format.stored_nbytes(n))
        image_format.Header("image", (h, w)).write(memoryview(buf))
        rows = ref.embed_w[torch.randint(1000, 100000, (n,), generator=g)].to(torch.bfloat16)
        buf[image_format.HEADER_NBYTES :] = rows.view(torch.int16).numpy().tobytes()
        out.append(buf)
    return out


def _rel(got, want):
    return ((got - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-6)).mean().item()


@pytest.mark.parametrize("block", [64, 2])
@mesh_parametrize(timeout_s=3600)
def test_image_prompt_matches_the_reference(mesh_device, monkeypatch, block):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests.packed.isolation_common import Bench
    from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import DS41PrefillAdapter as Adapter

    chunk = int(S.data["target"]["chunk"])
    g = torch.Generator().manual_seed(0)
    ref = ImageReference(str(S.hf_dir), layers=LAYERS, lm_head=False)
    values = _values(ref, g)
    keys = [bytes([i + 1]) * 32 for i in range(len(values))]
    counts = [(len(v) - image_format.HEADER_NBYTES) // (2 * ref.cfg.dim) for v in values]
    starts = [37, chunk - counts[1] // 3]
    refs = [MediaRef(0, a, a + n, k) for a, n, k in zip(starts, counts, keys)]
    end = chunk + chunk // 2 + 17
    text = torch.randint(1000, 100000, (end,), generator=g)
    ids, rows = text.clone(), torch.zeros(end, ref.cfg.dim, dtype=torch.bfloat16)
    for r, v in zip(refs, values):
        ids[r.start_pos : r.end_pos] = IMAGE_TOKEN_ID
        raw = np.frombuffer(v, dtype=np.int16, offset=image_format.HEADER_NBYTES).copy()
        rows[r.start_pos : r.end_pos] = torch.from_numpy(raw).view(torch.bfloat16).view(-1, ref.cfg.dim)

    monkeypatch.setattr(Adapter, "_open_media_reader", staticmethod(lambda *_: Reader(dict(zip(keys, values)))))
    # (Bench serves DECODER_SKIP=decode; a prefill that fills decode's window keeps the loaded fill)
    monkeypatch.setenv("DS41_DECODER_SKIP", "fill")
    monkeypatch.setenv("DS41_KV_BLOCK_SIZE", str(block))
    monkeypatch.setattr(TtDS41Model, "use_decoder_skip", lambda *_: None)
    bench = Bench(mesh_device, S, 4 * chunk, 8, layers=LAYERS)
    runtime, model = bench.runtime, bench.model
    bounds = [(0, chunk), (chunk, end)]

    def reference(ids, rows):
        ref.rows, out, state = rows, {}, ref.new_state(4 * chunk)
        for a, b in bounds:
            ref.at = a
            ref.forward_chunk(ids[a:b], a, state, rec=lambda n, t: out.setdefault(n, []).append(t.float().clone()))
        return {i: torch.cat(out[f"L{i}.out"]) for i in COMPARED}

    def device(ids, refs, slot, bounds=bounds, write_start=None):
        out, layer = {i: [] for i in COMPARED}, model.layer

        def wrapped(i, h, *a, **k):
            y = layer(i, h, *a, **k)
            if int(i) in out:
                out[int(i)].append(model.to_host(y)[: b - s])
            return y

        monkeypatch.setattr(model, "layer", wrapped, raising=False)
        for s, b in bounds:
            inp = runtime.make_chunk_input(ids[s:b].tolist(), s)
            tail = [int(x) for x in ids[max(0, s - 3) : s]]
            here = [r for r in refs if r.start_pos < b and r.end_pos > s]
            runtime.prefill_chunk(
                inp,
                bench.kv,
                slot_id=slot,
                actual_start=s,
                actual_end=b,
                prev_token_ids=[0xFFFFFFFF] * (3 - len(tail)) + tail,
                media_refs=here,
                global_write_start=write_start,
            )
            model.sync()
        monkeypatch.setattr(model, "layer", layer, raising=False)
        return {i: torch.cat(v) for i, v in out.items()}

    image = ids == IMAGE_TOKEN_ID
    want_text, got_text = reference(text, None), device(text, [], 6)
    want, got = reference(ids, rows), device(ids, refs, 7)
    with monkeypatch.context() as m:
        mask = model.mask_images
        m.setattr(model, "mask_images", lambda spans, start: mask([], start))
        unmasked = device(ids, refs, 6)
    again = device(text, [], 7)
    w = ref.cfg.hc * ref.cfg.dim
    bad = []
    # the served window of a stop inside a 32-row record equals those of the stops around it where they overlap
    if block < 32:
        snaps, stops = {}, [chunk + k for k in (1024, 1042, 1088)]
        below, stop, above = stops
        for e in stops:
            device(ids[:e], [r for r in refs if r.start_pos < e], 7, [(0, chunk), (chunk, e)])
            window = runtime.state(bench.kv, 7).window
            snaps[e] = {i: torch.stack(list(window[i].snapshot_host())) for i in LAYERS}
        for i in LAYERS:
            for other, lo, hi in ((below, stop - 128, below), (above, above - 128, stop)):
                rows_ = [p % 128 for p in range(lo, hi)]
                if not torch.equal(snaps[stop][i][:, rows_], snaps[other][i][:, rows_]):
                    bad.append(f"L{i}: the window at {stop} differs from the one at {other}")
    # the second chunk again as a request resumed at its start: the 128 rows before it, part of an image, replayed
    resumed = device(ids, refs, 7, [(chunk - 128, end)], chunk)
    base = _rel(got_text[0][:, :w], want_text[0][:, :w])
    for i in COMPARED:
        print(f"[images] L{i}: resumed at {chunk}: {_rel(resumed[i][128:, :w], want[i][chunk:, :w]):.4f}")
        assert torch.isfinite(resumed[i]).all()
    if _rel(resumed[0][128:, :w], want[0][chunk:, :w]) > 2 * base:  # (layer 0's rows are exact after 128 replayed rows)
        bad.append("resumed")
    for i in COMPARED:
        base = _rel(got_text[i][:, :w], want_text[i][:, :w])
        e_img = _rel(got[i][image, :w], want[i][image, :w])
        e_txt = _rel(got[i][~image, :w], want[i][~image, :w])
        control = _rel(unmasked[i][image, :w], want[i][image, :w])
        print(f"[images] L{i}: text prompt {base:.4f}; image prompt: text {e_txt:.4f} image {e_img:.4f}; no mask {control:.4f}")
        assert torch.isfinite(got[i]).all()
        assert torch.equal(again[i], got_text[i]), "a text prompt after an image one differs"
        if max(e_img, e_txt) > 2 * base or control < 2 * e_img:
            bad.append(i)
    assert not bad, bad
