# SPDX-License-Identifier: Apache-2.0
"""CPU check of the adapter's image plumbing (QWEN4_VISION): Qwen4TTForCausalLM._mm_rows over chunked prefills.

A prompt with two images is cut into chunks whose boundaries fall inside images; per chunk the adapter receives the
plugin's multimodal kwargs (pixel_values None for items wholly before the chunk = cached prefix). Checks, per chunk:
  * P3 == the full-prompt 3D positions restricted to [0, end), delta == the full-prompt delta
  * the image rows handed to Prefill.run for positions inside the chunk == the full encoder output at those positions
  * the encoder runs once per item (identifier cache), and the cache is empty at the end
Needs only torch + the checkpoint (vision weights); no device, no vLLM, no transformers.
Run: QWEN4_VISION=1 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_vision_mm_rows
"""

import os
import sys

import torch

os.environ.setdefault("QWEN4_VISION", "1")

from models.autoports.qwen_qwen4_35b_a3b.tt import generator_vllm as G  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.vision_host import IMAGE_TOKEN, mrope_delta, rope_index  # noqa: E402

VS, VE = 248053, 248054  # <|vision_start|>, <|vision_end|>


class _Enc:
    """deterministic stand-in encoder (rows depend on the pixels) that counts calls"""

    calls = 0

    def __call__(self, pv, grid):
        _Enc.calls += 1
        t, h, w = (int(v) for v in grid[0])
        n = t * (h // 2) * (w // 2)
        g = torch.Generator().manual_seed(int(pv.reshape(-1)[0].item() * 1e6) & 0xFFFF)
        return torch.randn(n, 2048, generator=g)


def main():
    rc = 0
    for dev in (False, True):
        print(f"--- {'device (lazy Pending / LazyRows)' if dev else 'host'} encoder path")
        rc |= run(dev)
    return rc


def run(device):
    grids = [(1, 16, 20), (1, 14, 14)]  # 80 and 49 image tokens
    n_img = [t * (h // 2) * (w // 2) for t, h, w in grids]
    ids = [1, 2, 3, VS] + [IMAGE_TOKEN] * n_img[0] + [VE] + list(range(10, 40)) + [VS] + [IMAGE_TOKEN] * n_img[1]
    ids += [VE] + list(range(50, 70))
    ids = torch.tensor(ids)
    L = ids.numel()
    offs = [4, 4 + n_img[0] + 1 + 30 + 1]
    pvs = [torch.full((n_img[0] * 4, 1536), 0.25), torch.full((n_img[1] * 4, 1536), 0.5)]
    P3_full, delta_full = rope_index(ids, grids)
    assert delta_full == mrope_delta(grids), (delta_full, mrope_delta(grids))
    enc = _Enc()
    full_emb = [enc(pvs[k], torch.tensor([grids[k]])) for k in range(2)]
    _Enc.calls = 0

    a = object.__new__(G.Qwen4TTForCausalLM)
    a.real = False
    a._log_step = lambda **kw: None
    a._venc, a._venc_cache = enc, {}
    a._venc_device = device
    cuts = [0, 40, 100, 130, L]  # 40: inside image 0; 100: text; 130: inside image 1
    fails = []
    for s, e in zip(cuts[:-1], cuts[1:]):
        before = [offs[k] + n_img[k] <= s for k in range(2)]
        kw = dict(
            image_grid_thw=[[torch.tensor(g) for g in grids]],
            pixel_values=[[None if before[k] else pvs[k] for k in range(2)]],
            mm_placeholder_offsets=[offs],
            mm_identifiers=[["imgA", "imgB"]],
        )
        rows, deltas = a._mm_rows(ids.reshape(1, -1), [s], [e], kw)
        r = rows[0]
        if callable(r["img_emb"]):  # what Qwen4Generator.prefill does after parking
            r["img_emb"] = r["img_emb"]()
        ok_p = torch.equal(r["P3"], P3_full[:, :e])
        ok_d = deltas[0] == delta_full == r["delta"]
        sel = (r["img_pos"] >= s) & (r["img_pos"] < e)
        want = []
        for p in r["img_pos"][sel].tolist():
            k = 0 if p < offs[1] else 1
            want.append(full_emb[k][p - offs[k]])
        got = r["img_emb"][sel]
        ok_e = (len(want) == 0 and got.numel() == 0) or torch.equal(got, torch.stack(want))
        n_in = int(((ids[s:e]) == IMAGE_TOKEN).sum())
        ok_n = int(sel.sum()) == n_in
        print(f"chunk [{s},{e}): P3 {ok_p} delta {ok_d} rows {ok_e} count {int(sel.sum())}/{n_in}")
        if not (ok_p and ok_d and ok_e and ok_n):
            fails.append((s, e))
    print(f"encoder calls {_Enc.calls} (want 2), cache left {list(a._venc_cache)}")
    if _Enc.calls != 2 or a._venc_cache:
        fails.append("cache")
    print("PASS" if not fails else f"FAIL {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
