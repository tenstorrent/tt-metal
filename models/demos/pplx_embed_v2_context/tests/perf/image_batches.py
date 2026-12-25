# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Image calls of several batch sizes: does each fit, and do its embeddings agree with those of single images?
python image_batches.py [5 8 ...]"""

import sys

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf.image_set import image_set


def main():
    ims = list(image_set("dev").values())
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        m = em.TtPplxContextualEmbedder(dev)

        def run(some):
            f = m.inputs.prepare_images(some, chunks=8, min_pixels=16384, max_pixels=1800000)
            out = m.run_features(f, "image")
            return torch.stack([torch.as_tensor(o).float().reshape(-1) for o in out]).reshape(len(some), -1)

        single = [run([im]) for im in ims]
        for b in map(int, sys.argv[1:] or ("2", "5", "8")):
            pick = [i % len(ims) for i in range(b)]
            try:
                out = [run([ims[i] for i in pick]) for _ in range(3)][-1]
                cos = torch.nn.functional.cosine_similarity(out, torch.cat([single[i] for i in pick]))
                print(f"BATCH {b}: smallest cosine to the single images {cos.min():.5f}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"BATCH {b}: {type(e).__name__} " + " | ".join(str(e).split("\n")[:6])[:700], flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
