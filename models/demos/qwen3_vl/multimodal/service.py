# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Qwen3-VL media service: the image half of the disaggregated stack, behind tt-d-gen's encoder endpoint.

tt-d-gen's encoder (``multimodal/tt_encoder``, ``--pup-front ADDRESS``) runs in the Dynamo environment, which has no
ttnn; it forwards each request's images to this process over ``multiprocessing.connection`` and returns the items it
gets back. Per image this process:

  1. decodes it (PIL, RGB) and runs the checkpoint's HF image processor, as ``AutoProcessor.apply_chat_template``
     does for each image of a prompt: ``pixel_values`` and the ``(t, h, w)`` patch grid;
  2. names it: ``media_key = sha256(sha256(image bytes) + salt)``, the salt being the checkpoint, the processor
     settings, the vision precision and the request's nonce;
  3. when the caller prefills (``segment`` set): runs the vision tower on this process's chips, unless the store
     already holds the key, and puts the value (:mod:`.format`: grid, embeddings, deepstack features) into the
     Mooncake store with the prefill's segment as the preferred one; it replies only once the value is stored;
  4. replies with the item: ``placeholder`` (``<|image_pad|>``), ``runs`` ``[(<|image_pad|>, n_tokens)]``, the media
     key (hex) and the grid.

Protocol (``tt_encoder.pup_front``): the client sends ``("encode", images: list[bytes], segment: str, nonce: bytes)``
and receives ``{"items": [...], "timing": {...}}`` or ``{"error": str}``.

Launch on one free (1, 4) column of the galaxy under tt-run (one rank, ``TT_VISIBLE_DEVICES`` of the column)::

    python -m models.demos.qwen3_vl.multimodal.service --address /path/media.sock \\
        --store-master 127.0.0.1:50151 --store-metadata http://127.0.0.1:18151/metadata

Environment: ``HF_MODEL`` (the checkpoint), ``TT_CACHE_PATH`` (weight cache), ``MEDIA_STORE_KEY_TRANSFORM`` (as the
prefill runner's reader: ``hex``, the default, or ``none``).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import signal
import time
from multiprocessing.connection import Listener

import numpy as np
import torch
from loguru import logger

from models.demos.qwen3_vl.multimodal import format as media_format

AUTHKEY = b"qwen35-media-svc"  # tt_encoder.pup_front's handshake key
VISION_MAX_SEQ_LEN = 4096


def bf16_bits(t: torch.Tensor) -> np.ndarray:
    """A float tensor as bf16 bit patterns (uint16), the stored rows."""
    return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


class MediaStoreWriter:
    """A Mooncake client that only writes: no segment of its own, a local buffer for one value at a time."""

    def __init__(self, master: str, metadata: str, hostname: str, buffer_bytes: int, protocol: str = "tcp"):
        from mooncake.store import MooncakeDistributedStore, ReplicateConfig

        from models.common.multimedia_store.config import key_transform_from_env

        self._client = MooncakeDistributedStore()
        rc = self._client.setup(hostname, metadata, 0, buffer_bytes, protocol, "", master)
        if rc != 0:
            raise RuntimeError(f"Mooncake setup failed ({rc}): master {master}, metadata {metadata}")
        self._replicate = ReplicateConfig
        self._transform = key_transform_from_env()

    def _key(self, media_key: bytes):
        return media_key.hex() if self._transform == "hex" else media_key

    def exists(self, media_key: bytes) -> bool:
        return self._client.is_exist(self._key(media_key)) == 1

    def put(self, media_key: bytes, value: bytes, segment: str) -> None:
        cfg = self._replicate()
        cfg.preferred_segments = [segment]
        rc = self._client.put(self._key(media_key), value, cfg)
        if rc != 0:
            raise RuntimeError(f"Mooncake put of media {media_key.hex()[:16]} into {segment} failed ({rc})")

    def close(self) -> None:
        self._client.close()


class Qwen3VLMedia:
    """The model's half: processor, vision tower and the value of one image."""

    def __init__(self, mesh, hf_model_dir: str, vision_precision: str = "full", max_seq_len: int = VISION_MAX_SEQ_LEN):
        from transformers import AutoConfig, AutoProcessor

        from models.demos.qwen3_vl.tt.prefill import build_vision

        self.hf_config = AutoConfig.from_pretrained(hf_model_dir)
        self.processor = AutoProcessor.from_pretrained(hf_model_dir).image_processor
        self.placeholder = int(self.hf_config.image_token_id)
        self.merge = int(self.hf_config.vision_config.spatial_merge_size)
        self.vision = build_vision(mesh, hf_model_dir, self.hf_config, max_seq_len, vision_precision, logger.info)
        settings = {
            k: getattr(self.processor, k, None) for k in ("size", "patch_size", "temporal_patch_size", "merge_size")
        }
        settings.update(
            model=os.path.realpath(hf_model_dir), vision_precision=vision_precision, format=media_format.VERSION
        )
        self.salt = json.dumps(settings, sort_keys=True, default=str).encode()

    def prepare(self, data: bytes):
        from PIL import Image

        try:
            image = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"not a decodable image: {e}") from None
        out = self.processor(images=[image], return_tensors="pt")
        grid = tuple(int(v) for v in out["image_grid_thw"].reshape(-1, 3)[0])
        return out["pixel_values"], grid

    def media_key(self, data: bytes, nonce: bytes) -> bytes:
        return hashlib.sha256(hashlib.sha256(data).digest() + self.salt + nonce).digest()

    def n_tokens(self, grid) -> int:
        t, h, w = grid
        return t * h * w // (self.merge * self.merge)

    def encode(self, pixel_values, grid) -> bytes:
        from models.demos.qwen3_vl.tt.prefill import encode_images

        embeds, deepstack = encode_images(self.vision, pixel_values, torch.tensor([grid], dtype=torch.long))
        header = media_format.Header(
            n_tokens=embeds.shape[0],
            hidden=embeds.shape[1],
            grid_thw=grid,
            n_deepstack=len(deepstack),
            merge=self.merge,
        )
        return media_format.pack(header, [bf16_bits(embeds)] + [bf16_bits(d) for d in deepstack])


class MediaService:
    def __init__(self, media: Qwen3VLMedia, store: MediaStoreWriter | None, default_segment: str = ""):
        self.media, self.store, self.default_segment = media, store, default_segment

    def encode(self, images, segment: str, nonce: bytes) -> dict:
        segment = segment or self.default_segment
        timing = {"prepare_ms": 0.0, "vision_ms": 0.0, "put_ms": 0.0, "hits": 0, "encoded": 0}
        items = []
        for data in images:
            t0 = time.perf_counter()
            pixel_values, grid = self.media.prepare(bytes(data))
            key = self.media.media_key(bytes(data), nonce)
            timing["prepare_ms"] += (time.perf_counter() - t0) * 1e3
            if segment:
                if self.store is None:
                    raise ValueError("this media service has no store: start it with --store-master")
                if self.store.exists(key):
                    timing["hits"] += 1
                else:
                    t0 = time.perf_counter()
                    value = self.media.encode(pixel_values, grid)
                    timing["vision_ms"] += (time.perf_counter() - t0) * 1e3
                    t0 = time.perf_counter()
                    self.store.put(key, value, segment)
                    timing["put_ms"] += (time.perf_counter() - t0) * 1e3
                    timing["encoded"] += 1
            items.append(
                {
                    "placeholder": self.media.placeholder,
                    "runs": [(self.media.placeholder, self.media.n_tokens(grid))],
                    "media_key": key.hex(),
                    "grid": list(grid),
                }
            )
        return {"items": items, "timing": timing}

    def handle(self, msg) -> dict:
        try:
            op, images, segment, nonce = msg
            if op != "encode":
                return {"error": f"unknown operation {op!r}"}
            return self.encode(images, segment, nonce or b"")
        except ValueError as e:
            return {"error": str(e)}
        except Exception as e:  # noqa: BLE001 -- a failed request must not take the service down
            logger.exception("media service: request failed")
            return {"error": f"media service failed: {e!r}"}

    def serve(self, address: str) -> None:
        if os.path.exists(address):
            os.unlink(address)
        stop = {"now": False}

        def on_signal(signum, frame):
            stop["now"] = True
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, on_signal)
        with Listener(address, authkey=AUTHKEY) as listener:
            os.chmod(address, 0o600)
            logger.info(f"media service ready on {address}")
            try:
                while not stop["now"]:
                    with listener.accept() as conn:
                        logger.info("media service: encoder connected")
                        while True:
                            try:
                                msg = conn.recv()
                            except EOFError:
                                logger.info("media service: encoder disconnected")
                                break
                            t0 = time.perf_counter()
                            reply = self.handle(msg)
                            reply.setdefault("timing", {})["total_ms"] = (time.perf_counter() - t0) * 1e3
                            logger.info(
                                f"MEDIA {json.dumps({'n': len(msg[1]) if len(msg) > 1 else 0, **reply['timing'], 'error': reply.get('error')})}"
                            )
                            conn.send(reply)
            except KeyboardInterrupt:
                logger.info("media service: stopping")


def _warm(media: Qwen3VLMedia, sizes: str) -> None:
    """Compile the vision tower for these image sizes (``WxH,...``) before serving."""
    from PIL import Image

    for wh in filter(None, sizes.split(",")):
        w, h = (int(v) for v in wh.lower().split("x"))
        buf = io.BytesIO()
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, "PNG")
        pixel_values, grid = media.prepare(buf.getvalue())
        t0 = time.perf_counter()
        media.encode(pixel_values, grid)
        logger.info(f"media service: warmed {w}x{h} (grid {grid}) in {time.perf_counter() - t0:.1f} s")


def main(argv=None) -> None:
    import ttnn

    from models.common.multimedia_store.config import parse_bytes

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--address", required=True, help="unix socket path the encoder's --pup-front connects to")
    p.add_argument("--hf-model", default=os.environ.get("HF_MODEL"), help="checkpoint (default $HF_MODEL)")
    p.add_argument("--vision-precision", default="full", choices=["full", "demo"])
    p.add_argument("--store-master", default="", help="Mooncake master host:port (without it: expansion only)")
    p.add_argument("--store-metadata", default="", help="Mooncake metadata server URL")
    p.add_argument("--store-hostname", default="127.0.0.1:17161", help="this writer's Mooncake address")
    p.add_argument("--store-buffer", default="256M", help="the writer's local buffer (holds one value)")
    p.add_argument("--store-protocol", default="tcp")
    p.add_argument("--default-segment", default="", help="segment for an encode request that names none")
    p.add_argument("--warm", default="", help="image sizes WxH,... to compile before serving")
    a = p.parse_args(argv)
    assert a.hf_model, "--hf-model or $HF_MODEL"

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4))
    store = None
    try:
        media = Qwen3VLMedia(mesh, a.hf_model, a.vision_precision)
        _warm(media, a.warm)
        if a.store_master:
            store = MediaStoreWriter(
                a.store_master, a.store_metadata, a.store_hostname, parse_bytes(a.store_buffer), a.store_protocol
            )
        MediaService(media, store, a.default_segment).serve(a.address)
    finally:
        if store is not None:
            store.close()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
