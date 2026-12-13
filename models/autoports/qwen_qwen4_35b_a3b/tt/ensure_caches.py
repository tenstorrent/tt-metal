# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Builds any missing served weight cache from the checkpoint at server start (QWEN4_BUILD_CACHES=1).

The served model reads four caches (reference/common.py cache_dir, under QWEN4_CACHE_ROOT or tt-inference-server's
TT_CACHE_PATH): the decode weight cache (tt/weight_cache.py, built on the open mesh), the prefill v0 cache
(tt/prefill_weights.py, host conversion), the PLE n-gram table shards (tools/ple_table_convert.py, numpy) and the
QSA prefill host weights (tt/qsa_prefill_weights.py, built lazily on first use). Each builder is the bring-up's own,
so the bytes are the ones the bring-up served. A cache that is present and fresh is left as it is.

While building, a heartbeat file in the cache root grows every 30 s, so a cache-growth watchdog (tt-inference-server
stops waiting after 15 min without growth) sees progress during steps that write one large file at a time.
"""

from __future__ import annotations

import os
import threading
import time

from loguru import logger


def _heartbeat(root: str, stop: threading.Event):
    path = os.path.join(root, ".qwen4_cache_build_heartbeat")
    while not stop.wait(30):
        with open(path, "a") as f:
            f.write(f"{time.time():.0f}\n")


def ensure_caches(mesh):
    from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT, cache_root
    from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_weights as PW
    from models.autoports.qwen_qwen4_35b_a3b.tt import weight_cache as WC
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ple_stage as PS

    root = cache_root()
    if root is None:
        raise RuntimeError(
            "QWEN4_BUILD_CACHES=1 needs QWEN4_CACHE_ROOT (or QWEN4_CACHE_IN_TT_CACHE_PATH=1 + TT_CACHE_PATH)"
        )
    os.makedirs(root, exist_ok=True)
    logger.info(f"Qwen4 caches: root {root}, checkpoint {CKPT}")
    stop = threading.Event()
    hb = threading.Thread(target=_heartbeat, args=(root, stop), daemon=True)
    hb.start()
    t_all = time.time()
    try:
        # 1. PLE n-gram table shards (~39 GB; numpy copy of the checkpoint's table), unless QWEN4_PLE_SOURCE=ckpt
        # (QWEN4_PLE_SOURCE=ckpt: the decode stage reads the checkpoint's table at load; no copy on disk) or
        # QWEN4_PLE_FMT=bfp8 (encoded from the checkpoint at load unless its own optional cache exists)
        if PS.FMT == "bf16" and PS.ple_source() == "cache" and not os.path.exists(os.path.join(PS.CACHE, "meta.json")):
            from models.autoports.qwen_qwen4_35b_a3b.tools import ple_table_convert

            t0 = time.time()
            logger.info(f"Qwen4 caches: building the PLE table in {PS.CACHE}")
            ple_table_convert.convert(PS.CACHE)
            logger.info(f"Qwen4 caches: PLE table built in {time.time() - t0:.0f}s")
        # 2. prefill v0 weights (~36 GB; host-side ttnn tensors; per layer, resumable)
        need = [L for L in range(40) if not os.path.exists(os.path.join(PW.ROOT, f"layer_{L:02d}", "manifest.json"))]
        need_head = not os.path.exists(os.path.join(PW.ROOT, "head", "manifest.json")) or not os.path.exists(
            os.path.join(PW.ROOT, "head", "embed.pt")
        )
        if need or need_head:
            t0 = time.time()
            logger.info(f"Qwen4 caches: building prefill weights in {PW.ROOT} (layers {need}, head {need_head})")
            PW.build(need, head=need_head, root=PW.ROOT)
            logger.info(f"Qwen4 caches: prefill weights built in {time.time() - t0:.0f}s")
        # 3. decode weight cache (~40 GB; captured on the open mesh; resumable, fresh layers skipped)
        out = WC.default_dir("v1")
        try:
            WC.check_fresh(out, mesh)
            fresh = True
        except WC.StaleCache as e:
            logger.info(f"Qwen4 caches: decode weight cache not usable ({e}): building in {out}")
            fresh = False
        if not fresh and os.environ.get("QWEN4_CACHE_NO_BUILD", "0") == "1":
            # a shared host's cache that another tree built: fail instead of rebuilding it in place
            raise RuntimeError(f"Qwen4 caches: decode weight cache {out} not usable and QWEN4_CACHE_NO_BUILD=1")
        if not fresh:
            t0 = time.time()
            WC.build_cache(out, mesh=mesh, log=logger.info)
            WC._FRESH.clear()
            logger.info(f"Qwen4 caches: decode weight cache built in {time.time() - t0:.0f}s")
        # 3b. QWEN4_SPEC=mtp: the MTP drafter's caches (decode layer_40, MTP head, prefill v0 layer_40; ~2.5 GB, seconds)
        from models.autoports.qwen_qwen4_35b_a3b.tt import spec_mtp as SM

        if SM.spec_mode() == "mtp":
            built = SM.ensure_caches(mesh, out, log=logger.info)
            logger.info(f"Qwen4 caches: MTP caches {'built: ' + ', '.join(built) if built else 'present'}")
        # 4. QSA prefill host weights: tt/qsa_prefill_weights.host_weights builds each layer's file on first use
    finally:
        stop.set()
    logger.info(f"Qwen4 caches ready in {time.time() - t_all:.0f}s")
