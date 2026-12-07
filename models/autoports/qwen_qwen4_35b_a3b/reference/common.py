"""Shared paths and runtime settings for the fp32 CPU reference (run with /home/ubuntu/bringup/ref_env/bin/python)."""

import os

# QWEN4_CKPT, else MODEL_WEIGHTS_DIR (tt-inference-server exports the downloaded snapshot), else the bring-up host's
CKPT = os.environ.get("QWEN4_CKPT") or os.environ.get("MODEL_WEIGHTS_DIR") or (
    "/home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/" "849378c8db0d4537b7c6731738147378729d8920")


def cache_root():
    """Root of the served weight caches: QWEN4_CACHE_ROOT, else TT_CACHE_PATH when QWEN4_CACHE_IN_TT_CACHE_PATH=1
    (tt-inference-server's per-model cache dir on its persistent volume), else None (the bring-up host's paths)."""
    root = os.environ.get("QWEN4_CACHE_ROOT")
    if not root and os.environ.get("QWEN4_CACHE_IN_TT_CACHE_PATH", "0") == "1":
        root = os.environ.get("TT_CACHE_PATH")
    return root or None


def cache_dir(name: str, default: str) -> str:
    root = cache_root()
    return os.path.join(root, name) if root else default
OUT = os.environ.get("QWEN4_REF_OUT", "/home/ubuntu/bringup/ref")
NUM_THREADS = int(os.environ.get("QWEN4_REF_THREADS", "12"))


def setup_torch():
    import torch

    torch.set_num_threads(NUM_THREADS)
    torch.set_grad_enabled(False)
    return torch


def assert_no_ttnn():
    import sys

    assert "ttnn" not in sys.modules, "the CPU reference must never import ttnn"
