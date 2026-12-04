"""Shared paths and runtime settings for the fp32 CPU reference (run with /home/ubuntu/bringup/ref_env/bin/python)."""

import os

CKPT = "/home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/" "849378c8db0d4537b7c6731738147378729d8920"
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
