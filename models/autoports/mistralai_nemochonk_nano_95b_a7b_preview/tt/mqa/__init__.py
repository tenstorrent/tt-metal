"""Sparse MQA (DSA) mixer stage: paged caches, prefill (ttnn ops), fused decode stage. See README.md."""
from .cache import MQACache, allocate_mqa_caches, num_blocks_for  # noqa: F401
from .prefill import mqa_prefill, prepare_mqa_weights  # noqa: F401
