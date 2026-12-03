# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# isort: skip_file  (dnij_t0_common installs the CPU stub before the code under test is imported)
"""dnij port (DS41F-0183): the runner <-> OUR deployed tt-d-gen contract points that can be checked on a CPU, from source.

  * the prefill H2D stream service: tt-d-gen e3364b9df links tt-metal-v41-main (DNIJ_OUR_METAL_SRC), whose
    H2DStreamServiceDescriptor::deserialize TT_FATALs on any version but its own (h2d_stream_service_descriptor.cpp:202-207);
    everything else the connector reads must be byte-identical
  * the 12-byte chunk header (tt-d-gen PrefillMetadata, pipeline_types.hpp:52-58) == their runner's H2D metadata size
  * max_seq at chunk 5,120: every divisibility rule of their model + the ring's CP2 positions

Run:
    cd models/demos/deepseek_v3_d_p/tests/v41_dnij
    python -m pytest -p no:cacheprovider -p no:benchmark --noconftest -c /dev/null --rootdir . test_dnij_serving_interface.py -q
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dnij_t0_common import stub  # noqa: E402  (installs the stub first)

import pytest  # noqa: E402

from models.demos.common.prefill import prefill_chunk  # noqa: E402

ROOT = stub.ROOT
OURS = Path(os.environ.get("DNIJ_OUR_METAL_SRC", "/home/ttuser/sdawle/tt-metal-v41-main"))
TTDGEN = Path(os.environ.get("DNIJ_TTDGEN_SRC", "/home/ttuser/sdawle/tt-d-gen/tt-d-gen-hostids"))
SOCK = "tt_metal/api/tt-metalium/experimental/sockets"


def _need(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"needs {missing}")


def _version(path: Path) -> int:
    return int(re.search(r"static constexpr uint32_t kVersion = (\d+);", path.read_text()).group(1))


def _datatype(path: Path) -> dict:
    body = re.search(r"enum class DataType \{(.*?)\};", path.read_text(), re.S).group(1)
    return {k: int(v) for k, v in re.findall(r"(\w+) = (\d+)", body)}


def test_h2d_descriptor_attaches_to_our_tt_d_gen():
    _need(OURS / SOCK)
    assert _version(ROOT / SOCK / "h2d_stream_service_descriptor.hpp") == _version(
        OURS / SOCK / "h2d_stream_service_descriptor.hpp"
    ), "tt-d-gen's H2DStreamService::connect would TT_FATAL on the descriptor version"
    for f in (
        "tt_metal/distributed/flatbuffer/h2d_stream_service_descriptor.fbs",
        "tt_metal/distributed/flatbuffer/hd_socket_descriptor.fbs",
        "tt_metal/distributed/hd_socket_connector_state.hpp",
        "tt_metal/hw/inc/hostdev/socket.h",
        "tt_metal/distributed/h2d_stream_service_descriptor.cpp",
    ):
        assert (ROOT / f).read_bytes() == (OURS / f).read_bytes(), f
    theirs = _datatype(ROOT / "tt_metal/api/tt-metalium/memory/tensor/tensor_types.hpp")
    ours = _datatype(OURS / "tt_metal/api/tt-metalium/tensor/tensor_types.hpp")
    assert theirs["UINT32"] == ours["UINT32"] == 2  # global_dtype is serialized as this ordinal
    utils = (ROOT / "models/demos/common/prefill/runners/runner_utils.py").read_text()
    spec = re.search(r"def make_token_spec\(.*?\n\n\n", utils, re.S).group(0)
    assert "dtype=ttnn.uint32" in spec  # their runner's H2D spec (make_h2d_spec -> make_token_spec)


def test_chunk_header_is_tt_d_gens_prefill_metadata():
    assert prefill_chunk.metadata_size_bytes(1, 0) == 12  # one chunk a forward, no media refs (the T4 runner env)
    _need(TTDGEN / "engine/include/engine/pipeline/pipeline_types.hpp")
    hdr = (TTDGEN / "engine/include/engine/pipeline/pipeline_types.hpp").read_text()
    assert "static_assert(sizeof(PrefillMetadata) == 12" in hdr


def _max_seq_ok(max_seq: int, chunk: int = 5120, sp: int = 8, tp: int = 4) -> list:
    """Problems of (max_seq, chunk) for their model on the 8x4 Galaxy (empty = fine)."""
    bad = []
    if max_seq % chunk:
        bad.append("max_seq % chunk (their DS41PrefillRuntime, tt/runners/adapter.py:181; kv_contract.py:127)")
        return bad
    w = chunk // sp
    for stripe in (w, w // tp):  # TP-dedup stripe (attention.py:308-309) or the whole W
        tok_rows = (max_seq // chunk) * stripe
        if tok_rows % 32:
            bad.append(f"tok_rows {tok_rows} % 32 (kv_contract.py:139)")
        for ratio in (1, 2):  # the window (1) and the V4.1-1017 compressed sources (2)
            if (tok_rows // ratio) % 32:
                bad.append(
                    f"slab rows {tok_rows // ratio} % 32 (stripe {stripe}, ratio {ratio}; history_gather.py:239)"
                )
    return bad


@pytest.mark.parametrize(
    "max_seq, ok",
    [(1_044_480, True), (1_048_576, False), (1_054_720, True), (1_049_600, False)],
)
def test_max_seq_for_chunk_5120(max_seq, ok):
    """1,044,480 (= 51 x 20,480 = the ring's DSV4_MAX_POSITIONS / V41_EXPORT_CP2_POSITIONS) is the T4 value; today's
    1,048,576 is not a multiple of 5,120; 1,049,600 = 205 x 5,120 has an odd chunk count (slab rows 80 x 205)."""
    assert (not _max_seq_ok(max_seq)) == ok, _max_seq_ok(max_seq)
