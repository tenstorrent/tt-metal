# t997 conversion drive (FastH3 #997, coordinator update 00:31 PST 11-29): load the Mystic Full 0.25 transformer
# (v1nm025.safetensors) on the 4x8 ring mesh as sulphur serves mode h3-10eros-max-mystic-nt (l1_small 32768,
# 640 MiB trace region, task t2va, yuv420), so the tree writes the file's converted weights under TT_DIT_CACHE_DIR
# (conv025.sh makes that entry a link to FastH3's shared folder). No warm-up and no clip.
# From tt-project/t940/drive_t940.py and the convert step of tt-project/t1007/drive_t1007.py.
# Copied into the snapshot's models/tt_dit/tests/models/minimax_h3/ for one job.
import os
import signal
import time
from pathlib import Path

import pytest

import ttnn
from models.tt_dit.utils.test import ring_params

_term = []


def _on_term(signum, frame):  # a broker preempt: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T997_CONV_OUT", "/tmp/t997-conv"))
# sulphur's open_mesh: ring_params (default fabric router config) + these two.
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_conv025(mesh_device):
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    assert tuple(mesh_device.shape) == (4, 8), f"mesh is {tuple(mesh_device.shape)}, not 4x8"
    submesh = mesh_device.create_submesh(ttnn.MeshShape(4, 8))
    t = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=submesh,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    print(f"[t997-conv] pipeline built in {time.perf_counter() - t:.1f}s, file {pipeline.transformer_file}", flush=True)
    loaded = pipeline._transformer.is_loaded()
    if not loaded:
        pipeline._prepare_transformer()
    assert pipeline._transformer.is_loaded(), "the transformer is not loaded"
    print(f"[t997-conv] transformer loaded ({'by the build' if loaded else 'now'}) {time.perf_counter() - t:.1f}s", flush=True)
    (OUT / "done_conv").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
