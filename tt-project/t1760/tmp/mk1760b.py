"""Makes drive1760b.py from the box's drive1756.py: swap steps in the plan loop of _run_plan (task 1763, part B)."""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()

def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (old, src.count(old))
    src = src.replace(old, new)

# 1. the swap plan, read at import: a bad one is a collection error, the device is never opened
sub(
    'ADAPTER = ADAPTERS / KINDS[MODE]["adapter"]\n',
    'ADAPTER = ADAPTERS / KINDS[MODE]["adapter"]\n'
    "# task 1763 part B: T1760_SWAP=<place in the plan>:<card|v1t>,... swaps the transformer file before that clip, in\n"
    "# this live process, by the steps of the tree's own switch test (test_transformer_switch_minimax_h3.py, lines 272-285\n"
    "# at 3dba04a274bc); T1760_CARD and T1760_V1T are the two files.\n"
    'SWAP_FILES = {k: os.environ.get(f"T1760_{k.upper()}", "") for k in ("card", "v1t")}\n'
    'SWAPS = {int(a): b for a, b in (x.split(":") for x in os.environ.get("T1760_SWAP", "").split(",") if x)}\n'
    "assert all(0 < i < len(PLAN) and b in SWAP_FILES and Path(SWAP_FILES[b]).is_file() for i, b in SWAPS.items()), SWAPS\n",
)

# 2. the swap itself, before _run_plan
sub(
    "def _run_plan(mesh_device):\n",
    '''def _swap(pipeline, mesh_device, to, before):
    """One transformer swap in the live pipeline: the tree test's steps, each timed; one results row."""
    import gc

    from safetensors import safe_open

    from models.tt_dit.models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3

    file = SWAP_FILES[to]
    host0, n0, stages = _host(), len(LOADS), {}
    t_all = t = time.perf_counter()

    def lap(name):
        nonlocal t
        now = time.perf_counter()
        stages[name] = round(now - t, 3)
        t = now

    os.environ["H3_TRANSFORMER_FILE"] = file
    pipeline.transformer_file, pipeline.transformer_layout = pm._transformer_file_from_env()
    lap("file_from_env")
    with safe_open(str(file), framework="pt") as f:
        pipeline._adaln_t_table = f.get_tensor(comfy_h3.CURVE_TABLE_KEY).float()
    lap("curve_table")
    pipeline._pdd, pipeline._pdd_active = pipeline._read_pdd_heads(), None
    lap("pdd_heads")
    new = pipeline._build_transformer()
    lap("build")
    pipeline.release_traces()
    lap("release_traces")
    for st in (*pipeline._buckets.values(), pipeline._request_state):
        st.warm = False
    pipeline._transformer.deallocate_weights()
    lap("deallocate")
    cache.load_model(new, **pipeline._transformer_spec())
    lap("load_model")
    pipeline._transformer = new
    gc.collect()  # the old transformer's own device buffers go now, not at some later collection
    lap("old_object_freed")
    ttnn.synchronize_device(mesh_device)
    lap("device_sync")
    whole = round(time.perf_counter() - t_all, 3)
    rec = {
        "event": "swap",
        "to": to,
        "file": file,
        "before_clip": before,
        "whole_s": whole,
        "stages": stages,
        "stages_sum_s": round(sum(stages.values()), 3),
        "loads": list(LOADS[n0:]),
        "layout": _plain(pipeline.transformer_layout),
        "path": "the tree test's switch: leaf read from disk (or page cache) by cache.load_model, plain place",
        "host_before": host0,
        "host": _host(),
    }
    _row(rec)
    logger.info(f"T1760 swap to {to} before {before}: {whole} s, stages {json.dumps(stages)}, loads {rec['loads']} ({_left():.0f} s left)")


def _run_plan(mesh_device):
''',
)

# 3. the plan loop: the swap before its clip, also when that clip is kept from an earlier job
sub(
    "        for c in PLAN:\n            if not c[\"warm_up\"] and all(",
    "        for place, c in enumerate(PLAN):\n"
    "            if place in SWAPS:\n"
    "                if _left() < 150:\n"
    "                    raise OutOfTime(f\"swap before {c['name']}: {_left():.0f} s left, under 150 s\")\n"
    "                _swap(pipeline, mesh_device, SWAPS[place], c[\"name\"])\n"
    "            if not c[\"warm_up\"] and all(",
)
Path(sys.argv[2]).write_text(src)
