"""Runs another test of this folder with tt/prefill_ring.py in the place of tt/prefill.py. Usage: SCRIPT.py [ITS ARGS]"""
import importlib, os, runpy, sys

PKG = "models.autoports.meta_models_muse_glimmer_1_5_30b.tt"
ring = importlib.import_module(f"{PKG}.prefill_ring")
sys.modules[f"{PKG}.prefill"] = ring
importlib.import_module(PKG).prefill = ring
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import generator as G  # noqa: E402

assert G.Prefill is ring.Prefill, "the generator does not use the ring version"
print("RING in use:", ring.__file__, flush=True)
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1]), *sys.argv[2:]]
runpy.run_path(sys.argv[0], run_name="__main__")
