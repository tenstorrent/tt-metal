"""an earlier build: the runner's completeness check (TtPrefillTransformer.check_cache_complete) on a GLM-5.3 4x4 cache dir,
for the sc1_4x4 rank split (rank 0 layers [0,39), rank 1 [39,78)), the whole trunk, and an MTP last rank (norm + LM head).
No device is opened. usage: python check_complete.py <dir>"""
import sys
from pathlib import Path
from models.demos.deepseek_v3_d_p.tests.conftest import TEST_VARIANTS
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer

d = Path(sys.argv[1]); cfg = TEST_VARIANTS["glm_5_3"].model_config
ok = True
for name, kw in (
    ("rank0 [0,39)", dict(num_layers=39, first_layer_idx=0, is_first_rank=True, is_last_rank=False)),
    ("rank1 [39,78)", dict(num_layers=39, first_layer_idx=39, is_first_rank=False, is_last_rank=True)),
    ("trunk [0,78)", dict(num_layers=78, first_layer_idx=0)),
    ("rank1 MTP tail", dict(num_layers=39, first_layer_idx=39, is_first_rank=False, is_last_rank=True, mtp_levels=1)),
):
    r = TtPrefillTransformer.check_cache_complete(d, experts_per_chip=cfg.NUM_ROUTED_EXPERTS // 16,
                                                  first_k_dense=cfg.NUM_DENSE_LAYERS, model_cfg=cfg, **kw)
    print(f"CHECK {name}: {r}", flush=True); ok &= r
sys.exit(0 if ok else 1)
