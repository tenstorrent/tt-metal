# FastH3 task 1486: the imports the author's HyperFlow Flash pipeline needs, with no device opened.
# Needs W (the author's python tree 4bf18ea1f153) and B (built tt-metal main 87a83b29395d) in the env; run with
# python -I, so the paths are set here.
import os
import sys

sys.path[:0] = [os.environ["W"], os.environ["B"] + "/ttnn", os.environ["B"] + "/tools"]
import torch

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as flash

print("IMPORT_OK torch", torch.__version__, "ttnn", os.path.dirname(ttnn.__file__), "flash", os.path.dirname(flash.__file__),
      flash.MiniMaxH3FlashPipeline.__name__, "forwards", flash.FLASH_DEFAULT_FORWARDS)
