# FastH3 task 1452: the imports the ErosMax clip driver (task 1422's drive_t1422.py) makes, with no device opened.
# Needs W (python tree) and B (built tt-metal ltx-rt) in the env; run with python -I, so the paths are set here.
import os
import sys

sys.path[:0] = [os.environ["W"], os.environ["B"] + "/ttnn", os.environ["B"] + "/tools"]
import numpy
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.scheduler import shift_sigmas
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

print("IMPORT_OK torch", torch.__version__, "numpy", numpy.__version__, "ttnn", os.path.dirname(ttnn.__file__),
      "turbo stems", policy.EROS_MAX_V1_TURBO)
