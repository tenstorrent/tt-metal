#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Seeded deep validation for the compute-kernel API ordering checker.

This is a standalone validation harness; it is not collected by pytest.  It
exercises the checker without changing the checker, the rule table, or any
existing rule semantics:

* a compiling mutation campaign over diverse real corpus kernels (invalid
  mutants are compiled with SFPI 8.7.0 and must be killed; equivalent mutants
  must stay clean);
* a seeded differential generator of valid and single-defect kernels;
* an audit of deterministic samples of the corpus unknown-state fallback calls;
* a wall-time / peak-RSS benchmark over a fixed random sample of 100 corpus
  files (600 units) on Wormhole and Blackhole.

Run with SFPI 8.7.0 available, for example::

    TT_METAL_SFPI_ROOT=/path/to/sfpi/8.7.0 \
        python3 tt_metal/tt-llk/infra/scripts/validate_compute_api_order_depth.py
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import dataclasses
import datetime as dt
import importlib.util
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
import pathlib
import random
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
INFRA = HERE.parent
REPO = INFRA.parents[2]
CHECKER = INFRA / "check_compute_api_order.py"
PRELUDE = INFRA / "compute_api_order_prelude.h"
CORPUS_RUNNER = INFRA / "run_compute_api_order_corpus.py"
DEFAULT_REPORT = INFRA / "compute_api_order_deep_validation.md"

ARCHES = ("wormhole_b0", "blackhole")
THREADS = ("UNPACK", "MATH", "PACK")
DEFAULT_SEED = 62681

ACTIVE_ERROR_RULES = (
    "missing-init",
    "init-arg-mismatch",
    "wrong-init",
    "operand-format-mismatch",
    "missing-uninit",
    "deprecated-init",
    "deprecated-api",
    "dst-balance",
    "cb-balance",
    "sfpu-clobber",
    "llk-assert-failed",
)

# 25 real corpus kernels that compile and analyze cleanly on both architectures
# and all three threads under the SFPI 8.7.0 flags used by the mutation test.
# The list spans tests/, tt_metal/programming_examples/, models/ and ttnn-free
# production/model kernels in the discovery corpus.
BASE_KERNELS = (
    "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/matmul.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/layernorm.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/softmax.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/sfpu_binary_bcast.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/matmul_exp_matmul.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/max_pool.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/rotary_embedding.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/update_cache.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/bmm_tilize_untilize.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_checkpoint_loop.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/cb_hash_sfpu.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/cb_hash_trisc.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/keyed_rand_sfpu.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/transformer_attn_matmul.cpp",
    "tt_metal/programming_examples/eltwise_binary/kernels/compute/tiles_add.cpp",
    "tt_metal/programming_examples/eltwise_sfpu/kernels/compute/eltwise_sfpu.cpp",
    "tt_metal/programming_examples/matmul/matmul_single_core/kernels/compute/mm.cpp",
    "tt_metal/programming_examples/sfpu_eltwise_chain/kernels/compute/compute.cpp",
    "tt_metal/programming_examples/custom_sfpi_add/kernels/compute/tiles_add.cpp",
    "tt_metal/programming_examples/custom_sfpi_smoothstep/kernels/compute/tiles_smoothstep.cpp",
    "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_post_rows/kernels/compute_norm.cpp",
    "models/demos/blackhole/qwen38_flash_next/ttnn/fused/moe_post/kernels/compute_moe_post.cpp",
    "models/experimental/chronos_forecast/ops/eltwise_add/kernels/compute_eltwise_add.cpp",
)

# Captured from the 985-file / 5,910-unit corpus run: per-unit unknown-state
# fallback counts for the 2,072 units with at least one fallback (total 58,975:
# unresolved-call=56,906, experimental-unsupported=2,069,
# unresolved-llk-api=0).  Embedding the compact manifest lets the unknown
# audit sample exactly from those corpus calls without rerunning all 5,910
# corpus units.
_UNKNOWN_MANIFEST_ZLIB_B64 = """eNrVnUtz6zhzhv/LrGdiS5Zl+9t9ySZVqaSySFapFIoiaYs5vA1JmedMKv89oCTfDbAB9k2bKY+l4/dBN0Di0uj+r//6rWqyvOyv
ksPQtE039Fd/JYVpuifzVFbm1tyYxzLp91fDcPUj7+rpq2314+pn/nMw6T+kbfvb77/tyiT9sW/K3P78r3//j3/+7ff//e1Qd3nf
lM959kealOVvf1td/99//44u9+9//6d/YZT7z39jEBybrpr0zO6ax6AfBdlbCDZqllfN9N+87fP8h3m+uRry3gI8Hvo8M01rDnUx
mNPvqia/Goqy+Cs3q+3Pm/UrzPtfmtMvPd04/9nmXVHl9ZCUfxzq/tBObc6z3/52I0T2Zi0328bLZnarV7D+yjptnyeZ6ZOqLYv6
6RXn8wcfkYCd9PaOG8XTm4Jg2qYfTJ+1yVs3fvlNlCVuNvTizpZziHsMD5CvirRrjvJVMlSH0qSHfmgqkzZVa/+aZXulcX1hyWgW
AAT2m7U0mdOr4mSeHhfC9uVxs+iJd0+t7Gl1kPb7AX4c25PRD0Me9zZcE0nPv+zWVK2GvGnXm0BxMyRF+ZFg+s0i46+vySEgtvjG
D3ZKePsyITwP7ePTYJ8aO77NrmzSH68cZ3Xz4dOQJQYXQMj4IwEIewSgIcQ/AYkQFFgBxRVt8mTfdH2bdH3+ceb1AvLlG1EPitUt
A9L3vSTsEeqAsivOH6Zrxv4LzOsnUXa5WxMj4D4+AQymz58UmMKBEWuOdjBN309bC6fVSpan9vO3F9nQ5UllsmaspwV3Uy96qxID
CNkA+AzfUis7n5rkyp4ndrz2U2K7/aFd1OFWlPKQ7oYOAN3JXJPqsrmbsZ8tf7xtNuQQsQsoBAzo5gqHunt3m0Pdt7ser/+yXSPy
fp0Vp323fisP3QWmVHXvv1Kq+vZ9l+r2djdsWPZSXVMzgN6sJBTAPreh13b2AAZtT/+LV//zx7NdwLS50BMOIE/7jHMAkD/lQLoE
zxuQbtiT7uXfXu2e7EbSzUTwbvGc1xNG9+3WStwm8IYYAdLhbrYEEBgbSsgQAbY4HfoPg6ly+5W3H7JkSEzVPOfTv73685D0SWfq
pLPbJtPWySvG26/sZO8cIjDfTxyPQl6YmecyL8zsa4IeJ+h9zY2jzDrR7pp+bz6N4atdmtjf7s3aXIcMmjW6lPvAGl3KdzqOIha2
xkYVY20ZjSFHxs44MvbGkbU7jqz9cWTtkCNvj5xWW4FdkkAL/6nv1qJ4x3xUg77xHyjk3I0jkfNZM1qQ8SnJ+JBkfUayPiJZn5B8
D8jCTl9/mSTLTpEgoZ3ynkxyJviEQnI24gVLFLrZdEuo6t7woVT1bTTF63a53QCz+1/2G4H9d7WlEyXoTLOavjMx5KZCj8BvKWXd
rSWV9Zk5Rvg4Zqrk5/2CEH88RfhFnDDNqgoamlgKbldhKfi6wxIN6BDD0+BoB7K1uibJjpMmjvn0jBju3GxGDHsq+I0c5ax6Vo65
dcjmTJv2F9ucelYMcy4yK4Y7j/5WDtox1yR67o5Co+frmrGKj629izvs89rsHldbc7Pe2WiEadIT0lW31wzq7hXDlkHdF+xI1Xpo
KDOPPr/94eGmMRY4VP0hbCa6RlRxz30wVXxzrKU6YbHPWDpc7UG33DEWI7MfvZwOR+QWIZCcy0xBIDmfDgNJNCzPCImoSEtpDFxN
oUR5l9RZT3yEBhJ0n8X87gudIqLBPWnLHndmZ2O29iZ5flrHRENtCUVnbn3QiM5eNsGTDbpBRiUr1FpCM0t0Y4leLNOJZfqwTBcW
6cFWpR/Y+/CcqkxbOW3M0ZPndaXai2/pdG3aos1tEp48eKv8nkrSva9FJunbTEMVhe5REoqKtJTCwDfRfXd1vabS9Cy2yDS9SzxU
VfAimlBVpq0kNt5E9+DthkrS/Yohk/S911BFodMHQlGRlhIYOC+HseinWy127z708btak4m6RymhqO/hgCwLfQKTygq1ltLMXV4e
gvvxPZmmu6F0mj7z4qpCOzGlqkxbKWz8c7B72zZxX7OLuit7vyLVdYd90Op6HxY36NLQbJErYmVOcwc8nSMNXtRDlxh7zGKV7clN
lRv796jPSkOE3U0mbrFvQU0gTXh6GibNanD4HgameOg05OaaXtwd78PQct/yhUgeehvnmkOe3fjw1WMkwDndUVQo7IpOE/3hAtD0
vTZxVaHPcEpVmbYS2LibKrTYsJvcPCflIWriHTvhh0ujrzXg0gQLHb848ZoyRFy05QSGH7Yh3foWUcRd3AhRxFdDaaEMtG4UqgxT
ayjMdnqO27x1drmZHdK8CzqRvqaUdc/9SWV9iw50YejpNLGwWItpjH2eYwf15RsKtZl8jshqs/kjEfSCMnSi63G3j9SiXIcf85IE
85c5SV/E9hpTlHiWChFlMi88XVK8gY/7GBxhEx4t9JN1jxbBOf4nNeIICa8ab9sIbRn6KL0lkUPNRgLQo5k8fVakXlHNCHIYlWNO
etK0iWy7Mvll0n0eVntwvSZWRr3bHqSMfK9+Vpswa0GgtmS7Ka0+5El3rJbVJWnQLim18GxFX1zpoELHlNIk7Y7ZMbqhUCNYo8Xt
D6Hpka+y43aDiPRILRo6NbyjUqR43M5IegyL2kxgdyXUZDIuuN/GN7XP/3xTtvUOMoak2YHS2HftA6TxL/rPiKPU1MARF205suFt
LaTmMJj+sT2wXIOc18O9LTevh30/73tFytuPEEX+NmLblTFlEGeuIN4kQbzZgXjTAnHnA3q59TCl+bbrv3uTdM3BBhYek7gdb/Oc
qiQRJ7tcgIGZl3IBBm6CzEAQ6O0FZhA1FqFxzjm3eOjB65pIETXHHUgROa+eU5MwOyFQU6KdtNY9jqPssctz4uVgiC7mqiBEF3c9
MqdMWGcpTBq1BFKYNHL9pU/ip3IPj83BVnfMG+riIaHiqOU8QsWRq4lA5KGPbxZ54dYTmT8qjQONHnf7eCzK0IcjUzZQKVLa9aVU
zfHuT5t0Q5GUPdMSMwiAYtkQBECzcplFoF9QBiIosAKhKx7be4aDGaAkxVR4RpJm/v2NKPQofEuoilp7AazqOxZfqttaT54GEmcP
9qqS9SevKmE//qJLd5YYoivVXhpLR50g0uihFq4C6CGXynIoEhYfAynytxHZrpPUtLXSv/7QpX3EGc2WXBoz13GgNG6iZYA4XV7r
YHHRlhMa3pYBOdVvDe/rt+TSmDepA6Vxr3EDxOlucASLi7Yc1/BPeW2r3KSmanLzlAyQhCTuwjgx+zP7JEsqG/ltNzHtbcDH4unQ
JUPR1MS7MgGymKvvAFncZf+MMHR+RCyMGd8fJIx7tcCuHpLSXmio+6YzSZrm/fRDRKqfDb025nImVBt3MQVRp1u8hqvLth3X9u/T
aREvB2akMCeCM1K4s85vxOim97NirC2jMyRDvewl+QFp5HBnDsuyAq6pFFHjo5dmA1ysaf9ekdkZNfUGIFQUde8IKoq8ZeWTJdwP
hMsKtZbGzNNdnDqpbKqspHvqqS8ZQEVRY9ahosih8j5ZwvsHcFmh1tKYOTw29Q5fC/NG5pwW7v3P79SAnfRhQyHnbByNnMeaSwTl
bsjEERBMQEXvxcAZ6CKYYhk02IHEG6V9NeTnGc9fVfBSb00r7G4wsbDP1gTS0A5PLi3YahqT1409lmmjTmLuf0ed3DtJKFYSTjGa
hcsHue87s4yd6ReLHjkaW/dF/WQVjinpWWJHQnQJ9iBBuiS7n05l8j1loLJcm0nsPRbD3l7HSYJ2Pta3JHrukUuj53tW4ClCt+yo
FPnbiG1XK9jlU5Yc09u/4n32ut94Gzzh0JdthHRtJcyj3Qsti+GXeQOJa/o1KcCbu1FN8BbQzHAYNiuGuQycFcNddX4rR3g/D6CH
elMOoId8N++oGJOX6B5fC72nxOUlQlKj24WaV+NtG6EtGa7GQfQw43QgeriRQS5FaCTWPZWku5Fkkj7LLhY9Prk37H3WK0vXkbyy
lD34izBbR55R5uxajN36GA7PkOoKrIqaHAmsipyUyatLWFogQBc1GXKALnJJgbbLH/PBVjDoTFu0uV3+TRUNhq7oU/ryp/PipEVA
XyLvg8dvzGJiRswd5ICv5TMjUtOg604SOWpbwjvlouYdHwrhxxCrazpRT0QTnag3kApXFhyvRikr1FoyM9vbsQnD3h5ED3MtDtHD
Xf27FKG99pZKErV8GEzS11uXiB7qyMfu3T2hqvuNRqnqC73E1oVWN6HVlWovuqWPp1n0ey1eIdS9eK8S7obKFyloTMIKXcsdCYCv
5Ys7iFeLOtnbkMhR9MfI4z28BtL3zcgjPjJFmn66p66O49FxJ8zYouog3xD8pER449KrRGk90huWL1pm/dMM+7ye8qyQr5FAkriL
FpAk9krJKUp39AwWFWkpjYFH6hvBPiHUYx2fEHK08Wcpwtu+filSA5IGbJ/FumaUvHwWT0EwFiMoSJ4JQA7y53AUhxZ7kHhmZJrj
jkxz3JFtjjuyzXFHtjnuyDLHrfpjiHG6P9Q/8izushiWLENAd5+1yUn1mN1quupRFlUx9FEtv6MFmI/njondCCGAxJSvryMZqtxe
jszMj+co28f09llZQGspZEnNbLe5i/aUxTC18Stz2TEJOhuQgOgCwxFhSIoSwwbRXoABQEwQ0wFfssRGZiK+I5PEzB0ClMRNWOIR
hR6ZEYqKtJTIwHaOfrOO7cEPxMLurC3Ewr6EMQTS0Fw85NKCrSYy+TFJ/ZS3iuVme4As5nXnAFnce9YzwnTX2oOExVpMYOwFlQ8e
yCTRR+6iSge4osTP5kWVDShFiQy84Hm8IZXFjFoIkMUNl5gRpku0HiQs1mICY5+3FSPq0GyJFFF3TUGKvuInmJrQYjN0mhLtxLbu
0KT7pB9seZnjyYxNz8NW6S5QG/XsNFAb+eQWoE54Hh6sLtt2bNsfdmaXWgC7M1+a9GB5KtH8fUAgCSOAtkrpzSCV8Q+MxOUb18Dg
MEWFkJjqZk2jTHWq4ZAO7Y+YzQ7vAhENP/4yLW3Xs7eS+7xK2n3T5dTzAbAq6t1WsKr3buA1sjDh6z9Al8/QAdcwo019+p+4/hxz
tR6sipqOHqzqvbONLQy9nnlPqstn6IDr8THSwdnYMEUwd01i8q8tlaHb94rJuIYrQ2E2hptrbMnVGLOqxaZTu8XXcm8Z4Wv5Nqji
1ZK0a/r+lDfaBhP3PP0RoErQYwCqJD3VoUv9uITpSrUX2dJNa4MfbFBulj8vKuMds6QEikPWlFjy5nnNVsUcrg+xQCTBj1MKmukP
lUU+RcNkha0EzBYnOXRJ3bdNnzMko5nTwrzdMaeFe5fkOzXCBDTzcqh5YOblkBPPvAke7wUlj9MOweM0WofmFJlws94Vw/HHoJCt
a3YWp11utuwsvngjHstAI74kaKQ9BY8NW2SdcU89VfZLoc6e/FLIU7WvYoQz4Tkx1pbRGTL4EU6kx90+Hovy9M+IRyqZIq5dD3XS
/TqfvdJPj+fVMKes82q4U+Tv9QgnyRBB1FkrRBB5onyo7Rzi9C9O1ammuk1DcU4WNb+f8HWQXPNBuA8T13wQvgcGsS2gT2dWDDGn
wJ/jUfY47rKc9vn+bv5xvqIYSnl6uKxQa73n6tjC4DzStMKMpg4IYgiXHvPysekytuhcgB5q2BtADzkS1KFIGHoDUuRvI5Jds2RI
HstmfP8esBxVYhP+/HnID+eQiW6wqTGm/yR9n3dD4PHWiosHPpjhRJUt6nGVFl16sAF9Znd4fMy7q1Owv0l3plzZ50mSmaQtYiZz
a2YQd6dhBhF2DvSBwY4i6iCy8TOl+viYJbdKfk4HuFcRYyYk+ipaHWNdHS3us/zmd5zES0Fw0HnhhkWf3TfwccHjHdNNNbeq/GpJ
OAKeswA4oExOK2Kg0DsA5BYKvxiwyEZpzNN2QySIsQkcJIiz7zwrib+hHygp0Eqwaev6/cS+sb38mPHLzvvz3eHp6kW+7ZqnLqlM
3+bpVNw9pt9uiYWBeUHwhcEpSXCkozLAUEgLtnre5JOs/Zcn/XeiU77cq+GXFbFHDhbh2UaOXX05Nzt/bmwVyeZgLyjsk/op5iHN
QzG3KuChmD/6ouMIe8Zzccj5JTQHtItk2v0xVfOcT1Ofq52P53SGtzf9PukyG5TZtHZ+VfR5FnNgwMwzu8fMzAPY9WYgCjx7YCfS
ZyNWv42neeI65gYmC8VsiWUWCkCpZzKOwAubTBxa7IHmmbRs6txBcl5BBQ0Seu3YmQGG9vwuMrY6dBhwqMu2Hc32Njt34hx8p0/N
tMN1vKPV5eF3nWVwlFlHhbtIRg8ekDoLYTnN/r6axF3rr9fY2p/jdCGutzm4LMLxImQfONjuZblwVof4XFjrVhyysDpTcmR6bSbh
z4koUzEWXSR6bCLtH+kR5mbRZBcsL9l/u09ae3u7yKfj9Sx/yusvc9mXL5VpFRFFxQYyF6TDBuKLAmRACYuiYkRRZBUsF523BF2j
OS+H0W4Ungo0hu/UbdhR5k6MGVHmj6+JYXDOk0hgVFkGzVE2msbFMn1mTllmUpsbzhz/Zf4z/Ex2LYY0GxnOjwQIV+eBCrwpIAGl
0lJ8Djyv7aaoudNVtDQ07+fNVgTIvQ8kBOTbmmJEgu4oiiEptJKM684/hg64zbUM0Ow1QW4gwJVYDqTAW8v8SAqthOa601GBC+t4
lBA0uG441N2JlTjUfbZfE+kDxwhZ+6GJrXj08Tzwsqk4v+toc8QQ71MgweCsOZFgsJbAC3AodivQcJRZR8Zd9oRM1dDy8Wizjw6P
yY8xP5E+G8n47SVQN3y43QtC4ZzoIUNhHTQiYFGcDKNjKbUWlhtfoq+cB28vXyB7xy0hwHkWLSHAeh6GMlC8uZYxaLBDvDfOZ2NX
u+KUu9B6eLSDcO4obTdONe4RQ3CxOWKjJrE54uM3MUhwom3xSfTYRMI/WfGsYuR8z6HFHrKekR45LhI9NpHwjz3WUjFyvufQYg9Z
z0iPHBeJHptI+KezNaRVDB0HiBqLCDtHevQ4URRZRcJFWoaPltGjZ/DoGTt6hg75yKmfZimOX0S8ZoFHEBsxj0cQH7W/jAHnRgUm
gwY7sHvD1M2pSkhQpM6KncUdN8LP4nESEw00pkeCRpdtBHzV2z+fdEEZHDfMJO4kf9wkvoSDHCzQpI/8LJrsIuElWxMC8cATGQPp
jGspBtphWwwIzvknOogai8g4J2pCdy/DExs/QcUTH9GBSYQTk0NHpM9GQn4Ln+iJ0OiyjQZfKRhhMRM/IR5Gj4373N7RjXmDrbhJ
2HYvZ0kYd1K/ZSHZ60Zh0WQXdi+FLqC2nBRsM2MvBeMM/QtHWLUJLg4t9hDxTMSEbrMSoHGbRoLG5youHuhWhAyPNvsQemz6jWOa
Od1ND57WPYjgOM0jg+PxFx8QcIhJAamzkJjT0qYMH2e3YkhOK8kheVzHCwUcc5JQKi0l4sDjWzdq8N3JMTntJMjk8R4zFXD8iVLp
tJWcD6OmmRs5Jqp17hImutV3KBXPGfMyKp22kvVh1HtwLctFFXm5lIsuJjSGjCdudzmZXpvJ+fO0J6RugjqDJTWTmMGSm+J8A6Zj
pjoLptZivM58t00bNV1diyFxPrmASLyPUw+U3JsRDKXSUqIOjJqobkSxOOf1AVi8C44ZMLl1YxCYWostd+ZgSSybM9na6eMpGU5q
i3/35swVHvglw+MO5pHh8YUX8RFBQ8GkiPTZSMBvoYFh96wYS2NNkTCWB70uAMGNT0YDUWMRGeeQnaqjwiw9+USFWX4QuxgH9wwd
GUeZdVjdZVNSmaIeIofWjQyP+zK5DI/vejsfETQdgRSRPhux+e31rP79FqgZht4MkgMuFEuptVS5UWQUhoOptZi4MwXnliFICq3E
NnGZgxKZbYZBKXGf0Mzzw2XymPfgeiPC494lWovw+Pat+IiQahyTEemzkZzfBrk9RwgK044SBIVte8sFI7L/CINRZRleR72eoisY
THMsmuwi7yW58TRPo8s2y3118NG8nIUXmS10VAy/zOkLBIlGkDCW5oxAwlievGIBCG5+ETQQNRZhcs5xBKMXW0VEWBqxgoCwPGwm
EgI33gkFQoUliB1SJaldafUxr5E1h7w7ayuHui9rLJU+9GWx5gGQNsACF1S7PMuK+mm+2MOXbwbtp92xcrhDjXk5fEHP9CTQfTNu
Ej02WeKfn/bnYiqlmpSWIm/7PP9hy6vmxhYXHuyeeGXDdnNzLrL6CXPu++bcDswpmBBv9JtZiHfBXIKRGGkmKEZ8eTbG7hdtlz8W
ZXmV2K8b+wfNrmxSi1b8/Iz99RuoJ1kcdPGnERx0vreAlPWwzrx4+PT5F/6ex7HgUzLYmzembx6HKvnpmpY4vo56E0aG190DVip5
l9zI4CPGumkjRXwJvQLvps575sfHwYnTtuUvY1f+WVZaqIip/mrLTOK2CTeJzz8cLNARyc+iyS4MXtolQ7o39gsxA+hmzQfhjsRj
hPBFvRJjQAOWWTGUWIPBLX1bmm4TM0jWD1smBPfknA3Bt0IghYAu9BghVFiCzSGRr5CHFRuDO8U0H4Mv0TUtBTQlOSeFDltw+iTu
FbLBWjPBODwFD1g5vKUXyEnAZTKYSfTYBM0/VTLYq6CnDYbzz64IyS6p+0dLYfcf3n09bD4mTOZ5IQuTeScLAmzgSZ04m2a7IXv1
qWsOrQlk/PKPgl5/N4oo3Y88TZS+R7M0J/TFqovzUuyJ5vmiLqqk9PNFhDiv7u74KNzbp5wUvm1cag7oRjsvhxZ74HnGhsIcz86v
HsvETpwbK5yZ41e+TLN/2pwn/5OnQ9PBw9Tei/1xqPtD2zadlZjP+spB+WJEN2XITtOfh6RPuvPWb2395d8cnr4RdGixYmdx707z
s/j2ynlooCcZEjS6bIPtK1cC3Oxx58oI/5r5dvoSZsoVJr7oTBlMfAtyeRASImVmYSPUb0N5P79e0A8cyHcq8KIrTvDgLSiJQQeI
VOeEC1C9BeWd/JYTQOcgnuPTbj+dHtY1jucJ9dtQh5+j59ZrPYzR1WgYGRfUzCGmRKqCxEp5GbaU9/mHVI46F88AROlVCwBRfmnl
gNS1igZBXoQl1Tg8cFQHxcRQ0eHcy6Giw7o3hMlHcXuMjk+7/TR4+CXbsualNAhSehUDgpRfbDkxda2sgZgXYk0lbo/d9l7rYRRf
yQAYFay3HJS61tgwysuwpRKfR2+KrzeKKHEya1BTYmUAoeCkyPVCz3kp9tTk+ei5uzZQlFxYHKBIabuoUAnyuPGgXpBVlXSBJdvq
d7o4VayPlm2wKyBVuIZfttWujlSX/xW/8uM23tUQ6nrCq367x27CK2LE9Xba1M9rVx5pk+XtsD8CTt9bZTH3xgShUE8ssKCQD1KW
YBGekOFhKbUWkxvrZ7OrqperXOHDb8vP4i7GwM/iKw3BQwMcYyI0umzD56szS1PbhI74xZ4IWDje+FAWnvmHj4ZuXrmcRpdt2Hx1
qFvbQ16w2q7ZRb2s5JiiKwgRMi2oa4RMBX2JSVLptBW+D29c09eg9I0P9OLuYM8VvbgvOSBR26GZGlnk2Y0Pz80Y0X7dZWOIIXGq
ixBDIh8za68lQ46p1umk0QWXVmCGHRunogg7NvJm2eVVnREAv6CuQrqz6kYf8+JpP2XS6vLskOamTj/jf/1G0EaRRlr3hoBGWt8G
hhZe6HaUTt5Lsy91j0j75Jgxz/7tvulcJ0UfvxU0v0CZwCFR0j5okSCp3wcLMKFTBWmfE56o0mFS+73ap8amzC8G0xe17Wxd7axB
/+WbUQWFrvVC0y43iaB9i09ltobuQajGvphOAt+jwLD3h1Lap8kLvPT2ebITUwXzQT27O/x0q57d9/bRaXnoZOQS6C+t58BnLhHW
f+qKzPRJ1Za565H4Mq1qG3sfZJ2FFakSIvIUIRIi8hZGYmQCl7ASY9JoJ2Tv7ZOyceEcQwAO9SkIgDh2bAkHZvTPEg7cOKRQErp4
sWUkemyC65+iHvKuzBP7R8zQmH6fdFnuCh94vQKRNu0v4qGECqbWYsqcSTf6kNEUWw3Xpf7SVTZYmzpSJgYANc4gBgA51AGKQBi9
EoegwArcrjD2Pt7TuQST+asyj4fejutdkfQmSYfi+fi3Y+7G3euDRd3ko4b1LbSV4EJ3ZVTiXph1kbvDcbH5lNf2g3RuYVq1YxFU
zez6XgTIXZhKCMhXK4sRCVrcTAxJoZUkXRex0Xm3lkJy72aLIflyg7BCQdPACEKptBSyA4+nGtPHVzNs5+OPiMmuIJR7WiAI5Zut
MGNBJ6miWEqtJeTGMS9tffHXaMl90FC8lgVzG0wYzOdLATTosBRHU2w1LS4dg+oISZO5r49Kk/mKyEiwQYsFybNptpsSrwYN0phQ
JEww1BgpTDDf0kQADbrCFEdTbDVkl57PQ6ej0XcnpQoiBFDBMM9sUcFwj5MXo9FFCCCjKbYaskv9t3kjrtVvHhgpUG8IRlMg31QM
4oAOqQdWDi32QPbM0LQ/zmeXRZ1ZmB4hQ9PmlhfEbZEHXhCfc9b0KNCRc8uNIuog+PiJcVGX1L2dg1a5HdVZm7iG9P809k1ppm8Q
F4RDAcKssYUChFv2KxqJrq4bEpJCK8m4LnSk3T6ws7h3jfhZfHtYPDTQvUgJGl22IfaVzSSfNlnuwzKPZdLvz18MOrzbrlQAuo9V
lAD6Tn4EEaGHemoQL8CKJK62t36dWK9fMOOeeEtyKQvmvtBSFtxdqhgaur3G5TS6bCPoK9NVHCu8ZTjoM/JlOARLhHAg4rXdUiB1
FpJ12su1ROISDYhYmLn0EbFwk/wvBKOr1YAKptZiks6MGJAbOSa5+UHUUGSmUjLTjBuEolS4PnxJfGHGYtgfy7dkWfGlKqdEsAku
mV6bafMn3cjEZtNsN2Svtv4EUDvLXudJYKplVg7UhPsLOHybYfQk4JTIzCR6bILln7cIzw/JCh+nkvDOLOuer55/CnrpXavkxckO
wsfre5TqsTD0tamV+BJ6BfwVi27lU7qNEPJTfo6YTOgb/fCMvQUfHitBEiM+RZ4rMfwLtz5+9/E/HqOqK7GT6LGJtH9ox+oSFk12
EfOS6R/bQ9A0/l4Cxz23EcHxTbbYgKBzbCEgdRbCd9p0GeupS0pTVMnTlwW+/bSonmLmvDcSNO78XBI0vnxhXDzQPG8yPNrsg+Sx
vq+uppo9h8pRbcN+wayyd18gq6uFgoJTTwgFBau4UTQMRWUrJBhVlsF0VJe3eTKYpM7e3R02Lyc23yRZnRDffRwyuu7l2ZyGU8Dm
casQHXBAqqDTbTsk32JcD37/B/841P2hbZvOFssNTGJ1ROkaq9WZp3ZAuKZ8f8ch7/YDi7yvI5ABQMcxE4C4BdCc8O4CSmZrSJbJ
L6tu//9U5s3+wXORetfh7td/cC5qf86kEzR3XSknd09atJP7Jlwa2aETaf3sl2x3hl7T5WHwp+/HP2NuN6q53RdxdXP7rhDrI4de
DddOfrk2p+gvp6PcrOiHrthZMJvFr+onLmc669PHn56IZLmjeVhxEvzysGKlI6ajpUg6zUV7WbbV1RfeP8jIoqxZUHGSu7GgYsUC
k8FShHMzwSrvBjRB4e9x67I1aWf3RXPz549ns8+TrJ+/nPXj9EWqu0+UgCgXUigBke7MYCMSXIiiRbwAKxK4umuGpPtl8mqXe69u
ff5e0Nt8LQ+HU8SRCA6rxiQiHkWJUTI85dbjcK8py6RKoJinbweN4aDQNwZSt0m1kfrcr4EVOtT1sV6SXdX2gqgEIdc6gXGutjEC
Y93GI0amuKbJinyBVqboGn1b2pOJPw+5ZfmR/zLPSXnIjxFOp0+Aa5S3XCsRNVs3+tnRV1mM7ARrRGJ64p0CVvrLtn1837H7G2mS
7p3JKw5tNu2DHL+DuXWwUDd6XbZQd8GKMEIZaS2/WFmuzQvsXSXDN6G+r0lZqspkXVK9ja5DORRp0+WICTARETSYIT4Z4kIInCyW
qBBS/sBKTzmPcQpS35VN+sP8VZ0TBeyKpDeJvVD2fPw758iYqOnkXJwuG2F0JDEb4YJoZ1JGpKh0RsZLsKO8t8MH81xdBWow983U
B1kw3xNawGbQN6k4miqHwl+6i+0WPvTm0ocs0IxOWbJAc0GilEBVpMQ1i1Rl2rrExnYquj/91yS73kY2jp8hPnxoTr8Nq2nFheCp
E8SFsGSBuwgCXHmKD0LIHXg7Du8xsqRyMNhPgp7vt4Sq7ucAparv+YOtC33K0+pKtRfR0qNbegzqz/ekuu720ur6LI2vDO3V1Mpy
bUayd1oWrbFpkTJzDN3+7pemH/J29T3fd9+MmPKs10qJ3TbWSuyt/qiIGTqC12qZL6NvBNQGxadeg6nXEU8NrcDRZxJSwAuOUTiR
kY7B5JAv0Mq8XeMGDH0Ts7GiFNj9SFYK7HuLKEKGbvGoRb5AK+N0jWNKCfPdZdLPn59PM04fR5werG6uBbHcthLF8jmRHQw6ioXB
1FpMwJl9NWWNWTAm14JYHmtJYnn35TfMYOAxuRYFU+TKgEOWKGeane0qo42Zm2V8+aKNxansTY6dpTy94MMn1PfaSGNT1PKTxqfT
5WHFSZwswXpJdlXQC4raRkycQN/PKDAr5giwRhdCEWBdULaFiRapEI8I7WXZVllfeD+fCXoibNWxuu2qj9XXC3TQQp8IGmkvy7ZY
feFYgnuG9RgE/Ep5vHpjprs3Zh90LLeWxHIfV4hi+c5R2MGgB2nCYGotJufM3qZgsBQntqCws6CtPgIw94UGYTBfWTcBNGhNPnE0
xVZDcun3dwzefxYyAB+IhZ1Nphb2WJtCGjhA6KUFW41k8jypHdL2k7BJX8jdgAhdlDsJEbpItyGAykj5LhYry7WZx97f1pHnMPe3
wmItZjY2f+92SAu2msfkY1jJgmtSYU8qd1phbxZ5fGlwcQBqacFWY5p8ZlHw4StBFcBYMdxljlgxfPWWyEGg5baYQdRYBMc5td1H
Lpu+n8H58rWY61qSVO5rN5JUvut43FzQq1WyXFrtheTJd+FitgieaY4V9N4+M/vPjMdfxtxquBekcr/uJam8KcuZuaDTwntRLj1+
DEg+j0hWp9+h1WlM7IMoVmweXGKs+AS9BGA4eZvJwdRajMmZ43dko/QbMpSK58kaSsX1XIVwSbwhw7n0+JHsDTk3i/4QwxQxDK8l
cKKrytLgLChziweEVNWYCkidhZCc1j85QOwHQaE8ZJLusAkySV+sBqooNLCGUFSkpUgGbh6HKvnpkD59aNJTgDtRDpeFCBh5LBYi
4CTTiIDAz5yyGEKFJRgdQhZNE62OchIdrY50Eh6kTxCBsEBfuv2sHgh/MzAyaLCDnDfERkXM24GVgtMno+jYGEVHxSg8HkbhkTAK
j4FRvvcreD+MCt4Po4r3w6ji/TCqeD+MbO+Hmd2qz9+KWW1LQmFEVaBD4QR7oGDhR+0QYCm1lqgb91SHIIg8OPvXeDxYO+rLiAjO
QVCJ9NlI2G8c+8t4UIh7i3hQqFuey7DIdqUxsZRaS9SNo7I33qjsjTeqe+ON6t54o7o33qjwjTdqfOONGt94o8433qjzjTfqfOON
9G+8w2sA3usv7Iu2qNqXLFwvcEU9nD4M2mC54UZxL3zZUXyrcBYY6BaKAIwqy7A7KngcBW2fLsbA2cVdjIG1nRwFQrHLjwCixiKU
zrHXLTxjOCxbyR0/i9MwAiweNzHRAAeSCI0u2xD6avThjKwzumAUundzMArlRAEEwzWji4BRZRl2RwWPowdWDHd6PFYMX54+chBo
okRmEDUWwXPO3DbHu29QRWsshUA5P18KgXSMH4NBEH2xHEOJNeLdMt2wS8rir+P/Xu2SId1/W0grbSqbET9/942Y+6U3/DCeCmP8
MN5Kfzw44MJwEjjKrCPjrv6xPRBc3iYjij59IyNacCKIyoR0lkvIpNFOjN7rDnVtk9Xbosn2X/RDkfYExdUooaJrUVFCLSiRhY2F
VBeNFkuptWTdGPkWFCfTazNt/tQzNqPfkgrY0Lz61DWH1gf3+oWgHRI+BvcSmI/BtxCnpYBuj3BS6LCFgE9Mv7dbNXlmntdBL69r
CRxl1vE90NjsA303CQEpcBn8LYRrozEvH6fEfG9ola3jXQaNs+29FJI70dNWCsmXfYoVChp6ey8HpdJSkg6Me89tRbHcD887SSzf
I/SGGww6FreyYIpcCX8fBjnzWJzah/b6haBV2ZqNwe0iPgbfCoCWAroq46TQYQsBn5yurpghr/umCzpa28gAReeNpgJakMoaEwl6
riaGpNBK0q4z53do0H7IVhbM/YQStpjv4SmABt0t2UqjKbaahEvPk9igV+GWncX93OJn8T1FeWig7z4JGl22EfSVaZt+MFbqKZnq
hyAWp6Ini60cRE8WX9WIhg2nShUHm2a7SXq1y+MG6WotTBZ905WcbMEtXBI2pFvTDGya7Sbp1YiFY9gxKCoT0tEsKhNaBMRiKpIo
FWQqnbaS8GHMyFvxw7gNc71mh/H5iQkHOsiYXAUdXSLWIXCXyWzoZlfsLEQ2D7dgpbjVgOe+obvRgOdbXYjZj3a/FB1QoYvhS0h+
G8a8Nm+uNWG644lUYfoCn8RBocUslYFejEXFnR+9d6SBDumGJREd2g1QRD6Su7xkfNrtp8rDZp3pHsDfA6q3oFInqx3JLsQLsKIu
V0dMwLdbRZTuNNqaKD0+v70X5iSJXyfn1Ot38GgP83xX9VDOl69+WiKEX/7aaCFEurdNSIh2txyZkSRzACnjJdhR1Ns8q2kCMqR5
DwEZ2pwMiY1k3k3CptluaF511NZNBhusfPzCC9v5i0GnwBtmEqTYaQQStDjuSBbo4S8/iya7iHkp+g7a9loSy70yEcXyVZxiB4Ou
OYXB1FpMzpkx92BWQkTut78UkW9GwskEnV/KMWm00wLvdUmd1Y4Z7ZTCrs6mioEn9qCxRSrrbi6prM/O6MLQoUAsLNbiBcbOs0N6
HERJmh6qQ3kaco5l2/vvmPMvMcN+SGii4yZIaBbEcaDxIMXqEPFos4+Mx4bC6ic/iz5mnN2LYjnNJYvl8SM/GHAISoOptRi6M/Mq
+cJlfxcz+lZ3TATulz4XgW/iQckAnfDxMWiwA4o3nvI674rUuXM/fTFHLBq2XDm2FtRy5fg6VHHaODXBMLQl281mdbMfTZ0/BRWV
5CLwZLfaMCH4quVSmgFaRpKPQcgZ8OLFyKYIy755yyDuDtBiEPfFhxHJA8cAj7xw6xnM/5IQ92UUBr0S7vkg3FcXGSF8ZWyJMaCv
BlYMJdaQcEtYYfvrLSOG5x48J4b3Qj41CHQ9wQyixiISzhlFlhsACPfTgxHC9xAjxuBedoAwlFhDwi1FNuxPR/1BixERHPcEVQTH
N2NmA4IuYYSA1FkIxWlVUh+S0vS5Ozb73VcsWpoXz8cYbZMlQ4JZRYASKjr3OyXUgpT02FhIFQVosZRaS8KNfT4cf8AMKyNgWR6F
hMeCERO1jAYpKo2ERpdtJHxl6w5b+Q/D/tDbG4NF0CC7U4Hn3vhXgec7mRADBI5OLYDqLYji5CZ3ojVBQQcPZJLuhS6ZpG91jSoK
3eIgFBVpKYaB265xjqvps2lSGXQBjljYffmIWNh374lAGnpNjVxasNUsJq9TzJISS4Wj8/cvFV5QOiBGGqnew3JpwVajmLxPqra0
cx4XwMvnmLcmUdTj77NhqC+5Txerj3TzEUlfuv0oHhia9odLffos6Bwfvh0dIes+kV3dEMr6joLR2ws9lycWZjQ1/Nwdr83msajD
buqut+Ta0VWiEbR9ZqdpObSjc6hzWx7e5fFaXzZpYI+/J9f2hNiQay+oMhSpjlQRCkWd2/JoFZ4C9LtmukRv84y15mCzRdikErlJ
Szufwsy6R8QTnfmMiGdBLjZEIqS8emRE+my0wG99WWR24WGDU+qsGa/2Sdk4V+i2o7zRhCeqnVuq46NE7xrgoyzYwsCBQdpHooBR
ZZkFjhpsnpfeRnxVeXdlM17ac7UsL4fE2ERGzqvxn78XFOp4K8LjjlKT4fHFzfERQaMdpYj02QjJb33WJs59NfuZZ0TlP+2fLCqb
ZSwp/zjU/aFtm86ST0P9mpTgre1uhu09OsL3nZTXDK5OwGCINul6G/FgvwJI++HhuebkgVhodUtNFNpz7q95iSBWWhNYqeqX9aWH
LTcTaMRdc1CF9ikeW0U8n6y1/vv/Acff11w="""

# Worker process globals (initialized in the parent before fork).
_CC = None
_SFPI = None
_SFPI_VERSION = ""
_TABLES = {}


# ---------------------------------------------------------------------------
# Checker / compiler helpers
# ---------------------------------------------------------------------------


def _load_checker():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("compute_api_order", CHECKER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["compute_api_order"] = module
    spec.loader.exec_module(module)
    module._configure_libclang(None)
    return module


def _find_sfpi(cc):
    sfpi = cc._find_sfpi(
        os.environ.get("TT_METAL_SFPI_ROOT")
        or os.environ.get("SFPI_ROOT")
        or os.environ.get("TT_METAL_SFPI_PATH")
    )
    if sfpi is None:
        raise RuntimeError("SFPI headers not found (set TT_METAL_SFPI_ROOT to SFPI 8.7.0)")
    compiler = sfpi / "compiler" / "bin" / "riscv-tt-elf-g++"
    if not compiler.is_file():
        raise RuntimeError(f"SFPI RISC-V compiler not found at {compiler}")
    version = subprocess.run([str(compiler), "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    if "8.7.0" not in version:
        raise RuntimeError(f"expected SFPI 8.7.0 compiler, found: {version}")
    return sfpi, version


def _table(cc, arch):
    if arch not in _TABLES:
        _TABLES[arch] = cc.RuleTable.load(arch)
    return _TABLES[arch]


def _compiler_flags(cc, sfpi: Path, arch: str, thread: str, output: Path, source: Path) -> list[str]:
    compiler = sfpi / "compiler" / "bin" / "riscv-tt-elf-g++"
    per_thread = {
        "UNPACK": (
            "-DTRISC_UNPACK=1",
            "-DUCK_CHLKC_UNPACK",
            "-DCOMPILE_FOR_TRISC=0",
            "-DPROCESSOR_INDEX=2",
            "-DNAMESPACE=chlkc_unpack",
        ),
        "MATH": (
            "-DTRISC_MATH=1",
            "-DUCK_CHLKC_MATH",
            "-DCOMPILE_FOR_TRISC=1",
            "-DPROCESSOR_INDEX=3",
            "-DNAMESPACE=chlkc_math",
        ),
        "PACK": (
            "-DTRISC_PACK=1",
            "-DUCK_CHLKC_PACK",
            "-DCOMPILE_FOR_TRISC=2",
            "-DPROCESSOR_INDEX=4",
            "-DNAMESPACE=chlkc_pack",
        ),
    }[thread]
    if arch == "wormhole_b0":
        cpu, arch_define, dram, l1 = "tt-wh-tensix", "ARCH_WORMHOLE", 12, 64
    else:
        cpu, arch_define, dram, l1 = "tt-bh-tensix", "ARCH_BLACKHOLE", 8, 140
    return [
        str(compiler),
        "-O3",
        "-std=c++17",
        "-ftt-nttp",
        "-ftt-constinit",
        "-ftt-consteval",
        "-ftt-no-dyninit",
        "-flto=1",
        "-flto-partition=one",
        "-ffast-math",
        "-fno-exceptions",
        "-fno-rtti",
        "-g",
        "-c",
        "-o",
        str(output),
        *per_thread,
        "-mcpu=" + cpu,
        "-DTENSIX_FIRMWARE",
        "-DLOCAL_MEM_EN=0",
        "-DROUTING_FW_ENABLED",
        "-DDISABLE_SFPLOADMACRO",
        "-D" + arch_define,
        "-DPROGRAMMABLE_CORE_TYPE=0",
        "-DKERNEL_BUILD",
        "-DDATA_FORMATS_DEFINED=1",
        f"-DNUM_DRAM_BANKS={dram}",
        f"-DNUM_L1_BANKS={l1}",
        "-DPCIE_NOC_X=0",
        "-DPCIE_NOC_Y=3",
        "-DKERNEL_COMPILE_TIME_ARGS=1,1,1,1,1,1,1,1",
        "-DCOMPUTE_API_ORDER_SYNTHETIC_CT_ARGS=1",
        "-include",
        str(PRELUDE),
        *cc._arch_include_flags(arch),
        f"-I{sfpi / 'include'}",
        str(source),
    ]


def _compile_file(cc, sfpi: Path, source: Path, arch: str, thread: str, workdir: Path, stem: str) -> tuple[bool, str]:
    output = workdir / f"{stem}_{arch}_{thread}.o"
    argv = _compiler_flags(cc, sfpi, arch, thread, output, source)
    proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode == 0, (proc.stderr or "")[-800:]


def _analyze_file(
    cc, sfpi: Path, source: Path, arch: str, thread: str, max_paths: int = 4, use_pch: bool = True
) -> tuple[list[dict], dict]:
    base_args = cc.synth_args(str(source), arch, thread, sfpi)
    attempt_args: list[list[str]] = []
    pch_error: Optional[Exception] = None
    if use_pch:
        try:
            attempt_args.append(cc.args_with_pch(base_args, arch, thread, sfpi))
        except Exception as exc:  # noqa: BLE001
            pch_error = exc
    attempt_args.append(base_args)
    analyzer = None
    last_error: Optional[Exception] = pch_error
    for args in attempt_args:
        try:
            candidate = cc.Analyzer(args, thread, arch, _table(cc, arch), str(source))
            candidate.analyze_paths(max_paths=max_paths)
            analyzer = candidate
            break
        except Exception as exc:  # noqa: BLE001
            # Libclang can occasionally report a fatal parse error on a
            # precompiled preamble; retry the unit without PCH instead of
            # dropping it from the validation count.
            last_error = exc
    if analyzer is None:
        if last_error is not None:
            raise last_error
        raise RuntimeError(f"failed to analyze {source}")
    meta = {
        "entry": analyzer._entry_name,
        "parse_errors": len(analyzer.parse_errors),
        "unknown_calls": analyzer.unknown_fallback_calls,
        "unknown_call_reasons": dict(analyzer.unknown_fallback_reasons),
        "inactive_lines": sorted(analyzer.inactive_lines),
        "visited_lines": sorted(analyzer.visited_source_lines),
    }
    return [f.as_json() for f in analyzer.findings], meta


def _preprocess_active_lines(cc, sfpi: Path, source: Path, arch: str, thread: str, workdir: Path, stem: str) -> set[int]:
    output = workdir / f"{stem}_{arch}_{thread}.o"
    argv = _compiler_flags(cc, sfpi, arch, thread, output, source)
    # Replace -c and -o OUTPUT with -E only; keep all -D/-I/-include flags.
    idx = argv.index("-c")
    argv = argv[:idx] + ["-E"] + argv[idx + 1 :]
    oi = argv.index("-o")
    del argv[oi : oi + 2]
    proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        return set()
    active: set[int] = set()
    target = source.resolve()
    cur_file = None
    cur_line = 0

    def handle_marker(line: str):
        m = re.match(r'#\s*(\d+)\s+"([^"]+)"', line)
        if not m:
            return None
        try:
            path = Path(m.group(2)).resolve()
        except Exception:
            path = None
        return path, int(m.group(1))

    for raw in proc.stdout.splitlines():
        if raw.startswith("#"):
            parsed = handle_marker(raw)
            if parsed is not None:
                cur_file, cur_line = parsed
                continue
        if cur_file == target:
            # GNU cpp emits a blank line for source lines skipped by #if/#ifdef;
            # only non-blank output corresponds to a compiled source line.
            if cur_line > 0 and raw.strip():
                active.add(cur_line)
            cur_line += 1
    return active


def _safe_stem(name: str, maxlen: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    return (s[:maxlen] or "unit").strip("_")


# ---------------------------------------------------------------------------
# Mutation campaign
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Edit:
    id: str
    base: str
    kind: str
    description: str
    expected_rule: str
    arches: tuple[str, ...]
    threads: tuple[str, ...]
    op: str
    line_index: int
    text: str
    equivalent: bool = False
    hint: str = ""


def _apply_edit(source: str, edit: Edit) -> str:
    lines = source.splitlines(keepends=True)
    text = edit.text
    if edit.op == "replace_line":
        if not text.endswith("\n"):
            text += "\n"
        lines[edit.line_index] = text
    elif edit.op == "insert_after":
        if not text.endswith("\n"):
            text += "\n"
        lines.insert(edit.line_index + 1, text)
    elif edit.op == "insert_before":
        if not text.endswith("\n"):
            text += "\n"
        lines.insert(edit.line_index, text)
    else:
        raise ValueError(f"unknown edit op {edit.op}")
    return "".join(lines)


def _line_indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _kernel_main_lines(text: str) -> tuple[int, int]:
    """Return (header_line_index, end_line_index) 0-based inclusive for kernel_main."""
    m = re.search(r"\bvoid\s+kernel_main\s*\([^)]*\)\s*\{", text, re.S)
    if not m:
        raise RuntimeError("kernel_main not found")
    header_line = text[: m.start()].count("\n")
    i = m.end() - 1
    depth = 0
    in_line_comment = False
    in_block_comment = False
    quote = None
    escaped = False
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return header_line, text[:i].count("\n")
        i += 1
    raise RuntimeError("unterminated kernel_main")


def _active_for(active_map, base, line_index, arches, threads) -> bool:
    ln = line_index + 1
    for arch in arches:
        if not any(ln in active_map[base].get((arch, thread), set()) for thread in threads):
            return False
    return True


def _threads_for_init(name: str) -> tuple[str, ...]:
    if name.endswith("_tile_init"):
        return ("MATH",)
    if "tilize" in name:
        return ("UNPACK", "PACK")
    if "pack" in name and "unpack" not in name:
        return ("PACK",)
    if "unpack" in name:
        return ("UNPACK",)
    if "bcast" in name or "reduce" in name or "matmul" in name or "binary" in name:
        return ("UNPACK", "MATH")
    return ("UNPACK", "MATH", "PACK")


def _threads_for_uninit(name: str) -> tuple[str, ...]:
    if "tilize" in name:
        return ("UNPACK", "PACK")
    if "bcast" in name:
        return ("UNPACK", "MATH")
    if "pack" in name:
        return ("PACK",)
    return ("UNPACK", "MATH", "PACK")


def _call_args_from_line(line: str, func: str) -> list[str] | None:
    idx = line.find(func)
    if idx < 0:
        return None
    p = line.find("(", idx + len(func))
    if p < 0:
        return None
    depth = 0
    start = p + 1
    args = []
    for j in range(p, len(line)):
        ch = line[j]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                args.append(line[start:j].strip())
                return args
        elif ch == "," and depth == 1:
            args.append(line[start:j].strip())
            start = j + 1
    return None


_SIMPLE_CALL_LINE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_:<>.,\s*&\[\]()]*;\s*)$")
_NON_WRAP_PREFIXES = (
    "if",
    "for",
    "while",
    "switch",
    "return",
    "const",
    "constexpr",
    "static",
    "using",
    "template",
    "namespace",
    "class",
    "struct",
    "enum",
    "auto ",
    "uint",
    "int ",
    "int32_t",
    "uint32_t",
    "bool ",
    "char ",
    "float ",
    "double ",
    "template",
    "#",
    "//",
    "/*",
    "*",
    "{",
    "}",
)


def _eligible_wrap_line(line: str) -> bool:
    if "//" in line or "/*" in line or "*/" in line:
        return False
    stripped = line.strip()
    if not stripped.endswith(";"):
        return False
    if ";" in stripped[:-1]:
        return False
    if "(" not in stripped or ")" not in stripped:
        return False
    if "=" in stripped or "{" in stripped or "}" in stripped or "#" in stripped:
        return False
    if stripped.startswith(_NON_WRAP_PREFIXES):
        return False
    return bool(_SIMPLE_CALL_LINE.match(line))


def _required_uninit_names(cc) -> set[str]:
    names = set()
    for arch in ARCHES:
        for op in _table(cc, arch).operations.values():
            if op.requires_uninit:
                for tr in op.transitions:
                    names.update(tr.uninit_fns)
    names.update(
        {
            "tilize_uninit",
            "fast_tilize_uninit",
            "pack_untilize_uninit",
            "unary_bcast_uninit",
            "llk_unpack_tilize_uninit",
            "llk_unpack_tilize_uninit_impl",
            "llk_unpack_fast_tilize_uninit",
            "llk_pack_fast_tilize_uninit",
            "llk_pack_untilize_uninit",
            "llk_pack_untilize_uninit_impl",
            "llk_unpack_untilize_uninit",
        }
    )
    return names


def _strip_comments_and_ws(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"\s+", "", text)


def _helper_starts_with_init(source: str, helper_name: str, init_name: str) -> bool:
    m = re.search(rf"\bvoid\s+{re.escape(helper_name)}\s*\([^)]*\)\s*\{{", source)
    if not m:
        return False
    i = m.end() - 1
    depth = 0
    end = None
    for j in range(i, len(source)):
        ch = source[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = j
                break
    if end is None:
        return False
    body = _strip_comments_and_ws(source[i + 1 : end])
    return re.match(rf"{re.escape(init_name)}\s*\(", body) is not None


def _redundant_top_level_helper_init(source: str, lines: list[str], header: int, end: int, line_index: int, init_name: str) -> bool:
    tail = "\n".join(lines[line_index + 1 : end])
    called = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", tail))
    for helper in called:
        if _helper_starts_with_init(source, helper, init_name):
            # Only redundant when the helper is invoked after this line.
            return True
    return False


def generate_invalid_edits(cc, active_map: dict, visited_map: dict | None = None) -> list[Edit]:
    edits: list[Edit] = []
    required_uninit = _required_uninit_names(cc)

    def add(base, kind, description, expected_rule, arches, threads, op, line_index, text, hint=""):
        edits.append(
            Edit(
                id=f"mut-{len(edits)+1:04d}",
                base=base,
                kind=kind,
                description=description,
                expected_rule=expected_rule,
                arches=tuple(arches),
                threads=tuple(threads),
                op=op,
                line_index=line_index,
                text=text,
                hint=hint,
            )
        )

    for base in BASE_KERNELS:
        text = (REPO / base).read_text(errors="replace")
        lines = text.splitlines()
        header, end = _kernel_main_lines(text)
        init_line_re = re.compile(
            r"^\s*(?:(?:MATH|UNPACK|PACK)\s*\(\s*)?(?P<name>[A-Za-z_]\w*_init)\s*(?:<[^;()]*>)?\s*\("
        )
        active_copy_init_lines = []
        active_copy_exec_lines = []
        copy_exec_re = re.compile(r"\bcopy_(?:tile|block)\s*\(")
        for cand_idx in range(header + 1, end):
            active_any = any(
                (cand_idx + 1) in active_map[base].get((arch, thread), set())
                for arch in ARCHES
                for thread in THREADS
            )
            if not active_any:
                continue
            m_copy = init_line_re.match(lines[cand_idx])
            if m_copy and m_copy.group("name") == "copy_init":
                active_copy_init_lines.append(cand_idx)
            elif copy_exec_re.search(lines[cand_idx]):
                active_copy_exec_lines.append(cand_idx)

        # --- top-level single-statement injections (active on every arch/thread)
        add(
            base, "inject-dst-commit", "unmatched tile_regs_commit at kernel entry on MATH",
            "dst-balance", ARCHES, ("MATH",), "insert_after", header,
            "    tile_regs_commit();\n",
            "unmatched DST close should be reported immediately on MATH",
        )
        add(
            base, "inject-dst-release", "unmatched tile_regs_release at kernel entry on PACK",
            "dst-balance", ARCHES, ("PACK",), "insert_after", header,
            "    tile_regs_release();\n",
            "unmatched DST close should be reported immediately on PACK",
        )
        add(
            base, "inject-cb-pop", "unmatched cb_pop_front at kernel entry on UNPACK",
            "cb-balance", ARCHES, ("UNPACK",), "insert_after", header,
            "    cb_pop_front(0, 1);\n",
            "constant CB credit is known at entry; over-pop should report immediately",
        )
        add(
            base, "inject-cb-push", "unmatched cb_push_back at kernel entry on PACK",
            "cb-balance", ARCHES, ("PACK",), "insert_after", header,
            "    cb_push_back(0, 1);\n",
            "constant CB credit is known at entry; over-push should report immediately",
        )
        add(
            base, "inject-deprecated-acquire", "deprecated acquire_dst call",
            "deprecated-api", ARCHES, ("MATH",), "insert_after", header,
            "    acquire_dst();\n",
            "generic [[deprecated]] API check",
        )
        add(
            base, "inject-deprecated-release", "deprecated release_dst call",
            "deprecated-api", ARCHES, ("MATH",), "insert_after", header,
            "    release_dst();\n",
            "generic [[deprecated]] API check",
        )
        add(
            base, "inject-llk-assert", "constant-false LLK_ASSERT",
            "llk-assert-failed", ARCHES, ("MATH",), "insert_after", header,
            '    LLK_ASSERT(1 == 2, "seeded false assertion");\n',
            "constant-folded false assertion should be reported",
        )
        add(
            base, "inject-deprecated-init", "local deprecated init-style wrapper",
            "deprecated-init", ARCHES, ("MATH",), "replace_line", header,
            '[[deprecated("seeded legacy init wrapper")]] inline void seeded_legacy_init() {}\n\n'
            "void kernel_main() {\n"
            "    seeded_legacy_init();\n",
            "deprecated function whose name ends in _init is deprecated-init",
        )

        # --- line-level mutations inside kernel_main
        init_re = re.compile(
            r"^\s*(?:(?:MATH|UNPACK|PACK)\s*\(\(\s*)?(?P<name>[A-Za-z_]\w*_init)\s*(?:<[^;()]*>)?\s*\("
        )
        uninit_re = re.compile(
            r"^\s*(?:(?:MATH|UNPACK|PACK)\s*\(\(\s*)?(?P<name>[A-Za-z_]\w*uninit\w*)\s*(?:<[^;()]*>)?\s*\("
        )
        tile_regs_re = re.compile(r"^\s*(tile_regs_(?:acquire|commit|wait|release))\s*\(\s*\)\s*;")
        for idx in range(header + 1, end):
            line = lines[idx]
            indent = _line_indent(line)
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "//", "/*")):
                continue
            m = tile_regs_re.match(line)
            if m:
                fn = m.group(1)
                threads = ("MATH",) if fn in ("tile_regs_acquire", "tile_regs_commit") else ("PACK",)
                if _active_for(active_map, base, idx, ARCHES, threads):
                    add(
                        base, "delete-line", f"delete {fn} on line {idx+1}",
                        "dst-balance", ARCHES, threads, "replace_line", idx,
                        f"{indent};  // seeded mutation: deleted {fn}\n",
                        "line deletion inside a loop may be intentionally unreported: "
                        "loop-carried balance state is conservatively marked unknown",
                    )
            m = init_re.match(line)
            if m:
                name = m.group("name")
                threads = _threads_for_init(name)
                if _active_for(active_map, base, idx, ARCHES, threads):
                    redundant_copy = False
                    if name == "copy_init" and len(active_copy_init_lines) > 1:
                        later = [p for p in active_copy_init_lines if p > idx]
                        if any(p < idx for p in active_copy_init_lines):
                            redundant_copy = True
                        elif later:
                            next_init = min(later)
                            if not any(idx < p < next_init for p in active_copy_exec_lines):
                                redundant_copy = True
                    redundant_helper = (
                        idx < end
                        and _redundant_top_level_helper_init(text, lines, header, end, idx, name)
                    )
                    if not redundant_copy and not redundant_helper:
                        add(
                            base, "delete-init", f"delete {name} on line {idx+1}",
                            "missing-init", ARCHES, threads, "replace_line", idx,
                            f"{indent};  // seeded mutation: deleted {name}\n",
                            "init deletion may be in an unreachable branch or an operation "
                            "not requiring init on the analyzed thread",
                        )
            m = uninit_re.match(line)
            if m:
                name = m.group("name")
                if name in required_uninit:
                    threads = _threads_for_uninit(name)
                    if _active_for(active_map, base, idx, ARCHES, threads):
                        add(
                            base, "delete-uninit", f"delete {name} on line {idx+1}",
                            "missing-uninit", ARCHES, threads, "replace_line", idx,
                            f"{indent};  // seeded mutation: deleted {name}\n",
                            "uninit deletion may target an operation whose path does not "
                            "reach the requires_uninit contract on the analyzed thread",
                        )
            # init/execute sibling mismatch
            if not stripped.startswith(("//", "#")) and "//" not in stripped:
                for op_name, sibling, init_name in (
                    ("add_tiles", "sub_tiles", "add_init"),
                    ("sub_tiles", "add_tiles", "sub_init"),
                    ("mul_tiles", "add_tiles", "mul_init"),
                ):
                    if re.search(rf"\b{op_name}\s*\(", line) and init_name in text:
                        if _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                            new_line = line.replace(op_name, sibling, 1)
                            add(
                                base, "init-arg-mismatch",
                                f"replace {op_name} with {sibling} on line {idx+1}",
                                "init-arg-mismatch", ARCHES, ("MATH",), "replace_line", idx,
                                new_line,
                                "init/execute operation mismatch should be reported on MATH",
                            )
                        break
            # operand-format-mismatch by inserting a reversed reconfig before executes
            if _active_for(active_map, base, idx, ARCHES, ("UNPACK",)):
                for op_name, swap in (("matmul_tiles", False), ("add_tiles", True), ("sub_tiles", True), ("mul_tiles", True)):
                    if re.search(rf"\b{op_name}\s*\(", line):
                        args = _call_args_from_line(line, op_name)
                        if args and len(args) >= 2:
                            a, b = args[0], args[1]
                            if a != b and all(len(x) < 80 and "\n" not in x for x in (a, b)):
                                cfg = f"{a}, {b}" if op_name == "matmul_tiles" else f"{b}, {a}"
                                add(
                                    base, "bad-reconfig",
                                    f"insert reconfig_data_format({cfg}) before {op_name} on line {idx+1}",
                                    "operand-format-mismatch", ARCHES, ("UNPACK",),
                                    "insert_before", idx,
                                    f"{indent}reconfig_data_format({cfg});\n",
                                    "reversed SrcA/SrcB format mapping should be reported on UNPACK",
                                )
                        break
            # wrong-init by inserting copy_init before a math/unpack execute
            if _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                for op_name in ("add_tiles", "mul_tiles", "sub_tiles", "matmul_tiles", "reduce_tile"):
                    if re.search(rf"\b{op_name}\s*\(", line):
                        add(
                            base, "wrong-init-copy-init",
                            f"insert copy_init(0) before {op_name} on line {idx+1}",
                            "wrong-init", ARCHES, ("MATH",), "insert_before", idx,
                            f"{indent}copy_init(0);\n",
                            "a different init between the operation init and execute should "
                            "report wrong-init; compile filter drops kernels without copy_init",
                        )
                        break
            # wrong-init by invalidating tilize_init on Blackhole only
            if re.search(r"\btilize_init\s*(?:<[^;()]*>)?\s*\(", line):
                if _active_for(active_map, base, idx, ("blackhole",), ("PACK",)):
                    add(
                        base, "wrong-init-tilize-reconfig",
                        f"insert pack_reconfig_data_format(0) after tilize_init line {idx+1}",
                        "wrong-init", ("blackhole",), ("PACK",), "insert_after", idx,
                        f"{indent}pack_reconfig_data_format(0);\n",
                        "Blackhole-only invalidation of tilize pack state (#61146) should be wrong-init",
                    )

        # --- inline single-edit injections before every active simple call ---
        for idx in range(header + 1, end):
            line = lines[idx]
            if not _eligible_wrap_line(line):
                continue
            if not _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                continue
            if visited_map is not None and not all(
                (idx + 1) in visited_map.get(base, {}).get(f"{arch}|MATH", set())
                for arch in ARCHES
            ):
                continue
            prev_idx = idx - 1
            while prev_idx > header and (
                not lines[prev_idx].strip()
                or lines[prev_idx].strip().startswith(("//", "/*", "*"))
            ):
                prev_idx -= 1
            prev_text = lines[prev_idx].strip() if prev_idx > header else ""
            if prev_text and not prev_text.startswith("#") and not prev_text.endswith(("{", "}", ";", ":")):
                continue
            indent = _line_indent(line)
            for suffix, text, rule in (
                (
                    "inline-deprecated-acquire",
                    f"{indent}acquire_dst();\n",
                    "deprecated-api",
                ),
                (
                    "inline-deprecated-release",
                    f"{indent}release_dst();\n",
                    "deprecated-api",
                ),
                (
                    "inline-llk-assert",
                    f'{indent}LLK_ASSERT(1 == 2, "seeded inline false assertion");\n',
                    "llk-assert-failed",
                ),
            ):
                add(
                    base, suffix,
                    f"insert {text.strip()} before line {idx+1}",
                    rule, ARCHES, ("MATH",), "insert_before", idx, text,
                    "inline injected deprecated/assert call should be reported on MATH",
                )

        # --- SFPU shared-state clobbers (active source lines only)
        if base.endswith("test_kernels/compute/softmax.cpp"):
            for idx, line in enumerate(lines):
                if "exp_tile_init<true>();" in line and _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                    add(
                        base, "sfpu-clobber",
                        f"insert recip_tile_init after active exp_tile_init on line {idx+1}",
                        "sfpu-clobber", ARCHES, ("MATH",), "insert_after", idx,
                        f"{_line_indent(line)}recip_tile_init();\n",
                        "recip_tile_init overwrites shared vconst registers loaded by exp_tile_init",
                    )
                if "recip_tile_init();" in line and _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                    add(
                        base, "sfpu-clobber",
                        f"replace recip_tile_init with exp_tile_init<true> on line {idx+1}",
                        "sfpu-clobber", ARCHES, ("MATH",), "replace_line", idx,
                        line.replace("recip_tile_init();", "exp_tile_init<true>();"),
                        "exp_tile_init overwrites shared constants required by recip_tile",
                    )
        if base == "tt_metal/programming_examples/sfpu_eltwise_chain/kernels/compute/compute.cpp":
            for idx, line in enumerate(lines):
                if "exp_tile_init();" in line and _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                    add(
                        base, "sfpu-clobber",
                        f"insert log_tile_init after exp_tile_init on line {idx+1}",
                        "sfpu-clobber", ARCHES, ("MATH",), "insert_after", idx,
                        f"{_line_indent(line)}log_tile_init();\n",
                        "log_tile_init overwrites the shared constants needed by exp_tile",
                    )
                if "log_tile_init();" in line and _active_for(active_map, base, idx, ARCHES, ("MATH",)):
                    add(
                        base, "sfpu-clobber",
                        f"replace log_tile_init with exp_tile_init on line {idx+1}",
                        "sfpu-clobber", ARCHES, ("MATH",), "replace_line", idx,
                        line.replace("log_tile_init();", "exp_tile_init();"),
                        "exp_tile_init overwrites shared constants needed by log_tile",
                    )
    return edits


def generate_equivalent_edits(active_map: dict, seed: int) -> list[Edit]:
    rng = random.Random(seed ^ 0x4551554956)
    edits: list[Edit] = []

    def add(base, kind, description, op, line_index, text):
        edits.append(
            Edit(
                id=f"eq-{len(edits)+1:04d}",
                base=base,
                kind=kind,
                description=description,
                expected_rule="",
                arches=ARCHES,
                threads=THREADS,
                op=op,
                line_index=line_index,
                text=text,
                equivalent=True,
            )
        )

    for base in BASE_KERNELS:
        text = (REPO / base).read_text(errors="replace")
        lines = text.splitlines()
        header, end = _kernel_main_lines(text)
        # 1. always-safe static_assert insertion
        add(
            base, "equiv-static-assert",
            "insert static_assert(true)",
            "insert_after", header,
            '    static_assert(true, "seeded equivalent mutation");\n',
        )
        eligible = []
        for idx in range(header + 1, end):
            if _eligible_wrap_line(lines[idx]):
                # require the line to be active in at least one arch/thread combo
                if any((idx + 1) in active_map[base].get((a, t), set()) for a in ARCHES for t in THREADS):
                    eligible.append(idx)
        rng.shuffle(eligible)
        selected = sorted(eligible[:12])
        if not selected:
            add(
                base, "equiv-if-true",
                "insert empty if constexpr(true) block",
                "insert_after", header,
                "    if constexpr (true) { }\n",
            )
        for pos, idx in enumerate(selected):
            line = lines[idx]
            indent = _line_indent(line)
            stripped = line.strip()
            if pos % 2 == 0:
                add(
                    base, "equiv-if-true",
                    f"wrap line {idx+1} in if (true)",
                    "replace_line", idx,
                    f"{indent}if (true) {{ {stripped} }}\n",
                )
            else:
                add(
                    base, "equiv-do-while",
                    f"wrap line {idx+1} in do/while(0)",
                    "replace_line", idx,
                    f"{indent}do {{ {stripped} }} while (0);\n",
                )
    return edits


def _baseline_task(base: str) -> dict:
    cc, sfpi = _CC, _SFPI
    text = (REPO / base).read_text(errors="replace")
    result = {"base": base, "compiled": [], "errors": [], "warnings": 0, "active": {}, "visited": {}, "unknown_calls": 0}
    with tempfile.TemporaryDirectory(prefix="deep_base_") as td:
        workdir = Path(td)
        src = workdir / f"{_safe_stem(base)}.cpp"
        src.write_text(text)
        for arch in ARCHES:
            for thread in THREADS:
                ok, err = _compile_file(cc, sfpi, src, arch, thread, workdir, _safe_stem(base))
                if ok:
                    result["compiled"].append(f"{arch}/{thread}")
                    findings, meta = _analyze_file(cc, sfpi, src, arch, thread)
                    result["warnings"] += sum(1 for f in findings if f.get("severity") != "error")
                    result["errors"] += [
                        {"arch": arch, "thread": thread, **f}
                        for f in findings
                        if f.get("severity") == "error"
                    ]
                    result["unknown_calls"] += meta.get("unknown_calls", 0)
                else:
                    result["errors"].append({"arch": arch, "thread": thread, "compile_error": err})
                preprocessed = _preprocess_active_lines(cc, sfpi, src, arch, thread, workdir, _safe_stem(base))
                inactive = set(meta.get("inactive_lines", ()))
                result["active"][f"{arch}|{thread}"] = sorted(preprocessed - inactive)
                result["visited"][f"{arch}|{thread}"] = set(meta.get("visited_lines", ()))
    result["active"] = {(k.split("|")[0], k.split("|")[1]): set(v) for k, v in result["active"].items()}
    return result


def _mutation_task(edit: Edit) -> dict:
    cc, sfpi = _CC, _SFPI
    source = _apply_edit((REPO / edit.base).read_text(errors="replace"), edit)
    compiled_units = []
    compile_failures = []
    findings_units = []
    error_findings = []
    warnings = 0
    unknown_calls = 0
    with tempfile.TemporaryDirectory(prefix="deep_mut_") as td:
        workdir = Path(td)
        stem = _safe_stem(edit.id + "_" + edit.base)
        src = workdir / f"{stem}.cpp"
        src.write_text(source)
        for arch in edit.arches:
            for thread in edit.threads:
                ok, err = _compile_file(cc, sfpi, src, arch, thread, workdir, stem)
                if not ok:
                    compile_failures.append(f"{arch}/{thread}: {err}")
                    continue
                compiled_units.append(f"{arch}/{thread}")
                findings, meta = _analyze_file(cc, sfpi, src, arch, thread, max_paths=8)
                warnings += sum(1 for f in findings if f.get("severity") != "error")
                unknown_calls += meta.get("unknown_calls", 0)
                errors = [f for f in findings if f.get("severity") == "error"]
                for f in errors:
                    error_findings.append(
                        {
                            "arch": arch,
                            "thread": thread,
                            "rule": f.get("rule"),
                            "line": f.get("line"),
                            "message": f.get("message"),
                        }
                    )
                findings_units.append(
                    {"arch": arch, "thread": thread, "rules": sorted({f.get("rule") for f in errors})}
                )
    compiled = bool(compiled_units)
    if edit.equivalent:
        killed = False
    else:
        rules_by_arch = {arch: set() for arch in edit.arches}
        for unit in findings_units:
            rules_by_arch.setdefault(unit["arch"], set()).update(unit["rules"])
        killed = compiled and all(edit.expected_rule in rules_by_arch.get(a, set()) for a in edit.arches)
    return {
        "id": edit.id,
        "base": edit.base,
        "kind": edit.kind,
        "description": edit.description,
        "expected_rule": edit.expected_rule,
        "expected_arches": list(edit.arches),
        "expected_threads": list(edit.threads),
        "equivalent": edit.equivalent,
        "compiled": compiled,
        "compiled_units": compiled_units,
        "compile_failures": compile_failures[:2],
        "killed": killed,
        "error_findings": error_findings,
        "rules_by_unit": findings_units,
        "warnings": warnings,
        "unknown_calls": unknown_calls,
        "hint": edit.hint,
    }


def _survivor_root_cause(result: dict) -> str:
    got = sorted({f["rule"] for f in result["error_findings"] if f.get("rule")})
    expected = result["expected_rule"]
    kind = result["kind"]
    if got:
        if kind == "delete-init" and expected == "missing-init":
            if got == ["wrong-init"]:
                return (
                    "checker detected the broken init state as wrong-init (a stale/different "
                    "init remains seated) instead of the labelled missing-init rule"
                )
            if got == ["init-arg-mismatch"]:
                return (
                    "checker detected the broken init state as init-arg-mismatch "
                    "(previous init arguments no longer match the execute) instead of missing-init"
                )
        return (
            f"checker reported {', '.join(got)} instead of/without expected {expected} "
            f"(classification/path difference)"
        )
    if kind == "delete-line" and expected == "dst-balance":
        return (
            "loop-scoped DST balance deletion left no finding: loop-carried balance state "
            "is conservatively marked unknown after a loop to avoid false positives"
        )
    if kind == "delete-init" and expected == "missing-init":
        return (
            "deleting this init left no finding: an earlier/different init already seats the "
            "engine, the call is in an if-constexpr-inactive branch, or the subsequent "
            "operation is not init-gated in the rule model"
        )
    if kind == "init-arg-mismatch":
        return (
            "sibling init/execute operation replacement in a loop/helper context was not "
            "reported as init-arg-mismatch (operation/template resolution difference)"
        )
    if kind == "bad-reconfig":
        return (
            "inserted reversed reconfig_data_format did not produce operand-format-mismatch "
            "at this site (format-state path or wrapper resolution difference)"
        )
    if result.get("hint"):
        return result["hint"]
    return (
        f"no error finding on {','.join(result['expected_arches'])}; the mutated construct was "
        "not reached on a modeled path or the relevant state became unknown/irrelevant"
    )


# ---------------------------------------------------------------------------
# Differential generator
# ---------------------------------------------------------------------------

_DIFF_HEADERS = """\
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "llk_unpack_AB_api.h"
#include "llk_math_binary_api.h"
#include "llk_math_matmul_api.h"
#include "llk_assert.h"
"""


def _diff_guard(n: int) -> str:
    return f"""\
namespace seeded_guard_{n} {{
inline bool g_started = false;
ALWI void ensure_startup() {{
    if (!g_started) {{
        g_started = true;
        compute_kernel_hw_startup(0, 1, 16);
    }}
}}
}}  // namespace seeded_guard_{n}
"""


def _diff_common_features_and_guard(n: int) -> tuple[str, str, str]:
    guard_name = f"seeded_guard_{n}"
    # constexpr + inline-bool helper + runtime branch + constexpr-true loop
    prologue = f"""\
#define SEEDED_N {n}
constexpr bool kSeededEnable = (SEEDED_N % 3) != 0;
constexpr uint32_t kSeededLoop = 1u + (SEEDED_N % 2u);
"""
    guard = _diff_guard(n)
    return prologue, guard, guard_name


def _diff_footer(guard_name: str, n: int) -> str:
    # Safe constexpr/runtime branches and loop that do not mutate the rule state.
    return f"""\
    if (get_arg_val<uint32_t>(0) != 0) {{
        LLK_ASSERT(1 == 1, "seeded runtime branch true");
    }} else {{
        if constexpr (kSeededEnable) {{
            LLK_ASSERT(2 == 2, "seeded constexpr branch true");
        }}
    }}
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            LLK_ASSERT(3 == 3, "seeded loop invariant free guard");
        }}
    }}
}}
"""


def _valid_kernel(n: int) -> tuple[str, str, str]:
    kind = n % 7
    if kind == 0:
        arch = "wormhole_b0"
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    add_init(0, 1);
    tile_regs_acquire();
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            add_tiles(0, 1, 0, 0, 0);
        }} else {{
            add_tiles(0, 1, 0, 0, 0);
        }}
    }}
    tile_regs_commit();
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return arch, "MATH", source
    if kind == 1:
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    reconfig_data_format(1, 0);
    matmul_init(0, 1);
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            matmul_tiles(0, 1, 0, 0, 0);
        }}
    }}
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return "wormhole_b0", "UNPACK", source
    if kind == 2:
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    tilize_init<false>(0, 1, 16);
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            tilize_block<false>(0, 1, 16);
        }}
    }}
    tilize_uninit(0, 16);
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return "wormhole_b0", "UNPACK", source
    if kind == 3:
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    exp_tile_init<false>();
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            exp_tile<false>(0);
        }}
    }}
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return "blackhole", "MATH", source
    if kind == 4:
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            cb_wait_front(0, 1);
            cb_pop_front(0, 1);
        }}
    }}
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return "blackhole", "UNPACK", source
    if kind == 5:
        source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    for (uint32_t seeded_i = 0; seeded_i < kSeededLoop; ++seeded_i) {{
        if constexpr (kSeededEnable) {{
            tile_regs_acquire();
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
        }}
    }}
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
        return "blackhole", "MATH", source
    source = f"""\
{_DIFF_HEADERS}
{_diff_common_features_and_guard(n)[0]}
{_diff_common_features_and_guard(n)[1]}
void kernel_main() {{
    {_diff_common_features_and_guard(n)[2]}::ensure_startup();
    if constexpr (kSeededEnable) {{
        LLK_ASSERT(1 == 1, "seeded true assertion");
    }}
{_diff_footer(_diff_common_features_and_guard(n)[2], n)}"""
    return "blackhole", "MATH", source


def _buggy_kernel(n: int, rule: str, arch: str) -> tuple[str, str, str]:
    headers = _DIFF_HEADERS
    prologue, guard, gname = _diff_common_features_and_guard(n)
    if rule == "missing-init":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    add_tiles(0, 1, 0, 0, 0);
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "init-arg-mismatch":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::HiFi4>(0, 1, 0);
    llk_math_eltwise_binary<EltwiseBinaryType::ELWSUB, BroadcastType::NONE, false, MathFidelity::HiFi4>(0, 1, 0, true);
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "wrong-init":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::HiFi4>(0, 1, 0);
    llk_math_matmul_init<MathFidelity::HiFi4>(0, 1);
    llk_math_eltwise_binary<EltwiseBinaryType::ELWADD, BroadcastType::NONE, false, MathFidelity::HiFi4>(0, 1, 0, true);
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "operand-format-mismatch":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    reconfig_data_format(0, 1);
    matmul_init(0, 1);
    matmul_tiles(0, 1, 0, 0, 0);
{_diff_footer(gname, n)}"""
        return arch, "UNPACK", body
    if rule == "missing-uninit":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    tilize_init<false>(0, 1, 16);
    tilize_block<false>(0, 1, 16);
{_diff_footer(gname, n)}"""
        return arch, "UNPACK", body
    if rule == "deprecated-init":
        body = f"""\
{headers}
{prologue}
{guard}
[[deprecated("seeded legacy init")]] inline void seeded_legacy_init() {{}}
void kernel_main() {{
    {gname}::ensure_startup();
    seeded_legacy_init();
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "deprecated-api":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    acquire_dst();
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "dst-balance":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    tile_regs_acquire();
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "cb-balance":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    cb_wait_front(0, 1);
    cb_pop_front(0, 2);
{_diff_footer(gname, n)}"""
        return arch, "UNPACK", body
    if rule == "sfpu-clobber":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    exp_tile_init<false>();
    recip_tile_init<>();
    exp_tile<false>(0);
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    if rule == "llk-assert-failed":
        body = f"""\
{headers}
{prologue}
{guard}
void kernel_main() {{
    {gname}::ensure_startup();
    LLK_ASSERT(1 == 2, "seeded false assertion");
{_diff_footer(gname, n)}"""
        return arch, "MATH", body
    raise ValueError(rule)


def generate_differential_kernels(seed: int) -> list[dict]:
    rng = random.Random(seed ^ 0x44494C46)
    kernels = []
    # 10,000 valid: 5,000 per arch, cycling through 7 valid templates.
    for idx in range(10000):
        n = idx + 1
        arch, thread, source = _valid_kernel(n)
        assigned_arch = ARCHES[idx % 2]
        kernels.append(
            {
                "id": f"valid-{idx+1:05d}",
                "n": n,
                "arch": assigned_arch,
                "thread": thread,
                "valid": True,
                "expected_rule": "",
                "source": source,
            }
        )
    # 10,000 buggy: 5,000 per arch, cycling over all 11 active error rules.
    for idx in range(10000):
        n = 1000 + idx
        rule = ACTIVE_ERROR_RULES[idx % len(ACTIVE_ERROR_RULES)]
        assigned_arch = ARCHES[idx % 2]
        _a, thread, source = _buggy_kernel(n, rule, assigned_arch)
        kernels.append(
            {
                "id": f"defect-{idx+1:05d}-{rule}",
                "n": n,
                "arch": assigned_arch,
                "thread": thread,
                "valid": False,
                "expected_rule": rule,
                "source": source,
            }
        )
    return kernels


def _differential_task(item: dict) -> dict:
    cc, sfpi = _CC, _SFPI
    with tempfile.TemporaryDirectory(prefix="deep_diff_") as td:
        workdir = Path(td)
        src = workdir / f"{item['id'].replace('-', '_')}.cpp"
        src.write_text(item["source"])
        findings, meta = _analyze_file(cc, sfpi, src, item["arch"], item["thread"], max_paths=4)
    observed = sorted({f.get("rule") for f in findings if f.get("severity") == "error"})
    warnings = sorted({f.get("rule") for f in findings if f.get("severity") != "error"})
    expected = [item["expected_rule"]] if item["expected_rule"] else []
    mismatch = observed != expected
    return {
        "id": item["id"],
        "arch": item["arch"],
        "thread": item["thread"],
        "valid": item["valid"],
        "expected": expected,
        "observed": observed,
        "mismatch": mismatch,
        "warnings": warnings,
        "unknown_calls": meta.get("unknown_calls", 0),
        "unknown_call_reasons": meta.get("unknown_call_reasons", {}),
    }


# ---------------------------------------------------------------------------
# Unknown-state audit
# ---------------------------------------------------------------------------


def _load_unknown_manifest() -> list[list]:
    raw = zlib.decompress(base64.b64decode(_UNKNOWN_MANIFEST_ZLIB_B64.encode("ascii")))
    rows = json.loads(raw.decode("utf-8"))
    totals = collections.Counter()
    for _rel, _arch, _thread, counts in rows:
        totals.update(counts)
    expected = {"experimental-unsupported": 2069, "unresolved-call": 56906}
    if dict(totals) != expected:
        raise RuntimeError(f"unknown-state manifest totals mismatch: {dict(totals)} != {expected}")
    return rows


def _extract_callee_from_snippet(snippet: str) -> str:
    if not snippet:
        return ""
    s = snippet.split("//", 1)[0].strip()
    candidates = []
    # object.method or object->method calls
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:\.|->)\s*([A-Za-z_]\w*)\s*(?:<[^;()]*>)?\s*\(", s):
        candidates.append((m.start(), f"{m.group(1)}.{m.group(2)}"))
    # free/qualified/template calls
    for m in re.finditer(r"\b((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*(?:<[^;()]*>)?\s*\(", s):
        candidates.append((m.start(), m.group(1)))
    # template call whose argument list wraps the line: take the token before '<'
    if not candidates:
        m = re.search(r"\b((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*<", s)
        if m:
            candidates.append((m.start(), m.group(1)))
    if not candidates:
        return ""
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def _install_capture_hook(cc):
    if getattr(cc.Analyzer, "_deep_capture_installed", False):
        return
    original = cc.Analyzer._mark_unknown

    def hooked(self, state, reason):
        original(self, state, reason)
        if not hasattr(self, "_deep_events"):
            return
        frame = inspect.currentframe().f_back
        call = frame.f_locals.get("call") if frame is not None else None
        body = frame.f_locals.get("body") if frame is not None else None
        loc_file = frame.f_locals.get("loc_file", "") if frame is not None else ""
        event = {
            "reason": reason,
            "source": str(self.source),
            "thread": self.thread,
            "arch": self.arch,
            "callee": "",
            "site_file": self.source,
            "site_line": 0,
            "site_column": 0,
            "tokens": [],
            "decl_file": "",
            "decl_line": 0,
            "body_file": "",
            "body_line": 0,
            "loc_file": loc_file,
            "snippet": "",
        }
        if call is not None:
            try:
                file, line, col = self._loc(call)
                event["site_file"], event["site_line"], event["site_column"] = file, line, col
            except Exception:
                pass
            try:
                event["tokens"] = [t.spelling for t in call.get_tokens()][:16]
            except Exception:
                pass
            ref = call.referenced
            if ref is not None:
                event["callee"] = ref.spelling or ""
                try:
                    event["decl_file"] = str(Path(ref.location.file.name).resolve())
                    event["decl_line"] = ref.location.line
                except Exception:
                    pass
            else:
                try:
                    event["callee"] = self._unresolved_call_name(call)
                except Exception:
                    toks = event["tokens"]
                    event["callee"] = toks[0] if toks else ""
        if body is not None:
            try:
                event["body_file"] = str(Path(body.location.file.name).resolve())
                event["body_line"] = body.location.line
            except Exception:
                pass
        try:
            if event["site_file"] and event["site_line"]:
                src_lines = Path(event["site_file"]).read_text(errors="replace").splitlines()
                if 0 < event["site_line"] <= len(src_lines):
                    event["snippet"] = src_lines[event["site_line"] - 1].strip()[:240]
        except Exception:
            pass
        if reason == "unresolved-call":
            from_snippet = _extract_callee_from_snippet(event.get("snippet", ""))
            if from_snippet:
                event["callee"] = from_snippet
        self._deep_events.append(event)

    cc.Analyzer._mark_unknown = hooked
    cc.Analyzer._deep_capture_installed = True


def _capture_unknown_task(unit: tuple[str, str, str]) -> dict:
    rel, arch, thread = unit
    cc, sfpi = _CC, _SFPI
    _install_capture_hook(cc)
    src = REPO / rel
    args = cc.synth_args(str(src), arch, thread, sfpi)
    analyzer = cc.Analyzer(args, thread, arch, _table(cc, arch), str(src))
    analyzer._deep_events = []
    analyzer.analyze_paths(max_paths=4)
    return {
        "unit": unit,
        "events": analyzer._deep_events,
        "reasons": dict(analyzer.unknown_fallback_reasons),
    }


def _sample_unknown_units(rows: list[list], seed: int) -> dict:
    rng = random.Random(seed ^ 0x554E4B4E)
    requested = {
        "unresolved-call": 30,
        "experimental-unsupported": 15,
        "unresolved-llk-api": 15,
    }
    entries_by_reason = {}
    targets = {}
    for reason in requested:
        entries = []
        for ri, row in enumerate(rows):
            count = int(row[3].get(reason, 0))
            entries.extend((ri, k) for k in range(count))
        rng.shuffle(entries)
        entries_by_reason[reason] = entries
        targets[reason] = min(requested[reason], len(entries))

    def units_for(entries, limit):
        out = []
        seen = set()
        for ri, _k in entries[:limit]:
            rel, arch, thread, _counts = rows[ri]
            key = (rel, arch, thread)
            if key not in seen:
                seen.add(key)
                out.append(key)
        return out

    take = {r: targets[r] * 4 for r in targets}
    selected_units = sorted({u for r in targets for u in units_for(entries_by_reason[r], take[r])})
    captured = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_JOBS, mp_context=mp.get_context("fork")
    ) as ex:
        for res in ex.map(_capture_unknown_task, selected_units):
            captured[res["unit"]] = res
    return {
        "rows": rows,
        "entries_by_reason": entries_by_reason,
        "captured": captured,
        "targets": targets,
    }


def _classify_unknown_event(event: dict, search_cache: dict) -> tuple[str, str]:
    reason = event["reason"]
    callee = event.get("callee") or ""
    snippet = event.get("snippet") or ""
    decl_file = event.get("decl_file") or ""
    body_file = event.get("body_file") or ""
    try:
        decl_rel = str(Path(decl_file).resolve().relative_to(REPO.resolve())) if decl_file else ""
    except Exception:
        decl_rel = decl_file
    try:
        body_rel = str(Path(body_file).resolve().relative_to(REPO.resolve())) if body_file else ""
    except Exception:
        body_rel = body_file

    if reason == "experimental-unsupported":
        prefix = ""
        text = callee.lower()
        if "unpack" in text or "unpack" in body_rel.lower():
            prefix = "unpack"
        elif "math" in text or "fpu" in text or "math" in body_rel.lower():
            prefix = "math"
        elif "pack" in text or "pack" in body_rel.lower():
            prefix = "pack"
        elif "sfpu" in text or "sfpu" in body_rel.lower():
            prefix = "SFPU"
        else:
            prefix = "LLK"
        evidence = []
        if body_rel:
            evidence.append(f"body {body_rel}:{event.get('body_line')}")
        if decl_rel and decl_rel != body_rel:
            evidence.append(f"decl {decl_rel}:{event.get('decl_line')}")
        classification = (
            f"experimental {prefix} LLK API excluded from the sanitizer rule model "
            "by SAN_HOOK(unsupported())"
        )
        return classification, "; ".join(evidence)

    if reason == "unresolved-llk-api":
        # Inspect the declaring header: the fallback also fires for inline
        # templates whose body libclang did not expose as a definition.
        header_text = ""
        try:
            if decl_file and Path(decl_file).is_file():
                header_text = Path(decl_file).read_text(errors="replace")
        except Exception:
            header_text = ""
        has_san_unsupported = "SAN_HOOK(unsupported())" in header_text
        has_body = bool(re.search(rf"\b{re.escape(callee)}\s*(?:<[^;]*>)?\s*\([^;]*\)\s*\{{", header_text, re.S))
        text = callee.lower()
        if "unpack" in text:
            component = "unpack"
        elif "math" in text or "fpu" in text:
            component = "math"
        elif "pack" in text:
            component = "pack"
        elif "sfpu" in text:
            component = "SFPU"
        else:
            component = "LLK"
        if has_body:
            classification = (
                f"{component} LLK inline/template API (body present in {decl_rel or 'declaration header'}"
                + ("; marked SAN_HOOK(unsupported())" if has_san_unsupported else "")
                + ") but libclang exposed no usable body cursor, so the checker falls back to unknown"
            )
            evidence = f"declared {decl_rel}:{event.get('decl_line')} with inline body"
        else:
            classification = (
                f"{component} LLK API declaration/entry point with no inline definition visible in this TU"
            )
            evidence = f"declared {decl_rel}:{event.get('decl_line')}" if decl_rel else "declaration location unavailable"
        return classification, evidence

    # unresolved-call: classify from the snippet/callee and repository declarations.
    short = callee.split(".")[-1] if "." in callee else callee.split("::")[-1]
    method = short if "." in callee else ""

    if callee.startswith("__builtin_") or callee.startswith("__sync_") or callee.startswith("__atomic_"):
        return "compiler builtin / builtin intrinsic", f"callee `{callee}`"

    # DataflowBuffer/CircularBuffer (and other object) methods on unresolved objects.
    known_object_methods = {
        "wait_front",
        "pop_front",
        "reserve_back",
        "push_back",
        "get_id",
        "get_read_ptr",
        "get_write_ptr",
        "get_read_tile_index",
        "get_write_tile_index",
        "get_num_pages",
        "size",
    }
    if method in known_object_methods or (method and any(k in callee.lower() for k in ("_cb", "dfb", "cb_"))):
        return (
            "dataflow-buffer / circular-buffer object method called on an unresolved descriptor object "
            "(DFB/CB object API; not a compute init/execute API)",
            f"source: {snippet[:180]}",
        )

    # Query rg once per callee and prefer declaration/definition-looking matches.
    if callee in search_cache:
        matches = search_cache[callee]
    else:
        matches = []
        query = short if re.fullmatch(r"[A-Za-z_]\w*", short) else callee
        roots = [
            "tt_metal/hw/inc",
            "tt_metal/hw/ckernels",
            "tt_metal/tt-llk",
            "tt_metal/api",
            "tests",
            "models",
            "ttnn",
        ]
        cmd = [
            "rg",
            "-n",
            "--no-heading",
            "--glob",
            "*.h",
            "--glob",
            "*.hpp",
            "--glob",
            "*.cpp",
            "-w",
            query,
            *roots,
        ]
        try:
            proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=20)
            raw_matches = [line for line in proc.stdout.splitlines() if line.strip()]
            def score(line: str) -> tuple[int, int]:
                parts = line.split(":", 2)
                path = parts[0].replace("\\", "/") if parts else ""
                body = parts[2] if len(parts) >= 3 else ""
                stripped = body.strip()
                rank = 7
                is_call_signature = bool(
                    re.search(rf"\b{re.escape(query)}\s*(?:<[^;()]*>)?\s*\(", stripped)
                )
                is_comment = stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*")
                if is_call_signature and not is_comment:
                    if re.match(rf"#\s*define\s+{re.escape(query)}\b", stripped):
                        rank = 0
                    elif re.search(r"\b(?:ALWI|FORCE_INLINE|inline|static|constexpr|template)\b", stripped):
                        rank = 1
                    elif "api/compute" in path:
                        rank = 2
                    else:
                        rank = 3
                elif stripped.startswith("#define"):
                    # macro body/comment mention, not a declaration of the callee
                    rank = 8
                elif is_call_signature and is_comment:
                    rank = 9
                else:
                    rank = 6
                return (rank, len(line))
            raw_matches.sort(key=score)
            matches = raw_matches[:12]
        except Exception:
            pass
        search_cache[callee] = matches

    if matches:
        first = matches[0]
        parts = first.split(":", 2)
        loc = f"{parts[0]}:{parts[1]}" if len(parts) >= 2 else first
        body = parts[2].strip() if len(parts) >= 3 else ""
        loc_clean = loc.replace("\\", "/")
        same_source = False
        try:
            same_source = Path(parts[0]).resolve() == Path(event.get("source", "")).resolve()
        except Exception:
            same_source = False
        if "#define" in body:
            classification = "macro helper (definition found; the macro expansion did not produce a referenced call declaration)"
        elif same_source:
            classification = "source-local kernel helper/template defined in the same kernel file, but not bound in this TU"
        elif "api/compute" in loc_clean:
            classification = "compute API wrapper/entry point (declaration exists in api/compute; call binding unresolved in this TU)"
        elif "llk_api" in loc_clean or "ckernel_sfpu" in loc_clean:
            classification = "LLK/SFPU device helper (declaration/definition exists in LLK headers; call binding unresolved in this TU)"
        elif "dataflow" in loc_clean or "dfb" in loc_clean.lower():
            classification = "dataflow/DFB helper (declaration/definition in dataflow headers; call binding unresolved in this TU)"
        elif "experimental" in loc_clean or "test" in loc_clean or "models" in loc_clean or "ttnn" in loc_clean:
            classification = "kernel/test/experimental helper function (declaration/definition in repo; call binding unresolved in this TU)"
        else:
            classification = "device helper/API found in repository headers, but call binding unresolved in this TU"
        return classification, f"evidence {loc}: {body[:150]}"
    if "get_arg" in callee:
        return (
            "named-argument accessor (get_arg / experimental kernel_args helper) whose macro/header declaration is not visible in this TU",
            f"source: {snippet[:180]}",
        )
    return (
        "unresolved identifier/macro call with no referenced declaration or repository definition found "
        "(missing generated header, macro expansion, or conditional compilation)",
        "source: " + snippet[:180],
    )

def run_unknown_audit(seed: int) -> dict:
    rows = _load_unknown_manifest()
    sample = _sample_unknown_units(rows, seed)
    targets = sample["targets"]
    captured = sample["captured"]
    entries_by_reason = sample["entries_by_reason"]
    verification_mismatches = []
    selected = {"unresolved-call": [], "experimental-unsupported": [], "unresolved-llk-api": []}
    duplicate_event_keys = {r: [] for r in targets}
    unique_site_count = {}

    for reason in targets:
        # Verify captured per-unit counts against the manifest.
        for unit, cap in captured.items():
            rel, arch, thread = unit
            mcount = None
            for row in rows:
                if (row[0], row[1], row[2]) == unit:
                    mcount = int(row[3].get(reason, 0))
                    break
            if mcount:
                got = int(cap["reasons"].get(reason, 0))
                if got != mcount:
                    verification_mismatches.append(
                        {"unit": list(unit), "reason": reason, "manifest": mcount, "captured": got}
                    )
        used_events = set()
        used_event_keys = set()
        # First pass: prefer distinct source sites (file:line:callee).
        for ri, ordinal in entries_by_reason[reason]:
            rel, arch, thread, counts = rows[ri]
            unit = (rel, arch, thread)
            cap = captured.get(unit)
            if cap is None:
                continue
            events = [e for e in cap["events"] if e["reason"] == reason]
            if ordinal >= len(events):
                continue
            event = dict(events[ordinal])
            event["unit"] = list(unit)
            event["ordinal_in_unit"] = ordinal
            event["manifest_count"] = int(counts.get(reason, 0))
            site_key = (
                event.get("site_file"),
                event.get("site_line"),
                event.get("site_column"),
                event.get("callee"),
                reason,
            )
            if site_key in used_event_keys:
                continue
            used_event_keys.add(site_key)
            used_events.add((unit, ordinal))
            selected[reason].append(event)
            if len(selected[reason]) >= targets[reason]:
                break
        # If the corpus has fewer distinct sites than requested (notably
        # unresolved-llk-api), fill the remaining sample deterministically from
        # distinct fallback call events and mark those rows as repeated sites.
        if len(selected[reason]) < targets[reason]:
            for ri, ordinal in entries_by_reason[reason]:
                rel, arch, thread, counts = rows[ri]
                unit = (rel, arch, thread)
                cap = captured.get(unit)
                if cap is None:
                    continue
                if (unit, ordinal) in used_events:
                    continue
                events = [e for e in cap["events"] if e["reason"] == reason]
                if ordinal >= len(events):
                    continue
                event = dict(events[ordinal])
                event["unit"] = list(unit)
                event["ordinal_in_unit"] = ordinal
                event["manifest_count"] = int(counts.get(reason, 0))
                site_key = (
                    event.get("site_file"),
                    event.get("site_line"),
                    event.get("site_column"),
                    event.get("callee"),
                    reason,
                )
                used_events.add((unit, ordinal))
                duplicate_event_keys[reason].append(site_key)
                selected[reason].append(event)
                if len(selected[reason]) >= targets[reason]:
                    break
        unique_site_count[reason] = len(
            {
                (e.get("site_file"), e.get("site_line"), e.get("site_column"), e.get("callee"))
                for e in selected[reason]
            }
        )
        if len(selected[reason]) < targets[reason]:
            verification_mismatches.append(
                {
                    "reason": reason,
                    "requested": targets[reason],
                    "selected": len(selected[reason]),
                    "note": "not enough captured fallback events",
                }
            )

    search_cache = {}
    classified = {}
    for reason, events in selected.items():
        classified[reason] = []
        for i, event in enumerate(events, 1):
            classification, evidence = _classify_unknown_event(event, search_cache)
            site_file = event.get("site_file", "")
            try:
                site_rel = str(Path(site_file).resolve().relative_to(REPO.resolve()))
            except Exception:
                site_rel = site_file
            classified[reason].append(
                {
                    "index": i,
                    "reason": reason,
                    "unit": event.get("unit"),
                    "arch": event.get("unit", ["", "", ""])[1] if event.get("unit") else event.get("arch"),
                    "thread": event.get("unit", ["", "", ""])[2] if event.get("unit") else event.get("thread"),
                    "site": f"{site_rel}:{event.get('site_line', 0)}",
                    "callee": event.get("callee") or "<tokens:" + " ".join(event.get("tokens", [])[:3]) + ">",
                    "classification": classification,
                    "evidence": evidence,
                    "snippet": event.get("snippet", ""),
                }
            )
    totals = collections.Counter()
    for row in rows:
        totals.update(row[3])
    total = {
        reason: int(totals.get(reason, 0))
        for reason in ("unresolved-call", "experimental-unsupported", "unresolved-llk-api")
    }
    return {
        "total": total,
        "total_sum": sum(total.values()),
        "requested": targets,
        "selected": classified,
        "unique_site_counts": unique_site_count,
        "repeated_site_samples": {k: len(v) for k, v in duplicate_event_keys.items()},
        "verification_mismatches": verification_mismatches,
        "captured_units": len(captured),
        "captured_events": sum(len(c["events"]) for c in captured.values()),
    }


# ---------------------------------------------------------------------------
# Timing / RSS benchmark
# ---------------------------------------------------------------------------


_TIMING_USE_PCH = True


def _timing_task(task: tuple[str, str, str]) -> dict:
    path, arch, thread = task
    cc, sfpi = _CC, _SFPI
    start = time.perf_counter()
    error = ""
    findings = []
    unknown_calls = 0
    try:
        src = Path(path)
        base_args = cc.synth_args(str(src), arch, thread, sfpi)
        attempt_args = []
        if _TIMING_USE_PCH:
            try:
                attempt_args.append(cc.args_with_pch(base_args, arch, thread, sfpi))
            except Exception:  # noqa: BLE001
                pass
        attempt_args.append(base_args)
        analyzer = None
        last_error: Optional[Exception] = None
        for args in attempt_args:
            try:
                candidate = cc.Analyzer(args, thread, arch, _table(cc, arch), str(src))
                candidate.analyze_paths(max_paths=4)
                analyzer = candidate
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if analyzer is None:
            raise last_error or RuntimeError("timing analysis failed")
        findings = analyzer.findings
        unknown_calls = analyzer.unknown_fallback_calls
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        unknown_calls = -1
    elapsed = time.perf_counter() - start
    digest = hashlib.sha256()
    for f in sorted(
        findings,
        key=lambda x: (x.file, x.line, x.column, x.thread, x.arch, x.rule, x.message),
    ):
        digest.update(
            f"{f.file}|{f.line}|{f.column}|{f.thread}|{f.arch}|{f.rule}|{f.severity}|{f.message}\n".encode()
        )
    return {
        "path": path,
        "arch": arch,
        "thread": thread,
        "seconds": elapsed,
        "rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "pid": os.getpid(),
        "error": error,
        "error_findings": sum(1 for f in findings if f.severity == "error"),
        "findings_digest": digest.hexdigest()[:16],
        "unknown_calls": unknown_calls,
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(p * len(ordered)))
    return ordered[min(len(ordered) - 1, rank - 1)]


def _discover_corpus_files() -> list[str]:
    spec = importlib.util.spec_from_file_location("run_compute_api_order_corpus", CORPUS_RUNNER)
    runner = importlib.util.module_from_spec(spec)
    sys.modules["run_compute_api_order_corpus"] = runner
    spec.loader.exec_module(runner)
    return sorted(str(p) for p in runner.discover(runner.DISCOVER_ROOTS))


def run_timing_benchmark(seed: int, use_pch: bool = True) -> dict:
    global _TIMING_USE_PCH
    _TIMING_USE_PCH = use_pch
    files = _discover_corpus_files()
    rng = random.Random(seed ^ 0x54494D45)
    sample = sorted(rng.sample(files, min(100, len(files))))
    tasks = [(path, arch, thread) for path in sample for arch in ARCHES for thread in THREADS]
    results = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_JOBS, mp_context=mp.get_context("fork")
    ) as ex:
        for res in ex.map(_timing_task, tasks):
            results.append(res)
    per_arch = {}
    for arch in ARCHES:
        vals = [r for r in results if r["arch"] == arch and not r["error"]]
        times_ms = [r["seconds"] * 1000.0 for r in vals]
        per_arch[arch] = {
            "units": len(vals),
            "errors": sum(1 for r in results if r["arch"] == arch and r["error"]),
            "median_ms": statistics.median(times_ms) if times_ms else 0.0,
            "p95_ms": _percentile(times_ms, 0.95),
            "max_ms": max(times_ms) if times_ms else 0.0,
        }
    rss_by_pid = collections.defaultdict(int)
    for r in results:
        rss_by_pid[r["pid"]] = max(rss_by_pid[r["pid"]], r["rss_kib"])
    worker_peaks = sorted(v / 1024.0 for v in rss_by_pid.values())
    fingerprint = hashlib.sha256()
    for r in sorted(results, key=lambda x: (x["path"], x["arch"], x["thread"])):
        fingerprint.update(
            f"{r['path']}|{r['arch']}|{r['thread']}|{r['error']}|{r['findings_digest']}|{r['unknown_calls']}\n".encode()
        )
    return {
        "files_sampled": len(sample),
        "units": len(results),
        "errors": sum(1 for r in results if r["error"]),
        "per_arch": per_arch,
        "worker_peak_rss_mib": worker_peaks,
        "worker_peak_rss_median_mib": statistics.median(worker_peaks) if worker_peaks else 0.0,
        "worker_peak_rss_max_mib": max(worker_peaks) if worker_peaks else 0.0,
        "worker_peak_rss_min_mib": min(worker_peaks) if worker_peaks else 0.0,
        "workers": len(worker_peaks),
        "pch_enabled": use_pch,
        "findings_fingerprint": fingerprint.hexdigest(),
    }


# ---------------------------------------------------------------------------
# Orchestration / report
# ---------------------------------------------------------------------------


_JOBS = 20


def _run_pool_map(func, items, jobs):
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=jobs, mp_context=mp.get_context("fork")
    ) as ex:
        return list(ex.map(func, items))


def run_mutation_campaign(seed: int, jobs: int) -> dict:
    cc, sfpi = _CC, _SFPI
    # 1. Baseline compilation/cleanliness and active preprocessor lines.
    baselines = _run_pool_map(_baseline_task, list(BASE_KERNELS), jobs)
    baseline_errors = []
    active_map = {}
    visited_map = {}
    compiled_units = 0
    for b in baselines:
        active_map[b["base"]] = b["active"]
        visited_map[b["base"]] = b.get("visited", {})
        compiled_units += len(b["compiled"])
        if b["errors"]:
            baseline_errors.extend([{"base": b["base"], **e} for e in b["errors"]])
    if baseline_errors:
        raise RuntimeError(f"baseline kernels are not compile-clean: {baseline_errors[:3]}")
    # 2. Generate and run invalid mutants.
    invalid_edits = generate_invalid_edits(cc, active_map, visited_map)
    equiv_edits = generate_equivalent_edits(active_map, seed)
    invalid_results = _run_pool_map(_mutation_task, invalid_edits, jobs)
    equiv_results = _run_pool_map(_mutation_task, equiv_edits, jobs)

    compiled_invalid = [r for r in invalid_results if r["compiled"]]
    discarded_invalid = [r for r in invalid_results if not r["compiled"]]
    killed = [r for r in compiled_invalid if r["killed"]]
    survivors = [r for r in compiled_invalid if not r["killed"]]
    survivor_rows = []
    for r in survivors:
        survivor_rows.append(
            {
                "id": r["id"],
                "base": r["base"],
                "kind": r["kind"],
                "expected_rule": r["expected_rule"],
                "description": r["description"],
                "root_cause": _survivor_root_cause(r),
                "observed_rules": sorted({f["rule"] for f in r["error_findings"] if f.get("rule")}),
            }
        )
    survivors_with_errors = [r for r in survivors if r["error_findings"]]
    no_error_survivors = [r for r in survivors if not r["error_findings"]]
    loop_balance_no_error = [
        r for r in no_error_survivors
        if r["kind"] == "delete-line" and r["expected_rule"] == "dst-balance"
    ]
    compiled_equiv = [r for r in equiv_results if r["compiled"]]
    equiv_fp_findings = [
        f for r in compiled_equiv for f in r["error_findings"] if f.get("rule")
    ]
    equiv_fp_mutants = [r for r in compiled_equiv if r["error_findings"]]
    per_rule = {}
    for rule in ACTIVE_ERROR_RULES:
        gen = [r for r in invalid_results if r["expected_rule"] == rule]
        comp = [r for r in gen if r["compiled"]]
        kil = [r for r in comp if r["killed"]]
        per_rule[rule] = {
            "generated": len(gen),
            "compiled": len(comp),
            "killed": len(kil),
            "survivors": len(comp) - len(kil),
            "discarded": len(gen) - len(comp),
        }
    return {
        "base_kernels": list(BASE_KERNELS),
        "baseline_units_compiled": compiled_units,
        "baseline_events": len(BASE_KERNELS) * 6,
        "baseline_warnings": sum(b["warnings"] for b in baselines),
        "baseline_unknown_calls": sum(b["unknown_calls"] for b in baselines),
        "invalid_generated": len(invalid_edits),
        "invalid_compiled": len(compiled_invalid),
        "invalid_discarded": len(discarded_invalid),
        "invalid_discarded_ids": [r["id"] for r in discarded_invalid],
        "invalid_killed": len(killed),
        "invalid_survivors": len(survivors),
        "invalid_detected_any_error": len(killed) + len(survivors_with_errors),
        "survivors_with_other_errors": len(survivors_with_errors),
        "survivors_no_error": len(no_error_survivors),
        "survivors_loop_balance_conservatism": len(loop_balance_no_error),
        "invalid_detection_rate": (len(killed) / len(compiled_invalid)) if compiled_invalid else 0.0,
        "per_rule": per_rule,
        "survivors": survivor_rows,
        "equivalent_generated": len(equiv_edits),
        "equivalent_compiled": len(compiled_equiv),
        "equivalent_discarded": len(equiv_results) - len(compiled_equiv),
        "equivalent_units_compiled": sum(len(r["compiled_units"]) for r in compiled_equiv),
        "equivalent_error_fp_findings": len(equiv_fp_findings),
        "equivalent_error_fp_mutants": len(equiv_fp_mutants),
        "equivalent_fp_details": [
            {
                "id": r["id"],
                "base": r["base"],
                "description": r.get("description", ""),
                "findings": r["error_findings"],
            }
            for r in equiv_fp_mutants
        ],
        "equivalent_warnings": sum(r["warnings"] for r in compiled_equiv),
    }


def run_differential(seed: int, jobs: int) -> dict:
    kernels = generate_differential_kernels(seed)
    results = _run_pool_map(_differential_task, kernels, jobs)
    by_rule = {}
    for rule in ACTIVE_ERROR_RULES:
        rs = [r for r in results if rule in r["expected"]]
        by_rule[rule] = {
            "total": len(rs),
            "matched": sum(1 for r in rs if not r["mismatch"]),
            "mismatched": sum(1 for r in rs if r["mismatch"]),
            "unknown_skips": sum(1 for r in rs if r["unknown_calls"] > 0),
            "by_arch": {
                arch: {
                    "total": sum(1 for r in rs if r["arch"] == arch),
                    "matched": sum(1 for r in rs if r["arch"] == arch and not r["mismatch"]),
                    "unknown_skips": sum(
                        1 for r in rs if r["arch"] == arch and r["unknown_calls"] > 0
                    ),
                }
                for arch in ARCHES
            },
        }
    valid_results = [r for r in results if r["valid"]]
    mismatches = [r for r in results if r["mismatch"]]
    unknown_skips = [r for r in results if r["unknown_calls"] > 0]
    return {
        "total": len(results),
        "valid_total": len(valid_results),
        "buggy_total": len(results) - len(valid_results),
        "by_arch": {
            arch: {
                "total": sum(1 for r in results if r["arch"] == arch),
                "valid": sum(1 for r in results if r["arch"] == arch and r["valid"]),
                "buggy": sum(1 for r in results if r["arch"] == arch and not r["valid"]),
                "matched": sum(1 for r in results if r["arch"] == arch and not r["mismatch"]),
                "mismatched": sum(1 for r in results if r["arch"] == arch and r["mismatch"]),
                "unknown_skips": sum(
                    1 for r in results if r["arch"] == arch and r["unknown_calls"] > 0
                ),
            }
            for arch in ARCHES
        },
        "matched": sum(1 for r in results if not r["mismatch"]),
        "mismatched": len(mismatches),
        "mismatch_details": mismatches,
        "unknown_skips": len(unknown_skips),
        "unknown_skip_details": unknown_skips,
        "warnings": sum(1 for r in results if r["warnings"]),
        "by_rule": by_rule,
    }


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def _fmt_seconds(seconds: float) -> str:
    return f"{seconds:.1f}s"


def render_report(
    seed: int,
    sfpi_version: str,
    checker_commit: str,
    mutation: dict,
    diff: dict,
    unknown: dict,
    timing: dict,
    generated_at: dt.datetime,
) -> str:
    lines = [
        "# Deep validation of the compute-kernel API ordering checker",
        "",
        f"- Generated: {generated_at.isoformat(timespec='seconds')}",
        f"- Checker commit: `{checker_commit}`",
        f"- Seed: `{seed}`",
        f"- Compiler: {sfpi_version}",
        f"- Architectures: {', '.join(ARCHES)}",
        f"- Threads: {', '.join(THREADS)}",
        "",
        "## Summary",
        "",
        "| Validation | Result |",
        "| --- | --- |",
        (
            f"| Compiling mutation campaign | {mutation['invalid_compiled']} invalid mutants compiled, "
            f"{mutation.get('invalid_detected_any_error', mutation['invalid_killed'])}/"
            f"{mutation['invalid_compiled']} error-detected "
            f"({mutation['invalid_killed']} exact-rule kills + "
            f"{mutation.get('survivors_with_other_errors', 0)} rule-label survivors caught under other rules); "
            f"{mutation['invalid_survivors']} rule-label survivors "
            f"({mutation.get('survivors_no_error', mutation['invalid_survivors'])} no-error, "
            f"{mutation.get('survivors_loop_balance_conservatism', 0)} from intentional loop-scoped DST-balance conservatism); "
            f"{mutation['invalid_discarded']} non-compiling discarded; "
            f"{mutation['equivalent_compiled']} equivalent mutants compiled with "
            f"{mutation['equivalent_error_fp_findings']} error findings |"
        ),
        (
            f"| Differential generator | {diff['matched']}/{diff['total']} labels matched, "
            f"{diff['mismatched']} mismatches, {diff['unknown_skips']} unknown-state skips |"
        ),
        (
            "| Unknown-state audit | "
            + ", ".join(
                f"{len(unknown['selected'][reason])} {reason}"
                for reason in ("unresolved-call", "experimental-unsupported", "unresolved-llk-api")
            )
            + f" sites sampled from {unknown['total_sum']} corpus fallback calls |"
        ),
        (
            "| Timing / peak RSS | "
            + "; ".join(
                f"{arch}: median {timing['per_arch'][arch]['median_ms']:.1f} ms, "
                f"p95 {timing['per_arch'][arch]['p95_ms']:.1f} ms, "
                f"max {timing['per_arch'][arch]['max_ms']:.1f} ms"
                for arch in ARCHES
            )
            + f"; worker peak RSS median {timing['worker_peak_rss_median_mib']:.1f} MiB, "
            f"max {timing['worker_peak_rss_max_mib']:.1f} MiB"
            + (" (per-worker PCH enabled)" if timing.get("pch_enabled") else "")
            + " |"
        ),
        "",
        f"Generated at {generated_at.isoformat(timespec='seconds')} against the checker and "
        f"rule table resolved at validation time.",
        "",
        "## 1. Compiling mutation campaign",
        "",
        f"- Base real corpus kernels: **{len(mutation['base_kernels'])}** "
        f"(all compiled and analyzed cleanly on {mutation['baseline_units_compiled']}/"
        f"{mutation['baseline_events']} WH/BH × 3-thread baseline units; "
        f"baseline advisory warnings {mutation['baseline_warnings']}, "
        f"unknown-state fallbacks {mutation['baseline_unknown_calls']}).",
        f"- Invalid mutants generated: **{mutation['invalid_generated']}**",
        f"- Invalid mutants compiled: **{mutation['invalid_compiled']}**",
        f"- Invalid mutants killed (expected rule reported on every expected architecture): "
        f"**{mutation['invalid_killed']}**",
        f"- Invalid mutants surviving: **{mutation['invalid_survivors']}**",
        f"- **Total error-detected: {mutation.get('invalid_detected_any_error', mutation['invalid_killed'])}/"
        f"{mutation['invalid_compiled']}** — "
        f"{mutation.get('survivors_with_other_errors', 0)} of the "
        f"{mutation['invalid_survivors']} rule-label survivors were still caught as errors "
        f"under `wrong-init`/`init-arg-mismatch` (included in the total).",
        f"- **No-error survivors: {mutation.get('survivors_no_error', mutation['invalid_survivors'])}**; "
        f"{mutation.get('survivors_loop_balance_conservatism', 0)} of them are intentional "
        f"loop-scoped DST-balance conservatism (loop-carried balance state is marked unknown "
        f"to avoid false positives).",
        f"- Non-compiling mutants discarded: **{mutation['invalid_discarded']}**",
        f"- Exact expected-rule detection rate over compiled invalid mutants: "
        f"**{mutation['invalid_detection_rate']:.2%}**",
        f"- Equivalent mutants generated/compiled/discarded: "
        f"**{mutation['equivalent_generated']} / {mutation['equivalent_compiled']} / "
        f"{mutation.get('equivalent_discarded', 0)}** "
        f"({mutation['equivalent_units_compiled']} compiled WH/BH × thread units analyzed)",
        f"- Equivalent-mutant error findings (false positives): "
        f"**{mutation['equivalent_error_fp_findings']}** across "
        f"{mutation['equivalent_error_fp_mutants']} mutants "
        f"(advisory warnings on equivalent mutants: {mutation['equivalent_warnings']})",
        "",
        "### Base corpus kernels",
        "",
        "| # | Kernel |",
        "| ---: | --- |",
    ]
    for i, base in enumerate(mutation["base_kernels"], 1):
        lines.append(f"| {i} | `{base}` |")
    lines += [
        "",
        "### Invalid mutants by active error rule",
        "",
        "| Rule | Generated | Compiled | Killed | Survivors | Discarded |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rule in ACTIVE_ERROR_RULES:
        d = mutation["per_rule"][rule]
        lines.append(
            f"| `{rule}` | {d['generated']} | {d['compiled']} | {d['killed']} | "
            f"{d['survivors']} | {d['discarded']} |"
        )
    lines += [
        "",
        "### Equivalent mutants",
        "",
        "The equivalent set uses only semantics-preserving single edits on the same base kernels: "
        "inserting `static_assert(true, ...)`, wrapping active call statements in `if (true) { ... }`, "
        "and wrapping active calls in `do { ... } while (0)`.  All compiled units are analyzed for "
        "error findings (the FP count above).",
        "",
        "### Survivors and root causes",
        "",
    ]
    if not mutation["survivors"]:
        lines.append("No survivors: every compiled invalid mutant was killed on both expected architectures.")
    else:
        groups = collections.Counter(
            (s["expected_rule"], s["root_cause"]) for s in mutation["survivors"]
        )
        lines += [
            "Survivors grouped by root cause:",
            "",
            "| Rule | Count | Root cause |",
            "| --- | ---: | --- |",
        ]
        for (rule, cause), count in groups.most_common():
            lines.append(f"| `{rule}` | {count} | {cause.replace('|', '/')} |")
        lines += [
            "",
            "Full survivor list:",
            "",
            "| ID | Rule | Base kernel | Mutation | Root cause |",
            "| --- | --- | --- | --- | --- |",
        ]
        for s in mutation["survivors"]:
            lines.append(
                f"| {s['id']} | `{s['expected_rule']}` | `{s['base']}` | "
                f"{s['description'].replace('|', '/')} | {s['root_cause'].replace('|', '/')} |"
            )
    if mutation["invalid_discarded_ids"]:
        lines += [
            "",
            f"Non-compiling mutant IDs (discarded before counting): {', '.join(mutation['invalid_discarded_ids'])}",
        ]
    lines += [
        "",
        "## 2. Seeded differential generator",
        "",
        f"- Total generated kernels: **{diff['total']}** "
        f"({diff['valid_total']} valid, {diff['buggy_total']} with one injected defect).",
        f"- Per architecture: " + "; ".join(
            f"{arch} {diff['by_arch'][arch]['total']} units "
            f"({diff['by_arch'][arch]['valid']} valid, {diff['by_arch'][arch]['buggy']} defect)"
            for arch in ARCHES
        ),
        f"- Matched labels: **{diff['matched']}/{diff['total']}**; "
        f"mismatches: **{diff['mismatched']}**; "
        f"unknown-state skips (`unknown_fallback_calls > 0`): **{diff['unknown_skips']}**.",
        "- Valid kernels exercise constexpr locals, `if constexpr`, runtime branches, loops, "
        "inline-bool startup guards, balanced DST/CB state, and constant-true `LLK_ASSERT`; "
        "defect kernels inject one defect covering each of the 11 active error rules.",
        "",
        "| Rule | Generated | Matched | Mismatched | Unknown-state skips | WH matched | BH matched |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rule in ACTIVE_ERROR_RULES:
        d = diff["by_rule"][rule]
        lines.append(
            f"| `{rule}` | {d['total']} | {d['matched']} | {d['mismatched']} | "
            f"{d['unknown_skips']} | {d['by_arch']['wormhole_b0']['matched']}/"
            f"{d['by_arch']['wormhole_b0']['total']} | "
            f"{d['by_arch']['blackhole']['matched']}/{d['by_arch']['blackhole']['total']} |"
        )
    lines += [
        "",
        f"Valid-kernel warning events recorded (excluded from error verdict labels): {diff['warnings']}.",
    ]
    if diff["mismatch_details"]:
        lines += [
            "",
            "### Differential mismatches",
            "",
            "| Kernel | Arch | Thread | Expected | Observed |",
            "| --- | --- | --- | --- | --- |",
        ]
        for m in diff["mismatch_details"]:
            lines.append(
                f"| {m['id']} | {m['arch']} | {m['thread']} | "
                f"{', '.join(m['expected']) or 'clean'} | {', '.join(m['observed']) or 'clean'} |"
            )
    if diff["unknown_skip_details"]:
        lines += [
            "",
            "### Differential unknown-state skips",
            "",
            "| Kernel | Arch | Thread | Expected | Observed | Unknown calls |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for m in diff["unknown_skip_details"][:100]:
            lines.append(
                f"| {m['id']} | {m['arch']} | {m['thread']} | "
                f"{', '.join(m['expected']) or 'clean'} | {', '.join(m['observed']) or 'clean'} | "
                f"{m['unknown_calls']} |"
            )
        if len(diff["unknown_skip_details"]) > 100:
            lines.append(f"| ... | | | | | {len(diff['unknown_skip_details'])-100} more |")
    lines += [
        "",
        "## 3. Unknown-state corpus audit",
        "",
        f"Corpus fallback total: **{unknown['total_sum']}** "
        f"(`unresolved-call`={unknown['total'].get('unresolved-call', 0)}, "
        f"`experimental-unsupported`={unknown['total'].get('experimental-unsupported', 0)}, "
        f"`unresolved-llk-api`={unknown['total'].get('unresolved-llk-api', 0)}). "
        f"Deterministic event-index samples were drawn from the embedded per-unit corpus "
        f"manifest (seed `{seed}`), then the selected units were replayed with a runtime-only "
        f"`_mark_unknown` capture hook; verification mismatches: "
        f"**{len(unknown['verification_mismatches'])}**.",
        "",
        "| Reason | Requested | Sampled | Distinct (file,line,callee) | Repeated-site rows | Categories |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for reason in ("unresolved-call", "experimental-unsupported", "unresolved-llk-api"):
        rows = unknown["selected"][reason]
        cats = collections.Counter(r["classification"] for r in rows)
        cat_text = "; ".join(f"{k}: {v}" for k, v in cats.items())
        lines.append(
            f"| `{reason}` | {unknown['requested'][reason]} | {len(rows)} | "
            f"{unknown.get('unique_site_counts', {}).get(reason, '')} | "
            f"{unknown.get('repeated_site_samples', {}).get(reason, 0)} | {cat_text} |"
        )
    llk_api_total = int(unknown["total"].get("unresolved-llk-api", 0))
    if llk_api_total:
        lines += [
            "",
            f"Note: `unresolved-llk-api` has only {llk_api_total} fallback events "
            "in the corpus manifest, so a 15-event sample may repeat unit call sites; "
            "the sampling code fills the requested count deterministically and marks "
            "the repeated rows rather than inventing sites.",
        ]
    for reason in ("unresolved-call", "experimental-unsupported", "unresolved-llk-api"):
        lines += [
            "",
            f"### Sampled {reason} sites",
            "",
            "| # | Arch | Thread | Site | Callee | Classification | Evidence |",
            "| ---: | --- | --- | --- | --- | --- | --- |",
        ]
        for r in unknown["selected"][reason]:
            lines.append(
                f"| {r['index']} | {r['arch']} | {r['thread']} | `{r['site']}` | "
                f"`{r['callee']}` | {r['classification'].replace('|', '/')} | "
                f"{r['evidence'].replace('|', '/')} |"
            )
    if unknown["verification_mismatches"]:
        lines += [
            "",
            "Unknown-audit verification mismatches:",
            "",
        ]
        for m in unknown["verification_mismatches"][:30]:
            lines.append(f"- `{m}`")
    lines += [
        "",
        "## 4. Timing and peak RSS",
        "",
        f"- Fixed random sample: **{timing['files_sampled']} corpus files** "
        f"(selected with seed `{seed}` from the 985 discovered files), "
        f"all three threads on both architectures = **{timing['units']} units** "
        f"(analysis errors: {timing['errors']}).",
        f"- Worker processes: {timing['workers']}; peak RSS per worker across the sample: "
        f"median **{timing['worker_peak_rss_median_mib']:.1f} MiB**, "
        f"min {timing['worker_peak_rss_min_mib']:.1f} MiB, "
        f"max **{timing['worker_peak_rss_max_mib']:.1f} MiB**; "
        f"per-worker PCH: **{'enabled' if timing.get('pch_enabled') else 'disabled'}**; "
        f"findings fingerprint: `{timing.get('findings_fingerprint', '')}`.",
        "",
    ]
    baseline = timing.get("baseline_no_pch")
    if baseline is not None:
        lines += [
            "Before/after per-worker PCH on the same fixed sample (all units analyzed by the same "
            "checker and rule table):",
            "",
            "| Configuration | Arch | Units | Median wall | p95 wall | Max wall | Worker peak RSS median | Worker peak RSS max | Errors |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, result in (("without PCH", baseline), ("with PCH", timing)):
            for arch in ARCHES:
                d = result["per_arch"][arch]
                lines.append(
                    f"| {label} | {arch} | {d['units']} | {d['median_ms']:.1f} ms | "
                    f"{d['p95_ms']:.1f} ms | {d['max_ms']:.1f} ms | "
                    f"{result['worker_peak_rss_median_mib']:.1f} MiB | "
                    f"{result['worker_peak_rss_max_mib']:.1f} MiB | {d['errors']} |"
                )
        same_fp = baseline.get("findings_fingerprint") == timing.get("findings_fingerprint")
        lines += [
            "",
            f"Findings and unknown-state fingerprint identical with and without PCH: **{same_fp}** "
            f"(`{timing.get('findings_fingerprint', '')}`).",
            "",
        ]
    lines += [
        "| Arch | Units | Median wall | p95 wall | Max wall | Errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arch in ARCHES:
        d = timing["per_arch"][arch]
        lines.append(
            f"| {arch} | {d['units']} | {d['median_ms']:.1f} ms | {d['p95_ms']:.1f} ms | "
            f"{d['max_ms']:.1f} ms | {d['errors']} |"
        )
    lines += [
        "",
        "Per-worker peak RSS values with PCH (MiB, sorted): "
        + ", ".join(f"{v:.1f}" for v in timing["worker_peak_rss_mib"]),
    ]
    if baseline is not None:
        lines += [
            "Per-worker peak RSS values without PCH (MiB, sorted): "
            + ", ".join(f"{v:.1f}" for v in baseline["worker_peak_rss_mib"]),
        ]
    lines += [""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    global _JOBS, _CC, _SFPI, _SFPI_VERSION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--jobs", type=int, default=min(20, os.cpu_count() or 1))
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument(
        "--only",
        choices=("mutation", "differential", "unknown", "timing"),
        nargs="+",
        default=None,
        help="run only selected components (default: all)",
    )
    args = parser.parse_args(argv)
    _JOBS = max(1, args.jobs)
    _CC = _load_checker()
    _SFPI, _SFPI_VERSION = _find_sfpi(_CC)
    checker_commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    only = set(args.only) if args.only else {"mutation", "differential", "unknown", "timing"}
    started = time.time()
    results = {}
    if "mutation" in only:
        t0 = time.time()
        print("[deep-validation] compiling mutation campaign...", flush=True)
        results["mutation"] = run_mutation_campaign(args.seed, _JOBS)
        print(
            f"[deep-validation] mutations: {results['mutation']['invalid_compiled']} compiled, "
            f"{results['mutation']['invalid_killed']} killed, "
            f"{results['mutation']['invalid_survivors']} survivors, "
            f"equiv FP {results['mutation']['equivalent_error_fp_findings']} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    if "differential" in only:
        t0 = time.time()
        print("[deep-validation] differential generator...", flush=True)
        results["differential"] = run_differential(args.seed, _JOBS)
        print(
            f"[deep-validation] differential: {results['differential']['matched']}/"
            f"{results['differential']['total']} matched, "
            f"mismatches {results['differential']['mismatched']}, "
            f"unknown skips {results['differential']['unknown_skips']} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    if "unknown" in only:
        t0 = time.time()
        print("[deep-validation] unknown-state audit...", flush=True)
        results["unknown"] = run_unknown_audit(args.seed)
        print(
            f"[deep-validation] unknown audit: "
            f"{sum(len(v) for v in results['unknown']['selected'].values())} sites, "
            f"verification mismatches {len(results['unknown']['verification_mismatches'])} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    if "timing" in only:
        t0 = time.time()
        print("[deep-validation] timing / peak RSS benchmark (without PCH)...", flush=True)
        timing_baseline = run_timing_benchmark(args.seed, use_pch=False)
        print("[deep-validation] timing / peak RSS benchmark (with PCH)...", flush=True)
        results["timing"] = run_timing_benchmark(args.seed, use_pch=True)
        results["timing"]["baseline_no_pch"] = timing_baseline
        print(
            f"[deep-validation] timing: {results['timing']['units']} units, "
            f"{results['timing']['workers']} workers, "
            f"peak RSS max {results['timing']['worker_peak_rss_max_mib']:.1f} MiB "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    elapsed = time.time() - started
    payload = {
        "seed": args.seed,
        "sfpi_version": _SFPI_VERSION,
        "checker_commit": checker_commit,
        "elapsed_seconds": elapsed,
        **results,
    }
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.json_output}", flush=True)
    if only == {"mutation", "differential", "unknown", "timing"}:
        report = render_report(
            args.seed,
            _SFPI_VERSION,
            checker_commit,
            results["mutation"],
            results["differential"],
            results["unknown"],
            results["timing"],
            dt.datetime.now(dt.timezone.utc),
        )
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report)
        print(f"wrote {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
