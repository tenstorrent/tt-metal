# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import pytest

from models.common.utility_functions import is_blackhole, is_wormhole_b0
from models.demos.stable_diffusion_xl_base.refiner.tests.pcc.test_module_tt_unet import run_refiner_unet_model
from models.demos.stable_diffusion_xl_base.tests.pcc.test_module_tt_unet import run_unet_model
from models.perf.device_perf_utils import run_model_device_perf_test

VAE_DEVICE_TEST_TOTAL_ITERATIONS = 1
UNET_DEVICE_TEST_TOTAL_ITERATIONS = 1
CLIP_ENCODER_DEVICE_TEST_TOTAL_ITERATIONS = 1


@pytest.mark.parametrize(
    "image_resolution, input_shape, timestep_shape, encoder_shape, temb_shape, time_ids_shape, pcc",
    [
        # 1024x1024 image resolution
        ((1024, 1024), (1, 4, 128, 128), (1,), (1, 77, 2048), (1, 1280), (1, 6), 0.9968),
        # 512x512 image resolution
        ((512, 512), (1, 4, 64, 64), (1,), (1, 77, 2048), (1, 1280), (1, 6), 0.9958),
    ],
    ids=["1024x1024", "512x512"],
)
@pytest.mark.parametrize("iterations", [UNET_DEVICE_TEST_TOTAL_ITERATIONS])
def test_unet(
    device,
    image_resolution,
    input_shape,
    timestep_shape,
    encoder_shape,
    temb_shape,
    time_ids_shape,
    pcc,
    iterations,
    is_ci_env,
    is_ci_v2_env,
    sdxl_base_unet_location,
    sdxl_inpainting_unet_location,
    reset_seeds,
):
    run_unet_model(
        device,
        image_resolution,
        input_shape,
        timestep_shape,
        encoder_shape,
        temb_shape,
        time_ids_shape,
        pcc,
        debug_mode=False,
        is_ci_env=is_ci_env,
        is_ci_v2_env=is_ci_v2_env,
        sdxl_base_unet_location=sdxl_base_unet_location,
        sdxl_inpainting_unet_location=sdxl_inpainting_unet_location,
        iterations=iterations,
    )


@pytest.mark.parametrize(
    "image_resolution, input_shape, timestep_shape, encoder_shape, temb_shape, time_ids_shape, pcc",
    [
        # 1024x1024 image resolution
        ((1024, 1024), (1, 4, 128, 128), (1,), (1, 77, 1280), (1, 1280), (1, 5), 0.995),
        # 512x512 image resolution
        ((512, 512), (1, 4, 64, 64), (1,), (1, 77, 1280), (1, 1280), (1, 5), 0.995),
    ],
    ids=["1024x1024", "512x512"],
)
@pytest.mark.parametrize("iterations", [UNET_DEVICE_TEST_TOTAL_ITERATIONS])
def test_refiner_unet(
    device,
    image_resolution,
    input_shape,
    timestep_shape,
    encoder_shape,
    temb_shape,
    time_ids_shape,
    pcc,
    iterations,
    is_ci_env,
    is_ci_v2_env,
    sdxl_refiner_unet_location,
    reset_seeds,
):
    run_refiner_unet_model(
        device,
        image_resolution,
        input_shape,
        timestep_shape,
        encoder_shape,
        temb_shape,
        time_ids_shape,
        pcc,
        debug_mode=False,
        is_ci_env=is_ci_env,
        is_ci_v2_env=is_ci_v2_env,
        sdxl_refiner_unet_location=sdxl_refiner_unet_location,
        iterations=iterations,
    )


# Device-specific performance expectations (ns per iteration)
# Format: {test_id: {"wormhole": perf_ns, "blackhole": perf_ns}}
DEVICE_PERF_EXPECTATIONS = {
    "unet_1024x1024": {
        # mean of 7 scheduled wh_n150 runs 2026-11-06..11-23 on 6 VMs (178.68M..180.33M)
        "wormhole": 179_605_000 * UNET_DEVICE_TEST_TOTAL_ITERATIONS,
        # mean of 3 scheduled bh_p150 runs 2026-10-10..10-12 (70.70M..70.74M); previous target 73.75M (2026-09-24, #55698)
        "blackhole": 70_724_000 * UNET_DEVICE_TEST_TOTAL_ITERATIONS,
    },
    "unet_512x512": {
        # mean of 7 scheduled wh_n150 runs 2026-11-06..11-23 on 6 VMs (70.62M..71.07M)
        "wormhole": 70_840_000 * UNET_DEVICE_TEST_TOTAL_ITERATIONS,
        "blackhole": None,  # Only 1024x1024 tested on Blackhole
    },
    "refiner_unet_1024x1024": {
        "wormhole": 244_107_203 * UNET_DEVICE_TEST_TOTAL_ITERATIONS,
        # mean of 8 scheduled bh_p150 runs 2026-11-06..11-23 on 4 VMs (107.05M..107.22M)
        "blackhole": 107_150_000 * UNET_DEVICE_TEST_TOTAL_ITERATIONS,
    },
    "refiner_unet_512x512": {
        # mean of 3 scheduled wh_n150 runs 2026-09-19..09-21 (75.30M..75.42M) after #56767 (nlp_create_qkv_heads kernels, 2026-09-18)
        "wormhole": 75_347_000 * UNET_DEVICE_TEST_TOTAL_ITERATIONS,
        "blackhole": None,  # Only 1024x1024 tested on Blackhole
    },
    "vae_decode_1024x1024": {
        # mean of 2 scheduled wh_n150 runs 2026-12-08..12-09 on 2 VMs (561.13M..561.89M)
        # HiFi2 VAE convs: estimate, 561_509_000 x 1.199 (HiFi2/LoFi measured with this test on one card)
        "wormhole": 673_342_000,
        # median of 5 bh_p150 CI runs 2026-12-14 after #69408 (201.07M..201.28M)
        # CI runs 49219634450..49219748680
        # HiFi2 VAE convs: estimate, 201_104_000 x 1.087 (HiFi2/LoFi measured with this test on one card)
        "blackhole": 218_551_000,
    },
    "vae_decode_512x512": {
        # mean of 2 scheduled wh_n150 runs 2026-12-08..12-09 on 2 VMs (137.484M..137.484M)
        # HiFi2 VAE convs: estimate, 137_484_000 x 1.202 (HiFi2/LoFi measured with this test on one card)
        "wormhole": 165_253_000,
        "blackhole": None,  # Only 1024x1024 tested on Blackhole
    },
    "vae_encode_1024x1024": {
        # mean of 2 scheduled wh_n150 runs 2026-12-08..12-09 on 2 VMs (265.39M..265.66M)
        # HiFi2 VAE convs: estimate, 265_525_000 x 1.183 (HiFi2/LoFi measured with this test on one card)
        "wormhole": 314_142_000,
        # median of 5 bh_p150 CI runs 2026-12-14 after #69408 (103.61M..103.79M)
        # CI runs 49219634450..49219748680
        # HiFi2 VAE convs: estimate, 103_701_000 x 1.079 (HiFi2/LoFi measured with this test on one card)
        "blackhole": 111_904_000,
    },
    "vae_encode_512x512": {
        # mean of 2 scheduled wh_n150 runs 2026-12-08..12-09 on 2 VMs (63.76M..63.84M)
        # HiFi2 VAE convs: estimate, 63_800_000 x 1.184 (HiFi2/LoFi measured with this test on one card)
        "wormhole": 75_543_000,
        "blackhole": None,  # Only 1024x1024 tested on Blackhole
    },
    "clip_encoder_1": {
        # mean of 3 wh_n150 runs 2026-11-07..11-23 on 3 VMs (18.05M..18.14M)
        "wormhole": 18_091_000,
        # mean of 8 scheduled bh_p150 runs 2026-11-06..11-23 on 4 VMs (9.00M..9.01M)
        "blackhole": 9_004_000,
    },
    "clip_encoder_2": {
        # mean of 3 wh_n150 runs 2026-11-07..11-23 on 3 VMs (60.09M..60.34M)
        "wormhole": 60_199_000,
        # mean of 2 scheduled bh_p150 runs 2026-11-28..11-30 on 2 VMs (26.888M..26.892M)
        "blackhole": 26_890_000,
    },
}


def get_device_perf(test_id):
    """Get expected performance for the current device."""
    perfs = DEVICE_PERF_EXPECTATIONS.get(test_id, {})
    if is_blackhole():
        return perfs.get("blackhole")
    elif is_wormhole_b0():
        return perfs.get("wormhole")
    return None


@pytest.mark.parametrize(
    "test_id, command, subdir, model_name, num_iterations, batch_size, margin, comments, op_support_count",
    [
        (
            "unet_1024x1024",
            'pytest models/demos/stable_diffusion_xl_base/tests/test_sdxl_perf.py::test_unet -k "1024x1024"',
            "sdxl_unet_1024x1024",
            "sdxl_unet_1024x1024",
            1,
            1 * UNET_DEVICE_TEST_TOTAL_ITERATIONS,
            0.015,
            f"iterations={UNET_DEVICE_TEST_TOTAL_ITERATIONS}",
            None,
        ),
        (
            "unet_512x512",
            'pytest models/demos/stable_diffusion_xl_base/tests/test_sdxl_perf.py::test_unet -k "512x512"',
            "sdxl_unet_512x512",
            "sdxl_unet_512x512",
            1,
            1 * UNET_DEVICE_TEST_TOTAL_ITERATIONS,
            0.015,
            f"iterations={UNET_DEVICE_TEST_TOTAL_ITERATIONS}",
            None,
        ),
        (
            "refiner_unet_1024x1024",
            'pytest models/demos/stable_diffusion_xl_base/tests/test_sdxl_perf.py::test_refiner_unet -k "1024x1024"',
            "sdxl_refiner_unet_1024x1024",
            "sdxl_refiner_unet_1024x1024",
            1,
            1 * UNET_DEVICE_TEST_TOTAL_ITERATIONS,
            0.06,
            f"iterations={UNET_DEVICE_TEST_TOTAL_ITERATIONS}",
            None,
        ),
        (
            "refiner_unet_512x512",
            'pytest models/demos/stable_diffusion_xl_base/tests/test_sdxl_perf.py::test_refiner_unet -k "512x512"',
            "sdxl_refiner_unet_512x512",
            "sdxl_refiner_unet_512x512",
            1,
            1 * UNET_DEVICE_TEST_TOTAL_ITERATIONS,
            0.06,
            f"iterations={UNET_DEVICE_TEST_TOTAL_ITERATIONS}",
            None,
        ),
        (
            "vae_decode_1024x1024",
            "pytest models/demos/stable_diffusion_xl_base/vae/tests/pcc/test_module_tt_autoencoder_kl.py::test_vae -k 'test_1024x1024_decode'",
            "sdxl_vae",
            "sdxl_vae_decode_1024x1024",
            VAE_DEVICE_TEST_TOTAL_ITERATIONS,
            1,
            0.015,
            "",
            None,
        ),
        (
            "vae_decode_512x512",
            "pytest models/demos/stable_diffusion_xl_base/vae/tests/pcc/test_module_tt_autoencoder_kl.py::test_vae -k 'test_512x512_decode'",
            "sdxl_vae",
            "sdxl_vae_decode_512x512",
            VAE_DEVICE_TEST_TOTAL_ITERATIONS,
            1,
            0.015,
            "",
            None,
        ),
        (
            "vae_encode_1024x1024",
            "pytest models/demos/stable_diffusion_xl_base/vae/tests/pcc/test_module_tt_autoencoder_kl.py::test_vae -k 'test_1024x1024_encode'",
            "sdxl_vae",
            "sdxl_vae_encode_1024x1024",
            VAE_DEVICE_TEST_TOTAL_ITERATIONS,
            1,
            0.015,
            "",
            None,
        ),
        (
            "vae_encode_512x512",
            "pytest models/demos/stable_diffusion_xl_base/vae/tests/pcc/test_module_tt_autoencoder_kl.py::test_vae -k 'test_512x512_encode'",
            "sdxl_vae",
            "sdxl_vae_encode_512x512",
            VAE_DEVICE_TEST_TOTAL_ITERATIONS,
            1,
            0.015,
            "",
            None,
        ),
        (
            "clip_encoder_1",
            "pytest models/demos/stable_diffusion_xl_base/tests/pcc/test_sdxl_clip_encoders.py::test_clip_encoder -k 'encoder_1'",
            "sdxl_clip_encoder_1",
            "sdxl_clip_encoder_1",
            CLIP_ENCODER_DEVICE_TEST_TOTAL_ITERATIONS,
            1,
            0.015,
            "",
            None,
        ),
        (
            "clip_encoder_2",
            "pytest models/demos/stable_diffusion_xl_base/tests/pcc/test_sdxl_clip_encoders.py::test_clip_encoder -k 'encoder_2'",
            "sdxl_clip_encoder_2",
            "sdxl_clip_encoder_2",
            CLIP_ENCODER_DEVICE_TEST_TOTAL_ITERATIONS,
            1,
            0.020,
            "",
            5000,
        ),
    ],
    ids=[
        "test_sdxl_unet_1024x1024",
        "test_sdxl_unet_512x512",
        "test_sdxl_refiner_unet_1024x1024",
        "test_sdxl_refiner_unet_512x512",
        "test_sdxl_vae_decode_1024x1024",
        "test_sdxl_vae_decode_512x512",
        "test_sdxl_vae_encode_1024x1024",
        "test_sdxl_vae_encode_512x512",
        "test_sdxl_clip_encoder_1",
        "test_sdxl_clip_encoder_2",
    ],
)
@pytest.mark.models_device_performance_bare_metal
def test_sdxl_perf_device(
    test_id, command, subdir, model_name, num_iterations, batch_size, margin, comments, op_support_count
):
    expected_perf = get_device_perf(test_id)
    if expected_perf is None:
        pytest.skip(f"Test {test_id} not configured for current device")

    if is_wormhole_b0():
        os.environ["TT_MM_THROTTLE_PERF"] = "0" if "clip_encoder" in command else "5"

    run_model_device_perf_test(
        command=command,
        expected_device_perf_ns_per_iteration=expected_perf,
        subdir=subdir,
        model_name=model_name,
        num_iterations=num_iterations,
        batch_size=batch_size,
        margin=margin,
        comments=comments,
        op_support_count=op_support_count,
    )
