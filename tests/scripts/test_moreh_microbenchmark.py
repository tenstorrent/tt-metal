# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import os
import copy
import re
import csv
import time
import random
import toolz
import subprocess as sp
from pathlib import Path
from itertools import chain
from functools import partial
from loguru import logger
import pytest
import numpy as np
import sys

from tracy.common import PROFILER_LOGS_DIR


def run_moreh_single_test(test_name, test_entry):
    full_env = copy.deepcopy(os.environ)
    logger.info(f"========= RUNNING MOREH TEST - {test_name}")
    print(test_entry)
    result = sp.run(test_entry, shell=True, capture_output=True, env=full_env)
    print(result.stdout.decode("utf-8"))
    print(result.stderr.decode("utf-8"))
    return result


def capture_line_from_str_output(str_output, keyword):
    lines = str_output.strip().split("\n")
    for line in lines:
        if keyword in line:
            return line


def capture_terminal_line(log, keyword):
    str_output = log.stdout.decode("utf-8")

    return capture_line_from_str_output(str_output, keyword)


def capture_line_result(line, position):
    float_pattern = r"[-+]?\d*\.\d+|\d+"
    float_values = re.findall(float_pattern, line)
    float_values = [float(value) for value in float_values]
    return float_values[position]


def generate_csv(file_name, header, data):
    with open(file_name, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(data)


# pcie write
def test_write_device_l1(iter=1, buffer_type=0, size=2048):
    command = (
        "./build/test/tt_metal/perf_microbenchmark/old/pcie/test_rw_device_l1"
        + " "
        + "--iter "
        + str(iter)
        + " --buffer_type "
        + str(buffer_type)
        + " --size "
        + str(size)
    )
    result = run_moreh_single_test("pcie write to device l1", command)
    line = capture_terminal_line(result, "WriteToDeviceL1")
    bw = capture_line_result(line, -1)
    return bw


def test_write_device_dram_channel(iter=1, buffer_type=0, size=2048):
    command = (
        "./build/test/tt_metal/perf_microbenchmark/old/pcie/test_rw_device_dram"
        + " "
        + "--iter "
        + str(iter)
        + " --buffer_type "
        + str(buffer_type)
        + " --size "
        + str(size)
    )
    result = run_moreh_single_test("pcie write to device dram", command)
    line = capture_terminal_line(result, "WriteToDeviceDRAMChannel")
    bw = capture_line_result(line, -1)
    return bw


def test_write_buffer(iter=1, buffer_type=0, size=2048):
    command = (
        "./build/test/tt_metal/perf_microbenchmark/old/pcie/test_rw_buffer_old"
        + " "
        + "--iter "
        + str(iter)
        + " --buffer_type "
        + str(buffer_type)
        + " --size "
        + str(size)
    )
    result = run_moreh_single_test("pcie write to buffer", command)
    line = capture_terminal_line(result, "WriteToBuffer")
    bw = capture_line_result(line, -1)
    return bw


def test_enqueue_write_buffer(iter=1, buffer_type=0, size=2048, timeout=600):
    command = (
        "./build/test/tt_metal/perf_microbenchmark/old/pcie/test_enqueue_rw_buffer"
        + " "
        + "--iter "
        + str(iter)
        + " --buffer_type "
        + str(buffer_type)
        + " --size "
        + str(size)
    )
    result = run_moreh_single_test("pcie enqueue write to buffer", command)
    line = capture_terminal_line(result, "EnqueueWriteBuffer")
    bw = capture_line_result(line, -1)
    return bw


# pcie read
def test_read_device_l1(iter=1, buffer_type=0, size=2048):
    command = (
        "./build/test/tt_metal/perf_microbenchmark/old/pcie/test_rw_device_l1"
        + " "
        + "--iter "
        + str(iter)
        + " --buffer_type "
        + str(buffer_type)
        + " --size "
        + str(size)
    )
    result = run_moreh_single_test("pcie read from device l1", command)
    line = capture_terminal_line(result, "ReadFromDeviceL1")
    bw = capture_line_result(line, -1)
    return bw


def test_read_device_dram_channel(iter=1, buffer_type=0, size=2048):
    command = (
        "./build/test/tt_metal/perf_microbenchmark/old/pcie/test_rw_device_dram"
        + " "
        + "--iter "
        + str(iter)
        + " --buffer_type "
        + str(buffer_type)
        + " --size "
        + str(size)
    )
    result = run_moreh_single_test("pcie read from device dram", command)
    line = capture_terminal_line(result, "ReadFromDeviceDRAMChannel")
    bw = capture_line_result(line, -1)
    return bw


def test_read_buffer(iter=1, buffer_type=0, size=2048):
    command = (
        "./build/test/tt_metal/perf_microbenchmark/old/pcie/test_rw_buffer_old"
        + " "
        + "--iter "
        + str(iter)
        + " --buffer_type "
        + str(buffer_type)
        + " --size "
        + str(size)
    )
    result = run_moreh_single_test("pcie read from buffer", command)
    line = capture_terminal_line(result, "ReadFromBuffer")
    bw = capture_line_result(line, -1)
    return bw


def test_enqueue_read_buffer(iter=1, buffer_type=0, size=2048, timeout=600):
    command = (
        "./build/test/tt_metal/perf_microbenchmark/old/pcie/test_enqueue_rw_buffer"
        + " "
        + "--iter "
        + str(iter)
        + " --buffer_type "
        + str(buffer_type)
        + " --size "
        + str(size)
    )
    result = run_moreh_single_test("pcie enqueue read from buffer", command)
    line = capture_terminal_line(result, "EnqueueReadBuffer")
    bw = capture_line_result(line, -1)
    return bw

@pytest.mark.parametrize(
    "iteration, test_vector_small, test_vector_large",
    [(2, np.array([8192, 32768, 131072, 524288, 2097152, 8388608]), np.array([33554432, 134217728, 536870912]))],
)
def test_pcie_h2d_dram(iteration, test_vector_small, test_vector_large):
    file_name = PROFILER_LOGS_DIR / "moreh_old_H2D_DRAM_Bandwidth.csv"
    header = ["Transfer Size", "WriteToDeviceDRAMChannel", "WriteToBuffer", "EnqueueWriteBuffer"]
    data = []
    for test_point in test_vector_small:
        bw_wdd = test_write_device_dram_channel(iteration, 0, test_point)
        bw_wb = test_write_buffer(iteration, 0, test_point)
        bw_ewb = test_enqueue_write_buffer(iteration, 0, test_point)
        data_entry = [test_point, bw_wdd, bw_wb, bw_ewb]
        data.append(data_entry)
    for test_point in test_vector_large:
        bw_wdd = test_write_device_dram_channel(1, 0, test_point)
        bw_wb = test_write_buffer(1, 0, test_point)
        bw_ewb = test_enqueue_write_buffer(1, 0, test_point)
        data_entry = [test_point, bw_wdd, bw_wb, bw_ewb]
        data.append(data_entry)
    generate_csv(file_name, header, data)
    return


@pytest.mark.parametrize(
    "iteration, test_vector_small, test_vector_large",
    [(2, np.array([8192, 32768, 131072, 524288, 2097152, 8388608]), np.array([33554432, 134217728, 536870912]))],
)
def test_pcie_d2h_dram(iteration, test_vector_small, test_vector_large):
    file_name = PROFILER_LOGS_DIR / "moreh_old_D2H_DRAM_Bandwidth.csv"
    header = ["Transfer Size", "ReadFromDeviceDRAMChannel", "ReadFromBuffer", "EnqueueReadBuffer"]
    data = []
    for test_point in test_vector_small:
        bw_wdd = test_read_device_dram_channel(iteration, 0, test_point)
        bw_wb = test_read_buffer(iteration, 0, test_point)
        bw_ewb = test_enqueue_read_buffer(iteration, 0, test_point)
        data_entry = [test_point, bw_wdd, bw_wb, bw_ewb]
        data.append(data_entry)
    for test_point in test_vector_large:
        bw_wdd = test_read_device_dram_channel(1, 0, test_point)
        bw_wb = test_read_buffer(1, 0, test_point)
        bw_ewb = test_enqueue_read_buffer(1, 0, test_point)
        data_entry = [test_point, bw_wdd, bw_wb, bw_ewb]
        data.append(data_entry)
    generate_csv(file_name, header, data)
    return


@pytest.mark.parametrize(
    "arch, iteration, L1_size, test_vector",
    [
        ("grayskull", 2, 1048576, np.array([4096, 16384, 65536, 262144, 1048576, 4194304, 16777216])),
        ("wormhole_b0", 2, 1499136, np.array([4096, 16384, 65536, 262144, 1048576, 4194304, 16777216])),
        ("blackhole", 2, 1499136, np.array([4096, 16384, 65536, 262144, 1048576, 4194304, 16777216])),
    ],
)
def test_pcie_h2d_l1(arch, iteration, L1_size, test_vector):
    file_name = PROFILER_LOGS_DIR / "moreh_old_H2D_L1_Bandwidth.csv"
    header = ["Transfer Size", "WriteToDeviceL1", "WriteToBuffer", "EnqueueWriteBuffer"]
    data = []
    for test_point in test_vector:
        if test_point < L1_size:
            bw_wdd = test_write_device_l1(iteration, 1, test_point)
        else:
            bw_wdd = 0
        bw_wb = test_write_buffer(iteration, 1, test_point)
        bw_ewb = test_enqueue_write_buffer(iteration, 1, test_point)
        data_entry = [test_point, bw_wdd, bw_wb, bw_ewb]
        data.append(data_entry)
    generate_csv(file_name, header, data)
    return


@pytest.mark.parametrize(
    "arch, iteration, L1_size, test_vector",
    [
        ("grayskull", 2, 1048576, np.array([4096, 16384, 65536])),
        ("wormhole_b0", 2, 1499136, np.array([4096, 16384, 65536])),
        ("blackhole", 2, 1499136, np.array([4096, 16384, 65536])),
    ],
)
def test_pcie_d2h_l1(arch, iteration, L1_size, test_vector):
    file_name = PROFILER_LOGS_DIR / "moreh_old_D2H_L1_Bandwidth.csv"
    header = ["Transfer Size", "ReadFromDeviceL1", "ReadFromBuffer", "EnqueueReadBuffer"]
    data = []
    for test_point in test_vector:
        if test_point < L1_size:
            bw_wdd = test_read_device_l1(iteration, 1, test_point)
        else:
            bw_wdd = 0
        bw_wb = test_read_buffer(iteration, 1, test_point)
        bw_ewb = test_enqueue_read_buffer(iteration, 1, test_point)
        data_entry = [test_point, bw_wdd, bw_wb, bw_ewb]
        data.append(data_entry)
    generate_csv(file_name, header, data)
    return
