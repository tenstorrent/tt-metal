// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

typedef struct {
    uint16_t subsystem;    // 0 = ARC, 1 = ??, 2 = ??
    uint16_t metric_code;
    uint16_t type;
    uint32_t metric_value;
} Metric;

typedef struct {
    char metric_name[32];
    char metric_value[64]
} MetricString;

typedef struct {
    uint32_t num_metrics;
    MetricString strings[64];
} MetricsStaticStrings;

typedef struct {
    uint32_t num_metrics;
    uint32_t num_bytes;             // Total size of this struct, based on how many metrics we're sending.
    Metric metrics[256];
} MetricsInitial;

typedef struct {
    uint32_t num_metrics;
    uint32_t num_bytes;             // Total size of this truct, based on how many metrics we're sending.
    Metric updated_metrics[256];
    Metric original_metrics[256];
} MetricsUpdated;

typedef struct {
    uint32_t message_type;
    uint32_t message_len;
} MetricMessage

