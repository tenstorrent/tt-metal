// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

typedef struct {
    char metric_name[32];       // TODO: I'm not sure we should keep this.
    uint16_t subsystem;         // 0 = ARC, 1 = ??, 2 = ??
    uint16_t metric_code;
    uint32_t metric_value;
} Metric;

typedef struct {
    char metric_name[32];
    char str_value[64];
} MetricString;

typedef struct {
    uint32_t num_strs;
    MetricString strs[64];
} MetricsStaticStrings;

typedef struct {
    uint32_t num_metrics;
    Metric metrics[256];
} MetricsInitial;

typedef struct {
    uint32_t num_metrics;
    Metric updated_metrics[256];
    Metric original_metrics[256];
} MetricsUpdated;

typedef struct {
    uint32_t message_type;
    uint32_t message_pages;
} MetricsMessageHeader;

