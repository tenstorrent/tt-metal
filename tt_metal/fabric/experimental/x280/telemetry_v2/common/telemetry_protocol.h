// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

// The first message we send.
typedef struct {
    uint32_t boot_count;
    uint32_t page_size;
    uint32_t fifo_size;
} Bonjour;

// The static strings table contains strings that will not change.
typedef struct {
    char metric_name[32];
    char str_value[64];
} MetricString;

typedef struct {
    uint32_t num_strs;
    MetricString strs[64];
} MetricsStaticStrings;

// The metric values we read from the various subsystems.
typedef struct {
    uint16_t subsystem;         // 0 = Unknown, 1 = ARC
    uint32_t metric_code;
    uint32_t metric_value;
} Metric;

typedef struct {
    uint32_t num_metrics;
    Metric metrics[256];
} MetricsInitial;

typedef struct {
    uint32_t num_metrics;
    Metric updated_metrics[256];
    Metric original_metrics[256];
} MetricsUpdated;


// Header we attach to all messages.
typedef struct {
    uint32_t protocol_version;
    uint32_t message_type;
    uint32_t message_pages;
} MetricsMessageHeader;

