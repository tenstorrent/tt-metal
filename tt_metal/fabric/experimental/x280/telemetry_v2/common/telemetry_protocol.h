// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

#define PROTOCOL_VERSION 20261203 // Dec 3, 2026 is the current protocol version.

// The first message we send.
typedef struct {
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
    uint32_t metric_tag;
    uint32_t metric_value;
} Metric;

typedef struct {
    uint32_t num_metrics;
    uint32_t table_version;
    Metric metrics[256];
} MetricsInitial;

typedef struct {
    uint32_t num_metrics;
    uint32_t table_version;
    Metric updated_metrics[256];
    Metric original_metrics[256];
} MetricsUpdated;


// Header we attach to all messages.
typedef struct {
    uint32_t protocol_version;
    uint32_t message_type;
    uint32_t message_pages;
} MetricsMessageHeader;

