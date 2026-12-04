#include <stdint.h>
#include <stddef.h>

#include "rt/x280_hw.h"
#include "noc.h"
#include "rt/x280_idle.h"

#include "common/arc_info.h"
#include "common/heart_beat.h"
#include "common/telemetry_protocol.h"
#include "telemetry_helpers.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

static ArcInfo g_arc_info = {.do_not_put_into_bss_pal = 1867, .version = 0, .length = 0};
static uint32_t g_arc_values[256] = {1867};


// TODO: Put in common place so both sides can grab it.
#define kConfigAddr 0x08133000

typedef struct {
    uint32_t bytes_sent;
    uint32_t num_downstreams;
    uint32_t write_ptr;
    uint32_t bytes_sent_addr_lo;
    uint32_t fifo_addr_lo;
    uint32_t fifo_size;
    uint32_t is_d2h;
    uint32_t pad0;
    uint32_t bytes_acked;
    uint32_t pad1[3];
    uint32_t bytes_sent_addr_hi;
    uint32_t fifo_addr_hi;
    uint32_t pcie_xy_enc;
    uint32_t pad2;
} D2HSocketConfig;

_Static_assert(offsetof(D2HSocketConfig, bytes_sent) == 0u, "bytes_sent");
_Static_assert(offsetof(D2HSocketConfig, is_d2h) == 24u, "is_d2h");
_Static_assert(offsetof(D2HSocketConfig, bytes_acked) == 32u, "bytes_acked");
_Static_assert(offsetof(D2HSocketConfig, bytes_sent_addr_hi) == 48u, "enc");
_Static_assert(sizeof(D2HSocketConfig) == 64u, "size");

static volatile D2HSocketConfig* const g_socket_config = (volatile D2HSocketConfig*) kConfigAddr;

// TODO: Move this to a common place so both sending and receiving side agree.
const uint32_t kPageSizeBytes = 64;


static volatile Heartbeat* g_heartbeat = (volatile Heartbeat*)X280_STANDALONE_HEARTBEAT_ADDR;
const uint64_t g_ticks_per_ms = X280_MTIME_HZ / 1000;
const uint64_t g_ticks_per_1s = g_ticks_per_ms * 1000;
const uint64_t g_ticks_per_2s = g_ticks_per_ms * 2000;
const uint64_t g_ticks_per_5s = g_ticks_per_ms * 5000;
uint64_t g_next_heartbeat = 1867;


void heart_beat() {
    if (x280_mtime() >= g_next_heartbeat) {
        g_next_heartbeat += g_ticks_per_ms;
        g_heartbeat->counter = g_heartbeat->counter + 1;
        if (g_heartbeat->counter >= UINT64_MAX-1) {
            g_heartbeat->counter = 1;
        }
    }
}


bool read_arc() {
    bool result = true;

    x280_noc_coord_t coords = {.x = 8, .y = 0};
    volatile uint32_t* arc_table_ptr = NULL;
    noc_window_status_t win_status = noc_open_window_2m(
        16, /* ARC can overwrite 0-15. */
        coords,
        0x80030434, /* SCRATCH_RAM_13 on ARC. */
        NOC_ORDER_DEFAULT,
        (volatile void**)&arc_table_ptr);
    if (win_status != NOC_WINDOW_OPEN) {
        result = false;
        goto cleanup;
    }

    // Just keep looping untl we see the value goto non-zero.
    // TODO: We should give up at some point?
    while (*arc_table_ptr == 0) {
        heart_beat();
    }

    // We now have the address of the table, map that in.
    volatile uint32_t* arc_table = NULL;
    win_status = noc_open_window_2m(
        16, /* ARC can overwrite 0-15. */
        coords,
        *arc_table_ptr, /* value in SCRATCH_RAM_13 on ARC. */
        NOC_ORDER_DEFAULT,
        (volatile void**)&arc_table);
    if (win_status != NOC_WINDOW_OPEN) {
        result = false;
        goto cleanup;
    }

    g_arc_info.version = arc_table[0];
    g_arc_info.length = arc_table[1] > 256 ? 256 : arc_table[1];
    copy_u32_memory(g_arc_info.data, arc_table + 2, g_arc_info.length);

cleanup:
    noc_clear_tlb_2m(16);

    return result;
}

uint32_t get_arc_value(uint16_t value_index) {
    uint32_t value = 0;

    x280_noc_coord_t coords = {.x = 8, .y = 0};
    volatile uint32_t* arc_value_table_ptr = NULL;
    noc_window_status_t win_status = noc_open_window_2m(
        16, /* ARC can overwrite 0-15. */
        coords,
        0x80030430, /* SCRATCH_RAM_12 on ARC. */
        NOC_ORDER_DEFAULT,
        (volatile void**)&arc_value_table_ptr);
    if (win_status != NOC_WINDOW_OPEN) {
        goto cleanup;
    }

    // We now have the address of the value table, map that in.
    volatile uint32_t* arc_value_table = NULL;
    win_status = noc_open_window_2m(
        16, /* ARC can overwrite 0-15. */
        coords,
        *arc_value_table_ptr, /* value in SCRATCH_RAM_12 on ARC. */
        NOC_ORDER_DEFAULT,
        (volatile void**)&arc_value_table);
    if (win_status != NOC_WINDOW_OPEN) {
        goto cleanup;
    }

    value = arc_value_table[value_index];

cleanup:
    noc_clear_tlb_2m(16);

    return value;
}

uint32_t calculate_pages(uint32_t bytes_to_send) {
    if (bytes_to_send == 0) {
        return 0;
    }

    uint32_t padding = (kPageSizeBytes - bytes_to_send % kPageSizeBytes) % kPageSizeBytes;
    return (bytes_to_send + padding) / kPageSizeBytes;
}

bool wait_for_room(
    uint32_t bytes_to_send
) {
    // Nothing to send?
    if (bytes_to_send == 0) {
        return false;
    }

    // Too much to send?
    if (bytes_to_send > g_socket_config->fifo_size) {
        return false;
    }

    // Pad to a 64-byte page.
    uint32_t padding = (kPageSizeBytes - bytes_to_send % kPageSizeBytes) % kPageSizeBytes;
    bytes_to_send += padding; 

    uint64_t last_change_time = x280_mtime();
    uint32_t curr_bytes_acked = 0;
    uint32_t bytes_acked = 0;
    uint32_t bytes_free = 0;
    do {
        heart_beat();

        x280_fence_iorw();
        bytes_acked = g_socket_config->bytes_acked;
        if (bytes_acked != curr_bytes_acked) {
            last_change_time = x280_mtime();
            curr_bytes_acked = bytes_acked;
        }

        // Check how long it's been since a change.
        if (x280_mtime() - last_change_time >= g_ticks_per_2s) {
            return false;
        }

        uint32_t bytes_sent = g_socket_config->bytes_sent;
        
        bytes_free = g_socket_config->fifo_size - (bytes_sent - bytes_acked);

        x280_pause();
    } while (bytes_free < bytes_to_send);

    return true;
}

bool write_data_to_socket(
    const uint8_t* src_bytes, 
    size_t num_bytes,
    uint64_t fifo_addr,
    uint64_t bytes_sent_addr,
    const x280_noc_coord_t* coords
) {
    heart_beat();


    bool result = wait_for_room(num_bytes);
    if (!result) {
        return false;
    }

    volatile uint8_t* fifo_ptr = NULL;
    noc_window_status_t win_status = noc_open_window_2m(
        16,             
        *coords,
        fifo_addr,    /* The address where the fifo lives. */
        NOC_ORDER_STRICT,
        (volatile void**)&fifo_ptr);
    if (win_status != NOC_WINDOW_OPEN) {
        result = false;
        goto cleanup;
    }

    // The total bytes includes the padding.
    uint32_t pad_bytes = (kPageSizeBytes - num_bytes % kPageSizeBytes) % kPageSizeBytes;
    uint32_t total_bytes = num_bytes + pad_bytes;
    uint32_t fifo_size = g_socket_config->fifo_size;
    uint32_t offset = g_socket_config->write_ptr;
  
    for (uint32_t i = 0; i < total_bytes; ++i) {
        if (i < num_bytes) {
            fifo_ptr[offset] = src_bytes[i];
        } else {
            // This is the padding we need to write to be on 64-byte page boundaries.
            fifo_ptr[offset] = 0;
        }
    
        ++offset;
        if (offset >= fifo_size) {
            offset = 0;
        }

        // Send a heartbeat every page.
        if (i % kPageSizeBytes == 0) {
            heart_beat();
        }
    }
    g_socket_config->write_ptr = offset;

    x280_fence_iorw();

    // Now let the other side know how much data we wrote.
    volatile uint32_t* bytes_sent_ptr = NULL;
    win_status = noc_open_window_2m(
        16,             
        *coords,
        bytes_sent_addr,    /* The address where the fifo lives. */
        NOC_ORDER_STRICT,
        (volatile void**)&bytes_sent_ptr);
    if (win_status != NOC_WINDOW_OPEN) {
        result = false;
        goto cleanup;
    }

    heart_beat();
    *bytes_sent_ptr = g_socket_config->bytes_sent + total_bytes;
    g_socket_config->bytes_sent += total_bytes;
    
cleanup:
    noc_clear_tlb_2m(16);

    return result;
}


uint32_t build_static_strings(MetricsStaticStrings* static_strs) {
    clear_memory(static_strs, sizeof(MetricsStaticStrings));

    const char* name = "tt_firmware_version";
    copy_memory(static_strs->strs[0].metric_name, name, str_len(name));
    const char* value = "0.0.1-alpha";
    copy_memory(static_strs->strs[0].str_value, value, str_len(value));

    name = "tt_firmware_author";
    copy_memory(static_strs->strs[1].metric_name, name, str_len(name));
    value = "yzabuairTT";
    copy_memory(static_strs->strs[1].str_value, value, str_len(value));

    static_strs->num_strs = 2;

    return static_strs->num_strs * sizeof(MetricString) + sizeof(uint32_t);
}

bool write_protocol_message_to_socket(
    const uint8_t* message,
    uint32_t size,
    uint32_t message_type,
    uint64_t fifo_addr,
    uint64_t bytes_sent_addr,
    const x280_noc_coord_t* coords
) {
    MetricsMessageHeader header;

    header.message_type = message_type;
    header.protocol_version = PROTOCOL_VERSION;
    header.message_pages = calculate_pages(size);

    bool result = write_data_to_socket(
        (const uint8_t*) &header,
        sizeof(MetricsMessageHeader),
        fifo_addr,
        bytes_sent_addr,
        coords
    );
    if (!result) {
        return false;
    }
    
    // Write the static strings to the socket.
    result = write_data_to_socket(
        message,
        size,
        fifo_addr,
        bytes_sent_addr,
        coords
    );
    if (!result) {
        return false;
    }

    return true;
}

uint32_t build_bonjour_message(Bonjour* hello) {
    hello->page_size = kPageSizeBytes;
    hello->fifo_size = g_socket_config->fifo_size;

    return sizeof(Bonjour);
}

uint32_t build_initial_metrics_message(MetricsInitial* initial) {
    clear_memory(initial, sizeof(MetricsInitial));
    // Make a message to fire out the arc data.
    for(int i = 0; i < g_arc_info.length && i < ARRAY_SIZE(initial->metrics); ++i) {
        uint32_t curr_word = g_arc_info.data[i];
        uint16_t tag_index = curr_word & 0xFFFF;
        uint16_t value_offset = curr_word >> 16;
        if (tag_index >= NUMBER_OF_TAGS) {
            initial->metrics[i].metric_tag = UNKNOWN_TAG;
            initial->metrics[i].metric_value = 0;
            g_arc_values[i] = 0;
        } else {
            initial->metrics[i].subsystem = 1;
            initial->metrics[i].metric_tag = tag_index;
            initial->metrics[i].metric_value = get_arc_value(value_offset);
            g_arc_values[i] = initial->metrics[i].metric_value;
        }

        if (i % 5 == 0) {
            heart_beat();
        }
    }
    initial->num_metrics = g_arc_info.length;
    initial->table_version = g_arc_info.version;

    return (initial->num_metrics * sizeof(Metric)) + sizeof(uint32_t) + sizeof(uint32_t);
}

uint32_t build_updated_metrics_message(MetricsUpdated* updated) {
    clear_memory(updated, sizeof(MetricsUpdated));

    int updated_metrics_idx = 0;
    for(int i = 0; i < g_arc_info.length && i < ARRAY_SIZE(updated->metrics); ++i) {
        uint32_t curr_word = g_arc_info.data[i];
        uint16_t tag_index = curr_word & 0xFFFF;
        uint16_t value_offset = curr_word >> 16;
        if (tag_index < NUMBER_OF_TAGS) {
            // Check if the value has changed.
            uint32_t value = get_arc_value(value_offset);
            if (value != g_arc_values[i]) {
                updated->metrics[updated_metrics_idx].subsystem = 1;
                updated->metrics[updated_metrics_idx].metric_tag = tag_index;
                updated->metrics[updated_metrics_idx].metric_value = get_arc_value(value_offset);
                g_arc_values[i] = updated->metrics[updated_metrics_idx].metric_value;
                ++updated_metrics_idx;
            }
        }

        if (i % 5 == 0) {
            heart_beat();
        }

    } // for()

    updated->num_metrics = updated_metrics_idx;
    updated->table_version = g_arc_info.version;

    return (updated->num_metrics * sizeof(Metric)) + sizeof(uint32_t) + sizeof(uint32_t);
}

void wait_for_connection(
    uint64_t* fifo_addr,
    uint64_t* bytes_sent_addr,
    x280_noc_coord_t* coords
) {
    *fifo_addr = 0;
    *bytes_sent_addr = 0;
    clear_memory(coords, sizeof(x280_noc_coord_t));

    // Make sure config is there.
    // TODO: Should we give up at some point.
    for(;;) {
        x280_fence_iorw();
        heart_beat();
        if (g_socket_config->is_d2h == 1 &&
            g_socket_config->bytes_sent == 0 &&
            g_socket_config->fifo_size >= 1 &&
            g_socket_config->pcie_xy_enc != 0) {
            break;
        } 
        x280_pause();
    }

    // Fifo Address.
    uint64_t addr_high = g_socket_config->fifo_addr_hi;
    uint64_t addr_lo =  g_socket_config->fifo_addr_lo;
    *fifo_addr = addr_high << 32;
    *fifo_addr += addr_lo;

    // Bytes sent addr.
    addr_high = g_socket_config->bytes_sent_addr_hi;
    addr_lo = g_socket_config->bytes_sent_addr_lo;
    *bytes_sent_addr = addr_high << 32;
    *bytes_sent_addr += addr_lo;

    // PCIE tile co-ords that we need to send data to host.
    uint32_t pcie_xy_enc = g_socket_config->pcie_xy_enc;
    coords->x = pcie_xy_enc & 0x3F;
    coords->y = (pcie_xy_enc >> 6) & 0x3F;

    // X280_noc_coord_t coords = {
    //     .x = pcie_xy_enc & 0x3F,
    //     .y = (pcie_xy_enc >> 6) & 0x3F
    // };
}

bool send_initial_connection_data(
    uint64_t fifo_addr,
    uint64_t bytes_sent_addr,
    x280_noc_coord_t* coords
) {
    // Send the hello message.
    Bonjour hello;
    uint32_t bytes = build_bonjour_message(&hello);
    bool result = write_protocol_message_to_socket(
        (const uint8_t*) &hello,
        bytes,
        0,
        fifo_addr,
        bytes_sent_addr,
        coords
    );
    if (!result) {
        return false;
    }

    // Send the first static strings table.
    MetricsStaticStrings static_strs;
    bytes = build_static_strings(&static_strs);
    result = write_protocol_message_to_socket(
        (const uint8_t*) &static_strs,
        bytes,
        1,
        fifo_addr,
        bytes_sent_addr,
        coords
    );
    if (!result) {
        return false;
    }

    // Send the initial metrics snapshot.
    result = read_arc();
    if (!result) {
        // Go back into waiting state?
        return false;
    }

    MetricsInitial initial;
    bytes = build_initial_metrics_message(&initial);
    result = write_protocol_message_to_socket(
        (const uint8_t*) &initial,
        bytes,
        2,
        fifo_addr,
        bytes_sent_addr,
        coords
    );
    if (!result) {
        return false;
    }

    return true;
}

int main(uint64_t hartid) {
    if (hartid == 0) {
        clear_memory(g_heartbeat, sizeof(Heartbeat));
        g_heartbeat->counter = 0;
        x280_fence_ow();
        g_heartbeat->magic = X280_STANDALONE_HEARTBEAT_MAGIC;

        uint64_t fifo_addr = 0;
        uint64_t bytes_sent_addr = 0;
        x280_noc_coord_t coords;
        clear_memory(&coords, sizeof(x280_noc_coord_t));

        bool connection_flag = true;
        uint64_t next_work = x280_mtime() + g_ticks_per_1s;

        uint32_t last_bytes_acked = 0;
        uint64_t last_ack_time = x280_mtime();
        uint32_t expected_bytes_sent = 0;
        for(;;) {
            if (connection_flag) {
                wait_for_connection(
                    &fifo_addr,
                    &bytes_sent_addr,
                    &coords
                );
                bool result = send_initial_connection_data(
                    fifo_addr,
                    bytes_sent_addr,
                    &coords
                );
                if (!result) {
                    connection_flag = true;
                } else {
                    connection_flag = false;

                    last_bytes_acked = g_socket_config->bytes_acked;
                    last_ack_time = x280_mtime();
                    expected_bytes_sent = g_socket_config->bytes_sent;
                }
            }

            // Check if bytes acked has done anything in the last little while.
            if (!connection_flag) {
                x280_fence_iorw();
                uint32_t bytes_sent = g_socket_config->bytes_sent;
                uint32_t bytes_acked = g_socket_config->bytes_acked;
            
                if (bytes_sent != expected_bytes_sent) {
                    connection_flag = true;
                } else if (bytes_sent == bytes_acked || bytes_acked != last_bytes_acked) {
                    last_bytes_acked = bytes_acked;
                    last_ack_time = x280_mtime();
                } else if (x280_mtime() - last_ack_time >= g_ticks_per_2s) {
                    connection_flag = true;
                }
            }

            if (!connection_flag && x280_mtime() >= next_work) {
                next_work += g_ticks_per_1s;

                MetricsUpdated updated;
                uint32_t bytes = build_updated_metrics_message(&updated);
                bool result = write_protocol_message_to_socket(
                    (const uint8_t*) &updated,
                    bytes,
                    3,
                    fifo_addr,
                    bytes_sent_addr,
                    &coords
                );   
                if (!result) {
                    connection_flag = true;
                } else {
                    expected_bytes_sent = g_socket_config->bytes_sent;
                }

            }

            heart_beat();
            x280_pause();
        }

        return 0;
    }

    for (;;) {
        x280_pause();
    }
}