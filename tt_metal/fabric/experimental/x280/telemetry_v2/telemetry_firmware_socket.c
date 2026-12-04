#include <stdint.h>
#include <stddef.h>

#include "rt/x280_hw.h"
#include "noc.h"
#include "rt/x280_idle.h"

#include "arc_info.h"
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
const uint64_t g_ticks_per_2s = g_ticks_per_ms * 2000;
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

void wait_for_room(
    uint32_t bytes_to_send
) {
    // Nothing to send?
    if (bytes_to_send == 0) {
        return;
    }

    // Too much to send?
    if (bytes_to_send > g_socket_config->fifo_size) {
        return;
    }

    // Pad to a 64-byte page.
    uint32_t padding = (kPageSizeBytes - bytes_to_send % kPageSizeBytes) % kPageSizeBytes;
    bytes_to_send += padding; 

    uint32_t bytes_acked = 0;
    uint32_t bytes_free = 0;
    do {
        heart_beat();

        x280_fence_iorw();
        bytes_acked = g_socket_config->bytes_acked;

        uint32_t bytes_sent = g_socket_config->bytes_sent;
        
        bytes_free = g_socket_config->fifo_size - (bytes_sent - bytes_acked);
    } while (bytes_free < bytes_to_send);
}

void write_data_to_socket(
    const uint8_t* src_bytes, 
    size_t num_bytes,
    const x280_noc_coord_t* coords,
    uint64_t fifo_addr,
    uint64_t bytes_sent_addr
) {
    heart_beat();

    wait_for_room(num_bytes);

    
    volatile uint8_t* fifo_ptr = NULL;
    noc_window_status_t win_status = noc_open_window_2m(
        16,             
        *coords,
        fifo_addr,    /* The address where the fifo lives. */
        NOC_ORDER_STRICT,
        (volatile void**)&fifo_ptr);
    if (win_status != NOC_WINDOW_OPEN) {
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
        goto cleanup;
    }

    heart_beat();
    *bytes_sent_ptr = g_socket_config->bytes_sent + total_bytes;
    g_socket_config->bytes_sent += total_bytes;
    
cleanup:
    noc_clear_tlb_2m(16);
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
    const x280_noc_coord_t* coords,
    uint64_t fifo_addr,
    uint64_t bytes_sent_addr
) {
    MetricsMessageHeader header;

    header.message_type = message_type;
    header.protocol_version = PROTOCOL_VERSION;
    header.message_pages = calculate_pages(size);

    write_data_to_socket(
        (const uint8_t*) &header,
        sizeof(MetricsMessageHeader),
        coords,
        fifo_addr,
        bytes_sent_addr);

    
    // Write the static strings to the socket.
    write_data_to_socket(
        message,
        size,
        coords,
        fifo_addr,
        bytes_sent_addr);

    return true;
}

// bool write_static_string_message_to_socket(
//     MetricsStaticStrings* static_strs,
//     uint32_t size,
//     const x280_noc_coord_t* coords,
//     uint64_t fifo_addr,
//     uint64_t bytes_sent_addr
// ) {
//     MetricsMessageHeader header;

//     header.message_type = 1;
//     header.protocol_version = PROTOCOL_VERSION;

//     // uint32_t padding = (kPageSizeBytes - size % kPageSizeBytes) % kPageSizeBytes;
//     // header.message_pages = (size + padding) / kPageSizeBytes;
//     header.message_pages = calculate_pages(size);

//     write_data_to_socket(
//         (const uint8_t*) &header,
//         sizeof(MetricsMessageHeader),
//         coords,
//         fifo_addr,
//         bytes_sent_addr);

    
//     // Write the static strings to the socket.
//     write_data_to_socket(
//         (const uint8_t*) static_strs,
//         size,
//         coords,
//         fifo_addr,
//         bytes_sent_addr);

//     return true;
// }


uint32_t build_bonjour_message(Bonjour* hello) {
    hello->page_size = kPageSizeBytes;
    hello->fifo_size = g_socket_config->fifo_size;

    return sizeof(Bonjour);
}

// bool write_bonjour_message_to_socket(
//     const Bonjour* hello,
//     uint32_t size,
//     const x280_noc_coord_t* coords,
//     uint64_t fifo_addr,
//     uint64_t bytes_sent_addr 
// ) {
//     MetricsMessageHeader header;

//     header.message_type = 0;
//     header.protocol_version = PROTOCOL_VERSION;

//     // uint32_t padding = (kPageSizeBytes - size % kPageSizeBytes) % kPageSizeBytes;
//     // header.message_pages = (size + padding) / kPageSizeBytes;
//     header.message_pages = calculate_pages(size);

//     write_data_to_socket(
//         (const uint8_t*) &header,
//         sizeof(MetricsMessageHeader),
//         coords,
//         fifo_addr,
//         bytes_sent_addr);

    
//     // Write the static strings to the socket.
//     write_data_to_socket(
//         (const uint8_t*) hello,
//         size,
//         coords,
//         fifo_addr,
//         bytes_sent_addr);

//     return true;
// }

uint32_t build_initial_metrics_message(MetricsInitial* initial) {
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
    }
    initial->num_metrics = g_arc_info.length;
    initial->table_version = g_arc_info.version;

    return (initial->num_metrics * sizeof(Metric)) + sizeof(uint32_t);
}

// bool write_initial_metrics_message_to_socket(
//     const MetricsInitial* initial,
//     uint32_t size,
//     const x280_noc_coord_t* coords,
//     uint64_t fifo_addr,
//     uint64_t bytes_sent_addr 
// ) {
//     return true;
// } 

uint32_t build_updated_metrics_message(MetricsUpdated* updated) {
    clear_memory(updated, sizeof(MetricsUpdated));

    return 2;
}

// bool write_updated_metrics_message_to_socket(
//     const MetricsUpdated* updated,
//     uint32_t size,
//     const x280_noc_coord_t* coords,
//     uint64_t fifo_addr,
//     uint64_t bytes_sent_addr 
// ) {
//     return true;
// } 



// size_t init_arc_data_in_table(size_t start_index) {
//     size_t curr_idx = start_index;
//     size_t str_idx = start_index;
//     size_t num_idx = 0;
//     for (int i = 0; i < g_arc_info.length && curr_idx < 128; ++i) {
//         uint32_t curr_word = g_arc_info.data[i];
//         uint16_t tag_index = curr_word & 0xFFFF;
//         uint16_t value_offset = curr_word >> 16;

//         if (tag_index >= NUMBER_OF_TAGS) {
//             copy_memory(g_table->labels[curr_idx].metric_name, TT_ARC_TAG_NAME_STR, str_len(TT_ARC_TAG_NAME_STR));
//             copy_memory(
//                 g_table->str_values[str_idx].str_value, TT_ARC_UNKNOWN_TAG_STR, str_len(TT_ARC_UNKNOWN_TAG_STR));
//             g_table->labels[curr_idx].metric_type = 1;
//             g_table->labels[curr_idx].value_index = str_idx;
//             g_table->labels[curr_idx].arc_index = 999;
//             ++curr_idx;
//             ++str_idx;
//         } else {
//             copy_memory(
//                 g_table->labels[curr_idx].metric_name, g_arc_tag_names[tag_index], str_len(g_arc_tag_names[tag_index]));
//             g_table->labels[curr_idx].arc_index = value_offset;
//             if (value_offset >= g_arc_info.length) {
//                 copy_memory(
//                     g_table->str_values[str_idx].str_value,
//                     TT_ARC_INVALID_VALUE_STR,
//                     str_len(TT_ARC_INVALID_VALUE_STR));
//                 g_table->labels[curr_idx].metric_type = 1;
//                 g_table->labels[curr_idx].value_index = str_idx;
//                 g_table->labels[curr_idx].arc_index = 999;
//                 ++str_idx;
//             } else {
//                 g_table->num_values[num_idx].num_value = get_arc_value(value_offset);
//                 g_table->labels[curr_idx].metric_type = 0;
//                 g_table->labels[curr_idx].value_index = num_idx;
//                 ++num_idx;
//             }
//             ++curr_idx;
//         }
//     }

//     return curr_idx;
// }

int main(uint64_t hartid) {
    if (hartid == 0) {
        clear_memory(g_heartbeat, sizeof(Heartbeat));
        g_heartbeat->counter = 0;
        x280_fence_ow();
        g_heartbeat->magic = X280_STANDALONE_HEARTBEAT_MAGIC;  

        // Make sure config is there.
        // TODO: Should we give up at some point.
        for(;;) {
            x280_fence_iorw();
            heart_beat();
            if (g_socket_config->is_d2h == 1 &&
                g_socket_config->fifo_size >= 1) {
                break;
            } 
            x280_pause();
        }

        // Fifo Address.
        uint64_t addr_high = g_socket_config->fifo_addr_hi;
        uint64_t addr_lo =  g_socket_config->fifo_addr_lo;
        uint64_t fifo_addr = addr_high << 32;
        fifo_addr += addr_lo;

        // Bytes sent addr.
        addr_high = g_socket_config->bytes_sent_addr_hi;
        addr_lo = g_socket_config->bytes_sent_addr_lo;
        uint64_t bytes_sent_addr = addr_high << 32;
        bytes_sent_addr += addr_lo;

        // PCIE tile co-ords that we need to send data to host.
        uint32_t pcie_xy_enc = g_socket_config->pcie_xy_enc;
        x280_noc_coord_t coords = {
            .x = pcie_xy_enc & 0x3F,
            .y = (pcie_xy_enc >> 6) & 0x3F
        };

        // Send the hello message.
        Bonjour hello;
        uint32_t bytes = build_bonjour_message(&hello);
        // write_bonjour_message_to_socket(
        //     &hello,
        //     bytes,
        //     &coords,
        //     fifo_addr,
        //     bytes_sent_addr            
        // );

        write_protocol_message_to_socket(
            (const uint8_t*) &hello,
            bytes,
            0,
            &coords,
            fifo_addr,
            bytes_sent_addr            
        );

        // Send the first static strings table.
        MetricsStaticStrings static_strs;
        bytes = build_static_strings(&static_strs);
        // write_static_string_message_to_socket(
        //     &static_strs,
        //     bytes,
        //     &coords,
        //     fifo_addr,
        //     bytes_sent_addr
        // );
        write_protocol_message_to_socket(
            (const uint8_t*) &static_strs,
            bytes,
            1,
            &coords,
            fifo_addr,
            bytes_sent_addr            
        );

        // Send the initial metrics snapshot.
        bool result = read_arc();
        if (!result) {
            // Not sure what I can do.
        }

        MetricsInitial initial;
        bytes = build_initial_metrics_message(&initial);
        // write_initial_metrics_message_to_socket(
        //     &initial,
        //     bytes,
        //     &coords,
        //     fifo_addr,
        //     bytes_sent_addr
        // );
        write_protocol_message_to_socket(
            (const uint8_t*) &initial,
            bytes,
            2,
            &coords,
            fifo_addr,
            bytes_sent_addr            
        );

        uint64_t next_work = x280_mtime() + g_ticks_per_2s;
        for(;;) {

            if (x280_mtime() >= next_work) {
                next_work += g_ticks_per_2s;



            }

            heart_beat();
            x280_pause();
        }
    }

    for (;;) {
        x280_pause();
    }
}