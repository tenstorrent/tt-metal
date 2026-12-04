// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/experimental/sockets/d2h_socket.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include "impl/context/metal_context.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"

#include "x280_metal_transport.hpp"
#include "x280_address_map.h"

#include <ftxui/component/component.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/elements.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/arc_info.h"
#include "common/telemetry_protocol.h"

using namespace ftxui;

namespace {

namespace dist = tt::tt_metal::distributed;

using Clock = std::chrono::steady_clock;

constexpr uint32_t kPageSize = 64;
constexpr uint32_t kFifoSize = kPageSize * 1000;
constexpr uint32_t kConfigAddr = 0x08133000;
constexpr uint32_t kMaxMessagePages = 256;
constexpr size_t kHistoryLength = 600;
constexpr size_t kMaxEvents = 300;
constexpr auto kFirmwareStaleAfter = std::chrono::seconds(5);
constexpr auto kMessageStaleAfter = std::chrono::seconds(15);
constexpr auto kBodyTimeout = std::chrono::seconds(3);
constexpr auto kHeartbeatPoll = std::chrono::seconds(1);
constexpr const char* kDefaultLogFile = "x280_telemetry_tui_socket.log";
constexpr const char* kArcPrefix = "TT_ARC_";

constexpr uint32_t kMessageBonjour = 0;
constexpr uint32_t kMessageStaticStrings = 1;
constexpr uint32_t kMessageInitialMetrics = 2;
constexpr uint32_t kMessageUpdatedMetrics = 3;

std::string format_double(const char* fmt, double value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), fmt, value);
    return buf;
}

std::string hex32(uint32_t value) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", value);
    return buf;
}

std::string dotted_bytes(uint32_t value) {
    char buf[32];
    std::snprintf(
        buf, sizeof(buf), "%u.%u.%u.%u", (value >> 24) & 0xFF, (value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF);
    return buf;
}

std::string arc_tag(const std::string& name) {
    const std::string prefix = kArcPrefix;
    if (name.rfind(prefix, 0) == 0) {
        return name.substr(prefix.size());
    }
    return name;
}

std::string format_duration(Clock::duration duration) {
    const auto total = std::chrono::duration_cast<std::chrono::seconds>(duration).count();
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld", total / 3600LL, (total / 60LL) % 60LL, total % 60LL);
    return buf;
}

template <size_t N>
std::string fixed_string(const char (&chars)[N]) {
    return std::string(chars, strnlen(chars, N));
}

struct Decoded {
    std::string text;
    std::optional<double> number;
};

Decoded decode_arc_value(const std::string& tag, uint32_t raw) {
    static const std::map<std::string, const char*> kUnits = {
        {"MAX_GDDR_TEMP", "°C"},      {"THM_LIMIT_SHUTDOWN", "°C"}, {"THM_LIMIT_THROTTLE", "°C"},
        {"VCORE", "mV"},              {"TDP", "W"},                 {"TDP_LIMIT_MAX", "W"},
        {"BOARD_POWER_LIMIT", "W"},   {"INPUT_POWER", "W"},         {"TDC", "A"},
        {"TDC_LIMIT_MAX", "A"},       {"AICLK", "MHz"},             {"AXICLK", "MHz"},
        {"ARCCLK", "MHz"},            {"L2CPUCLK0", "MHz"},         {"L2CPUCLK1", "MHz"},
        {"L2CPUCLK2", "MHz"},         {"L2CPUCLK3", "MHz"},         {"AICLK_LIMIT_MAX", "MHz"},
        {"AICLK_ARB_MIN", "MHz"},     {"AICLK_ARB_MAX", "MHz"},     {"FAN_SPEED", "%"},
        {"FAN_RPM", "rpm"},
    };
    static const std::set<std::string> kTopByteVersions = {"FLASH_BUNDLE_VERSION", "CM_FW_VERSION", "DM_APP_FW_VERSION"};
    static const std::set<std::string> kRawVersions = {"ETH_FW_VERSION", "DM_BL_FW_VERSION", "L2CPU_FW_VERSION"};
    static const std::set<std::string> kHex = {
        "BOARD_ID_HIGH",
        "BOARD_ID_LOW",
        "ASIC_ID",
        "ASIC_ID_HIGH",
        "ASIC_ID_LOW",
        "HARVESTING_STATE",
        "ETH_LIVE_STATUS",
        "GDDR_STATUS",
        "ENABLED_TENSIX_COL",
        "ENABLED_ETH",
        "ENABLED_GDDR",
        "ENABLED_L2CPU",
        "NOC_TRANSLATION",
        "GDDR_UNCORR_ERRS",
        "VDD_LIMITS",
    };

    if (tag == "ASIC_TEMPERATURE" || tag == "BOARD_TEMPERATURE") {
        const double celsius = static_cast<int32_t>(raw) / 65536.0;
        return {format_double("%.1f °C", celsius), celsius};
    }

    if (tag.rfind("GDDR_", 0) == 0 && tag.size() > 5 && tag.substr(tag.size() - 5) == "_TEMP") {
        const uint32_t b0 = raw & 0xFF, t0 = (raw >> 8) & 0xFF, b1 = (raw >> 16) & 0xFF, t1 = (raw >> 24) & 0xFF;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%u/%u  %u/%u °C", b0, t0, b1, t1);
        return {buf, static_cast<double>(std::max({b0, t0, b1, t1}))};
    }

    if (tag == "FAN_RPM" && raw == 0xFFFFFFFF) {
        return {"n/a", std::nullopt};
    }

    char version[48];
    if (kTopByteVersions.contains(tag)) {
        std::snprintf(version, sizeof(version), "%u.%u.%u", raw >> 24, (raw >> 16) & 0xFF, (raw >> 8) & 0xFF);
        if (tag == "FLASH_BUNDLE_VERSION" && (raw & 0xFF) != 0) {
            std::snprintf(version + std::strlen(version), sizeof(version) - std::strlen(version), "-rc%u", raw & 0xFF);
        }
        return {version, std::nullopt};
    }
    if (tag == "TT_FLASH_VERSION") {
        std::snprintf(version, sizeof(version), "%u.%u.%u", (raw >> 16) & 0xFF, (raw >> 8) & 0xFF, raw & 0xFF);
        return {version, std::nullopt};
    }
    if (tag == "GDDR_FW_VERSION") {
        std::snprintf(version, sizeof(version), "%u.%u", raw >> 16, raw & 0xFFFF);
        return {version, std::nullopt};
    }
    if (kRawVersions.contains(tag)) {
        return {dotted_bytes(raw), std::nullopt};
    }

    if (kHex.contains(tag)) {
        return {hex32(raw), std::nullopt};
    }

    auto unit = kUnits.find(tag);
    if (unit != kUnits.end()) {
        return {std::to_string(raw) + " " + unit->second, static_cast<double>(raw)};
    }

    return {std::to_string(raw), static_cast<double>(raw)};
}

struct Tile {
    int chip_id;
    tt::umd::CoreCoord core;
};

struct Reading {
    std::string name;
    uint32_t tag = 0;
    uint32_t value = 0;
};

struct Sample {
    Clock::time_point when;
    double value;
};

struct History {
    std::deque<Sample> samples;

    void add(std::optional<double> value, Clock::time_point now) {
        if (!value) {
            return;
        }
        samples.push_back({now, *value});
        if (samples.size() > kHistoryLength) {
            samples.pop_front();
        }
    }
};

struct Model {
    explicit Model(const Tile& tile_in) : tile(tile_in) {}

    std::mutex mutex;
    Tile tile;
    Clock::time_point started = Clock::now();

    bool hb_polled = false;
    bool magic_ok = false;
    uint64_t fw_counter = 0;
    Clock::time_point fw_counter_changed{};
    double fw_ticks_per_s = 0;
    Clock::time_point last_hb_poll{};
    std::string hb_error;

    bool got_hello = false;
    uint32_t hello_page_size = 0;
    uint32_t hello_fifo_size = 0;

    bool have_initial = false;
    uint32_t table_version = 0;
    std::vector<Reading> arc;
    std::map<std::string, std::string> strings;
    std::set<std::string> changed;

    uint64_t messages = 0;
    uint64_t updates = 0;
    uint64_t errors = 0;
    uint64_t bytes_received = 0;
    uint32_t last_update_metrics = 0;
    Clock::time_point last_message{};

    std::string last_error;
    Clock::time_point last_error_time{};

    History asic_temp;
    History power;
    History aiclk;

    std::deque<std::string> events;
};

const Reading* find_arc(const Model& model, const std::string& tag) {
    for (const auto& reading : model.arc) {
        if (arc_tag(reading.name) == tag) {
            return &reading;
        }
    }
    return nullptr;
}

std::optional<double> arc_number(const Model& model, const std::string& tag) {
    const auto* reading = find_arc(model, tag);
    if (reading == nullptr) {
        return std::nullopt;
    }
    return decode_arc_value(tag, reading->value).number;
}

std::string string_value(const Model& model, const std::string& name) {
    auto found = model.strings.find(name);
    if (found == model.strings.end()) {
        return "—";
    }
    return found->second;
}

void add_event(Model& model, const std::string& text_in) {
    const std::string line = format_duration(Clock::now() - model.started) + "  " + text_in;
    model.events.push_back(line);
    if (model.events.size() > kMaxEvents) {
        model.events.pop_front();
    }
}

void record_error(Model& model, const std::string& what) {
    std::lock_guard lock(model.mutex);
    ++model.errors;
    model.last_error = what;
    model.last_error_time = Clock::now();
    add_event(model, "error: " + what);
}

void record_history(Model& model, Clock::time_point now) {
    model.asic_temp.add(arc_number(model, "ASIC_TEMPERATURE"), now);
    model.power.add(arc_number(model, "TDP"), now);
    model.aiclk.add(arc_number(model, "AICLK"), now);
}

void apply_heartbeat(Model& model, uint64_t magic, uint64_t counter, const std::string& error) {
    std::lock_guard lock(model.mutex);
    const auto now = Clock::now();

    model.hb_polled = true;
    model.hb_error = error;
    model.magic_ok = error.empty() && magic == static_cast<uint64_t>(X280_STANDALONE_HEARTBEAT_MAGIC);
    if (model.magic_ok) {
        if (counter != model.fw_counter) {
            if (model.last_hb_poll != Clock::time_point{} && counter > model.fw_counter) {
                const double seconds = std::chrono::duration<double>(now - model.last_hb_poll).count();
                if (seconds > 0) {
                    model.fw_ticks_per_s = static_cast<double>(counter - model.fw_counter) / seconds;
                } else {
                    model.fw_ticks_per_s = 0;
                }
            }
            model.fw_counter_changed = now;
        } else {
            model.fw_ticks_per_s = 0;
        }
        if (model.fw_counter_changed == Clock::time_point{}) {
            model.fw_counter_changed = now;
        }
        model.fw_counter = counter;
    }
    model.last_hb_poll = now;
}

template <typename T>
std::vector<Reading> parse_metrics(const std::vector<uint8_t>& body, uint32_t& table_version) {
    T message;
    std::memset(&message, 0, sizeof(T));
    std::memcpy(&message, body.data(), std::min(body.size(), sizeof(T)));

    table_version = message.table_version;

    size_t count = message.num_metrics;
    count = std::min<size_t>(count, sizeof(message.metrics) / sizeof(message.metrics[0]));
    std::vector<Reading> readings;
    readings.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t tag = message.metrics[i].metric_tag;
        if (tag == UNKNOWN_TAG || tag >= NUMBER_OF_TAGS) {
            continue;
        }
        Reading reading;
        reading.name = g_arc_tag_names[tag];
        reading.tag = tag;
        reading.value = message.metrics[i].metric_value;
        readings.push_back(std::move(reading));
    }
    return readings;
}

class Receiver {
public:
    Receiver(
        dist::D2HSocket& socket,
        std::shared_ptr<x280::X280MetalTransport> transport,
        Model& model,
        ScreenInteractive& screen) :
        socket_(socket),
        transport_(std::move(transport)),
        model_(model),
        screen_(screen),
        thread_([this] { run(); }) {}

    ~Receiver() { stop(); }

    void stop() {
        stopping_ = true;
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:
    void run() {
        auto next_heartbeat = Clock::now();
        while (!stopping_) {
            const auto now = Clock::now();
            if (now >= next_heartbeat) {
                poll_heartbeat();
                next_heartbeat = now + kHeartbeatPoll;
                screen_.PostEvent(Event::Custom);
            }

            uint32_t available = 0;
            try {
                available = socket_.pages_available();
            } catch (const std::exception& e) {
                record_error(model_, e.what());
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                continue;
            }

            if (available == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }

            try {
                process_one_message();
            } catch (const std::exception& e) {
                record_error(model_, e.what());
            }
            screen_.PostEvent(Event::Custom);
        }
    }

    void poll_heartbeat() {
        uint64_t magic = 0;
        uint64_t counter = 0;
        std::string error;
        try {
            magic = transport_->read_u64(model_.tile.chip_id, model_.tile.core, X280_STANDALONE_HEARTBEAT_ADDR);
            if (magic == static_cast<uint64_t>(X280_STANDALONE_HEARTBEAT_MAGIC)) {
                counter = transport_->read_u64(
                    model_.tile.chip_id, model_.tile.core, X280_STANDALONE_HEARTBEAT_COUNTER_ADDR);
            }
        } catch (const std::exception& e) {
            error = e.what();
        }
        apply_heartbeat(model_, magic, counter, error);
    }

    bool read_pages(std::vector<uint8_t>& out, uint32_t pages) {
        const auto deadline = Clock::now() + kBodyTimeout;
        while (socket_.pages_available() < pages) {
            if (stopping_ || Clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        socket_.read(out.data(), pages);
        return true;
    }

    void process_one_message() {
        std::vector<uint8_t> page(kPageSize);
        socket_.read(page.data(), 1);

        MetricsMessageHeader header;
        std::memcpy(&header, page.data(), sizeof(MetricsMessageHeader));

        if (header.protocol_version != PROTOCOL_VERSION) {
            record_error(model_, "bad protocol version " + hex32(header.protocol_version) + ", resyncing");
            return;
        }
        if (header.message_pages > kMaxMessagePages) {
            record_error(model_, "message of " + std::to_string(header.message_pages) + " pages is too large");
            return;
        }

        std::vector<uint8_t> body(static_cast<size_t>(header.message_pages) * kPageSize);
        if (header.message_pages > 0) {
            if (!read_pages(body, header.message_pages)) {
                record_error(model_, "timed out waiting for the body of message type " +
                                         std::to_string(header.message_type));
                return;
            }
        }

        {
            std::lock_guard lock(model_.mutex);
            ++model_.messages;
            model_.bytes_received += static_cast<uint64_t>(header.message_pages + 1) * kPageSize;
            model_.last_message = Clock::now();
        }

        if (header.message_type == kMessageBonjour) {
            handle_bonjour(body);
        } else if (header.message_type == kMessageStaticStrings) {
            handle_static_strings(body);
        } else if (header.message_type == kMessageInitialMetrics) {
            handle_initial_metrics(body);
        } else if (header.message_type == kMessageUpdatedMetrics) {
            handle_updated_metrics(body);
        } else {
            record_error(model_, "unknown message type " + std::to_string(header.message_type));
        }
    }

    void handle_bonjour(const std::vector<uint8_t>& body) {
        Bonjour hello;
        std::memset(&hello, 0, sizeof(Bonjour));
        std::memcpy(&hello, body.data(), std::min(body.size(), sizeof(Bonjour)));

        std::lock_guard lock(model_.mutex);
        model_.got_hello = true;
        model_.hello_page_size = hello.page_size;
        model_.hello_fifo_size = hello.fifo_size;
        add_event(
            model_,
            "bonjour: page " + std::to_string(hello.page_size) + " B, fifo " + std::to_string(hello.fifo_size) + " B");
    }

    void handle_static_strings(const std::vector<uint8_t>& body) {
        auto strs = std::make_unique<MetricsStaticStrings>();
        std::memset(strs.get(), 0, sizeof(MetricsStaticStrings));
        std::memcpy(strs.get(), body.data(), std::min(body.size(), sizeof(MetricsStaticStrings)));

        const size_t count = std::min<size_t>(strs->num_strs, sizeof(strs->strs) / sizeof(strs->strs[0]));

        std::lock_guard lock(model_.mutex);
        for (size_t i = 0; i < count; ++i) {
            model_.strings[fixed_string(strs->strs[i].metric_name)] = fixed_string(strs->strs[i].str_value);
        }
        add_event(model_, "static strings: " + std::to_string(count));
    }

    void handle_initial_metrics(const std::vector<uint8_t>& body) {
        uint32_t table_version = 0;
        auto readings = parse_metrics<MetricsInitial>(body, table_version);

        std::lock_guard lock(model_.mutex);
        const auto now = Clock::now();
        model_.arc = std::move(readings);
        model_.table_version = table_version;
        model_.have_initial = true;
        model_.changed.clear();
        record_history(model_, now);
        add_event(model_, "initial metrics: " + std::to_string(model_.arc.size()));
    }

    void handle_updated_metrics(const std::vector<uint8_t>& body) {
        uint32_t table_version = 0;
        auto readings = parse_metrics<MetricsUpdated>(body, table_version);

        std::lock_guard lock(model_.mutex);
        const auto now = Clock::now();
        model_.changed.clear();
        for (const auto& incoming : readings) {
            bool found = false;
            for (auto& existing : model_.arc) {
                if (existing.tag == incoming.tag) {
                    existing.value = incoming.value;
                    found = true;
                    break;
                }
            }
            if (!found) {
                model_.arc.push_back(incoming);
            }
            model_.changed.insert(incoming.name);
        }
        model_.table_version = table_version;
        model_.last_update_metrics = static_cast<uint32_t>(readings.size());
        ++model_.updates;
        record_history(model_, now);
        add_event(model_, "update: " + std::to_string(readings.size()) + " changed");
    }

    dist::D2HSocket& socket_;
    std::shared_ptr<x280::X280MetalTransport> transport_;
    Model& model_;
    ScreenInteractive& screen_;
    std::atomic<bool> stopping_{false};
    std::thread thread_;
};

enum class Status { Live, Waiting, Stale, NoFirmware };

Status current_status(const Model& model) {
    if (!model.hb_polled) {
        return Status::Waiting;
    }
    if (!model.magic_ok) {
        return Status::NoFirmware;
    }
    const auto now = Clock::now();
    if (now - model.fw_counter_changed > kFirmwareStaleAfter) {
        return Status::Stale;
    }
    if (!model.have_initial) {
        return Status::Waiting;
    }
    if (now - model.last_message > kMessageStaleAfter) {
        return Status::Stale;
    }
    return Status::Live;
}

Element status_badge(Status status) {
    if (status == Status::Live) {
        return text("● LIVE") | color(Color::Green) | bold;
    }
    if (status == Status::Waiting) {
        return text("◌ WAITING") | color(Color::Yellow);
    }
    if (status == Status::Stale) {
        return text("◐ STALE") | color(Color::Yellow) | bold;
    }
    return text("■ NO FIRMWARE") | color(Color::Red) | bold;
}

Element heartbeat_indicator(const Model& model) {
    if (!model.magic_ok) {
        return hbox({text("♡ ") | color(Color::Red), text("no heartbeat") | dim});
    }
    const bool beating = Clock::now() - model.fw_counter_changed <= kFirmwareStaleAfter;
    std::string heart = "♡ ";
    Color heart_color = Color::Red;
    if (beating) {
        heart = "♥ ";
        heart_color = Color::Green;
    }
    return hbox({
        text(heart) | color(heart_color) | bold,
        text(std::to_string(model.fw_counter)),
        text(" (" + format_double("%.0f", model.fw_ticks_per_s) + "/s)") | dim,
    });
}

Color level_color(double fraction) {
    if (fraction < 0.7) {
        return Color::Green;
    }
    if (fraction < 0.9) {
        return Color::Yellow;
    }
    return Color::Red;
}

constexpr int kLabelWidth = 11;
constexpr int kValueWidth = 12;

Element meter(const std::string& label, const Model& model, const std::string& tag, const std::string& limit_tag = "") {
    const auto* reading = find_arc(model, tag);
    if (reading == nullptr) {
        return hbox(
            text(label) | size(WIDTH, EQUAL, kLabelWidth), text("—") | dim | size(WIDTH, EQUAL, kValueWidth), filler());
    }

    const auto value = decode_arc_value(tag, reading->value);
    Elements row = {
        text(label) | size(WIDTH, EQUAL, kLabelWidth),
        text(value.text) | bold | size(WIDTH, EQUAL, kValueWidth),
    };

    std::optional<double> limit;
    std::string limit_text;
    if (!limit_tag.empty()) {
        if (const auto* limit_reading = find_arc(model, limit_tag); limit_reading != nullptr) {
            const auto decoded = decode_arc_value(limit_tag, limit_reading->value);
            limit = decoded.number;
            limit_text = decoded.text;
        }
    } else if (tag == "FAN_SPEED") {
        limit = 100.0;
        limit_text = "100 %";
    }

    if (value.number && limit && *limit > 0) {
        const double fraction = std::clamp(*value.number / *limit, 0.0, 1.0);
        row.push_back(gauge(static_cast<float>(fraction)) | color(level_color(fraction)) | flex);
        row.push_back(text(" " + limit_text) | dim | size(WIDTH, EQUAL, 11));
    } else {
        row.push_back(filler());
    }

    return hbox(std::move(row));
}

Element l2cpu_clocks(const Model& model) {
    std::string values;
    for (int i = 0; i < 4; ++i) {
        const auto clock = arc_number(model, "L2CPUCLK" + std::to_string(i));
        if (clock) {
            values += std::to_string(static_cast<int>(*clock));
        } else {
            values += "—";
        }
        if (i < 3) {
            values += " / ";
        } else {
            values += " MHz";
        }
    }
    return hbox(text("L2CPU 0-3") | size(WIDTH, EQUAL, kLabelWidth), text(values) | bold, filler());
}

Element panel(const std::string& title, Elements rows) {
    return window(text(" " + title + " ") | bold, vbox(std::move(rows))) | flex;
}

Element history_graph(
    const std::string& title, const char* unit_fmt, const History& history, double min_span, Color graph_color) {
    if (history.samples.empty()) {
        return window(text(" " + title + " ") | bold, text("no samples yet") | dim | center) | flex;
    }

    std::vector<double> samples;
    samples.reserve(history.samples.size());
    for (const auto& sample : history.samples) {
        samples.push_back(sample.value);
    }

    const auto [lo_it, hi_it] = std::minmax_element(samples.begin(), samples.end());
    const double mid = (*lo_it + *hi_it) / 2;
    const double half_span = std::max(*hi_it - *lo_it, min_span) / 2;
    const double lo = mid - half_span;
    const double hi = mid + half_span;
    const auto window_length = history.samples.back().when - history.samples.front().when;
    const std::string now_text = " " + format_double(unit_fmt, samples.back()) + " ";
    const std::string stats = "min " + format_double(unit_fmt, *lo_it) + "  max " + format_double(unit_fmt, *hi_it) +
                              "  last " + format_duration(window_length);

    auto plot = [samples, lo, hi](int width, int height) {
        std::vector<int> out(width, -1);
        const double span = hi - lo;
        const size_t count = std::min<size_t>(samples.size(), static_cast<size_t>(width));
        for (size_t i = 0; i < count; ++i) {
            const double value = samples[samples.size() - count + i];
            double fraction = 0.5;
            if (span > 0) {
                fraction = (value - lo) / span;
            }
            out[width - count + i] = static_cast<int>(std::lround(fraction * (height - 2))) + 1;
        }
        return out;
    };

    return window(
               hbox(text(" " + title + " ") | bold, filler(), text(now_text) | bold | color(graph_color)),
               vbox(graph(std::move(plot)) | color(graph_color) | flex, text(stats) | dim)) |
           flex;
}

std::string age_text(Clock::time_point when) {
    if (when == Clock::time_point{}) {
        return "never";
    }
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - when).count();
    return std::to_string(seconds) + " s ago";
}

std::string format_bytes(uint64_t bytes) {
    if (bytes >= 1024 * 1024) {
        return format_double("%.1f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    }
    if (bytes >= 1024) {
        return format_double("%.1f KiB", static_cast<double>(bytes) / 1024.0);
    }
    return std::to_string(bytes) + " B";
}

Element render_dashboard(const Model& model) {
    auto thermals = panel(
        "Thermals",
        {
            meter("ASIC", model, "ASIC_TEMPERATURE", "THM_LIMIT_THROTTLE"),
            meter("Board", model, "BOARD_TEMPERATURE"),
            meter("GDDR max", model, "MAX_GDDR_TEMP", "THM_LIMIT_THROTTLE"),
            meter("Fan", model, "FAN_SPEED"),
            meter("Fan speed", model, "FAN_RPM"),
            meter("Shutdown", model, "THM_LIMIT_SHUTDOWN"),
        });

    auto power = panel(
        "Power",
        {
            meter("TDP", model, "TDP", "BOARD_POWER_LIMIT"),
            meter("TDC", model, "TDC", "TDC_LIMIT_MAX"),
            meter("VCORE", model, "VCORE"),
            meter("Input", model, "INPUT_POWER"),
        });

    auto clocks = panel(
        "Clocks",
        {
            meter("AICLK", model, "AICLK", "AICLK_LIMIT_MAX"),
            meter("AXICLK", model, "AXICLK"),
            meter("ARCCLK", model, "ARCCLK"),
            l2cpu_clocks(model),
        });

    auto graphs = hbox({
        history_graph("ASIC temperature", "%.1f °C", model.asic_temp, 10.0, Color::RedLight),
        history_graph("Power (TDP)", "%.0f W", model.power, 20.0, Color::YellowLight),
        history_graph("AICLK", "%.0f MHz", model.aiclk, 200.0, Color::CyanLight),
    });

    auto info_row = [](const std::string& label, const std::string& value) {
        return hbox(text(label) | dim | size(WIDTH, EQUAL, 16), text(value));
    };

    auto info = window(
        text(" Firmware and socket ") | bold,
        hbox({
            vbox({
                info_row("X280 firmware", string_value(model, "tt_firmware_version")),
                info_row("Author", string_value(model, "tt_firmware_author")),
                info_row("Table version", hex32(model.table_version)),
                info_row("Metrics", std::to_string(model.arc.size())),
            }) | flex,
            separator(),
            vbox({
                info_row("Messages", std::to_string(model.messages) + " (" + std::to_string(model.updates) + " updates)"),
                info_row("Last message", age_text(model.last_message)),
                info_row("Received", format_bytes(model.bytes_received)),
                info_row("Errors", std::to_string(model.errors)),
            }) | flex,
            separator(),
            vbox({
                info_row("Page size", std::to_string(model.hello_page_size) + " B"),
                info_row("FIFO size", std::to_string(model.hello_fifo_size) + " B"),
                info_row("Last update", std::to_string(model.last_update_metrics) + " changed"),
                info_row(
                    "Tile",
                    "NoC (" + std::to_string(model.tile.core.x) + "," + std::to_string(model.tile.core.y) + ")"),
            }) | flex,
        }));

    return vbox({
        hbox({thermals, power, clocks}),
        graphs | size(HEIGHT, GREATER_THAN, 8) | flex,
        info,
    });
}

struct Row {
    std::string name;
    std::string value;
    std::string raw;
    bool changed = false;
};

Element render_metrics(const Model& model, int& selected_row) {
    std::vector<Row> rows;
    for (const auto& reading : model.arc) {
        Row row;
        row.name = reading.name;
        row.value = decode_arc_value(arc_tag(reading.name), reading.value).text;
        row.raw = hex32(reading.value);
        row.changed = model.changed.contains(reading.name);
        rows.push_back(std::move(row));
    }
    for (const auto& [name, value] : model.strings) {
        Row row;
        row.name = name;
        row.value = value;
        row.raw = "string";
        rows.push_back(std::move(row));
    }

    selected_row = std::clamp(selected_row, 0, std::max(0, static_cast<int>(rows.size()) - 1));

    auto header = hbox({
                      text("Metric") | size(WIDTH, EQUAL, 34),
                      text("Value") | size(WIDTH, EQUAL, 30),
                      text("Raw"),
                  }) |
                  bold;

    Elements lines;
    for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
        auto line = hbox({
            text(rows[i].name) | size(WIDTH, EQUAL, 34),
            text(rows[i].value) | size(WIDTH, EQUAL, 30),
            text(rows[i].raw) | dim,
            filler(),
        });
        if (rows[i].changed) {
            line = line | color(Color::Yellow) | bold;
        }
        if (i == selected_row) {
            line = line | inverted | focus;
        }
        lines.push_back(line);
    }

    auto table = vbox({header, separator(), vbox(std::move(lines)) | vscroll_indicator | yframe | flex});
    return window(
        hbox(
            text(" All metrics ") | bold,
            filler(),
            text(" highlighted = changed in the last update ") | color(Color::Yellow) | dim),
        table);
}

Element render_events(const Model& model, int& selected_row) {
    const int count = static_cast<int>(model.events.size());
    selected_row = std::clamp(selected_row, 0, std::max(0, count - 1));

    Elements lines;
    for (int i = 0; i < count; ++i) {
        const auto& line_text = model.events[count - 1 - i];
        auto line = text(line_text);
        if (line_text.find("error:") != std::string::npos) {
            line = line | color(Color::Red);
        }
        if (i == selected_row) {
            line = line | inverted | focus;
        }
        lines.push_back(line);
    }
    if (lines.empty()) {
        lines.push_back(text("no events yet") | dim);
    }

    return window(
        hbox(text(" Events ") | bold, filler(), text(" newest first ") | dim),
        vbox(std::move(lines)) | vscroll_indicator | yframe | flex);
}

Element render_waiting(const Model& model, Status status) {
    std::string headline = "Waiting for the firmware to send its first messages...";
    std::string detail = "The firmware pushes Bonjour, its strings and an initial snapshot once the socket is up.";
    if (status == Status::NoFirmware) {
        headline = "No standalone firmware heartbeat on this tile.";
        detail =
            "Quit, run x280_telemetry_v2_loader --start with the socket firmware, then start this program again.";
    } else if (status == Status::Stale) {
        headline = "The firmware heartbeat has stopped moving.";
        detail = "The firmware may be stuck. Reset the board and start it again.";
    }

    Elements lines = {status_badge(status) | center, text(headline) | center, text(detail) | dim | center};
    if (!model.last_error.empty()) {
        lines.push_back(text("Last error: " + model.last_error) | color(Color::Red) | center);
    }
    return window(
               text(" Chip " + std::to_string(model.tile.chip_id) + " ") | bold,
               vbox(std::move(lines)) | center) |
           flex;
}

int run_tui(const std::shared_ptr<dist::MeshDevice>& mesh) {
    using tt::tt_metal::MetalContext;

    if (!tt::tt_metal::experimental::GetMemoryPinningParameters(*mesh).can_map_to_noc) {
        std::cerr << "Host memory cannot be mapped to NOC on this system\n";
        return 1;
    }

    const auto chip = mesh->get_device(dist::MeshCoordinate(0, 0))->id();
    auto l2cpu_cores =
        MetalContext::instance().get_cluster().get_soc_desc(chip).get_cores(tt::CoreType::L2CPU, tt::CoordSystem::TRANSLATED);
    if (l2cpu_cores.empty()) {
        std::cerr << "No L2CPU tiles on chip " << chip << "\n";
        return 1;
    }

    const Tile tile{.chip_id = static_cast<int>(chip), .core = l2cpu_cores.front()};
    const dist::MeshCoreCoord sender(
        dist::MeshCoordinate(0, 0), tt::tt_metal::CoreCoord(l2cpu_cores.front().x, l2cpu_cores.front().y));

    dist::D2HSocket socket(*mesh, sender, kFifoSize, kConfigAddr);
    socket.set_page_size(kPageSize);

    auto transport = x280::X280MetalTransport::bind(*mesh);

    Model model(tile);
    {
        std::lock_guard lock(model.mutex);
        add_event(model, "socket ready, waiting for the firmware");
    }

    int view = 0;
    int selected_row = 0;
    const std::vector<std::string> view_names = {"[1] Dashboard", "[2] Metrics", "[3] Events"};

    auto screen = ScreenInteractive::Fullscreen();

    auto renderer = Renderer([&] {
        std::lock_guard lock(model.mutex);
        const Status status = current_status(model);

        auto header = vbox({
            hbox({
                text(" X280 Telemetry ") | bold | color(Color::Black) | bgcolor(Color::CyanLight),
                text(" D2H socket ") | dim,
                filler(),
                text("up " + format_duration(Clock::now() - model.started) + " "),
            }),
            hbox({
                text(" Chip " + std::to_string(model.tile.chip_id) + " "),
                status_badge(status),
                filler(),
                heartbeat_indicator(model),
                text("  "),
                text(view_names[view] + " ") | bold,
            }),
        });

        Element body;
        if (view == 2) {
            body = render_events(model, selected_row);
        } else if (!model.have_initial) {
            body = render_waiting(model, status);
        } else if (view == 1) {
            body = render_metrics(model, selected_row);
        } else {
            body = render_dashboard(model);
        }

        if (model.have_initial && !model.last_error.empty() && view != 2) {
            const auto since_error = Clock::now() - model.last_error_time;
            if (since_error < std::chrono::seconds(30)) {
                body = vbox({text(" Last error: " + model.last_error) | color(Color::Red), body | flex});
            }
        }

        auto footer = hbox({
            text(" 1/2/3 view  ↑/↓ PgUp/PgDn scroll  q quit (the firmware keeps running) ") | dim,
            filler(),
        });

        return vbox({header, separator(), body | flex, footer});
    });

    auto app = CatchEvent(renderer, [&](const Event& event) {
        if (event == Event::Character('q') || event == Event::Character('Q') || event == Event::Escape) {
            screen.Exit();
            return true;
        }
        if (event == Event::Character('1')) {
            view = 0;
            selected_row = 0;
            return true;
        }
        if (event == Event::Character('2')) {
            view = 1;
            selected_row = 0;
            return true;
        }
        if (event == Event::Character('3')) {
            view = 2;
            selected_row = 0;
            return true;
        }
        if (event == Event::Character('v') || event == Event::Tab) {
            view = (view + 1) % 3;
            selected_row = 0;
            return true;
        }
        if (event == Event::ArrowDown || event == Event::Character('j')) {
            ++selected_row;
            return true;
        }
        if (event == Event::ArrowUp || event == Event::Character('k')) {
            selected_row = std::max(0, selected_row - 1);
            return true;
        }
        if (event == Event::PageDown) {
            selected_row += 20;
            return true;
        }
        if (event == Event::PageUp) {
            selected_row = std::max(0, selected_row - 20);
            return true;
        }
        if (event == Event::Home) {
            selected_row = 0;
            return true;
        }
        if (event == Event::End) {
            selected_row = 1 << 20;
            return true;
        }
        return false;
    });

    {
        Receiver receiver(socket, transport, model, screen);
        screen.Loop(app);
        receiver.stop();
    }

    std::cout << "Telemetry UI closed. The firmware is still running on the X280.\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            std::printf("usage: %s\n", argv[0]);
            return 0;
        }
        std::printf("usage: %s\n", argv[0]);
        return 1;
    }

    std::string log_file = kDefaultLogFile;
    if (const char* chosen = std::getenv("TT_LOGGER_FILE"); chosen != nullptr) {
        log_file = chosen;
    } else if (const char* chosen = std::getenv("TT_METAL_LOGGER_FILE"); chosen != nullptr) {
        log_file = chosen;
    } else {
        setenv("TT_LOGGER_FILE", kDefaultLogFile, 1);
    }

    std::cout << "Opening the device, Metal's log goes to " << log_file << "\n";

    int result = 1;
    try {
        auto mesh = dist::MeshDevice::create(dist::MeshDeviceConfig(dist::MeshShape(1, 1)));
        result = run_tui(mesh);
        mesh->close();
    } catch (const std::exception& e) {
        std::cerr << "Failed: " << e.what() << "\n";
        return 1;
    }
    return result;
}
