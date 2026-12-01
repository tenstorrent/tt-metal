// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <tt-metalium/experimental/realtime_profiler.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <vector>
#include <unistd.h>

namespace ttnn::profiler {

// Native callback: no Python objects or GIL in the record path. The backend's
// bounded ring remains authoritative for backend loss. Our encoded buffer is
// bounded in bytes and flushed directly from the native callback thread.
class GlmRealtimeSink {
public:
    using Counts = std::map<uint32_t, uint64_t>;
    struct Report {
        Counts received, written, expected;
        uint64_t backend_dropped = 0, local_dropped = 0, invalid_records = 0;
        size_t buffer_limit_bytes = 0, buffer_high_water_bytes = 0;
        size_t kernel_dictionary_bytes = 0, kernel_dictionary_entries = 0;
        std::string error;
        bool pass() const {
            return error.empty() && !backend_dropped && !local_dropped && !invalid_records &&
                   !expected.empty() && received == expected && written == expected;
        }
    };

    GlmRealtimeSink(const std::string& path, const std::vector<uint32_t>& chips, size_t buffer_bytes = 1024 * 1024) :
        chips_(chips.begin(), chips.end()), limit_(buffer_bytes) {
        if (chips_.empty() || chips_.size() != chips.size() || limit_ < 64 || limit_ > 16 * 1024 * 1024) {
            throw std::invalid_argument("unique chip IDs and a 64-byte to 16-MiB sink buffer required");
        }
        report_.buffer_limit_bytes = limit_;
        buffer_.reserve(limit_);
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "create exclusive profiler output");
        }
        stream_ = ::fdopen(fd, "w");
        if (!stream_) {
            int error = errno;
            ::close(fd);
            throw std::system_error(error, std::generic_category(), "open profiler output stream");
        }
        // Avoid a second hidden stdio buffer. Writes are already batched below.
        ::setvbuf(stream_, nullptr, _IONBF, 0);
        try {
            handle_ = tt::tt_metal::experimental::RegisterProgramRealtimeProfilerCallback(
                [this](const auto& batch) { consume(batch); });
            registered_ = true;
        } catch (...) {
            ::fclose(stream_);
            stream_ = nullptr;
            throw;
        }
    }

    GlmRealtimeSink(const GlmRealtimeSink&) = delete;
    GlmRealtimeSink& operator=(const GlmRealtimeSink&) = delete;
    ~GlmRealtimeSink() {
        try {
            if (!closed_) {
                finish({}, 0.0);
            }
        } catch (...) {
            // Explicit finish reports errors; destructor must never throw.
        }
    }

    Report finish(const Counts& expected, double timeout_s = 10.0) {
        if (closed_) {
            throw std::logic_error("native profiler sink already closed");
        }
        if (!std::isfinite(timeout_s) || timeout_s < 0 || timeout_s > 60) {
            throw std::invalid_argument("finish timeout must be within 0..60 seconds");
        }
        {
            std::unique_lock lock(mutex_);
            report_.expected = expected;
            if (expected.size() != chips_.size() ||
                std::any_of(expected.begin(), expected.end(), [&](const auto& entry) {
                    return !chips_.contains(entry.first) || entry.second == 0;
                })) {
                fail("expected counts must be positive for every physical chip");
            }
            ready_.wait_for(lock, std::chrono::duration<double>(timeout_s), [&] {
                return !report_.error.empty() || report_.backend_dropped || report_.local_dropped ||
                       std::all_of(expected.begin(), expected.end(), [&](const auto& entry) {
                           auto found = report_.received.find(entry.first);
                           return found != report_.received.end() && found->second >= entry.second;
                       });
            });
        }
        // Unregister waits for in-flight callbacks; never hold their mutex here.
        if (registered_) {
            tt::tt_metal::experimental::UnregisterProgramRealtimeProfilerCallback(handle_);
            registered_ = false;
        }
        std::lock_guard lock(mutex_);
        flush();
        if (::fflush(stream_) != 0 || ::fsync(::fileno(stream_)) != 0) {
            fail("profiler output flush/fsync failed");
        }
        if (::fclose(stream_) != 0) {
            fail("profiler output close failed");
        }
        stream_ = nullptr;
        closed_ = true;
        return report_;
    }

private:
    static constexpr size_t max_sources = 64;
    static constexpr size_t max_source_bytes = 64 * 1024;
    // At most six JSON escape bytes per source byte, plus bounded scalar fields.
    static constexpr size_t max_encoded_record_bytes = 512 * 1024;
    static constexpr size_t max_dictionary_bytes = 16 * 1024 * 1024;
    static constexpr size_t max_dictionary_entries = 65536;
    std::set<uint32_t> chips_;
    size_t limit_;
    std::string buffer_;
    Counts buffered_counts_;
    std::unordered_map<std::string, uint32_t> kernel_dictionary_;
    Report report_;
    std::mutex mutex_;
    std::condition_variable ready_;
    FILE* stream_ = nullptr;
    uint64_t handle_ = 0;
    bool registered_ = false, closed_ = false, write_failed_ = false;

    void fail(const std::string& error) {
        if (report_.error.empty()) {
            report_.error = error;
        }
    }
    static void quote(std::string& out, std::string_view value) {
        constexpr char hex[] = "0123456789abcdef";
        out += '"';
        for (unsigned char c : value) {
            if (c == '"' || c == '\\') {
                out += '\\';
                out += static_cast<char>(c);
            } else if (c < 32) {
                out += "\\u00";
                out += hex[c >> 4];
                out += hex[c & 15];
            } else {
                out += static_cast<char>(c);
            }
        }
        out += '"';
    }
    void flush() {
        if (buffer_.empty()) {
            return;
        }
        if (!write_failed_ && ::fwrite(buffer_.data(), 1, buffer_.size(), stream_) == buffer_.size()) {
            for (const auto& [chip, count] : buffered_counts_) {
                report_.written[chip] += count;
            }
        } else {
            write_failed_ = true;
            fail("profiler output write failed");
        }
        buffer_.clear();
        buffered_counts_.clear();
    }
    void consume(const tt::tt_metal::experimental::ProgramRealtimeRecordBatch& batch) noexcept {
        std::lock_guard lock(mutex_);
        report_.backend_dropped += batch.dropped;
        try {
            for (const auto& record : batch.records) {
                if (!chips_.contains(record.chip_id)) {
                    ++report_.invalid_records;
                    ++report_.local_dropped;
                    continue;
                }
                ++report_.received[record.chip_id];
                size_t source_bytes = 0;
                for (auto source : record.kernel_sources) {
                    if (source.size() > max_source_bytes - source_bytes) {
                        source_bytes = max_source_bytes + 1;
                        break;
                    }
                    source_bytes += source.size();
                }
                if (record.kernel_sources.size() > max_sources || source_bytes > max_source_bytes) {
                    ++report_.invalid_records;
                    ++report_.local_dropped;
                    continue;
                }
                if (record.end_timestamp <= record.start_timestamp || !std::isfinite(record.frequency) ||
                    record.frequency <= 0 || record.kernel_sources.empty()) {
                    ++report_.invalid_records;
                }
                std::array<std::string_view, max_sources> sources;
                std::copy(record.kernel_sources.begin(), record.kernel_sources.end(), sources.begin());
                std::sort(sources.begin(), sources.begin() + record.kernel_sources.size());
                std::string source_key = "[";
                for (size_t i = 0; i < record.kernel_sources.size(); ++i) {
                    if (i) { source_key += ','; }
                    quote(source_key, sources[i]);
                }
                source_key += ']';
                auto found = kernel_dictionary_.find(source_key);
                uint32_t source_id;
                if (found == kernel_dictionary_.end()) {
                    if (kernel_dictionary_.size() == max_dictionary_entries ||
                        source_key.size() > max_dictionary_bytes - report_.kernel_dictionary_bytes) {
                        ++report_.local_dropped;
                        fail("kernel source dictionary bound exceeded");
                        continue;
                    }
                    source_id = static_cast<uint32_t>(kernel_dictionary_.size());
                    std::string definition = "{\"kind\":\"kernel_sources\",\"source_id\":" +
                        std::to_string(source_id) + ",\"kernel_sources\":" + source_key + "}\n";
                    if (definition.size() > limit_) {
                        ++report_.local_dropped;
                        continue;
                    }
                    if (buffer_.size() + definition.size() > limit_) { flush(); }
                    if (write_failed_) { ++report_.local_dropped; continue; }
                    buffer_ += definition;
                    report_.buffer_high_water_bytes = std::max(report_.buffer_high_water_bytes, buffer_.size());
                    report_.kernel_dictionary_bytes += source_key.size();
                    kernel_dictionary_.emplace(std::move(source_key), source_id);
                    report_.kernel_dictionary_entries = kernel_dictionary_.size();
                } else {
                    source_id = found->second;
                }
                std::array<char, 64> frequency;
                std::string frequency_text = "null";
                if (std::isfinite(record.frequency)) {
                    auto [end, error] = std::to_chars(frequency.data(), frequency.data() + frequency.size(),
                        record.frequency, std::chars_format::general, std::numeric_limits<double>::max_digits10);
                    if (error != std::errc{}) {
                        throw std::runtime_error("frequency encoding failed");
                    }
                    frequency_text.assign(frequency.data(), end);
                }
                std::string line = "{\"runtime_id\":" + std::to_string(record.runtime_id) +
                    ",\"chip_id\":" + std::to_string(record.chip_id) +
                    ",\"start_cycles\":" + std::to_string(record.start_timestamp) +
                    ",\"end_cycles\":" + std::to_string(record.end_timestamp) +
                    ",\"frequency_cycles_per_ns\":" + frequency_text +
                    ",\"kernel_source_id\":" + std::to_string(source_id);
                auto now = std::chrono::steady_clock::now().time_since_epoch();
                line += ",\"callback_monotonic_ns\":" +
                    std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()) +
                    ",\"host_alignment\":null}\n";
                if (line.size() > max_encoded_record_bytes || line.size() > limit_) {
                    ++report_.local_dropped;
                    continue;
                }
                if (buffer_.size() + line.size() > limit_) {
                    flush();
                }
                if (!report_.error.empty()) {
                    ++report_.local_dropped;
                    continue;
                }
                buffer_ += line;
                ++buffered_counts_[record.chip_id];
                report_.buffer_high_water_bytes = std::max(report_.buffer_high_water_bytes, buffer_.size());
            }
        } catch (const std::exception& error) {
            fail(error.what());
        } catch (...) {
            fail("unknown native profiler callback error");
        }
        ready_.notify_all();
    }
};

}  // namespace ttnn::profiler
