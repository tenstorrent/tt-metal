// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "hal/replay.h"

// The code-sequence helper the face-compressed kernels use (the HAL form of ckernel_code_sequence.h): the replay
// handles are encoded with hal::replay::get_operation and the sequence is recorded with hal::replay::record (record
// only, as ckernel::load_replay_buf<NoExec>).

namespace hal_lib
{
namespace code_seq
{

/**
 * @brief A compile-time code sequence bound to its slot in the replay buffer.
 *
 * @tparam CodeLen: Number of instructions in the sequence, deduced from the literal by @ref make_sequence.
 * @tparam ReplayBase: Offset of the sequence within the replay buffer.
 */
template <std::size_t CodeLen, std::uint32_t ReplayBase>
class sequence
{
public:
    constexpr explicit sequence(const char (&codes)[CodeLen + 1]) : m_codes(codes)
    {
    }

    /**
     * @brief Resolve an instruction fragment to a replay handle over this sequence.
     *
     * @param needle: The fragment to replay, as characters of the sequence.
     * @note Returns 0 when unrepresentable; a REPLAY encoding always sets an opcode bit, so 0 is never a real handle.
     */
    constexpr std::uint32_t fragment(const char* needle) const
    {
        const std::uint32_t needle_len = length(needle);
        const std::uint32_t start      = locate(needle, needle_len);
        if (start == CodeLen)
        {
            return 0; // empty, or not a substring of this sequence
        }
        return hal::replay::get_operation(hal::replay::BufferRange {ReplayBase + start /*start*/, needle_len /*count*/});
    }

    /**
     * @brief Resolve an instruction fragment to a replay operation over this sequence.
     *
     * @param needle: The fragment to replay, as characters of the sequence.
     * @note An empty fragment, or one that is not a substring of the sequence, fails constant evaluation.
     */
    constexpr hal::Operation operation(const char* needle) const
    {
        const std::uint32_t needle_len = length(needle);
        const std::uint32_t start      = locate(needle, needle_len);
        if (start == CodeLen)
        {
            unresolved_fragment();
        }
        return hal::replay::get_operation(hal::replay::BufferRange {ReplayBase + start /*start*/, needle_len /*count*/});
    }

    /**
     * @brief Resolve the fragment a has-work mask selects out of a lower-case template.
     *
     * @param tmpl: All-lower-case template, one character per work item.
     * @param mask: Bit i set upper-cases character i, e.g. case_encode("ni", 0b10) resolves "nI".
     */
    template <std::size_t N>
    constexpr std::uint32_t case_encode(const char (&tmpl)[N], const std::uint32_t mask) const
    {
        std::array<char, N> encoded {};
        std::size_t n = 0;
        for (; tmpl[n] != '\0'; ++n)
        {
            encoded[n] = ((mask >> n) & 1u) ? static_cast<char>(tmpl[n] - ('a' - 'A')) : tmpl[n];
        }
        encoded[n] = '\0';
        return fragment(encoded.data());
    }

    /**
     * @brief Record the sequence into the replay buffer, one instruction per character.
     *
     * @param emit: Callable taking one code character and issuing exactly one instruction for it.
     */
    template <typename Emit>
    [[gnu::always_inline, gnu::flatten]] inline void load(Emit&& emit) const
    {
        const char* codes = m_codes;
        hal::replay::record<hal::replay::BufferRange {ReplayBase /*start*/, CodeLen /*count*/}>(
            [codes, &emit]
            {
                auto step = [&](auto self, auto idx) -> void
                {
                    constexpr std::size_t i = decltype(idx)::value;
                    if constexpr (i < CodeLen)
                    {
                        emit(codes[i]);
                        self(self, std::integral_constant<std::size_t, i + 1> {});
                    }
                };
                step(step, std::integral_constant<std::size_t, 0> {});
            });
    }

private:
    static constexpr std::uint32_t length(const char* needle)
    {
        std::uint32_t needle_len = 0;
        while (needle[needle_len] != '\0')
        {
            ++needle_len;
        }
        return needle_len;
    }

    // Start of the first match of needle, or CodeLen when needle is empty (no instruction) or absent.
    constexpr std::uint32_t locate(const char* needle, const std::uint32_t needle_len) const
    {
        if (needle_len == 0)
        {
            return CodeLen;
        }
        for (std::uint32_t i = 0; i + needle_len <= CodeLen; ++i)
        {
            std::uint32_t k = 0;
            for (; k < needle_len; ++k)
            {
                if (m_codes[i + k] != needle[k])
                {
                    break;
                }
            }
            if (k == needle_len)
            {
                return i;
            }
        }
        return CodeLen;
    }

    // Not constexpr: reaching it during constant evaluation reports the unresolved fragment as a compile error.
    static void unresolved_fragment()
    {
    }

    const char* m_codes;
};

namespace detail
{

template <std::size_t N>
constexpr bool all_resolved(const std::array<std::uint32_t, N>& table)
{
    for (const std::uint32_t entry : table)
    {
        if (entry == 0)
        {
            return false;
        }
    }
    return true;
}

template <const auto& Seq, std::size_t N, typename Entry>
constexpr std::array<std::uint32_t, N> build_table(Entry&& entry)
{
    const auto find        = [](const char* needle) { return Seq.fragment(needle); };
    const auto case_encode = [](const auto& tmpl, const std::uint32_t mask) { return Seq.case_encode(tmpl, mask); };

    std::array<std::uint32_t, N> table {};
    for (std::uint32_t i = 0; i < N; ++i)
    {
        if constexpr (std::is_invocable_v<Entry&, std::uint32_t, decltype(find), decltype(case_encode)>)
        {
            table[i] = entry(i, find, case_encode);
        }
        else if constexpr (std::is_invocable_v<Entry&, std::uint32_t, decltype(find)>)
        {
            table[i] = entry(i, find);
        }
        else
        {
            table[i] = entry(i);
        }
    }
    return table;
}

template <const auto& Seq, typename Entry, std::size_t... Index>
constexpr std::array<hal::Operation, sizeof...(Index)> build_operation_table(Entry&& entry, std::index_sequence<Index...>)
{
    const auto find = [](const char* needle) { return Seq.operation(needle); };
    return {entry(static_cast<std::uint32_t>(Index), find)...};
}

} // namespace detail

/**
 * @brief Bind a code-sequence literal to its slot in the replay buffer.
 *
 * @tparam ReplayBase: Offset of the sequence within the replay buffer.
 * @tparam MaxLen: Instructions the sequence may occupy.
 * @param codes: One character per instruction, NUL-terminated.
 */
template <std::uint32_t ReplayBase, std::size_t MaxLen, std::size_t N>
constexpr sequence<N - 1, ReplayBase> make_sequence(const char (&codes)[N])
{
    static_assert(N - 1 <= MaxLen, "code sequence is longer than its slot in the replay buffer");
    return sequence<N - 1, ReplayBase> {codes};
}

/**
 * @brief Build a runtime-index -> instruction decode table over a code sequence.
 *
 * @tparam Seq: The @ref sequence to resolve against.
 * @tparam N: Table size.
 * @tparam Entry: Callable invoked as entry(index), entry(index, find) or entry(index, find, case_encode).
 */
template <const auto& Seq, std::size_t N, typename Entry>
constexpr std::array<std::uint32_t, N> make_table(Entry&& entry)
{
    constexpr auto table = detail::build_table<Seq, N>(entry);
    static_assert(detail::all_resolved(table), "code sequence: a table fragment is not a substring of the sequence");
    return table;
}

/**
 * @brief Build a runtime-index -> hal::Operation decode table over a code sequence, issued with hal::run.
 *
 * @tparam Seq: The @ref sequence to resolve against.
 * @tparam N: Table size.
 * @tparam Entry: Callable invoked as entry(index, find), returning a hal::Operation; find resolves a fragment
 *         with @ref sequence::operation.
 */
template <const auto& Seq, std::size_t N, typename Entry>
constexpr std::array<hal::Operation, N> make_operation_table(Entry&& entry)
{
    return detail::build_operation_table<Seq>(entry, std::make_index_sequence<N> {});
}

} // namespace code_seq
} // namespace hal_lib
