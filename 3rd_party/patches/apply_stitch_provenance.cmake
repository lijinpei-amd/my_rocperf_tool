# Fail-closed configure-time patch for pinned rocprof-trace-decoder's
# stitch/stitch.cpp. Exposes a thread-local observer reporting exact required
# ISA lookup failures at their stitchWave call sites without modifying the
# 3rd_party/rocm-systems git submodule or changing any public decoder API.

set(_ROCPROF_STITCH_EXPECTED_SHA256
    "275ae4264facbb1060dabd78f5e216dd7abd680676963fb38c08b20ae29a5dcb")
set(_ROCPROF_PCTRANSLATOR_EXPECTED_SHA256
    "3c55214f9e487006086ef430634dd510f4e4c20291de2def182eba35e91261fe")

function(_apply_unique_replace content_var old_text new_text label)
  set(_content "${${content_var}}")
  string(FIND "${_content}" "${old_text}" _first_pos)
  if(_first_pos EQUAL -1)
    message(FATAL_ERROR
      "apply_stitch_provenance: anchor '${label}' not found in pinned stitch.cpp")
  endif()
  string(FIND "${_content}" "${old_text}" _last_pos REVERSE)
  if(NOT _first_pos EQUAL _last_pos)
    message(FATAL_ERROR
      "apply_stitch_provenance: anchor '${label}' matched multiple times in pinned stitch.cpp")
  endif()
  string(REPLACE "${old_text}" "${new_text}" _updated "${_content}")
  set(${content_var} "${_updated}" PARENT_SCOPE)
endfunction()

function(apply_rocprof_stitch_provenance orig_path out_path)
  if(NOT EXISTS "${orig_path}")
    message(FATAL_ERROR "Pinned stitch.cpp not found: ${orig_path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${orig_path}")

  file(SHA256 "${orig_path}" _actual_sha256)
  if(NOT _actual_sha256 STREQUAL "${_ROCPROF_STITCH_EXPECTED_SHA256}")
    message(FATAL_ERROR
      "Pinned ${orig_path} SHA-256 mismatch:\n"
      "  expected: ${_ROCPROF_STITCH_EXPECTED_SHA256}\n"
      "  actual:   ${_actual_sha256}\n"
      "Review and update 3rd_party/patches/apply_stitch_provenance.cmake before building.")
  endif()

  file(READ "${orig_path}" _src)

  # Hunk 1: Thread-local provenance observer registration (default-visible C
  # entry point declared in shared stitch_provenance.h, zero behavior change
  # when observer callbacks are null).
  set(_old_1 "#define MAX_FAILED_STTICHES 1000")
  set(_new_1 "#define MAX_FAILED_STTICHES 1000

#include <algorithm>
#include <map>
#include <set>
#include <unordered_set>
#include \"stitch_provenance.h\"

extern \"C\"
{
static thread_local my_rocperf_tool_stitch_provenance_observer_t
    g_my_rocperf_tool_stitch_observer{nullptr, nullptr, nullptr};
static thread_local my_rocperf_tool_stitch_estimated_wait_observer_t
    g_my_rocperf_tool_estimated_wait_observer{nullptr, nullptr, nullptr};
static thread_local uint64_t g_my_rocperf_tool_wait_lookahead_steps = 0;
static thread_local uint64_t g_my_rocperf_tool_barrier_dedup_checks = 0;
static thread_local uint64_t g_my_rocperf_tool_gfx9_align_states = 0;

my_rocperf_tool_stitch_provenance_observer_t
my_rocperf_tool_set_stitch_provenance_observer(
    my_rocperf_tool_stitch_provenance_observer_t observer)
{
    auto prev = g_my_rocperf_tool_stitch_observer;
    g_my_rocperf_tool_stitch_observer = observer;
    return prev;
}

my_rocperf_tool_stitch_estimated_wait_observer_t
my_rocperf_tool_set_stitch_estimated_wait_observer(
    my_rocperf_tool_stitch_estimated_wait_observer_t observer)
{
    auto prev = g_my_rocperf_tool_estimated_wait_observer;
    g_my_rocperf_tool_estimated_wait_observer = observer;
    return prev;
}

uint64_t my_rocperf_tool_last_stitch_wait_lookahead_steps(void)
{
    return g_my_rocperf_tool_wait_lookahead_steps;
}

uint64_t my_rocperf_tool_last_stitch_barrier_dedup_checks(void)
{
    return g_my_rocperf_tool_barrier_dedup_checks;
}

uint64_t my_rocperf_tool_last_stitch_gfx9_align_states(void)
{
    return g_my_rocperf_tool_gfx9_align_states;
}
}

namespace
{
inline void notify_stitch_wave_begin(int is_complete)
{
    if (g_my_rocperf_tool_stitch_observer.on_wave_begin)
        g_my_rocperf_tool_stitch_observer.on_wave_begin(
            is_complete, g_my_rocperf_tool_stitch_observer.userdata);
}

inline void notify_stitch_required_failure(pcinfo_t pc)
{
    if (g_my_rocperf_tool_stitch_observer.on_required_failure)
        g_my_rocperf_tool_stitch_observer.on_required_failure(
            pc, g_my_rocperf_tool_stitch_observer.userdata);
}

inline void notify_stitch_estimated_wait_split(const pcinfo_t* pcs, size_t count, int64_t total_cycles)
{
    if (g_my_rocperf_tool_estimated_wait_observer.on_estimated_split)
        g_my_rocperf_tool_estimated_wait_observer.on_estimated_split(
            pcs, count, total_cycles, g_my_rocperf_tool_estimated_wait_observer.userdata);
}

inline void notify_stitch_ambiguous_wait(const pcinfo_t* pcs, size_t count)
{
    if (g_my_rocperf_tool_estimated_wait_observer.on_ambiguous_wait)
        g_my_rocperf_tool_estimated_wait_observer.on_ambiguous_wait(
            pcs, count, g_my_rocperf_tool_estimated_wait_observer.userdata);
}

inline bool is_skipped_category(InstCategory cat)
{
    return cat == InstCategory::DONT_KNOW || cat == InstCategory::SKIP;
}

inline bool is_opt_wait_line(const assemblyLinePtr& cur)
{
    return cur && cur->cat == InstCategory::IMMED && cur->line.find(\"s_barrier_wait\") == 0;
}

inline bool can_emit_msg_line(const assemblyLinePtr& cur)
{
    if (!cur || cur->cat != InstCategory::IMMED) return false;
    const auto& s = cur->line;
    if (s.find(\"s_barrier_wait\") == 0) return false;
    return s.find(\"s_endpgm\") == 0 || s.find(\"s_sendmsg\") == 0 ||
           s.find(\"s_ttrace\") == 0 || s.find(\"s_barrier\") == 0 ||
           s.find(\"s_wakeup_barrier\") == 0;
}

inline bool is_direct_call_line(const assemblyLinePtr& cur)
{
    return cur && cur->line.find(\"s_call\") == 0 && bValid(cur->to_line);
}

inline bool is_indirect_transfer_line(const assemblyLinePtr& cur, int inst2cat)
{
    if (!cur) return false;
    if (cur->cat == InstCategory::BRANCH && inst2cat == WaveInstCategory::JUMP &&
        !bValid(cur->to_line))
        return true;
    const auto& s = cur->line;
    if (s.find(\"s_call\") == 0) return !bValid(cur->to_line);
    return s.find(\"s_setpc\") == 0 || s.find(\"s_set_pc\") == 0 ||
           s.find(\"s_swappc\") == 0 || s.find(\"s_swap_pc\") == 0 ||
           s.find(\"s_rfe\") == 0;
}
}  // namespace")
  _apply_unique_replace(_src "${_old_1}" "${_new_1}" "observer-registration")

  # Hunk 2: Track deferred next-PC failure and mismatch-scan state in stitchWave,
  # report explicit pc_infos failures immediately, and report bValid(inst.pc) /
  # SKIP / taken-branch target failures accurately.
  set(_old_2 "    assemblyLinePtr line = nullptr;
    assemblyLinePtr next = nullptr;

    barrier_list_t barrier_gap{};

    while (inst_index < insts.size() && num_failed_stitches < MAX_FAILED_STTICHES)
    {
        while (pc_info_index < wave.pc_infos.size() && wave.pc_infos.at(pc_info_index).first <= inst_index)
        {
            if (wave.pc_infos.at(pc_info_index).first == inst_index)
            {
                auto pc = wave.pc_infos.at(pc_info_index).second;
                try
                {
                    auto result = pctranslator->getcode(pc);
                    if (!result) throw std::exception();

                    insts.at(inst_index).pc = wave.pc_infos.at(pc_info_index).second;
                }
                catch (const std::exception&)
                {
                    if (pc_info_index + 1 < wave.pc_infos.size())
                    {
                        auto next_inst = wave.pc_infos.at(pc_info_index + 1).first;
                        skipped_stitchs += next_inst - inst_index;
                        inst_index = next_inst;
                        if (inst_index >= insts.size()) return {inst_index, barrier_gap};
                    }
                }
            }
            pc_info_index++;
        }

        Instruction& inst = insts.at(inst_index);

        if (inst.category == WaveInstCategory::TRAP)
        {
            inst_index++;
            continue;
        }
#ifndef ARCH_MODEL
        else if (bValid(inst.pc))
#else
        else if (bValid(inst.pc) || inst_index == 0)
#endif
        {
            inst_index++;
            next = nullptr;
            try
            {
                line = pctranslator->getcode(inst.pc);
                if (line) try
                    {
                        while (line && bValid(line->next) && line->cat == InstCategory::SKIP)
                        {
                            inst.pc = line->next;
                            line = pctranslator->getcode(line->next);
                        }

                        // Edge case: First instruction is s_barrier
                        if (line->cat == InstCategory::GFX9_BARRIER && inst_index < insts.size())
                        {
                            insts.at(inst_index).pc = inst.pc;
                            inst_index++;
                        }

                        if (line->cat == InstCategory::BRANCH && inst.category == WaveInstCategory::JUMP)
                            next = pctranslator->jump(*line);
                        else
                            next = pctranslator->getcode(line->next);
                    }
                    catch (...)
                    {}
            }
            catch (...)
            {
                return {0, barrier_gap};
            }
            continue;
        }

        line = std::move(next);
        next = nullptr;

        if (!line || inst.category == WaveInstCategory::WAVE_NOT_FINISHED) break;

        try
        {
            next = pctranslator->getcode(line->next);
        }
        catch (...)
        {}")

  set(_new_2 "    assemblyLinePtr line = nullptr;
    assemblyLinePtr next = nullptr;
    std::optional<pcinfo_t> next_failed_pc;
    bool in_mismatch_scan = false;
    std::optional<int> first_trap_index;
    bool prev_was_indirect_transfer = false;
    bool prev_was_direct_call = false;

    barrier_list_t barrier_gap{};
    struct WaitLookKey
    {
        size_t idx;
        uint64_t coid;
        uint64_t addr;
        bool check_anchor;
        bool operator==(const WaitLookKey& o) const
        {
            return idx == o.idx && coid == o.coid && addr == o.addr &&
                   check_anchor == o.check_anchor;
        }
    };
    struct WaitLookKeyHash
    {
        size_t operator()(const WaitLookKey& s) const noexcept
        {
            size_t h = std::hash<size_t>{}(s.idx);
            h ^= std::hash<uint64_t>{}(s.coid) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<uint64_t>{}(s.addr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<bool>{}(s.check_anchor) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    // Wave-scoped memoization for gfx12 barrier-wait lookahead: 0=active, 1=false, 2=true.
    std::unordered_map<WaitLookKey, uint8_t, WaitLookKeyHash> wait_lookahead_memo;
    std::unordered_map<WaitLookKey, uint8_t, WaitLookKeyHash> gfx9_align_memo;
    g_my_rocperf_tool_wait_lookahead_steps = 0;
    g_my_rocperf_tool_barrier_dedup_checks = 0;
    g_my_rocperf_tool_gfx9_align_states = 0;
    struct ImmedChainInfo
    {
        assemblyLinePtr end_la;
        uint64_t chain_id = 0;
        size_t min_req = 0;
        size_t max_opt = 0;
    };
    uint64_t next_immed_chain_id = 1;
    struct RunEndKey
    {
        uint64_t coid;
        uint64_t addr;
        size_t end_idx;
        bool operator==(const RunEndKey& o) const
        {
            return coid == o.coid && addr == o.addr && end_idx == o.end_idx;
        }
    };
    struct RunEndKeyHash
    {
        size_t operator()(const RunEndKey& k) const noexcept
        {
            size_t h = std::hash<uint64_t>{}(k.coid);
            h ^= std::hash<uint64_t>{}(k.addr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<size_t>{}(k.end_idx) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct RunEndCache
    {
        std::map<size_t, size_t> checked;
        std::set<size_t> true_ranks;

        bool has_true_in(size_t lo, size_t hi) const
        {
            auto it = true_ranks.lower_bound(lo);
            return it != true_ranks.end() && *it <= hi;
        }

        std::optional<size_t> next_unchecked(size_t lo, size_t hi) const
        {
            if (lo > hi) return std::nullopt;
            auto it = checked.upper_bound(hi);
            if (it != checked.begin())
            {
                --it;
                if (it->second >= hi)
                {
                    if (it->first <= lo) return std::nullopt;
                    return it->first - 1;
                }
            }
            return hi;
        }

        void mark_checked(size_t r, bool is_true)
        {
            if (is_true) true_ranks.insert(r);
            size_t L = r;
            size_t R = r;
            auto it = checked.upper_bound(r);
            if (it != checked.begin())
            {
                auto prev = std::prev(it);
                if (prev->second >= r) return;
                if (prev->second + 1 == r)
                {
                    L = prev->first;
                    checked.erase(prev);
                }
            }
            if (it != checked.end() && it->first == R + 1)
            {
                R = it->second;
                checked.erase(it);
            }
            checked.emplace(L, R);
        }
    };
    std::unordered_map<pcinfo_t, ImmedChainInfo> immed_chain_cache;
    std::unordered_map<RunEndKey, RunEndCache, RunEndKeyHash> run_end_cache;
    bool immed_index_built = false;
    std::vector<size_t> immed_next_stop;
    std::vector<size_t> immed_rank;
    std::vector<size_t> immed_idx_of_rank;
    struct AmbiguousSpanKey
    {
        uint64_t chain_id;
        size_t end_idx;
        bool operator==(const AmbiguousSpanKey& o) const
        {
            return chain_id == o.chain_id && end_idx == o.end_idx;
        }
    };
    struct AmbiguousSpanKeyHash
    {
        size_t operator()(const AmbiguousSpanKey& k) const noexcept
        {
            size_t h = std::hash<uint64_t>{}(k.chain_id);
            h ^= std::hash<size_t>{}(k.end_idx) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct AmbiguousRangeKey
    {
        uint64_t start_co;
        uint64_t start_addr;
        uint64_t stop_co;
        uint64_t stop_addr;
        bool has_stop;
        bool operator==(const AmbiguousRangeKey& o) const
        {
            return start_co == o.start_co && start_addr == o.start_addr &&
                   stop_co == o.stop_co && stop_addr == o.stop_addr &&
                   has_stop == o.has_stop;
        }
    };
    struct AmbiguousRangeKeyHash
    {
        size_t operator()(const AmbiguousRangeKey& k) const noexcept
        {
            size_t h = std::hash<uint64_t>{}(k.start_co);
            h ^= std::hash<uint64_t>{}(k.start_addr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<uint64_t>{}(k.stop_co) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<uint64_t>{}(k.stop_addr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<bool>{}(k.has_stop) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    std::unordered_set<AmbiguousSpanKey, AmbiguousSpanKeyHash> reported_ambiguous_spans;
    std::unordered_set<AmbiguousRangeKey, AmbiguousRangeKeyHash> reported_ambiguous_ranges;
    struct Gfx9BarrierChainInfo
    {
        assemblyLinePtr end_la;
        uint64_t chain_id = 0;
        size_t count = 0;
    };
    struct Gfx9StopBounds
    {
        bool bounded = false;
        bool stop_is_endpgm = false;
        assemblyLinePtr stop_la = nullptr;
        size_t min_tok = 0;
        size_t max_tok = 0;
        size_t max_msg = 0;
    };
    uint64_t next_gfx9_barrier_chain_id = 1;
    std::unordered_map<pcinfo_t, Gfx9BarrierChainInfo> gfx9_barrier_chain_cache;
    std::unordered_map<pcinfo_t, Gfx9StopBounds> gfx9_stop_bounds_cache;
    std::unordered_map<RunEndKey, std::pair<size_t, size_t>, RunEndKeyHash> gfx9_bwd_bounds_cache;
    std::unordered_map<RunEndKey, RunEndCache, RunEndKeyHash> gfx9_run_end_cache;
    std::unordered_set<RunEndKey, RunEndKeyHash> reported_gfx9_ambiguous_spans;
    std::unordered_set<AmbiguousRangeKey, AmbiguousRangeKeyHash> reported_gfx9_ambiguous_ranges;
    bool gfx9_index_built = false;
    std::vector<uint8_t> gfx9_has_pc;
    std::vector<size_t> gfx9_next_stop;
    std::vector<size_t> gfx9_tok_rank;
    std::vector<size_t> gfx9_tok_idx_of_rank;
    std::vector<size_t> gfx9_pair_starts;
    std::vector<size_t> gfx9_next_immed_rank;
    std::vector<size_t> gfx9_prev_immed_rank;

    auto explicit_pc_at = [&](int idx) -> std::optional<pcinfo_t>
    {
        if (bValid(insts.at(idx).pc)) return insts.at(idx).pc;
        const size_t uidx = static_cast<size_t>(idx);
        auto it = std::lower_bound(
            wave.pc_infos.begin() + pc_info_index, wave.pc_infos.end(), uidx,
            [](const std::pair<size_t, pcinfo_t>& entry, size_t target) { return entry.first < target; });
        for (; it != wave.pc_infos.end() && it->first == uidx; ++it)
            if (bValid(it->second)) return it->second;
        return std::nullopt;
    };

    auto has_any_explicit_pc = [&](int idx) -> bool
    {
        if (bValid(insts.at(idx).pc)) return true;
        const size_t uidx = static_cast<size_t>(idx);
        auto it = std::lower_bound(
            wave.pc_infos.begin() + pc_info_index, wave.pc_infos.end(), uidx,
            [](const std::pair<size_t, pcinfo_t>& entry, size_t target) { return entry.first < target; });
        return it != wave.pc_infos.end() && it->first == uidx;
    };

    auto successor_needs_target = [&](int idx) -> bool
    {
        while (idx < static_cast<int>(insts.size()) &&
               insts.at(idx).category == WaveInstCategory::TRAP)
            idx++;
        if (idx >= static_cast<int>(insts.size())) return false;
        if (insts.at(idx).category == WaveInstCategory::WAVE_NOT_FINISHED) return false;
        return !has_any_explicit_pc(idx);
    };

    auto successor_needs_direct_call_target = [&](int idx) -> bool
    {
        while (idx < static_cast<int>(insts.size()) &&
               insts.at(idx).category == WaveInstCategory::TRAP)
            idx++;
        if (idx >= static_cast<int>(insts.size())) return false;
        if (insts.at(idx).category == WaveInstCategory::WAVE_NOT_FINISHED) return false;
        return !explicit_pc_at(idx).has_value();
    };

    auto next_code_safe = [&](const assemblyLinePtr& cur, bool taken_branch) -> assemblyLinePtr
    {
        try
        {
            if (taken_branch) return pctranslator->jump(*cur);
            auto nxt = pctranslator->getcode(cur->next);
            if (nxt && nxt->addr.code_object_id == cur->addr.code_object_id &&
                nxt->addr.address == cur->addr.address)
                return nullptr;
            return nxt;
        }
        catch (...)
        {
            return nullptr;
        }
    };

    auto anchor_matches_safe = [&](pcinfo_t anchor, pcinfo_t la_addr) -> bool
    {
        if (anchor.code_object_id == la_addr.code_object_id &&
            anchor.address == la_addr.address)
            return true;
        try
        {
            auto a = pctranslator->getcode(anchor);
            while (a && is_skipped_category(a->cat)) a = next_code_safe(a, false);
            return a && a->addr.code_object_id == la_addr.code_object_id &&
                   a->addr.address == la_addr.address;
        }
        catch (...)
        {
            return false;
        }
    };

    auto gfx9_barrier_can_pair_raw = [&](size_t first_idx, pcinfo_t barrier_pc) -> bool
    {
        const size_t sec_idx = first_idx + 1;
        if (sec_idx >= insts.size()) return false;
        const Instruction& first_i = insts.at(first_idx);
        const Instruction& second_i = insts.at(sec_idx);
        if (first_i.category != WaveInstCategory::MSG || second_i.category != WaveInstCategory::IMMED)
            return false;
        if (second_i.time != first_i.time + static_cast<int64_t>(first_i.duration)) return false;
        if (bValid(second_i.pc) &&
            (second_i.pc.code_object_id != barrier_pc.code_object_id ||
             second_i.pc.address != barrier_pc.address))
            return false;
        if (auto anchor = explicit_pc_at(static_cast<int>(sec_idx)))
        {
            if (anchor->code_object_id != barrier_pc.code_object_id ||
                anchor->address != barrier_pc.address)
                return false;
        }
        return true;
    };

    // Wave-scoped memoized iterative alignment check for gfx9 s_barrier
    // pairing when the next instruction in .text is also IMMED / GFX9_BARRIER.
    // Collapses consecutive GFX9_BARRIER runs via [c - p, c] + monotonic
    // RunEndCache so adjacent single-token barriers stay O(N) in states/memory,
    // and verifies through the next explicit PC anchor, s_endpgm, or wave end
    // with no depth or category-diversity cutoff.
    auto get_gfx9_barrier_chain = [&](const assemblyLinePtr& start_la) -> Gfx9BarrierChainInfo
    {
        if (auto c_it = gfx9_barrier_chain_cache.find(start_la->addr); c_it != gfx9_barrier_chain_cache.end())
            return c_it->second;
        std::vector<assemblyLinePtr> chain_lines;
        std::unordered_set<pcinfo_t> in_walk;
        assemblyLinePtr cur = start_la;
        Gfx9BarrierChainInfo info{};
        for (;;)
        {
            if (!cur)
            {
                info = {nullptr, next_gfx9_barrier_chain_id++, 0};
                break;
            }
            if (auto c_it = gfx9_barrier_chain_cache.find(cur->addr); c_it != gfx9_barrier_chain_cache.end())
            {
                info = c_it->second;
                break;
            }
            if (!is_skipped_category(cur->cat) && cur->cat != InstCategory::GFX9_BARRIER)
            {
                info = {cur, next_gfx9_barrier_chain_id++, 0};
                break;
            }
            if (!in_walk.insert(cur->addr).second)
            {
                info = {nullptr, next_gfx9_barrier_chain_id++, 0};
                break;
            }
            chain_lines.push_back(cur);
            cur = next_code_safe(cur, false);
        }
        for (size_t i = chain_lines.size(); i-- > 0;)
        {
            const auto& ln = chain_lines[i];
            if (ln->cat == InstCategory::GFX9_BARRIER) info.count++;
            gfx9_barrier_chain_cache[ln->addr] = info;
        }
        return info;
    };

    auto get_gfx9_stop_bounds = [&](const assemblyLinePtr& start_la) -> Gfx9StopBounds
    {
        if (!start_la) return Gfx9StopBounds{};
        if (auto c_it = gfx9_stop_bounds_cache.find(start_la->addr);
            c_it != gfx9_stop_bounds_cache.end())
            return c_it->second;
        std::vector<assemblyLinePtr> lines;
        std::unordered_set<pcinfo_t> in_walk;
        assemblyLinePtr cur = start_la;
        Gfx9StopBounds bounds{};
        for (;;)
        {
            if (!cur)
            {
                bounds = Gfx9StopBounds{};
                break;
            }
            if (auto c_it = gfx9_stop_bounds_cache.find(cur->addr);
                c_it != gfx9_stop_bounds_cache.end())
            {
                bounds = c_it->second;
                break;
            }
            if (cur->line.find(\"s_endpgm\") == 0)
            {
                bounds = Gfx9StopBounds{true, true, cur, 0, 0, 0};
                gfx9_stop_bounds_cache[cur->addr] = bounds;
                break;
            }
            if (!is_skipped_category(cur->cat) &&
                ((cur->cat != InstCategory::GFX9_BARRIER && cur->cat != InstCategory::IMMED) ||
                 is_indirect_transfer_line(cur, 0) || is_direct_call_line(cur)))
            {
                bounds = Gfx9StopBounds{true, false, cur, 0, 0, 0};
                gfx9_stop_bounds_cache[cur->addr] = bounds;
                break;
            }
            if (!in_walk.insert(cur->addr).second)
            {
                bounds = Gfx9StopBounds{};
                break;
            }
            lines.push_back(cur);
            cur = next_code_safe(cur, false);
        }
        for (size_t i = lines.size(); i-- > 0;)
        {
            const auto& ln = lines[i];
            if (bounds.bounded && !is_skipped_category(ln->cat))
            {
                if (ln->cat == InstCategory::GFX9_BARRIER)
                {
                    bounds.min_tok += 1;
                    bounds.max_tok += 2;
                    bounds.max_msg += 1;
                }
                else
                {
                    bounds.min_tok += 1;
                    bounds.max_tok += 1;
                    if (can_emit_msg_line(ln)) bounds.max_msg += 1;
                }
            }
            gfx9_stop_bounds_cache[ln->addr] = bounds;
        }
        return bounds;
    };

    auto gfx9_aligns = [&](size_t start_idx, assemblyLinePtr start_la) -> bool
    {
        if (!gfx9_index_built)
        {
            gfx9_index_built = true;
            const size_t n_inst = insts.size();
            gfx9_has_pc.assign(n_inst, 0);
            for (size_t i = 0; i < n_inst; ++i)
                if (bValid(insts.at(i).pc)) gfx9_has_pc[i] = 1;
            for (const auto& entry : wave.pc_infos)
                if (entry.first < n_inst) gfx9_has_pc[entry.first] = 1;
            gfx9_tok_rank.assign(n_inst + 1, 0);
            gfx9_tok_idx_of_rank.clear();
            for (size_t i = 0; i < n_inst; ++i)
            {
                const auto cat = insts.at(i).category;
                const bool is_btok = (cat == WaveInstCategory::MSG || cat == WaveInstCategory::IMMED);
                gfx9_tok_rank[i + 1] = gfx9_tok_rank[i] + (is_btok ? 1 : 0);
                if (is_btok) gfx9_tok_idx_of_rank.push_back(i);
            }
            const size_t n_tok = gfx9_tok_idx_of_rank.size();
            gfx9_pair_starts.assign(n_tok + 1, 0);
            for (size_t r = 0; r < n_tok; ++r)
            {
                const size_t t = gfx9_tok_idx_of_rank[r];
                bool pairable = false;
                if (r + 1 < n_tok)
                {
                    const size_t t2 = gfx9_tok_idx_of_rank[r + 1];
                    if (t2 == t + 1 && !gfx9_has_pc[t2] &&
                        insts.at(t).category == WaveInstCategory::MSG &&
                        insts.at(t2).category == WaveInstCategory::IMMED &&
                        insts.at(t2).time == insts.at(t).time + static_cast<int64_t>(insts.at(t).duration))
                        pairable = true;
                }
                gfx9_pair_starts[r + 1] = gfx9_pair_starts[r] + (pairable ? 1 : 0);
            }
            gfx9_next_immed_rank.assign(n_tok + 1, n_tok);
            gfx9_prev_immed_rank.assign(n_tok + 1, ~size_t{0});
            size_t next_im = n_tok;
            for (size_t r = n_tok; r-- > 0;)
            {
                if (insts.at(gfx9_tok_idx_of_rank[r]).category == WaveInstCategory::IMMED)
                    next_im = r;
                gfx9_next_immed_rank[r] = next_im;
            }
            size_t prev_im = ~size_t{0};
            for (size_t r = 0; r < n_tok; ++r)
            {
                if (insts.at(gfx9_tok_idx_of_rank[r]).category == WaveInstCategory::IMMED)
                    prev_im = r;
                gfx9_prev_immed_rank[r] = prev_im;
            }
            gfx9_prev_immed_rank[n_tok] = prev_im;
            gfx9_next_stop.assign(n_inst, n_inst);
            size_t stop = n_inst;
            for (size_t i = n_inst; i-- > 0;)
            {
                gfx9_next_stop[i] = stop;
                const auto cat = insts.at(i).category;
                if ((cat != WaveInstCategory::MSG && cat != WaveInstCategory::IMMED &&
                     cat != WaveInstCategory::TRAP) ||
                    gfx9_has_pc[i])
                    stop = i;
            }
        }
        auto gfx9_rank_to_idx = [&](size_t r, size_t end_idx) -> size_t
        {
            return r >= gfx9_tok_rank[end_idx] ? end_idx : gfx9_tok_idx_of_rank[r];
        };
        auto get_gfx9_bwd_bounds = [&](const assemblyLinePtr& start_la,
                                       size_t end_idx) -> std::pair<size_t, size_t>
        {
            const size_t r_end = gfx9_tok_rank[end_idx];
            const bool partial_end =
                (end_idx < insts.size() &&
                 insts.at(end_idx).category == WaveInstCategory::WAVE_NOT_FINISHED) ||
                (end_idx >= insts.size() && !wave.bIsComplete);
            if (!start_la || partial_end) return {0, r_end};
            const RunEndKey start_key{
                start_la->addr.code_object_id, start_la->addr.address, end_idx};
            if (auto c_it = gfx9_bwd_bounds_cache.find(start_key);
                c_it != gfx9_bwd_bounds_cache.end())
                return c_it->second;

            assemblyLinePtr anchor_la = nullptr;
            bool has_wildcard_anchor = false;
            if (end_idx < insts.size() && gfx9_has_pc[end_idx])
            {
                if (auto anchor = explicit_pc_at(static_cast<int>(end_idx)))
                {
                    try
                    {
                        anchor_la = pctranslator->getcode(*anchor);
                        while (anchor_la && is_skipped_category(anchor_la->cat))
                            anchor_la = next_code_safe(anchor_la, false);
                    }
                    catch (...)
                    {
                        anchor_la = nullptr;
                    }
                }
                else
                {
                    has_wildcard_anchor = true;
                }
            }
            if (has_wildcard_anchor) return {0, r_end};

            std::vector<assemblyLinePtr> seg;
            std::unordered_set<pcinfo_t> in_walk;
            assemblyLinePtr cur = start_la;
            size_t lo = 0;
            size_t hi = r_end;
            bool can_swap_into_after = false;
            bool unbounded = false;
            for (;;)
            {
                if (!cur)
                {
                    unbounded = true;
                    break;
                }
                const RunEndKey ck{cur->addr.code_object_id, cur->addr.address, end_idx};
                if (auto c_it = gfx9_bwd_bounds_cache.find(ck);
                    c_it != gfx9_bwd_bounds_cache.end())
                {
                    lo = c_it->second.first;
                    hi = c_it->second.second;
                    break;
                }
                if (anchor_la &&
                    cur->addr.code_object_id == anchor_la->addr.code_object_id &&
                    cur->addr.address == anchor_la->addr.address)
                {
                    if (anchor_la->cat == InstCategory::GFX9_BARRIER &&
                        insts.at(end_idx).category == WaveInstCategory::IMMED && r_end > 0)
                    {
                        lo = r_end - 1;
                        hi = r_end;
                    }
                    else
                    {
                        lo = r_end;
                        hi = r_end;
                    }
                    gfx9_bwd_bounds_cache[ck] = {lo, hi};
                    break;
                }
                if (cur->line.find(\"s_endpgm\") == 0)
                {
                    if (end_idx >= insts.size() && wave.bIsComplete)
                    {
                        if (r_end > 0)
                        {
                            lo = r_end - 1;
                            hi = r_end - 1;
                        }
                        else
                        {
                            lo = 1;
                            hi = 0;
                        }
                    }
                    else
                    {
                        lo = 1;
                        hi = 0;
                    }
                    gfx9_bwd_bounds_cache[ck] = {lo, hi};
                    break;
                }
                if (!is_skipped_category(cur->cat) &&
                    ((cur->cat != InstCategory::GFX9_BARRIER && cur->cat != InstCategory::IMMED) ||
                     is_indirect_transfer_line(cur, 0) || is_direct_call_line(cur)))
                {
                    if (end_idx < insts.size() && gfx9_has_pc[end_idx])
                    {
                        if (cur->cat != InstCategory::IMMED || !is_indirect_transfer_line(cur, 0))
                        {
                            lo = 1;
                            hi = 0;
                        }
                        else
                        {
                            unbounded = true;
                        }
                    }
                    else if (end_idx < insts.size())
                    {
                        if (cur->cat == InstCategory::BRANCH)
                        {
                            lo = r_end;
                            hi = r_end;
                        }
                        else if (cur->cat != InstCategory::IMMED)
                        {
                            const bool can_swap_from_before =
                                end_idx > 0 &&
                                insts.at(end_idx - 1).category == WaveInstCategory::IMMED;
                            can_swap_into_after =
                                end_idx + 1 < insts.size() && !gfx9_has_pc[end_idx + 1] &&
                                insts.at(end_idx + 1).category == WaveInstCategory::IMMED;
                            lo = (can_swap_from_before && r_end > 0) ? (r_end - 1) : r_end;
                            hi = r_end;
                        }
                        else
                        {
                            unbounded = true;
                        }
                    }
                    else
                    {
                        if (cur->cat != InstCategory::IMMED || !is_indirect_transfer_line(cur, 0))
                        {
                            lo = 1;
                            hi = 0;
                        }
                        else
                        {
                            unbounded = true;
                        }
                    }
                    if (!unbounded) gfx9_bwd_bounds_cache[ck] = {lo, hi};
                    break;
                }
                if (!in_walk.insert(cur->addr).second)
                {
                    unbounded = true;
                    break;
                }
                seg.push_back(cur);
                cur = next_code_safe(cur, false);
            }

            if (unbounded)
            {
                for (const auto& ln : seg)
                    gfx9_bwd_bounds_cache[{ln->addr.code_object_id, ln->addr.address, end_idx}] =
                        {0, r_end};
                return {0, r_end};
            }

            bool at_stop_pred = true;
            for (size_t i = seg.size(); i-- > 0;)
            {
                const auto& ln = seg[i];
                if (!is_skipped_category(ln->cat))
                {
                    const bool swap_skip =
                        at_stop_pred && can_swap_into_after && ln->cat == InstCategory::IMMED;
                    at_stop_pred = false;
                    if (lo <= hi)
                    {
                        if (ln->cat == InstCategory::GFX9_BARRIER)
                        {
                            if (hi == 0)
                            {
                                lo = 1;
                                hi = 0;
                            }
                            else
                            {
                                hi = hi - 1;
                                if (lo >= 2 && lo - 1 < r_end &&
                                    gfx9_pair_starts[lo - 1] > gfx9_pair_starts[lo - 2])
                                    lo = lo - 2;
                                else if (lo >= 1)
                                    lo = lo - 1;
                                else
                                    lo = 0;
                            }
                        }
                        else
                        {
                            size_t nlo = 1;
                            size_t nhi = 0;
                            if (hi > 0)
                            {
                                nlo = lo > 0 ? (lo - 1) : 0;
                                nhi = hi - 1;
                                if (!can_emit_msg_line(ln))
                                {
                                    nlo = gfx9_next_immed_rank[nlo];
                                    nhi = gfx9_prev_immed_rank[nhi];
                                    if (nhi == ~size_t{0} || nlo > nhi)
                                    {
                                        nlo = 1;
                                        nhi = 0;
                                    }
                                }
                            }
                            if (swap_skip)
                            {
                                if (nlo > nhi)
                                {
                                    nlo = r_end;
                                    nhi = r_end;
                                }
                                else
                                {
                                    nhi = r_end;
                                }
                            }
                            lo = nlo;
                            hi = nhi;
                        }
                    }
                    else if (swap_skip)
                    {
                        lo = r_end;
                        hi = r_end;
                    }
                }
                gfx9_bwd_bounds_cache[{ln->addr.code_object_id, ln->addr.address, end_idx}] =
                    {lo, hi};
            }
            return {lo, hi};
        };
        struct Gfx9Frame
        {
            WaitLookKey key;
            bool is_chain = false;
            bool has_alt = false;
            size_t alt_idx = 0;
            assemblyLinePtr alt_la = nullptr;
            bool alt_check_anchor = false;
            RunEndKey rc_key{};
            assemblyLinePtr rc_end_la = nullptr;
            size_t rc_cur_rank = 0;
            size_t rc_lo_rank = 0;
            size_t rc_hi_rank = 0;
        };
        std::vector<Gfx9Frame> frames;
        size_t idx = start_idx;
        assemblyLinePtr la = std::move(start_la);
        bool check_anchor = true;
        bool result = false;
        for (;;)
        {
            bool have_result = false;
            while (idx < insts.size() && insts.at(idx).category == WaveInstCategory::TRAP)
                idx++;
            while (la && is_skipped_category(la->cat)) la = next_code_safe(la, false);
            if (idx >= insts.size() || insts.at(idx).category == WaveInstCategory::WAVE_NOT_FINISHED)
            {
                if (idx < insts.size() && insts.at(idx).category == WaveInstCategory::WAVE_NOT_FINISHED)
                    result = true;
                else
                    result = !wave.bIsComplete || !la;
                have_result = true;
            }
            else if (!la)
            {
                result = false;
                have_result = true;
            }

            if (!have_result)
            {
                WaitLookKey key{idx, la->addr.code_object_id, la->addr.address, check_anchor};
                auto [it, inserted] = gfx9_align_memo.emplace(key, uint8_t{0});
                if (!inserted)
                {
                    result = (it->second == 2);
                    have_result = true;
                }
                else if (check_anchor && has_any_explicit_pc(static_cast<int>(idx)))
                {
                    if (auto anchor = explicit_pc_at(static_cast<int>(idx)))
                        result = anchor_matches_safe(*anchor, la->addr);
                    else
                        result = true;
                    it->second = result ? 2 : 1;
                    have_result = true;
                }
                else
                {
                    const auto inst2cat = insts.at(idx).category;
                    const auto line2cat = la->cat;
                    if (line2cat == InstCategory::GFX9_BARRIER)
                    {
                        if (inst2cat != WaveInstCategory::MSG && inst2cat != WaveInstCategory::IMMED)
                        {
                            it->second = 1;
                            result = false;
                            have_result = true;
                        }
                        else
                        {
                            const Gfx9BarrierChainInfo bchain = get_gfx9_barrier_chain(la);
                            if (bchain.count >= 2)
                            {
                                const size_t end_idx = gfx9_next_stop[idx];
                                const size_t r_base = gfx9_tok_rank[idx];
                                const size_t r_end = gfx9_tok_rank[end_idx];
                                const size_t avail = r_end - r_base;
                                bool anchor_resolved = false;
                                if (end_idx < insts.size() &&
                                    has_any_explicit_pc(static_cast<int>(end_idx)))
                                {
                                    if (auto anchor = explicit_pc_at(static_cast<int>(end_idx)))
                                    {
                                        assemblyLinePtr anchor_la = nullptr;
                                        try
                                        {
                                            anchor_la = pctranslator->getcode(*anchor);
                                            while (anchor_la && is_skipped_category(anchor_la->cat))
                                                anchor_la = next_code_safe(anchor_la, false);
                                        }
                                        catch (...)
                                        {
                                            anchor_la = nullptr;
                                        }
                                        if (anchor_la && anchor_la->cat == InstCategory::GFX9_BARRIER)
                                        {
                                            const Gfx9BarrierChainInfo achain = get_gfx9_barrier_chain(anchor_la);
                                            if (achain.chain_id == bchain.chain_id && achain.count <= bchain.count)
                                            {
                                                const size_t b_need = bchain.count - achain.count;
                                                const size_t pairs =
                                                    avail >= 2 ? (gfx9_pair_starts[r_end - 1] - gfx9_pair_starts[r_base])
                                                               : 0;
                                                bool match_ok = (avail - pairs <= b_need && b_need <= avail);
                                                if (!match_ok && avail >= 1 &&
                                                    insts.at(end_idx).category == WaveInstCategory::IMMED)
                                                {
                                                    const size_t prev_idx = gfx9_tok_idx_of_rank[r_end - 1];
                                                    if (prev_idx + 1 == end_idx &&
                                                        insts.at(prev_idx).category == WaveInstCategory::MSG &&
                                                        insts.at(end_idx).time ==
                                                            insts.at(prev_idx).time +
                                                                static_cast<int64_t>(insts.at(prev_idx).duration))
                                                    {
                                                        const size_t avail_before = avail - 1;
                                                        const size_t pairs_before =
                                                            avail_before >= 2
                                                                ? (gfx9_pair_starts[r_end - 2] -
                                                                   gfx9_pair_starts[r_base])
                                                                : 0;
                                                        match_ok = (avail_before - pairs_before <= b_need &&
                                                                    b_need <= avail_before);
                                                    }
                                                }
                                                anchor_resolved = true;
                                                result = match_ok;
                                                it->second = result ? 2 : 1;
                                                have_result = true;
                                            }
                                        }
                                    }
                                    else
                                    {
                                        const size_t pairs =
                                            avail >= 2 ? (gfx9_pair_starts[r_end - 1] - gfx9_pair_starts[r_base]) : 0;
                                        if (avail - pairs <= bchain.count)
                                        {
                                            anchor_resolved = true;
                                            it->second = 2;
                                            result = true;
                                            have_result = true;
                                        }
                                    }
                                }
                                if (!anchor_resolved)
                                {
                                    const bool at_partial_end =
                                        (end_idx < insts.size() &&
                                         insts.at(end_idx).category == WaveInstCategory::WAVE_NOT_FINISHED) ||
                                        (end_idx >= insts.size() && !wave.bIsComplete);
                                    const size_t all_pairs =
                                        avail >= 2 ? (gfx9_pair_starts[r_end - 1] - gfx9_pair_starts[r_base]) : 0;
                                    if (at_partial_end && avail - all_pairs <= bchain.count)
                                    {
                                        it->second = 2;
                                        result = true;
                                        have_result = true;
                                    }
                                    else if (avail < bchain.count)
                                    {
                                        it->second = 1;
                                        result = false;
                                        have_result = true;
                                    }
                                    else
                                    {
                                        size_t r_lo = r_base + bchain.count;
                                        size_t lo = r_lo;
                                        size_t hi = r_end;
                                        while (lo < hi)
                                        {
                                            const size_t mid = lo + (hi - lo + 1) / 2;
                                            const size_t c = mid - r_base;
                                            const size_t p =
                                                c >= 2 ? (gfx9_pair_starts[mid - 1] - gfx9_pair_starts[r_base]) : 0;
                                            if (c - p <= bchain.count)
                                                lo = mid;
                                            else
                                                hi = mid - 1;
                                        }
                                        size_t r_hi = lo;
                                        if (!bchain.end_la)
                                        {
                                            const bool at_end =
                                                end_idx >= insts.size() ||
                                                insts.at(end_idx).category == WaveInstCategory::WAVE_NOT_FINISHED;
                                            result = at_end && r_hi == r_end;
                                            it->second = result ? 2 : 1;
                                            have_result = true;
                                        }
                                        else
                                        {
                                            const auto [bwd_lo, bwd_hi] =
                                                get_gfx9_bwd_bounds(bchain.end_la, end_idx);
                                            if (bwd_lo > bwd_hi)
                                            {
                                                r_lo = r_hi + 1;
                                            }
                                            else
                                            {
                                                r_lo = std::max(r_lo, bwd_lo);
                                                r_hi = std::min(r_hi, bwd_hi);
                                            }
                                            if (r_lo > r_hi)
                                            {
                                                it->second = 1;
                                                result = false;
                                                have_result = true;
                                            }
                                            else
                                            {
                                                const RunEndKey rc_key{
                                                    bchain.end_la->addr.code_object_id,
                                                    bchain.end_la->addr.address, end_idx};
                                                auto& rc = gfx9_run_end_cache[rc_key];
                                                if (rc.has_true_in(r_lo, r_hi))
                                                {
                                                    it->second = 2;
                                                    result = true;
                                                    have_result = true;
                                                }
                                                else if (auto next_rank = rc.next_unchecked(r_lo, r_hi))
                                                {
                                                    Gfx9Frame frame{key};
                                                    frame.is_chain = true;
                                                    frame.rc_key = rc_key;
                                                    frame.rc_end_la = bchain.end_la;
                                                    frame.rc_lo_rank = r_lo;
                                                    frame.rc_hi_rank = r_hi;
                                                    frame.rc_cur_rank = *next_rank;
                                                    frames.push_back(std::move(frame));
                                                    idx = gfx9_rank_to_idx(*next_rank, end_idx);
                                                    la = bchain.end_la;
                                                    check_anchor = true;
                                                    continue;
                                                }
                                                else
                                                {
                                                    it->second = 1;
                                                    result = false;
                                                    have_result = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            else if (inst2cat == WaveInstCategory::MSG)
                            {
                                auto next_la = next_code_safe(la, false);
                                Gfx9Frame frame{key};
                                if (gfx9_barrier_can_pair_raw(idx, la->addr))
                                {
                                    frame.has_alt = true;
                                    frame.alt_idx = idx + 1;
                                    frame.alt_la = next_la;
                                    frame.alt_check_anchor = true;
                                    frames.push_back(std::move(frame));
                                    idx = idx + 2;
                                    la = std::move(next_la);
                                    check_anchor = true;
                                    continue;
                                }
                                frames.push_back(std::move(frame));
                                idx = idx + 1;
                                la = std::move(next_la);
                                check_anchor = true;
                                continue;
                            }
                            else
                            {
                                auto next_la = next_code_safe(la, false);
                                frames.push_back(Gfx9Frame{key});
                                idx = idx + 1;
                                la = std::move(next_la);
                                check_anchor = true;
                                continue;
                            }
                        }
                    }
                    else if ((inst2cat == WaveInstCategory::MSG && can_emit_msg_line(la)) ||
                             (inst2cat != WaveInstCategory::MSG &&
                              (is_trivial_match(inst2cat, line2cat) ||
                               (line2cat == InstCategory::BRANCH && inst2cat == WaveInstCategory::JUMP) ||
                               (is_direct_call_line(la) &&
                                (inst2cat == WaveInstCategory::SALU || inst2cat == WaveInstCategory::JUMP)) ||
                               (line2cat == InstCategory::MFMA_SCALE && inst2cat == WaveInstCategory::VALU))))
                    {
                        size_t next_idx = idx + 1;
                        if (la->line.find(\"s_endpgm\") == 0)
                        {
                            while (next_idx < insts.size() &&
                                   insts.at(next_idx).category == WaveInstCategory::TRAP)
                                next_idx++;
                            result = next_idx >= insts.size() ||
                                     insts.at(next_idx).category == WaveInstCategory::WAVE_NOT_FINISHED;
                            it->second = result ? 2 : 1;
                            have_result = true;
                        }
                        else
                        {
                            bool followed_indirect = false;
                            if (is_indirect_transfer_line(la, inst2cat))
                            {
                                size_t target_idx = next_idx;
                                while (target_idx < insts.size() &&
                                       insts.at(target_idx).category == WaveInstCategory::TRAP)
                                    target_idx++;
                                if (target_idx >= insts.size() ||
                                    insts.at(target_idx).category == WaveInstCategory::WAVE_NOT_FINISHED)
                                {
                                    it->second = 2;
                                    result = true;
                                    have_result = true;
                                    followed_indirect = true;
                                }
                                else if (has_any_explicit_pc(static_cast<int>(target_idx)))
                                {
                                    followed_indirect = true;
                                    if (auto target = explicit_pc_at(static_cast<int>(target_idx)))
                                    {
                                        assemblyLinePtr target_la = nullptr;
                                        try
                                        {
                                            target_la = pctranslator->getcode(*target);
                                        }
                                        catch (...)
                                        {
                                            target_la = nullptr;
                                        }
                                        if (!target_la)
                                        {
                                            it->second = 2;
                                            result = true;
                                            have_result = true;
                                        }
                                        else
                                        {
                                            frames.push_back(Gfx9Frame{key});
                                            idx = target_idx;
                                            la = std::move(target_la);
                                            check_anchor = false;
                                            continue;
                                        }
                                    }
                                    else
                                    {
                                        it->second = 2;
                                        result = true;
                                        have_result = true;
                                    }
                                }
                            }
                            if (!followed_indirect)
                            {
                                auto next_la = next_code_safe(
                                    la, (line2cat == InstCategory::BRANCH && inst2cat == WaveInstCategory::JUMP) ||
                                            is_direct_call_line(la));
                                frames.push_back(Gfx9Frame{key});
                                idx = next_idx;
                                la = std::move(next_la);
                                check_anchor = true;
                                continue;
                            }
                        }
                    }
                    else
                    {
                        bool swapped = false;
                        if (idx + 1 < insts.size() &&
                            !has_any_explicit_pc(static_cast<int>(idx + 1)) &&
                            la->line.find(\"s_endpgm\") != 0 &&
                            !is_direct_call_line(la))
                        {
                            auto next_la = next_code_safe(la, false);
                            if (next_la && insts.at(idx + 1).category == la->cat &&
                                inst2cat == next_la->cat)
                            {
                                size_t next_idx = idx + 2;
                                if (next_la->line.find(\"s_endpgm\") == 0)
                                {
                                    while (next_idx < insts.size() &&
                                           insts.at(next_idx).category == WaveInstCategory::TRAP)
                                        next_idx++;
                                    result = next_idx >= insts.size() ||
                                             insts.at(next_idx).category == WaveInstCategory::WAVE_NOT_FINISHED;
                                    it->second = result ? 2 : 1;
                                    have_result = true;
                                    swapped = true;
                                }
                                else if (is_indirect_transfer_line(next_la, inst2cat))
                                {
                                    size_t target_idx = next_idx;
                                    while (target_idx < insts.size() &&
                                           insts.at(target_idx).category == WaveInstCategory::TRAP)
                                        target_idx++;
                                    if (target_idx >= insts.size() ||
                                        insts.at(target_idx).category == WaveInstCategory::WAVE_NOT_FINISHED)
                                    {
                                        it->second = 2;
                                        result = true;
                                        have_result = true;
                                        swapped = true;
                                    }
                                    else if (has_any_explicit_pc(static_cast<int>(target_idx)))
                                    {
                                        swapped = true;
                                        if (auto target = explicit_pc_at(static_cast<int>(target_idx)))
                                        {
                                            assemblyLinePtr target_la = nullptr;
                                            try
                                            {
                                                target_la = pctranslator->getcode(*target);
                                            }
                                            catch (...)
                                            {
                                                target_la = nullptr;
                                            }
                                            if (!target_la)
                                            {
                                                it->second = 2;
                                                result = true;
                                                have_result = true;
                                            }
                                            else
                                            {
                                                frames.push_back(Gfx9Frame{key});
                                                idx = target_idx;
                                                la = std::move(target_la);
                                                check_anchor = false;
                                                continue;
                                            }
                                        }
                                        else
                                        {
                                            it->second = 2;
                                            result = true;
                                            have_result = true;
                                        }
                                    }
                                    else
                                    {
                                        auto after_la = next_code_safe(next_la, false);
                                        frames.push_back(Gfx9Frame{key});
                                        idx = next_idx;
                                        la = std::move(after_la);
                                        check_anchor = true;
                                        continue;
                                    }
                                }
                                else
                                {
                                    auto after_la = next_code_safe(next_la, is_direct_call_line(next_la));
                                    frames.push_back(Gfx9Frame{key});
                                    idx = next_idx;
                                    la = std::move(after_la);
                                    check_anchor = true;
                                    continue;
                                }
                            }
                        }
                        if (!swapped)
                        {
                            it->second = 1;
                            result = false;
                            have_result = true;
                        }
                    }
                }
            }

            while (!frames.empty())
            {
                Gfx9Frame& top = frames.back();
                if (top.is_chain)
                {
                    auto& rc = gfx9_run_end_cache[top.rc_key];
                    rc.mark_checked(top.rc_cur_rank, result);
                    if (result || rc.has_true_in(top.rc_lo_rank, top.rc_hi_rank))
                    {
                        result = true;
                        gfx9_align_memo[top.key] = 2;
                        frames.pop_back();
                    }
                    else if (auto next_rank = rc.next_unchecked(top.rc_lo_rank, top.rc_hi_rank))
                    {
                        top.rc_cur_rank = *next_rank;
                        idx = gfx9_rank_to_idx(top.rc_cur_rank, top.rc_key.end_idx);
                        la = top.rc_end_la;
                        check_anchor = true;
                        have_result = false;
                        break;
                    }
                    else
                    {
                        gfx9_align_memo[top.key] = 1;
                        result = false;
                        frames.pop_back();
                    }
                }
                else if (result)
                {
                    gfx9_align_memo[top.key] = 2;
                    frames.pop_back();
                }
                else if (top.has_alt)
                {
                    top.has_alt = false;
                    idx = top.alt_idx;
                    la = std::move(top.alt_la);
                    check_anchor = top.alt_check_anchor;
                    have_result = false;
                    break;
                }
                else
                {
                    gfx9_align_memo[top.key] = 1;
                    frames.pop_back();
                }
            }
            if (have_result) break;
        }
        g_my_rocperf_tool_gfx9_align_states = gfx9_align_memo.size();
        return result;
    };

    auto pair_gfx9_barrier_second_token = [&](const Instruction& first, int next_idx, const assemblyLine& barrier_line) -> bool
    {
        const pcinfo_t barrier_pc = barrier_line.addr;
        if (first.category != WaveInstCategory::MSG) return false;
        if (next_idx >= static_cast<int>(insts.size())) return false;
        const Instruction& second = insts.at(next_idx);
        if (second.category != WaveInstCategory::IMMED) return false;
        if (second.time != first.time + static_cast<int64_t>(first.duration)) return false;
        if (bValid(second.pc) &&
            (second.pc.code_object_id != barrier_pc.code_object_id ||
             second.pc.address != barrier_pc.address))
            return false;
        for (size_t k = pc_info_index; k < wave.pc_infos.size(); ++k)
        {
            if (wave.pc_infos.at(k).first > next_idx) break;
            if (wave.pc_infos.at(k).first == next_idx &&
                (wave.pc_infos.at(k).second.code_object_id != barrier_pc.code_object_id ||
                 wave.pc_infos.at(k).second.address != barrier_pc.address))
                return false;
        }
        assemblyLinePtr after_barrier = nullptr;
        try
        {
            if (bValid(barrier_line.next))
            {
                after_barrier = pctranslator->getcode(barrier_line.next);
                while (after_barrier && is_skipped_category(after_barrier->cat))
                    after_barrier = next_code_safe(after_barrier, false);
            }
        }
        catch (...)
        {
            after_barrier = nullptr;
        }
        bool need_lookahead = false;
        if (after_barrier)
        {
            if (after_barrier->cat == InstCategory::IMMED ||
                after_barrier->cat == InstCategory::GFX9_BARRIER)
            {
                need_lookahead = true;
            }
            else if (static_cast<size_t>(next_idx + 1) < insts.size() &&
                     !has_any_explicit_pc(next_idx + 1) &&
                     insts.at(next_idx + 1).category == after_barrier->cat)
            {
                auto after_next = next_code_safe(after_barrier, false);
                if (after_next && after_next->cat == InstCategory::IMMED)
                    need_lookahead = true;
            }
        }
        if (need_lookahead)
        {
            const bool paired_ok = gfx9_aligns(static_cast<size_t>(next_idx + 1), after_barrier);
            if (!paired_ok && gfx9_aligns(static_cast<size_t>(next_idx), after_barrier))
                return false;
            if (paired_ok && wave.bIsComplete && !in_mismatch_scan &&
                next_idx > 0 && static_cast<size_t>(next_idx) < insts.size())
            {
                const size_t first_idx = static_cast<size_t>(next_idx - 1);
                const size_t ambig_end_idx = gfx9_next_stop[first_idx];
                const Gfx9StopBounds sb = get_gfx9_stop_bounds(after_barrier);
                const pcinfo_t stop_key_pc =
                    (sb.bounded && sb.stop_la) ? sb.stop_la->addr : pcinfo_t{0, 0};
                const RunEndKey span_key{
                    stop_key_pc.code_object_id, stop_key_pc.address, ambig_end_idx};
                if (reported_gfx9_ambiguous_spans.count(span_key) == 0 &&
                    gfx9_aligns(static_cast<size_t>(next_idx), after_barrier))
                {
                    reported_gfx9_ambiguous_spans.insert(span_key);
                    bool has_stop_pc = false;
                    pcinfo_t stop_pc{0, 0};
                    if (ambig_end_idx < insts.size() && gfx9_has_pc[ambig_end_idx])
                    {
                        if (auto anchor = explicit_pc_at(static_cast<int>(ambig_end_idx)))
                        {
                            assemblyLinePtr anchor_la = nullptr;
                            try
                            {
                                anchor_la = pctranslator->getcode(*anchor);
                                while (anchor_la && is_skipped_category(anchor_la->cat))
                                    anchor_la = next_code_safe(anchor_la, false);
                            }
                            catch (...)
                            {
                                anchor_la = nullptr;
                            }
                            if (anchor_la)
                            {
                                has_stop_pc = true;
                                stop_pc = anchor_la->addr;
                            }
                        }
                    }
                    const AmbiguousRangeKey range_key{
                        barrier_pc.code_object_id, barrier_pc.address,
                        stop_pc.code_object_id, stop_pc.address, has_stop_pc};
                    if (reported_gfx9_ambiguous_ranges.insert(range_key).second)
                    {
                        std::vector<pcinfo_t> ambig_pcs;
                        std::unordered_set<pcinfo_t> seen_walk;
                        ambig_pcs.push_back(barrier_pc);
                        seen_walk.insert(barrier_pc);
                        assemblyLinePtr cur = after_barrier;
                        while (cur)
                        {
                            while (cur && is_skipped_category(cur->cat))
                                cur = next_code_safe(cur, false);
                            if (!cur) break;
                            if (cur->line.find(\"s_endpgm\") == 0) break;
                            if ((cur->cat != InstCategory::GFX9_BARRIER &&
                                 cur->cat != InstCategory::IMMED) ||
                                is_indirect_transfer_line(cur, 0) ||
                                is_direct_call_line(cur))
                                break;
                            if (has_stop_pc &&
                                cur->addr.code_object_id == stop_pc.code_object_id &&
                                cur->addr.address == stop_pc.address)
                            {
                                if (cur->cat == InstCategory::GFX9_BARRIER &&
                                    insts.at(ambig_end_idx).category == WaveInstCategory::IMMED &&
                                    seen_walk.insert(cur->addr).second)
                                    ambig_pcs.push_back(cur->addr);
                                break;
                            }
                            if (!seen_walk.insert(cur->addr).second) break;
                            if (cur->cat == InstCategory::GFX9_BARRIER)
                                ambig_pcs.push_back(cur->addr);
                            cur = next_code_safe(cur, false);
                        }
                        if (ambig_pcs.size() > 1)
                            notify_stitch_ambiguous_wait(ambig_pcs.data(), ambig_pcs.size());
                    }
                }
            }
        }
        insts.at(next_idx).pc = barrier_pc;
        return true;
    };

    auto matched_count = [&]() -> size_t
    {
        return inst_index > skipped_stitchs ? static_cast<size_t>(inst_index - skipped_stitchs) : 0u;
    };

    auto resume_at_next_pc_info = [&]() -> bool
    {
        while (pc_info_index < wave.pc_infos.size() && wave.pc_infos.at(pc_info_index).first <= inst_index)
            pc_info_index++;
        if (pc_info_index >= wave.pc_infos.size()) return false;
        auto next_inst = wave.pc_infos.at(pc_info_index).first;
        if (next_inst >= static_cast<int>(insts.size())) return false;
        skipped_immed = 0;
        skipped_stitchs += next_inst - inst_index;
        inst_index = next_inst;
        line = nullptr;
        next = nullptr;
        next_failed_pc.reset();
        num_failed_stitches = 0;
        in_mismatch_scan = false;
        first_trap_index.reset();
        prev_was_indirect_transfer = false;
        prev_was_direct_call = false;
        return true;
    };

    auto validate_remaining_pc_infos = [&]()
    {
        for (size_t k = pc_info_index; k < wave.pc_infos.size(); ++k)
        {
            const auto& entry = wave.pc_infos.at(k);
            if (entry.first >= static_cast<int>(insts.size())) continue;
            const auto pc = entry.second;
            if (!bValid(pc)) continue;
            try
            {
                auto result = pctranslator->getcode(pc);
                if (!result) throw std::exception();
            }
            catch (const std::exception&)
            {
                notify_stitch_required_failure(pc);
            }
        }
    };

    bool wave_not_finished = false;
    for (;;)
    {
    while (inst_index < insts.size() && num_failed_stitches < MAX_FAILED_STTICHES)
    {
        if (insts.at(inst_index).category == WaveInstCategory::WAVE_NOT_FINISHED)
        {
            wave_not_finished = true;
            break;
        }
        while (pc_info_index < wave.pc_infos.size() && wave.pc_infos.at(pc_info_index).first <= inst_index)
        {
            if (wave.pc_infos.at(pc_info_index).first == inst_index)
            {
                auto pc = wave.pc_infos.at(pc_info_index).second;
                if (!bValid(pc))
                {
                    if (prev_was_direct_call && next)
                    {
                        // Hardware left the NEW_PC placeholder unfilled after an
                        // immediate s_call_b64 whose target is already resolved in `next`.
                        prev_was_direct_call = false;
                        pc_info_index++;
                        continue;
                    }
                    // Unfilled NEW_PC placeholder after an indirect jump / rfe
                    // (e.g. truncated trace). Discard the unexecuted sequential
                    // fall-through and resume at the next explicit PC, if any.
                    next = nullptr;
                    next_failed_pc.reset();
                    in_mismatch_scan = false;
                    first_trap_index.reset();
                    prev_was_indirect_transfer = false;
                    prev_was_direct_call = false;
                    if (pc_info_index + 1 < wave.pc_infos.size())
                    {
                        auto next_inst = wave.pc_infos.at(pc_info_index + 1).first;
                        if (next_inst > inst_index) skipped_immed = 0;
                        skipped_stitchs += next_inst - inst_index;
                        inst_index = next_inst;
                        if (inst_index >= insts.size())
                        {
                            pc_info_index++;
                            validate_remaining_pc_infos();
                            return {matched_count(), barrier_gap};
                        }
                    }
                    pc_info_index++;
                    continue;
                }
                try
                {
                    auto result = pctranslator->getcode(pc);
                    if (!result) throw std::exception();

                    insts.at(inst_index).pc = wave.pc_infos.at(pc_info_index).second;
                }
                catch (const std::exception&)
                {
                    next = nullptr;
                    next_failed_pc.reset();
                    in_mismatch_scan = false;
                    first_trap_index.reset();
                    prev_was_indirect_transfer = false;
                    prev_was_direct_call = false;
                    notify_stitch_required_failure(pc);
                    if (pc_info_index + 1 < wave.pc_infos.size())
                    {
                        auto next_inst = wave.pc_infos.at(pc_info_index + 1).first;
                        if (next_inst > inst_index) skipped_immed = 0;
                        skipped_stitchs += next_inst - inst_index;
                        inst_index = next_inst;
                        if (inst_index >= insts.size())
                        {
                            pc_info_index++;
                            validate_remaining_pc_infos();
                            return {matched_count(), barrier_gap};
                        }
                    }
                }
            }
            pc_info_index++;
        }

        if (insts.at(inst_index).category == WaveInstCategory::WAVE_NOT_FINISHED)
        {
            wave_not_finished = true;
            break;
        }

        Instruction& inst = insts.at(inst_index);

        if (inst.category == WaveInstCategory::TRAP)
        {
            if (!first_trap_index) first_trap_index = inst_index;
            if (bValid(inst.pc))
            {
                if (!next)
                {
                    try
                    {
                        next = pctranslator->getcode(inst.pc);
                    }
                    catch (...)
                    {}
                    prev_was_indirect_transfer = false;
                    prev_was_direct_call = false;
                    in_mismatch_scan = false;
                }
                inst.pc = pcinfo_t{0, 0};
            }
            inst_index++;
            continue;
        }
#ifndef ARCH_MODEL
        else if (bValid(inst.pc))
#else
        else if (bValid(inst.pc) || inst_index == 0)
#endif
        {
            const int cur_inst_index = inst_index;
            const assemblyLinePtr prev_next = std::move(next);
            const bool can_reconstruct_waits =
                gfxip == 12 && wave.exclude_barrier_wait && prev_next &&
                !prev_was_indirect_transfer && !in_mismatch_scan;
            const std::optional<int> trap_before = first_trap_index;
            first_trap_index.reset();
            prev_was_indirect_transfer = false;
            prev_was_direct_call = false;
            inst_index++;
            next = nullptr;
            next_failed_pc.reset();
            in_mismatch_scan = false;
            try
            {
                line = pctranslator->getcode(inst.pc);
                if (line) try
                    {
                        while (line && bValid(line->next) && is_skipped_category(line->cat))
                        {
                            inst.pc = line->next;
                            try
                            {
                                line = pctranslator->getcode(line->next);
                            }
                            catch (...)
                            {
                                notify_stitch_required_failure(inst.pc);
                                throw;
                            }
                        }

                        if (can_reconstruct_waits && line)
                        {
                            std::vector<pcinfo_t> skipped_waits;
                            std::unordered_set<pcinfo_t> seen_walk;
                            assemblyLinePtr cur = prev_next;
                            bool reached_target = false;
                            while (cur)
                            {
                                while (cur && is_skipped_category(cur->cat))
                                    cur = next_code_safe(cur, false);
                                if (!cur) break;
                                if (cur->addr.code_object_id == line->addr.code_object_id &&
                                    cur->addr.address == line->addr.address)
                                {
                                    reached_target = true;
                                    break;
                                }
                                if (!is_opt_wait_line(cur) || !seen_walk.insert(cur->addr).second)
                                    break;
                                skipped_waits.push_back(cur->addr);
                                cur = next_code_safe(cur, false);
                            }
                            if (reached_target && !skipped_waits.empty())
                            {
                                const int insert_idx = trap_before ? *trap_before : cur_inst_index;
                                for (const pcinfo_t& wpc : skipped_waits)
                                    barrier_gap.push_back({insert_idx, wpc});
                            }
                        }

                        if (line && gfxip == 12 && wave.exclude_barrier_wait &&
                            is_opt_wait_line(line))
                        {
                            // Route an explicit PC landing on an excluded gfx12
                            // s_barrier_wait through the sequential barrier-wait
                            // lookahead so each wave decides omission independently.
                            inst.pc = pcinfo_t{0, 0};
                            next = std::move(line);
                            inst_index--;
                            continue;
                        }

                        // Edge case: First instruction is s_barrier
                        if (gfxip == 9 && line->cat == InstCategory::GFX9_BARRIER &&
                            pair_gfx9_barrier_second_token(inst, inst_index, *line))
                        {
                            inst_index++;
                        }

                        prev_was_indirect_transfer = is_indirect_transfer_line(line, inst.category);
                        prev_was_direct_call = is_direct_call_line(line);

                        if ((line->cat == InstCategory::BRANCH && inst.category == WaveInstCategory::JUMP) ||
                            is_direct_call_line(line))
                        {
                            const bool needs_target = is_direct_call_line(line)
                                                          ? successor_needs_direct_call_target(inst_index)
                                                          : successor_needs_target(inst_index);
                            if (needs_target)
                            {
                                try
                                {
                                    next = pctranslator->jump(*line);
                                }
                                catch (...)
                                {
                                    notify_stitch_required_failure(bValid(line->to_line) ? line->to_line : line->addr);
                                    throw;
                                }
                            }
                            else if (gfxip == 12 && wave.exclude_barrier_wait && bValid(line->to_line))
                            {
                                next = next_code_safe(line, true);
                            }
                        }
                        else
                        {
                            try
                            {
                                next = pctranslator->getcode(line->next);
                            }
                            catch (...)
                            {
                                next_failed_pc = line->next;
                                throw;
                            }
                        }
                    }
                    catch (...)
                    {}
            }
            catch (...)
            {
                notify_stitch_required_failure(inst.pc);
                validate_remaining_pc_infos();
                return {0, barrier_gap};
            }
            continue;
        }

        line = std::move(next);
        next = nullptr;
        auto cur_failed_pc = next_failed_pc;
        next_failed_pc.reset();

        if (!line || inst.category == WaveInstCategory::WAVE_NOT_FINISHED)
        {
            if (inst.category == WaveInstCategory::WAVE_NOT_FINISHED)
                wave_not_finished = true;
            else if (!line && cur_failed_pc && !in_mismatch_scan)
                notify_stitch_required_failure(*cur_failed_pc);
            break;
        }

        try
        {
            next = pctranslator->getcode(line->next);
        }
        catch (...)
        {
            next_failed_pc = line->next;
        }")
  _apply_unique_replace(_src "${_old_2}" "${_new_2}" "stitchWave-lookup-sites")

  # Hunk 3: Share skip-category check on the sequential path, clear discarded
  # sequential next_failed_pc when taken branch overwrites next, and report
  # required jump target failure if jump() throws.
  set(_old_3a "        if (line->cat == InstCategory::DONT_KNOW || line->cat == InstCategory::SKIP) continue;")
  set(_new_3a "        if (is_skipped_category(line->cat)) continue;")
  _apply_unique_replace(_src "${_old_3a}" "${_new_3a}" "stitchWave-seq-skip")

  # Hunk 3c: Fix gfx12 barrier-wait exclusion lookahead (avoid double idx++ and
  # check is_elaborate_match before advancing lookahead past .text end) and allow
  # BARRIER_WAIT_EXCLUDED to match a recorded IMMED token on subsequent waves.
  set(_old_3c "        if (wave.exclude_barrier_wait &&
            (line->cat == InstCategory::BARRIER_WAIT_EXCLUDED ||
             (!line->parsed && line->cat == InstCategory::IMMED && line->line.find(\"s_barrier_wait\") == 0)))
        {
            // If barrier wait was excluded, it can send an IMMED or send nothing. Look ahead to find which.
            bool addEntry = true;
            if (inst.category == WaveInstCategory::IMMED) try
                {
                    auto type = 0;
                    auto lookahead = next;
                    // Apply ahead and if we dont match, then we should not exclude this
                    for (size_t idx = inst_index; idx < wave.instructions.size() && addEntry && lookahead; idx++)
                    {
                        auto line2cat = lookahead->cat;
                        auto inst2cat = wave.instructions.at(idx).category;

                        if (line2cat == InstCategory::BRANCH && inst2cat == WaveInstCategory::JUMP)
                            lookahead = pctranslator->jump(*lookahead);
                        else
                            lookahead = pctranslator->getcode(lookahead->next);

                        if (line2cat == InstCategory::DONT_KNOW || line2cat == InstCategory::SKIP) continue;

                        addEntry = is_elaborate_match(inst2cat, line2cat);
                        if (inst2cat != WaveInstCategory::IMMED && line2cat != InstCategory::VALU)
                        {
                            if (type != 0 && type != (int) line2cat) break;
                            type = (int) line2cat;
                        }
                        idx++;
                    }
                }
                catch (std::exception& e)
                {}

            if (addEntry)
            {
                barrier_gap.push_back({inst_index, line->addr});
                line->cat = InstCategory::BARRIER_WAIT_EXCLUDED;
                continue;
            }
        }

        if (is_trivial_match(inst.category, line->cat))")
  set(_new_3c "        if (wave.exclude_barrier_wait &&
            line->cat == InstCategory::IMMED && line->line.find(\"s_barrier_wait\") == 0)
        {
            // If barrier wait was excluded, it can send an IMMED or send nothing. Look ahead per wave to find which.
            bool addEntry = true;
            if (inst.category == WaveInstCategory::IMMED)
            {
                auto is_msg_only_gfx12 = [](const assemblyLinePtr& cur) -> bool
                {
                    if (!cur || cur->cat != InstCategory::IMMED) return false;
                    const auto& s = cur->line;
                    return s.find(\"s_barrier_signal\") == 0 ||
                           s.find(\"s_barrier_join\") == 0 ||
                           s.find(\"s_sendmsg\") == 0 ||
                           s.find(\"s_endpgm\") == 0;
                };
                auto is_plain_immed_code = [&](const assemblyLinePtr& cur) -> bool
                {
                    return cur && cur->cat == InstCategory::IMMED &&
                           cur->line.find(\"s_endpgm\") != 0 &&
                           !can_emit_msg_line(cur) && !is_msg_only_gfx12(cur);
                };
                auto lookahead_inst_matches = [&](int inst2cat, const assemblyLinePtr& cur) -> bool
                {
                    if (inst2cat == WaveInstCategory::MSG) return can_emit_msg_line(cur);
                    if (gfxip == 12 && inst2cat == WaveInstCategory::IMMED && is_msg_only_gfx12(cur))
                        return false;
                    if (is_direct_call_line(cur) &&
                        (inst2cat == WaveInstCategory::SALU || inst2cat == WaveInstCategory::JUMP))
                        return true;
                    if (is_elaborate_match(inst2cat, cur->cat)) return true;
                    return gfxip == 12 && cur->cat == InstCategory::V_MOV_B64 &&
                           inst2cat == WaveInstCategory::VALU;
                };
                if (!immed_index_built)
                {
                    immed_index_built = true;
                    const size_t n_inst = wave.instructions.size();
                    std::vector<uint8_t> has_pc(n_inst, 0);
                    for (size_t i = 0; i < n_inst; ++i)
                        if (bValid(wave.instructions.at(i).pc)) has_pc[i] = 1;
                    for (const auto& entry : wave.pc_infos)
                        if (entry.first < n_inst) has_pc[entry.first] = 1;
                    immed_rank.assign(n_inst + 1, 0);
                    immed_idx_of_rank.clear();
                    for (size_t i = 0; i < n_inst; ++i)
                    {
                        const bool is_im = wave.instructions.at(i).category == WaveInstCategory::IMMED;
                        immed_rank[i + 1] = immed_rank[i] + (is_im ? 1 : 0);
                        if (is_im) immed_idx_of_rank.push_back(i);
                    }
                    immed_next_stop.assign(n_inst, n_inst);
                    size_t stop = n_inst;
                    for (size_t i = n_inst; i-- > 0;)
                    {
                        immed_next_stop[i] = stop;
                        const auto cat = wave.instructions.at(i).category;
                        if ((cat != WaveInstCategory::IMMED && cat != WaveInstCategory::TRAP) || has_pc[i])
                            stop = i;
                    }
                }
                auto rank_to_token_idx = [&](size_t r, size_t end_idx) -> size_t
                {
                    return r >= immed_rank[end_idx] ? end_idx : immed_idx_of_rank[r];
                };
                auto get_immed_chain = [&](const assemblyLinePtr& start_la) -> ImmedChainInfo
                {
                    if (auto c_it = immed_chain_cache.find(start_la->addr); c_it != immed_chain_cache.end())
                        return c_it->second;
                    std::vector<assemblyLinePtr> chain_lines;
                    std::unordered_map<pcinfo_t, bool> in_walk;
                    assemblyLinePtr cur = start_la;
                    ImmedChainInfo info{};
                    for (;;)
                    {
                        if (!cur)
                        {
                            info = {nullptr, next_immed_chain_id++, 0, 0};
                            break;
                        }
                        if (auto c_it = immed_chain_cache.find(cur->addr); c_it != immed_chain_cache.end())
                        {
                            info = c_it->second;
                            break;
                        }
                        if (!is_skipped_category(cur->cat) && !is_plain_immed_code(cur))
                        {
                            info = {cur, next_immed_chain_id++, 0, 0};
                            break;
                        }
                        if (!in_walk.emplace(cur->addr, true).second)
                        {
                            info = {nullptr, next_immed_chain_id++, 0, 0};
                            break;
                        }
                        chain_lines.push_back(cur);
                        cur = next_code_safe(cur, false);
                    }
                    for (size_t i = chain_lines.size(); i-- > 0;)
                    {
                        const auto& ln = chain_lines[i];
                        if (is_skipped_category(ln->cat))
                        {}
                        else if (is_opt_wait_line(ln))
                            info.max_opt++;
                        else
                            info.min_req++;
                        immed_chain_cache[ln->addr] = info;
                    }
                    return info;
                };
                struct WaitFrame
                {
                    WaitLookKey key;
                    bool is_chain = false;
                    bool has_alt = false;
                    size_t alt_idx = 0;
                    assemblyLinePtr alt_la = nullptr;
                    bool alt_check_anchor = false;
                    RunEndKey rc_key{};
                    assemblyLinePtr rc_end_la = nullptr;
                    size_t rc_cur_rank = 0;
                    size_t rc_lo_rank = 0;
                    size_t rc_hi_rank = 0;
                };
                auto gfx12_wait_aligns = [&](size_t start_idx, assemblyLinePtr start_la, bool start_check_anchor) -> bool
                {
                std::vector<WaitFrame> frames;
                size_t idx = start_idx;
                assemblyLinePtr la = std::move(start_la);
                bool check_anchor = start_check_anchor;
                bool result = false;

                for (;;)
                {
                    ++g_my_rocperf_tool_wait_lookahead_steps;
                    bool have_result = false;
                    while (idx < wave.instructions.size() &&
                           wave.instructions.at(idx).category == WaveInstCategory::TRAP)
                        idx++;
                    if (idx >= wave.instructions.size() ||
                        wave.instructions.at(idx).category == WaveInstCategory::WAVE_NOT_FINISHED)
                    {
                        result = true;
                        have_result = true;
                    }
                    else
                    {
                        while (la && is_skipped_category(la->cat)) la = next_code_safe(la, false);
                        if (!la)
                        {
                            result = false;
                            have_result = true;
                        }
                    }

                    if (!have_result)
                    {
                        WaitLookKey key{idx, la->addr.code_object_id, la->addr.address, check_anchor};
                        auto [it, inserted] = wait_lookahead_memo.emplace(key, uint8_t{0});
                        if (!inserted)
                        {
                            result = (it->second == 2);
                            have_result = true;
                        }
                        else if (check_anchor && has_any_explicit_pc(static_cast<int>(idx)))
                        {
                            if (auto anchor = explicit_pc_at(static_cast<int>(idx)))
                            {
                                if (anchor_matches_safe(*anchor, la->addr))
                                {
                                    it->second = 2;
                                    result = true;
                                    have_result = true;
                                }
                                else if (is_opt_wait_line(la))
                                {
                                    frames.push_back(WaitFrame{key});
                                    la = next_code_safe(la, false);
                                    continue;
                                }
                                else
                                {
                                    it->second = 1;
                                    result = false;
                                    have_result = true;
                                }
                            }
                            else
                            {
                                it->second = 2;
                                result = true;
                                have_result = true;
                            }
                        }
                        else if (is_plain_immed_code(la) &&
                                 wave.instructions.at(idx).category == WaveInstCategory::IMMED)
                        {
                            const size_t end_idx = immed_next_stop[idx];
                            const size_t r_base = immed_rank[idx];
                            const size_t avail = immed_rank[end_idx] - r_base;
                            const ImmedChainInfo chain = get_immed_chain(la);
                            bool anchor_resolved = false;
                            if (end_idx < wave.instructions.size() &&
                                has_any_explicit_pc(static_cast<int>(end_idx)))
                            {
                                if (auto anchor = explicit_pc_at(static_cast<int>(end_idx)))
                                {
                                    assemblyLinePtr anchor_la = nullptr;
                                    try
                                    {
                                        anchor_la = pctranslator->getcode(*anchor);
                                        while (anchor_la && is_skipped_category(anchor_la->cat))
                                            anchor_la = next_code_safe(anchor_la, false);
                                    }
                                    catch (...)
                                    {
                                        anchor_la = nullptr;
                                    }
                                    if (anchor_la && is_plain_immed_code(anchor_la))
                                    {
                                        const ImmedChainInfo anchor_chain = get_immed_chain(anchor_la);
                                        if (anchor_chain.chain_id == chain.chain_id &&
                                            anchor_chain.min_req <= chain.min_req &&
                                            anchor_chain.max_opt <= chain.max_opt)
                                        {
                                            const size_t min_a = chain.min_req - anchor_chain.min_req;
                                            const size_t max_a = chain.max_opt - anchor_chain.max_opt;
                                            anchor_resolved = true;
                                            result = (min_a <= avail && avail <= min_a + max_a);
                                            it->second = result ? 2 : 1;
                                            have_result = true;
                                        }
                                    }
                                }
                                else if (avail <= chain.min_req + chain.max_opt)
                                {
                                    anchor_resolved = true;
                                    it->second = 2;
                                    result = true;
                                    have_result = true;
                                }
                            }
                            if (!anchor_resolved)
                            {
                                const bool at_wave_end =
                                    end_idx >= wave.instructions.size() ||
                                    wave.instructions.at(end_idx).category == WaveInstCategory::WAVE_NOT_FINISHED;
                                if (at_wave_end && avail <= chain.min_req + chain.max_opt)
                                {
                                    it->second = 2;
                                    result = true;
                                    have_result = true;
                                }
                                else if (avail < chain.min_req)
                                {
                                    it->second = 1;
                                    result = false;
                                    have_result = true;
                                }
                                else if (!chain.end_la)
                                {
                                    result = false;
                                    it->second = 1;
                                    have_result = true;
                                }
                                else
                                {
                                    const size_t r_hi =
                                        r_base + std::min(avail, chain.min_req + chain.max_opt);
                                    const bool need_zero_alt = (chain.min_req == 0 && !check_anchor);
                                    const size_t r_lo =
                                        need_zero_alt ? (r_base + 1) : (r_base + chain.min_req);
                                    if (r_lo > r_hi)
                                    {
                                        frames.push_back(WaitFrame{key});
                                        la = chain.end_la;
                                        check_anchor = false;
                                        continue;
                                    }
                                    const RunEndKey rc_key{
                                        chain.end_la->addr.code_object_id,
                                        chain.end_la->addr.address, end_idx};
                                    auto& rc = run_end_cache[rc_key];
                                    if (rc.has_true_in(r_lo, r_hi))
                                    {
                                        it->second = 2;
                                        result = true;
                                        have_result = true;
                                    }
                                    else if (auto next_rank = rc.next_unchecked(r_lo, r_hi))
                                    {
                                        WaitFrame frame{key};
                                        frame.is_chain = true;
                                        frame.rc_key = rc_key;
                                        frame.rc_end_la = chain.end_la;
                                        frame.rc_lo_rank = r_lo;
                                        frame.rc_hi_rank = r_hi;
                                        frame.rc_cur_rank = *next_rank;
                                        if (need_zero_alt)
                                        {
                                            frame.has_alt = true;
                                            frame.alt_idx = idx;
                                            frame.alt_la = chain.end_la;
                                            frame.alt_check_anchor = false;
                                        }
                                        frames.push_back(std::move(frame));
                                        idx = rank_to_token_idx(*next_rank, end_idx);
                                        la = chain.end_la;
                                        check_anchor = true;
                                        continue;
                                    }
                                    else if (need_zero_alt)
                                    {
                                        frames.push_back(WaitFrame{key});
                                        la = chain.end_la;
                                        check_anchor = false;
                                        continue;
                                    }
                                    else
                                    {
                                        it->second = 1;
                                        result = false;
                                        have_result = true;
                                    }
                                }
                            }
                        }
                        else if (is_opt_wait_line(la))
                        {
                            auto after_wait = next_code_safe(la, false);
                            frames.push_back(WaitFrame{key});
                            la = std::move(after_wait);
                            continue;
                        }
                        else
                        {
                            auto inst2cat = wave.instructions.at(idx).category;
                            auto line2cat = la->cat;
                            if (!lookahead_inst_matches(inst2cat, la))
                            {
                                it->second = 1;
                                result = false;
                                have_result = true;
                            }
                            else
                            {
                                size_t next_idx = idx + 1;
                                if (la->line.find(\"s_endpgm\") == 0)
                                {
                                    while (next_idx < wave.instructions.size() &&
                                           wave.instructions.at(next_idx).category == WaveInstCategory::TRAP)
                                        next_idx++;
                                    result = next_idx >= wave.instructions.size() ||
                                             wave.instructions.at(next_idx).category == WaveInstCategory::WAVE_NOT_FINISHED;
                                    it->second = result ? 2 : 1;
                                    have_result = true;
                                }
                                else
                                {
                                    bool followed_indirect = false;
                                    if (is_indirect_transfer_line(la, inst2cat))
                                    {
                                        size_t target_idx = next_idx;
                                        while (target_idx < wave.instructions.size() &&
                                               wave.instructions.at(target_idx).category == WaveInstCategory::TRAP)
                                            target_idx++;
                                        if (target_idx >= wave.instructions.size() ||
                                            wave.instructions.at(target_idx).category == WaveInstCategory::WAVE_NOT_FINISHED)
                                        {
                                            it->second = 2;
                                            result = true;
                                            have_result = true;
                                            followed_indirect = true;
                                        }
                                        else if (has_any_explicit_pc(static_cast<int>(target_idx)))
                                        {
                                            followed_indirect = true;
                                            if (auto target = explicit_pc_at(static_cast<int>(target_idx)))
                                            {
                                                assemblyLinePtr target_la = nullptr;
                                                try
                                                {
                                                    target_la = pctranslator->getcode(*target);
                                                }
                                                catch (...)
                                                {
                                                    target_la = nullptr;
                                                }
                                                if (!target_la)
                                                {
                                                    it->second = 2;
                                                    result = true;
                                                    have_result = true;
                                                }
                                                else
                                                {
                                                    frames.push_back(WaitFrame{key});
                                                    idx = target_idx;
                                                    la = std::move(target_la);
                                                    check_anchor = false;
                                                    continue;
                                                }
                                            }
                                            else
                                            {
                                                it->second = 2;
                                                result = true;
                                                have_result = true;
                                            }
                                        }
                                    }
                                    if (!followed_indirect)
                                    {
                                        auto next_la = next_code_safe(
                                            la, (line2cat == InstCategory::BRANCH && inst2cat == WaveInstCategory::JUMP) ||
                                                    is_direct_call_line(la));
                                        frames.push_back(WaitFrame{key});
                                        idx = next_idx;
                                        la = std::move(next_la);
                                        check_anchor = true;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    while (!frames.empty())
                    {
                        WaitFrame& top = frames.back();
                        if (top.is_chain)
                        {
                            auto& rc = run_end_cache[top.rc_key];
                            rc.mark_checked(top.rc_cur_rank, result);
                            if (result || rc.has_true_in(top.rc_lo_rank, top.rc_hi_rank))
                            {
                                result = true;
                                wait_lookahead_memo[top.key] = 2;
                                frames.pop_back();
                            }
                            else if (auto next_rank = rc.next_unchecked(top.rc_lo_rank, top.rc_hi_rank))
                            {
                                top.rc_cur_rank = *next_rank;
                                idx = rank_to_token_idx(top.rc_cur_rank, top.rc_key.end_idx);
                                la = top.rc_end_la;
                                check_anchor = true;
                                have_result = false;
                                break;
                            }
                            else if (top.has_alt)
                            {
                                top.is_chain = false;
                                top.has_alt = false;
                                idx = top.alt_idx;
                                la = std::move(top.alt_la);
                                check_anchor = top.alt_check_anchor;
                                have_result = false;
                                break;
                            }
                            else
                            {
                                wait_lookahead_memo[top.key] = 1;
                                result = false;
                                frames.pop_back();
                            }
                        }
                        else if (result)
                        {
                            wait_lookahead_memo[top.key] = 2;
                            frames.pop_back();
                        }
                        else if (top.has_alt)
                        {
                            top.has_alt = false;
                            idx = top.alt_idx;
                            la = std::move(top.alt_la);
                            check_anchor = top.alt_check_anchor;
                            have_result = false;
                            break;
                        }
                        else
                        {
                            wait_lookahead_memo[top.key] = 1;
                            frames.pop_back();
                        }
                    }
                    if (have_result) break;
                }
                return result;
                };
                addEntry = gfx12_wait_aligns(static_cast<size_t>(inst_index), next, false);
                if (addEntry && !in_mismatch_scan)
                {
                    const size_t ambig_end_idx = immed_next_stop[static_cast<size_t>(inst_index)];
                    const ImmedChainInfo ambig_chain = get_immed_chain(line);
                    const AmbiguousSpanKey span_key{ambig_chain.chain_id, ambig_end_idx};
                    if (reported_ambiguous_spans.count(span_key) == 0 &&
                        gfx12_wait_aligns(static_cast<size_t>(inst_index + 1), next, true))
                    {
                        reported_ambiguous_spans.insert(span_key);
                        bool has_stop_pc = false;
                        pcinfo_t stop_pc{0, 0};
                        if (ambig_end_idx < wave.instructions.size() &&
                            has_any_explicit_pc(static_cast<int>(ambig_end_idx)))
                        {
                            if (auto anchor = explicit_pc_at(static_cast<int>(ambig_end_idx)))
                            {
                                assemblyLinePtr anchor_la = nullptr;
                                try
                                {
                                    anchor_la = pctranslator->getcode(*anchor);
                                    while (anchor_la && is_skipped_category(anchor_la->cat))
                                        anchor_la = next_code_safe(anchor_la, false);
                                }
                                catch (...)
                                {
                                    anchor_la = nullptr;
                                }
                                if (anchor_la && is_plain_immed_code(anchor_la))
                                {
                                    const ImmedChainInfo anchor_chain = get_immed_chain(anchor_la);
                                    if (anchor_chain.chain_id == ambig_chain.chain_id &&
                                        anchor_chain.min_req <= ambig_chain.min_req &&
                                        anchor_chain.max_opt <= ambig_chain.max_opt &&
                                        (anchor_chain.min_req < ambig_chain.min_req ||
                                         anchor_chain.max_opt < ambig_chain.max_opt))
                                    {
                                        has_stop_pc = true;
                                        stop_pc = anchor_la->addr;
                                    }
                                }
                            }
                        }
                        const AmbiguousRangeKey range_key{
                            line->addr.code_object_id, line->addr.address,
                            stop_pc.code_object_id, stop_pc.address, has_stop_pc};
                        if (reported_ambiguous_ranges.insert(range_key).second)
                        {
                            std::vector<pcinfo_t> ambig_pcs;
                            std::unordered_set<pcinfo_t> seen_walk;
                            ambig_pcs.push_back(line->addr);
                            seen_walk.insert(line->addr);
                            assemblyLinePtr cur = next;
                            while (cur)
                            {
                                while (cur && is_skipped_category(cur->cat)) cur = next_code_safe(cur, false);
                                if (!cur || !is_plain_immed_code(cur)) break;
                                if (has_stop_pc &&
                                    cur->addr.code_object_id == stop_pc.code_object_id &&
                                    cur->addr.address == stop_pc.address)
                                    break;
                                if (!seen_walk.insert(cur->addr).second) break;
                                if (is_opt_wait_line(cur)) ambig_pcs.push_back(cur->addr);
                                cur = next_code_safe(cur, false);
                            }
                            if (ambig_pcs.size() > 1)
                                notify_stitch_ambiguous_wait(ambig_pcs.data(), ambig_pcs.size());
                        }
                    }
                }
            }

            if (addEntry)
            {
                if (!in_mismatch_scan || barrier_gap.empty() || barrier_gap.back().first != inst_index)
                    barrier_gap.push_back({inst_index, line->addr});
                continue;
            }
        }

        if (is_direct_call_line(line) &&
            (inst.category == WaveInstCategory::SALU || inst.category == WaveInstCategory::JUMP))
        {
            next_failed_pc.reset();
            if (successor_needs_direct_call_target(inst_index + 1))
            {
                try
                {
                    next = pctranslator->jump(*line);
                }
                catch (...)
                {
                    notify_stitch_required_failure(bValid(line->to_line) ? line->to_line : line->addr);
                    throw;
                }
            }
            else if (gfxip == 12 && wave.exclude_barrier_wait && bValid(line->to_line))
            {
                next = next_code_safe(line, true);
            }
            else
            {
                next = nullptr;
            }
        }
        else if (is_trivial_match(inst.category, line->cat))")
  _apply_unique_replace(_src "${_old_3c}" "${_new_3c}" "stitchWave-barrier-wait-lookahead")

  set(_old_3 "        else if (line->cat == InstCategory::BRANCH)
        {
            if (inst.category != WaveInstCategory::JUMP) break;
            next = pctranslator->jump(*line);
        }")
  set(_new_3 "        else if (line->cat == InstCategory::BRANCH)
        {
            if (inst.category != WaveInstCategory::JUMP) break;
            next_failed_pc.reset();
            if (successor_needs_target(inst_index + 1))
            {
                try
                {
                    next = pctranslator->jump(*line);
                }
                catch (...)
                {
                    notify_stitch_required_failure(bValid(line->to_line) ? line->to_line : line->addr);
                    throw;
                }
            }
            else if (gfxip == 12 && wave.exclude_barrier_wait && bValid(line->to_line))
            {
                next = next_code_safe(line, true);
            }
            else
            {
                next = nullptr;
            }
        }")
  _apply_unique_replace(_src "${_old_3}" "${_new_3}" "stitchWave-branch-jump")

  # Hunk 3b: Use the same explicit-PC-safe gfx9 barrier pairing check on the
  # sequential path so an unpaired MSG does not consume the following record
  # and an explicit PC on the following IMMED is never overwritten.
  set(_old_3b "        else if (gfxip == 9 && line->cat == InstCategory::GFX9_BARRIER)
        {
            // GFX9 Barriers can emit 2 tokens: MSG for entry and IMMED for exit.
            if (inst.category == WaveInstCategory::MSG)
            {
                inst_index++;
                if (inst_index < insts.size() && insts.at(inst_index).category == WaveInstCategory::IMMED)
                    insts.at(inst_index).pc = line->addr;
            }
            else
                bMatched = inst.category == WaveInstCategory::IMMED;
        }")
  set(_new_3b "        else if (gfxip == 9 && line->cat == InstCategory::GFX9_BARRIER)
        {
            // GFX9 Barriers can emit 2 tokens: MSG for entry and IMMED for exit.
            if (inst.category == WaveInstCategory::MSG)
            {
                if (pair_gfx9_barrier_second_token(inst, inst_index + 1, *line))
                    inst_index++;
            }
            else
                bMatched = inst.category == WaveInstCategory::IMMED;
        }")
  _apply_unique_replace(_src "${_old_3b}" "${_new_3b}" "stitchWave-seq-barrier")

  # Hunk 4: Reuse the already-fetched successor `next` for gfx9 swap matching
  # instead of calling try_match_swapped() (which re-fetches line->next uncaught
  # and throws out of stitchWave when line is at the end of .text), clear
  # next_failed_pc when next = line, and update in_mismatch_scan on bMatched.
  set(_old_4 "            if (gfxip == 9 && insts.size() > inst_index + 1 &&
                pctranslator->try_match_swapped(inst, insts.at(inst_index + 1), *line))
            {
                Instruction temp = insts.at(inst_index);
                insts.at(inst_index) = insts.at(inst_index + 1);
                insts.at(inst_index + 1) = temp;
                next = line;
            }")
  set(_new_4 "            if (gfxip == 9 && next && insts.size() > inst_index + 1 &&
                !has_any_explicit_pc(inst_index + 1) &&
                line->line.find(\"s_endpgm\") != 0 &&
                !is_direct_call_line(line) &&
                insts.at(inst_index + 1).category == line->cat &&
                inst.category == next->cat)
            {
                inst.pc = next->addr;
                insts.at(inst_index + 1).pc = line->addr;
                line->parsed = true;
                next->parsed = true;
                prev_was_indirect_transfer = is_indirect_transfer_line(next, inst.category);
                prev_was_direct_call = is_direct_call_line(next);
                inst_index += 2;
                num_failed_stitches = 0;
                in_mismatch_scan = false;
                first_trap_index.reset();
                next_failed_pc.reset();
                if (is_direct_call_line(next))
                {
                    if (successor_needs_direct_call_target(inst_index))
                    {
                        try
                        {
                            next = pctranslator->jump(*next);
                        }
                        catch (...)
                        {
                            notify_stitch_required_failure(bValid(next->to_line) ? next->to_line : next->addr);
                            throw;
                        }
                    }
                    else
                    {
                        next = nullptr;
                    }
                }
                else
                {
                    const pcinfo_t after_pc = next->next;
                    try
                    {
                        next = pctranslator->getcode(after_pc);
                    }
                    catch (...)
                    {
                        next = nullptr;
                        next_failed_pc = after_pc;
                    }
                }
                continue;
            }")
  _apply_unique_replace(_src "${_old_4}" "${_new_4}" "stitchWave-swapped")

  set(_old_5 "        if (bMatched)
        {
            inst.pc = line->addr;
            inst_index++;
            num_failed_stitches = 0;
            line->parsed = true;
        }
        else { num_failed_stitches++; }")
  set(_new_5 "        if (bMatched)
        {
            inst.pc = line->addr;
            inst_index++;
            num_failed_stitches = 0;
            in_mismatch_scan = false;
            first_trap_index.reset();
            prev_was_indirect_transfer = is_indirect_transfer_line(line, inst.category);
            prev_was_direct_call = is_direct_call_line(line);
            line->parsed = true;
        }
        else
        {
            num_failed_stitches++;
            in_mismatch_scan = true;
        }")
  _apply_unique_replace(_src "${_old_5}" "${_new_5}" "stitchWave-matched-flag")

  # Hunk 5b: Resume stitching at any later explicit PC after an early stop
  # (other than WAVE_NOT_FINISHED), validate any remaining explicit PCs, and
  # return the matched count (excluding skipped records) so STITCH_INCOMPLETE
  # fires whenever records were skipped.
  set(_old_5b "    return {inst_index, barrier_gap};
}")
  set(_new_5b "    if (wave_not_finished || !resume_at_next_pc_info()) break;
    }
    validate_remaining_pc_infos();
    return {matched_count(), barrier_gap};
}")
  _apply_unique_replace(_src "${_old_5b}" "${_new_5b}" "stitchWave-validate-remaining-pcs")

  # Hunk 5c: Support excluded gfx12 s_barrier_wait at wave entry (index == 0)
  # using wave.begin_time and preserve consecutive distinct-PC excluded waits
  # at the same insertion index. Hardware omits individual tokens for the
  # group and only the combined gap is observable; for count > 1, partition the
  # observed gap deterministically across the group's distinct PCs so every
  # wait PC is retained and durations sum to the exact measured gap.
  set(_old_5c "    size_t prev_index = 0;
    size_t timeline_index = 0;
    int64_t current_time = wave.begin_time;

    for (auto& [index, pc] : barriers)
    {
        if (index <= prev_index) continue;

        insts.insert(insts.end(), wave.instructions.begin() + prev_index, wave.instructions.begin() + index);

        auto& previous = wave.instructions.at(index - 1);
        auto& current = wave.instructions.at(index);

        Instruction inst{};
        inst.category = WaveInstCategory::IMMED;
        inst.pc = pc;
        inst.time = previous.time + previous.duration;
        if (current.time == inst.time && current.duration > 1)
        {
            current.time++;
            current.duration--;
        }
        inst.duration = current.time - inst.time;
        inst.stall = 0;

        while (current_time <= inst.time && timeline_index < wave.timeline.size())
        {
            current_time += wave.timeline[timeline_index].duration;
            wstates.push_back(wave.timeline[timeline_index]);
            timeline_index++;
        }

        if (wave.timeline.size() && wstates.back().duration >= current_time - inst.time && current_time >= current.time)
        {
            wstates.back().duration -= current_time - inst.time;
            int type = wstates.back().type;
            wstates.push_back(att_wave_state_t{.type = WaveslotState::WS_WAIT, .duration = int(inst.duration)});
            wstates.push_back(att_wave_state_t{.type = type, .duration = int(current_time - inst.time - inst.duration)}
            );
        }

        insts.push_back(std::move(inst));
        prev_index = index;
    }")
  set(_new_5c "    size_t prev_index = 0;
    bool has_prev = false;
    size_t timeline_index = 0;
    int64_t current_time = wave.begin_time;

    for (size_t b = 0; b < barriers.size();)
    {
        const size_t index = barriers[b].first;
        size_t b_end = b + 1;
        while (b_end < barriers.size() && barriers[b_end].first == index) ++b_end;

        if (has_prev && index <= prev_index)
        {
            b = b_end;
            continue;
        }
        has_prev = true;

        std::vector<pcinfo_t> group_pcs;
        std::unordered_set<pcinfo_t> seen_pcs;
        const size_t group_span = b_end - b;
        if (group_span > 1)
        {
            group_pcs.reserve(group_span);
            seen_pcs.reserve(group_span);
        }
        for (size_t k = b; k < b_end; ++k)
        {
            const pcinfo_t pc = barriers[k].second;
            ++g_my_rocperf_tool_barrier_dedup_checks;
            if (group_span == 1 || seen_pcs.insert(pc).second) group_pcs.push_back(pc);
        }
        b = b_end;
        if (group_pcs.empty()) continue;

        insts.insert(insts.end(), wave.instructions.begin() + prev_index, wave.instructions.begin() + index);

        auto prev_end = index ? wave.instructions.at(index - 1).time + wave.instructions.at(index - 1).duration : wave.begin_time;
        auto& current = wave.instructions.at(index);

        int64_t gap_start = std::min(prev_end, current.time);
        int64_t total_dur = current.time - gap_start;

        while (current_time <= gap_start && timeline_index < wave.timeline.size())
        {
            current_time += wave.timeline[timeline_index].duration;
            wstates.push_back(wave.timeline[timeline_index]);
            timeline_index++;
        }

        if (total_dur > 0 && wave.timeline.size() && !wstates.empty() &&
            wstates.back().duration >= current_time - gap_start && current_time >= current.time)
        {
            wstates.back().duration -= current_time - gap_start;
            int type = wstates.back().type;
            wstates.push_back(att_wave_state_t{.type = WaveslotState::WS_WAIT, .duration = int(total_dur)});
            wstates.push_back(att_wave_state_t{.type = type, .duration = int(current_time - gap_start - total_dur)}
            );
        }

        const size_t n = group_pcs.size();
        if (n > 1 && total_dur > 0)
            notify_stitch_estimated_wait_split(group_pcs.data(), n, total_dur);
        int64_t cursor = gap_start;
        for (size_t g = 0; g < n; ++g)
        {
            int64_t seg_dur = 0;
            if (total_dur > 0)
                seg_dur = total_dur / static_cast<int64_t>(n) + (static_cast<int64_t>(g) < (total_dur % static_cast<int64_t>(n)) ? 1 : 0);
            else if (g == 0)
                seg_dur = total_dur;
            Instruction inst{};
            inst.category = WaveInstCategory::IMMED;
            inst.pc = group_pcs[g];
            inst.time = cursor;
            inst.duration = static_cast<int32_t>(seg_dur);
            inst.stall = 0;
            cursor += seg_dur;
            insts.push_back(std::move(inst));
        }
        prev_index = index;
    }")
  _apply_unique_replace(_src "${_old_5c}" "${_new_5c}" "insert-gfx12-barrier-wait-index0")

  # Hunk 6: Notify observer when Stitcher::stitch begins a wave, passing its
  # native completion status (wave.bIsComplete).
  set(_old_6 "    auto stitch_rate = stitchWave(wave);")
  set(_new_6 "    notify_stitch_wave_begin(wave.bIsComplete ? 1 : 0);
    auto stitch_rate = stitchWave(wave);")
  _apply_unique_replace(_src "${_old_6}" "${_new_6}" "stitch-wave-begin")

  get_filename_component(_out_dir "${out_path}" DIRECTORY)
  file(MAKE_DIRECTORY "${_out_dir}")
  set(_need_write TRUE)
  if(EXISTS "${out_path}")
    file(READ "${out_path}" _existing)
    if(_existing STREQUAL "${_src}")
      set(_need_write FALSE)
    endif()
  endif()
  if(_need_write)
    file(WRITE "${out_path}" "${_src}")
  endif()
endfunction()

function(apply_rocprof_pctranslator_patch orig_path out_path)
  if(NOT EXISTS "${orig_path}")
    message(FATAL_ERROR "Pinned pctranslator.cpp not found: ${orig_path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${orig_path}")

  file(SHA256 "${orig_path}" _actual_sha256)
  if(NOT _actual_sha256 STREQUAL "${_ROCPROF_PCTRANSLATOR_EXPECTED_SHA256}")
    message(FATAL_ERROR
      "Pinned ${orig_path} SHA-256 mismatch:\n"
      "  expected: ${_ROCPROF_PCTRANSLATOR_EXPECTED_SHA256}\n"
      "  actual:   ${_actual_sha256}\n"
      "Review and update 3rd_party/patches/apply_stitch_provenance.cmake before building.")
  endif()

  file(READ "${orig_path}" _src)

  # Rewrite relative #include "stitch.hpp" to "stitch/stitch.hpp" for the
  # build-tree copy and defer branch-target parsing failures (such as
  # register-derived branches like `s_cbranch_join s0`) until jump() is
  # actually called on a taken JUMP, so non-taken NEXT fall-throughs succeed.
  set(_old_pc_inc "#include \"stitch.hpp\"")
  set(_new_pc_inc "#include \"stitch/stitch.hpp\"")
  _apply_unique_replace(_src "${_old_pc_inc}" "${_new_pc_inc}" "pctranslator-stitch-include")

  set(_old_pc "    if (newline.cat == InstCategory::BRANCH) newline.to_line = getjump_loc(newline);")
  set(_new_pc "    if (newline.cat == InstCategory::BRANCH || newline.line.find(\"s_call\") == 0)
    {
        try
        {
            newline.to_line = getjump_loc(newline);
        }
        catch (...)
        {}
    }")
  _apply_unique_replace(_src "${_old_pc}" "${_new_pc}" "pctranslator-defer-branch-target")

  get_filename_component(_out_dir "${out_path}" DIRECTORY)
  file(MAKE_DIRECTORY "${_out_dir}")
  set(_need_write TRUE)
  if(EXISTS "${out_path}")
    file(READ "${out_path}" _existing)
    if(_existing STREQUAL "${_src}")
      set(_need_write FALSE)
    endif()
  endif()
  if(_need_write)
    file(WRITE "${out_path}" "${_src}")
  endif()
endfunction()
