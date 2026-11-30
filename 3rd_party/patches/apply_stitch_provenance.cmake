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
#include \"stitch_provenance.h\"

extern \"C\"
{
static thread_local my_rocperf_tool_stitch_provenance_observer_t
    g_my_rocperf_tool_stitch_observer{nullptr, nullptr, nullptr};

my_rocperf_tool_stitch_provenance_observer_t
my_rocperf_tool_set_stitch_provenance_observer(
    my_rocperf_tool_stitch_provenance_observer_t observer)
{
    auto prev = g_my_rocperf_tool_stitch_observer;
    g_my_rocperf_tool_stitch_observer = observer;
    return prev;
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

inline bool is_skipped_category(InstCategory cat)
{
    return cat == InstCategory::DONT_KNOW || cat == InstCategory::SKIP;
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

    barrier_list_t barrier_gap{};
    struct WaitLookKey
    {
        size_t idx;
        uint64_t coid;
        uint64_t addr;
        int type;
        bool check_anchor;
        bool operator==(const WaitLookKey& o) const
        {
            return idx == o.idx && coid == o.coid && addr == o.addr &&
                   type == o.type && check_anchor == o.check_anchor;
        }
    };
    struct WaitLookKeyHash
    {
        size_t operator()(const WaitLookKey& s) const noexcept
        {
            size_t h = std::hash<size_t>{}(s.idx);
            h ^= std::hash<uint64_t>{}(s.coid) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<uint64_t>{}(s.addr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<int>{}(s.type) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<bool>{}(s.check_anchor) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    // Wave-scoped memoization for gfx12 barrier-wait lookahead: 0=active, 1=false, 2=true.
    std::unordered_map<WaitLookKey, uint8_t, WaitLookKeyHash> wait_lookahead_memo;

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

    auto pair_gfx9_barrier_second_token = [&](const Instruction& first, int next_idx, pcinfo_t barrier_pc) -> bool
    {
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
                    // Unfilled NEW_PC placeholder after an indirect jump / rfe
                    // (e.g. truncated trace). Discard the unexecuted sequential
                    // fall-through and resume at the next explicit PC, if any.
                    next = nullptr;
                    next_failed_pc.reset();
                    in_mismatch_scan = false;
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

                        if (line && gfxip == 12 && wave.exclude_barrier_wait &&
                            line->cat == InstCategory::IMMED &&
                            line->line.find(\"s_barrier_wait\") == 0)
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
                            pair_gfx9_barrier_second_token(inst, inst_index, inst.pc))
                        {
                            inst_index++;
                        }

                        if (line->cat == InstCategory::BRANCH && inst.category == WaveInstCategory::JUMP)
                        {
                            if (successor_needs_target(inst_index))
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
                auto next_code = [&](const assemblyLinePtr& cur, bool taken_branch) -> assemblyLinePtr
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
                auto is_opt_wait = [](const assemblyLinePtr& cur) -> bool
                {
                    return cur && cur->cat == InstCategory::IMMED && cur->line.find(\"s_barrier_wait\") == 0;
                };
                auto lookahead_inst_matches = [&](int inst2cat, InstCategory line2cat) -> bool
                {
                    if (is_elaborate_match(inst2cat, line2cat)) return true;
                    return gfxip == 12 && line2cat == InstCategory::V_MOV_B64 &&
                           inst2cat == WaveInstCategory::VALU;
                };
                auto anchor_matches = [&](pcinfo_t anchor, pcinfo_t la_addr) -> bool
                {
                    if (anchor.code_object_id == la_addr.code_object_id &&
                        anchor.address == la_addr.address)
                        return true;
                    try
                    {
                        auto a = pctranslator->getcode(anchor);
                        while (a && is_skipped_category(a->cat)) a = next_code(a, false);
                        return a && a->addr.code_object_id == la_addr.code_object_id &&
                               a->addr.address == la_addr.address;
                    }
                    catch (...)
                    {
                        return false;
                    }
                };
                auto is_indirect_transfer = [](const assemblyLinePtr& cur, int inst2cat) -> bool
                {
                    if (!cur) return false;
                    if (cur->cat == InstCategory::BRANCH && inst2cat == WaveInstCategory::JUMP &&
                        !bValid(cur->to_line))
                        return true;
                    const auto& s = cur->line;
                    return s.find(\"s_setpc\") == 0 || s.find(\"s_set_pc\") == 0 ||
                           s.find(\"s_swappc\") == 0 || s.find(\"s_swap_pc\") == 0 ||
                           s.find(\"s_call\") == 0 || s.find(\"s_rfe\") == 0;
                };
                struct WaitFrame
                {
                    WaitLookKey key;
                    bool has_alt = false;
                    size_t alt_idx = 0;
                    assemblyLinePtr alt_la = nullptr;
                    int alt_type = 0;
                    bool alt_check_anchor = false;
                };
                std::vector<WaitFrame> frames;
                size_t idx = static_cast<size_t>(inst_index);
                assemblyLinePtr la = next;
                int type = 0;
                bool check_anchor = false;
                bool result = false;

                for (;;)
                {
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
                        while (la && is_skipped_category(la->cat)) la = next_code(la, false);
                        if (!la)
                        {
                            result = false;
                            have_result = true;
                        }
                    }

                    if (!have_result)
                    {
                        WaitLookKey key{idx, la->addr.code_object_id, la->addr.address, type, check_anchor};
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
                                if (anchor_matches(*anchor, la->addr))
                                {
                                    it->second = 2;
                                    result = true;
                                    have_result = true;
                                }
                                else if (is_opt_wait(la))
                                {
                                    frames.push_back(WaitFrame{key});
                                    la = next_code(la, false);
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
                        else if (is_opt_wait(la))
                        {
                            auto after_wait = next_code(la, false);
                            auto inst2cat = wave.instructions.at(idx).category;
                            WaitFrame frame{key};
                            if (inst2cat == WaveInstCategory::IMMED)
                            {
                                frame.has_alt = true;
                                frame.alt_idx = idx + 1;
                                frame.alt_la = after_wait;
                                frame.alt_type = type;
                                frame.alt_check_anchor = true;
                            }
                            frames.push_back(std::move(frame));
                            la = std::move(after_wait);
                            continue;
                        }
                        else
                        {
                            auto inst2cat = wave.instructions.at(idx).category;
                            auto line2cat = la->cat;
                            if (!lookahead_inst_matches(inst2cat, line2cat))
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
                                    int next_type = type;
                                    if (inst2cat != WaveInstCategory::IMMED &&
                                        line2cat != InstCategory::VALU &&
                                        line2cat != InstCategory::V_MOV_B64)
                                    {
                                        if (type != 0 && type != (int) line2cat)
                                        {
                                            it->second = 2;
                                            result = true;
                                            have_result = true;
                                        }
                                        next_type = (int) line2cat;
                                    }
                                    if (!have_result)
                                    {
                                        bool followed_indirect = false;
                                        if (is_indirect_transfer(la, inst2cat))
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
                                                        type = next_type;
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
                                            auto next_la = next_code(
                                                la, line2cat == InstCategory::BRANCH && inst2cat == WaveInstCategory::JUMP);
                                            frames.push_back(WaitFrame{key});
                                            idx = next_idx;
                                            la = std::move(next_la);
                                            type = next_type;
                                            check_anchor = true;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    while (!frames.empty())
                    {
                        WaitFrame& top = frames.back();
                        if (result)
                        {
                            wait_lookahead_memo[top.key] = 2;
                            frames.pop_back();
                        }
                        else if (top.has_alt)
                        {
                            top.has_alt = false;
                            idx = top.alt_idx;
                            la = std::move(top.alt_la);
                            type = top.alt_type;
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
                addEntry = result;
            }

            if (addEntry)
            {
                if (!in_mismatch_scan || barrier_gap.empty() || barrier_gap.back().first != inst_index)
                    barrier_gap.push_back({inst_index, line->addr});
                continue;
            }
        }

        if (is_trivial_match(inst.category, line->cat))")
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
                if (pair_gfx9_barrier_second_token(inst, inst_index + 1, line->addr))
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
                insts.at(inst_index + 1).category == line->cat &&
                inst.category == next->cat)
            {
                Instruction temp = insts.at(inst_index);
                insts.at(inst_index) = insts.at(inst_index + 1);
                insts.at(inst_index + 1) = temp;
                next = line;
                next_failed_pc.reset();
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
        for (size_t k = b; k < b_end; ++k)
        {
            const pcinfo_t pc = barriers[k].second;
            bool dup = false;
            for (const pcinfo_t& seen : group_pcs)
            {
                if (seen.code_object_id == pc.code_object_id && seen.address == pc.address)
                {
                    dup = true;
                    break;
                }
            }
            if (!dup) group_pcs.push_back(pc);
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
  set(_new_pc "    if (newline.cat == InstCategory::BRANCH)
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
