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
inline void notify_stitch_wave_begin()
{
    if (g_my_rocperf_tool_stitch_observer.on_wave_begin)
        g_my_rocperf_tool_stitch_observer.on_wave_begin(
            g_my_rocperf_tool_stitch_observer.userdata);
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

    auto has_any_explicit_pc = [&](int idx) -> bool
    {
        if (bValid(insts.at(idx).pc)) return true;
        for (size_t k = pc_info_index; k < wave.pc_infos.size(); ++k)
        {
            if (wave.pc_infos.at(k).first > idx) break;
            if (wave.pc_infos.at(k).first == idx) return true;
        }
        return false;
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
                            (line->cat == InstCategory::BARRIER_WAIT_EXCLUDED ||
                             (!line->parsed && line->cat == InstCategory::IMMED &&
                              line->line.find(\"s_barrier_wait\") == 0)))
                        {
                            // Route an explicit PC landing on an excluded gfx12
                            // s_barrier_wait through the sequential barrier-wait
                            // lookahead so the following token is not consumed.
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

  set(_old_3 "        else if (line->cat == InstCategory::BRANCH)
        {
            if (inst.category != WaveInstCategory::JUMP) break;
            next = pctranslator->jump(*line);
        }")
  set(_new_3 "        else if (line->cat == InstCategory::BRANCH)
        {
            if (inst.category != WaveInstCategory::JUMP) break;
            next_failed_pc.reset();
            try
            {
                next = pctranslator->jump(*line);
            }
            catch (...)
            {
                notify_stitch_required_failure(bValid(line->to_line) ? line->to_line : line->addr);
                throw;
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

  # Hunk 6: Notify observer when Stitcher::stitch begins a wave.
  set(_old_6 "    auto stitch_rate = stitchWave(wave);")
  set(_new_6 "    notify_stitch_wave_begin();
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
