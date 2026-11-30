#include "my_rocperf_tool/wave_analysis.h"

#include "my_rocperf_tool/inst_kind.h"
#include "my_rocperf_tool/loop_detection.h"
#include "my_rocperf_tool/loop_profile.h"

#include "trace_decoder_types.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace my_rocperf_tool {

WaveAnalysis::WaveAnalysis(WaveAnalysisOptions options, InstClassifier classify)
    : options(options), classify(std::move(classify)) {
  result.profile = LoopProfile(options.mfma_coexec, options.wave_loop_rows);
  if (options.inst_profile)
    result.inst_profile.emplace(*options.inst_profile, options.aggregate,
                                options.mfma_coexec);
}

void WaveAnalysis::add_wave(const wave_t& decoded) {
  add_wave(decoded, /*wave_complete=*/true);
}

void WaveAnalysis::add_wave(const wave_t& decoded, bool wave_complete) {
  if (options.simd >= 0 && decoded.simd != options.simd) {
    result.counts.waves_filtered++;
    return;
  }
  coalesce_barrier_tokens(decoded);
  wave_t wave = decoded;
  wave.instructions_array = coalesced.data();
  wave.instructions_size = coalesced.size();
  const uint64_t wave_index = result.counts.waves++;

  for (size_t j = 0; j < wave.instructions_size; j++) {
    const auto& inst = wave.instructions_array[j];
    if (is_null_pc(inst)) continue;
    result.counts.insts++;
    assert(inst.pc.code_object_id != 0);
    if (options.duration_check != DurationCheck::Off &&
        inst.duration < static_cast<int32_t>(inst.stall))
      add_duration_below_stall(inst);
  }

  if (result.inst_profile) {
    for (const auto& overlap : result.inst_profile->add_wave(
             wave, wave_index, [this](const pc_t& pc) { return kind_at(pc); }))
      result.diagnostics.push_back(overlap);
  }

  WaveLoopInfo loop_info{};
  if (options.detect_loops) loop_info = detect_loops(wave, wave_complete);
  loop_info.wave_index = wave_index;
  for (const auto& overlap : result.profile.add_wave(
           wave, loop_info, [this](const pc_t& pc) { return kind_at(pc); }))
    result.diagnostics.push_back(overlap);
  if (loop_info.loops.empty()) return;
  result.counts.loop_waves++;
  result.counts.loops += loop_info.loops.size();
  result.wave_loops.push_back(std::move(loop_info));
}

WaveAnalysisResult WaveAnalysis::finish() && { return std::move(result); }

InstKind WaveAnalysis::kind_at(const pc_t& pc) {
  auto [it, inserted] = kinds.try_emplace(pc);
  if (inserted) it->second = classify(pc);
  return it->second;
}

// gfx9-style `s_barrier` lands in the trace as two back-to-back tokens at the
// same PC: a barrier_signal (MESSAGE) entry token followed immediately by a
// barrier_wait (IMMED) exit token, with no scheduling gap between them.
// Coalesce only that recognized pair into one record so PC-keyed accumulation
// downstream counts a single execution. Other consecutive same-PC executions
// (such as a branch-to-self, non-barrier instructions, reversed tokens, or
// records separated by a timing gap) remain separate.
void WaveAnalysis::coalesce_barrier_tokens(const wave_t& wave) {
  coalesced.clear();
  coalesced.reserve(wave.instructions_size);
  constexpr uint32_t kStallMax = (1u << 24) - 1;
  constexpr int64_t kDurMin = std::numeric_limits<int32_t>::min();
  constexpr int64_t kDurMax = std::numeric_limits<int32_t>::max();
  auto pc_eq = [](const auto& a, const auto& b) {
    return a.pc.address == b.pc.address &&
           a.pc.code_object_id == b.pc.code_object_id;
  };
  for (size_t i = 0; i < wave.instructions_size;) {
    const auto& cur = wave.instructions_array[i];
    const bool can_coalesce =
        i + 1 < wave.instructions_size && cur.pc.code_object_id != 0 &&
        pc_eq(cur, wave.instructions_array[i + 1]) &&
        cur.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_MESSAGE &&
        wave.instructions_array[i + 1].category ==
            ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED &&
        wave.instructions_array[i + 1].time ==
            cur.time + static_cast<int64_t>(cur.duration) &&
        kind_at(cur.pc).cls == InstClass::ClassicBarrier;
    if (!can_coalesce) {
      coalesced.push_back(cur);
      ++i;
      continue;
    }
    const auto& nxt = wave.instructions_array[i + 1];
    auto merged = cur;
    int64_t total_dur =
        static_cast<int64_t>(cur.duration) + static_cast<int64_t>(nxt.duration);
    uint64_t total_stall =
        static_cast<uint64_t>(cur.stall) + static_cast<uint64_t>(nxt.stall);
    merged.duration =
        static_cast<int32_t>(std::clamp(total_dur, kDurMin, kDurMax));
    merged.stall = total_stall > kStallMax ? kStallMax
                                           : static_cast<uint32_t>(total_stall);
    coalesced.push_back(merged);
    i += 2;
  }
}

void WaveAnalysis::add_duration_below_stall(
    const rocprofiler_thread_trace_decoder_inst_t& inst) {
  DurationBelowStall record{inst.pc, inst.duration, inst.stall};
  if (options.duration_check == DurationCheck::Warn)
    result.diagnostics.push_back(record);
  else if (result.duration_check_failure)
    result.duration_check_failure->records++;
  else
    result.duration_check_failure = DurationCheckFailure{1, record};
}

}  // namespace my_rocperf_tool
