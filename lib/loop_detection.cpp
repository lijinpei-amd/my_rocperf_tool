#include "my_rocperf_tool/loop_detection.h"

#include "llvm/ADT/DenseMap.h"
#include "trace_decoder_types.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace my_rocperf_tool {

WaveLoopInfo detect_loops(const rocprofiler_thread_trace_decoder_wave_t& wave) {
  WaveLoopInfo result;
  result.cu = wave.cu;
  result.simd = wave.simd;
  result.wave_id = wave.wave_id;

  // Pass 1: discover all back-edges.
  llvm::DenseMap<BackEdge, LoopStats> loop_map;
  for (size_t i = 0; i + 1 < wave.instructions_size; i++) {
    const auto& inst = wave.instructions_array[i];
    if (is_null_pc(inst)) continue;
    if (inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP) {
      const auto& next = wave.instructions_array[i + 1];
      // The successor record is the branch target. An unattributed successor
      // (code_object_id 0) compares unequal below and drops the back-edge
      // silently, so trip on it rather than under-report. This covers both
      // fully-null records and the decoder's {addr != 0, code_object_id == 0}
      // form, which is_null_pc alone would let through.
      assert(next.pc.code_object_id != 0 &&
             "JUMP successor must have an attributed PC");
      if (next.pc.code_object_id == inst.pc.code_object_id &&
          next.pc.address <= inst.pc.address) {
        BackEdge edge{inst.pc.code_object_id, inst.pc.address, next.pc.address};
        loop_map.try_emplace(edge, LoopStats{});
      }
    }
  }

  if (loop_map.empty()) return result;

  // The pass in progress through each loop's body, plus boundary tracking so
  // re-entered inner loops flush each invocation's final pass without
  // overcounting temporary excursions that return to mid-body.
  struct ActivePass {
    LoopStats stats;
    bool prev_in_body = false;
    bool prev_at_closing_branch = false;
  };
  llvm::DenseMap<BackEdge, ActivePass> active_iters;
  for (const auto& [edge, _] : loop_map) active_iters[edge] = ActivePass{};
  auto flush = [&loop_map](const BackEdge& edge, LoopStats& pass) {
    pass.iteration_count = 1;
    loop_map[edge] += pass;
    pass = LoopStats{};
  };

  // Pass 2: accumulate stats, flushing on each loop pass boundary.
  int64_t last_time = wave.begin_time;

  for (size_t i = 0; i < wave.instructions_size; i++) {
    const auto& inst = wave.instructions_array[i];
    if (is_null_pc(inst)) continue;

    uint32_t idle = compute_idle(inst, last_time);

    std::optional<BackEdge> taken_back_edge;
    if (inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP &&
        i + 1 < wave.instructions_size) {
      const auto& next = wave.instructions_array[i + 1];
      if (next.pc.code_object_id == inst.pc.code_object_id &&
          next.pc.address <= inst.pc.address) {
        taken_back_edge =
            BackEdge{inst.pc.code_object_id, inst.pc.address, next.pc.address};
      }
    }

    for (auto& [edge, active] : active_iters) {
      if (!edge.contains(inst.pc)) {
        // Leaving the body directly from the closing branch completes the
        // current pass (e.g. loop fall-through or branch out of an inner loop).
        // Leaving from mid-body keeps the pass pending so a temporary call or
        // cold-path excursion returning to the middle of the body stays in the
        // same iteration.
        if (active.prev_at_closing_branch && active.stats.total_inst_count > 0)
          flush(edge, active.stats);
        active.prev_in_body = false;
        active.prev_at_closing_branch = false;
        continue;
      }

      // If an earlier exit bypassed the closing branch, re-entering the loop
      // header from outside closes that pending pass before counting the new
      // header execution.
      if (!active.prev_in_body && inst.pc.address == edge.target_addr &&
          active.stats.total_inst_count > 0) {
        flush(edge, active.stats);
      }

      active.stats.total_inst_count++;
      active.stats.total_duration += inst.duration;
      active.stats.total_stall += inst.stall;
      active.stats.total_idle += idle;

      if (taken_back_edge && *taken_back_edge == edge) {
        flush(edge, active.stats);
        active.prev_in_body = true;
        active.prev_at_closing_branch = false;
      } else {
        active.prev_in_body = true;
        active.prev_at_closing_branch = (inst.pc.address == edge.source_addr);
      }
    }
  }

  // Flush any remaining nonempty active pass (e.g. a trailing partial pass or
  // a final pass ending at wave end).
  for (auto& [edge, active] : active_iters)
    if (active.stats.total_inst_count > 0) flush(edge, active.stats);

  // Collect loops with >= 2 iterations
  for (auto& [edge, stats] : loop_map) {
    if (stats.iteration_count >= 2) {
      result.loops.push_back({edge, stats});
    }
  }

  // Sort by iteration count descending
  std::sort(result.loops.begin(), result.loops.end(),
            [](const DetectedLoop& a, const DetectedLoop& b) {
              return a.stats.iteration_count > b.stats.iteration_count;
            });

  return result;
}

}  // namespace my_rocperf_tool
