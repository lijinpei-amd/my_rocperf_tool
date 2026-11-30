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

  // Only adjacent attributed records provide back-edge evidence. An immediate
  // fully-null {0, 0} placeholder (such as an unfinished or unstitched tail in
  // a partial wave) leaves the branch target unknown rather than aborting.
  // Nonzero raw PCs (code_object_id == 0, address != 0) remain an attribution
  // invariant violation.
  auto back_edge_at = [&wave](size_t i) -> std::optional<BackEdge> {
    const auto& inst = wave.instructions_array[i];
    if (inst.category != ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP ||
        i + 1 >= wave.instructions_size)
      return std::nullopt;
    const auto& next = wave.instructions_array[i + 1];
    if (is_null_pc(next)) return std::nullopt;
    assert(next.pc.code_object_id != 0 &&
           "JUMP successor must have an attributed PC or be null");
    if (next.pc.code_object_id == inst.pc.code_object_id &&
        next.pc.address <= inst.pc.address) {
      return BackEdge{inst.pc.code_object_id, inst.pc.address, next.pc.address};
    }
    return std::nullopt;
  };

  // Pass 1: discover all back-edges.
  llvm::DenseMap<BackEdge, LoopStats> loop_map;
  for (size_t i = 0; i + 1 < wave.instructions_size; i++) {
    if (is_null_pc(wave.instructions_array[i])) continue;
    if (auto edge = back_edge_at(i)) loop_map.try_emplace(*edge, LoopStats{});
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
  std::optional<BackEdge> prev_taken_back_edge;

  for (size_t i = 0; i < wave.instructions_size; i++) {
    const auto& inst = wave.instructions_array[i];
    if (is_null_pc(inst)) {
      // Only a loop whose immediately preceding attributed record was its own
      // closing branch can resume at its header across an unstitched {0, 0}
      // gap; keep enclosing/mid-body loops' prev_in_body intact so a gap inside
      // an inner loop does not flush a shared-header enclosing loop.
      for (auto& [_, active] : active_iters) {
        if (active.prev_at_closing_branch) active.prev_in_body = false;
      }
      prev_taken_back_edge.reset();
      continue;
    }

    uint32_t idle = compute_idle(inst, last_time);
    auto taken_back_edge = back_edge_at(i);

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
      // header execution. Another loop's taken back-edge jumping to a shared
      // header (such as an inner closing branch placed after the outer closing
      // branch) does not complete this loop's pass.
      const bool from_other_back_edge =
          prev_taken_back_edge && !(*prev_taken_back_edge == edge);
      if (!active.prev_in_body && !from_other_back_edge &&
          inst.pc.address == edge.target_addr &&
          active.stats.total_inst_count > 0) {
        flush(edge, active.stats);
      }

      active.stats.total_inst_count++;
      active.stats.total_duration += duration_cycles(inst);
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
    prev_taken_back_edge = taken_back_edge;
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
