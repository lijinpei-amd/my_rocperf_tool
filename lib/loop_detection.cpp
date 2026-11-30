#include "my_rocperf_tool/loop_detection.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "trace_decoder_types.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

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

  // When two or more discovered loops share the same header (code_object_id,
  // target_addr), determine dynamic nesting: record (inner, outer) whenever
  // inner's closing branch executes without taking its back-edge and execution
  // then reaches outer's closing branch before returning to the shared header.
  // This distinguishes an inner closing branch laid out after an outer closing
  // branch from an outer back-edge re-entering a shared header after an inner
  // early exit.
  using HeaderKey = std::pair<uint64_t, uint64_t>;
  llvm::DenseMap<HeaderKey, llvm::SmallVector<BackEdge, 2>> edges_by_header;
  bool has_shared_header = false;
  for (const auto& [edge, _] : loop_map) {
    auto& list = edges_by_header[{edge.code_object_id, edge.target_addr}];
    list.push_back(edge);
    if (list.size() > 1) has_shared_header = true;
  }
  std::vector<std::pair<BackEdge, BackEdge>> exits_into;
  auto is_exits_into = [&exits_into](const BackEdge& inner,
                                     const BackEdge& outer) {
    return std::find(exits_into.begin(), exits_into.end(),
                     std::pair{inner, outer}) != exits_into.end();
  };
  if (has_shared_header) {
    llvm::DenseMap<HeaderKey, llvm::SmallVector<BackEdge, 4>> seen_exit;
    llvm::DenseMap<BackEdge, size_t> first_taken_index;
    llvm::DenseMap<BackEdge, uint64_t> non_taken_counts;
    std::optional<std::pair<size_t, rocprofiler_thread_trace_decoder_pc_t>>
        last_jump_before_gap;
    bool in_gap = false;
    for (size_t i = 0; i < wave.instructions_size; i++) {
      const auto& inst = wave.instructions_array[i];
      if (is_null_pc(inst)) {
        if (inst.category != ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT)
          seen_exit.clear();
        in_gap = true;
        continue;
      }
      if (in_gap) {
        if (last_jump_before_gap &&
            last_jump_before_gap->second.code_object_id ==
                inst.pc.code_object_id &&
            inst.pc.address <= last_jump_before_gap->second.address) {
          BackEdge candidate{last_jump_before_gap->second.code_object_id,
                             last_jump_before_gap->second.address,
                             inst.pc.address};
          if (loop_map.count(candidate))
            first_taken_index.try_emplace(candidate,
                                          last_jump_before_gap->first);
        }
        in_gap = false;
      }
      HeaderKey pc_key{inst.pc.code_object_id, inst.pc.address};
      if (auto it = seen_exit.find(pc_key); it != seen_exit.end())
        it->second.clear();

      auto taken = back_edge_at(i);
      const bool jump_before_null =
          inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP &&
          i + 1 < wave.instructions_size &&
          is_null_pc(wave.instructions_array[i + 1]);
      for (const auto& [header, edges] : edges_by_header) {
        if (edges.size() < 2 || header.first != inst.pc.code_object_id)
          continue;
        for (const auto& edge : edges) {
          if (inst.pc.address != edge.source_addr) continue;
          auto& exited = seen_exit[header];
          for (const auto& prev_edge : exited) {
            if (!(prev_edge == edge) && !is_exits_into(prev_edge, edge))
              exits_into.emplace_back(prev_edge, edge);
          }
          if (taken && *taken == edge) {
            first_taken_index.try_emplace(edge, i);
          } else if (!jump_before_null) {
            non_taken_counts[edge]++;
            if (std::find(exited.begin(), exited.end(), edge) == exited.end())
              exited.push_back(edge);
          }
        }
      }
      if (inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP)
        last_jump_before_gap = {i, inst.pc};
      else
        last_jump_before_gap.reset();
    }

    // When an inner loop exits early (before reaching its unconditional
    // back-edge), direct closing-branch exit order observes neither direction
    // between the inner and outer shared-header edges. For any unordered pair
    // sharing a header with no direct exit-order edge, infer (inner, outer)
    // when one edge never executes non-taken while the other does, or when
    // neither executes non-taken (e.g. a wave cut off before outer exit) by
    // the earliest taken back-edge order (an inner loop finishes its first
    // iteration before its enclosing outer loop does).
    for (const auto& [_, edges] : edges_by_header) {
      if (edges.size() < 2) continue;
      for (size_t a = 0; a < edges.size(); ++a) {
        for (size_t b = a + 1; b < edges.size(); ++b) {
          const BackEdge& ea = edges[a];
          const BackEdge& eb = edges[b];
          if (is_exits_into(ea, eb) || is_exits_into(eb, ea)) continue;
          const uint64_t nta = non_taken_counts.lookup(ea);
          const uint64_t ntb = non_taken_counts.lookup(eb);
          if (nta == 0 && ntb > 0) {
            exits_into.emplace_back(ea, eb);
          } else if (ntb == 0 && nta > 0) {
            exits_into.emplace_back(eb, ea);
          } else if (nta == 0 && ntb == 0) {
            auto ita = first_taken_index.find(ea);
            auto itb = first_taken_index.find(eb);
            if (ita != first_taken_index.end() &&
                itb != first_taken_index.end()) {
              if (ita->second < itb->second)
                exits_into.emplace_back(ea, eb);
              else if (itb->second < ita->second)
                exits_into.emplace_back(eb, ea);
            }
          }
        }
      }
    }
  }

  // The pass in progress through each loop's body, plus boundary tracking so
  // re-entered inner loops flush each invocation's final pass without
  // overcounting temporary excursions that return to mid-body or stray
  // body-range instructions (such as an enclosing outer closing branch) that
  // execute after the loop exited via its closing branch without re-entering
  // its header. `awaiting_reentry` starts false so an initial partial wave
  // beginning mid-body still counts its initial pass.
  struct ActivePass {
    LoopStats stats;
    bool has_pass = false;
    bool awaiting_reentry = false;
    bool prev_in_body = false;
    bool prev_at_closing_branch = false;
  };
  llvm::DenseMap<BackEdge, ActivePass> active_iters;
  for (const auto& [edge, _] : loop_map) active_iters[edge] = ActivePass{};
  auto flush = [&loop_map](const BackEdge& edge, ActivePass& active) {
    if (active.stats.total_inst_count == 0) return;
    active.stats.iteration_count = active.has_pass ? 1 : 0;
    loop_map[edge] += active.stats;
    active.stats = LoopStats{};
    active.has_pass = false;
  };

  // Pass 2: accumulate stats, flushing on each loop pass boundary.
  int64_t last_time = wave.begin_time;
  std::optional<BackEdge> prev_taken_back_edge;
  std::optional<rocprofiler_thread_trace_decoder_pc_t> last_jump_pc;
  bool in_null_gap = false;

  for (size_t i = 0; i < wave.instructions_size; i++) {
    const auto& inst = wave.instructions_array[i];
    if (is_null_pc(inst)) {
      // Only a loop whose immediately preceding attributed record was its own
      // closing branch can resume at its header across a {0, 0} gap; keep
      // enclosing/mid-body loops' prev_in_body intact so a gap inside an inner
      // loop does not flush a shared-header enclosing loop.
      for (auto& [_, active] : active_iters) {
        if (active.prev_at_closing_branch) active.prev_in_body = false;
      }
      prev_taken_back_edge.reset();
      in_null_gap = true;
      continue;
    }

    uint32_t idle = compute_idle(inst, last_time);
    if (in_null_gap) {
      // If a {0, 0} record (such as a CWSR CONTEXT trap) separates a
      // discovered back-edge's taken JUMP from its header, preserve that
      // back-edge identity so an enclosing shared-header loop does not split
      // while the taken back-edge's own loop still closes its pending pass.
      if (last_jump_pc &&
          last_jump_pc->code_object_id == inst.pc.code_object_id &&
          inst.pc.address <= last_jump_pc->address) {
        BackEdge candidate{last_jump_pc->code_object_id, last_jump_pc->address,
                           inst.pc.address};
        if (loop_map.count(candidate)) prev_taken_back_edge = candidate;
      }
      in_null_gap = false;
    }
    auto taken_back_edge = back_edge_at(i);

    for (auto& [edge, active] : active_iters) {
      if (!edge.contains(inst.pc)) {
        // Leaving the body directly from the closing branch completes the
        // current pass (e.g. loop fall-through or branch out of an inner loop)
        // and requires re-entering the header (or closing branch) before
        // counting another pass. Leaving from mid-body keeps the pass pending
        // so a temporary call or cold-path excursion returning to the middle
        // of the body stays in the same iteration.
        if (active.prev_at_closing_branch &&
            active.stats.total_inst_count > 0) {
          flush(edge, active);
          active.awaiting_reentry = true;
        }
        active.prev_in_body = false;
        active.prev_at_closing_branch = false;
        continue;
      }

      // If an earlier exit bypassed the closing branch, re-entering the loop
      // header from outside closes that pending pass before counting the new
      // header execution. Suppress this flush when the jump came from an inner
      // loop's back-edge laid out after this loop's closing branch, and flush
      // an inner loop when its enclosing shared-header outer back-edge fires.
      const bool from_inner_back_edge =
          prev_taken_back_edge && is_exits_into(*prev_taken_back_edge, edge);
      const bool from_outer_back_edge =
          prev_taken_back_edge && is_exits_into(edge, *prev_taken_back_edge);
      if (inst.pc.address == edge.target_addr && active.has_pass &&
          active.stats.total_inst_count > 0 &&
          ((!active.prev_in_body && !from_inner_back_edge) ||
           from_outer_back_edge)) {
        flush(edge, active);
      }

      if (inst.pc.address == edge.target_addr ||
          inst.pc.address == edge.source_addr) {
        active.awaiting_reentry = false;
      }
      if (!active.awaiting_reentry) active.has_pass = true;
      active.stats.total_inst_count++;
      active.stats.total_duration += duration_cycles(inst);
      active.stats.total_stall += inst.stall;
      active.stats.total_idle += idle;

      if (taken_back_edge && *taken_back_edge == edge) {
        flush(edge, active);
        active.prev_in_body = true;
        active.prev_at_closing_branch = false;
      } else {
        active.prev_in_body = true;
        active.prev_at_closing_branch = (inst.pc.address == edge.source_addr);
      }
    }
    prev_taken_back_edge = taken_back_edge;
    if (inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP)
      last_jump_pc = inst.pc;
    else
      last_jump_pc.reset();
  }

  // Flush any remaining nonempty active pass (e.g. a trailing partial pass or
  // a final pass ending at wave end) or stray body-range instructions.
  for (auto& [edge, active] : active_iters)
    if (active.stats.total_inst_count > 0) flush(edge, active);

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
