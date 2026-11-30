#include "my_rocperf_tool/loop_detection.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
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

  // Only adjacent attributed records (skipping null-PC CONTEXT/CWSR traps,
  // which the stitcher skips without advancing the program PC) provide
  // back-edge evidence. An immediate non-CONTEXT fully-null {0, 0} placeholder
  // (such as an unfinished or unstitched tail in a partial wave) leaves the
  // branch target unknown rather than aborting. Nonzero raw PCs
  // (code_object_id == 0, address != 0) remain an attribution invariant
  // violation.
  auto successor_index_after = [&wave](size_t i) -> size_t {
    size_t next_i = i + 1;
    while (next_i < wave.instructions_size &&
           is_null_pc(wave.instructions_array[next_i]) &&
           wave.instructions_array[next_i].category ==
               ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT) {
      ++next_i;
    }
    return next_i;
  };
  auto back_edge_at =
      [&wave, &successor_index_after](size_t i) -> std::optional<BackEdge> {
    const auto& inst = wave.instructions_array[i];
    if (inst.category != ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP)
      return std::nullopt;
    const size_t next_i = successor_index_after(i);
    if (next_i >= wave.instructions_size) return std::nullopt;
    const auto& next = wave.instructions_array[next_i];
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
    struct HeaderPassState {
      bool active = false;
      bool saw_outside_all = false;
      llvm::SmallDenseSet<uint64_t, 16> pcs;
    };
    llvm::DenseMap<HeaderKey, llvm::SmallVector<BackEdge, 4>> seen_exit;
    llvm::DenseMap<HeaderKey, HeaderPassState> pass_states;
    llvm::DenseMap<HeaderKey, llvm::SmallDenseSet<uint64_t, 16>> exit_pass_pcs;
    llvm::DenseMap<BackEdge, llvm::SmallDenseSet<uint64_t, 16>> taken_pass_pcs;
    llvm::DenseMap<BackEdge, llvm::SmallDenseSet<uint64_t, 16>> post_exit_pcs;
    llvm::DenseMap<BackEdge, uint64_t> non_taken_counts;
    std::optional<rocprofiler_thread_trace_decoder_pc_t> last_jump_before_gap;
    bool in_gap = false;

    auto record_taken_pass = [&](const BackEdge& edge,
                                 const HeaderKey& header) {
      auto& pcs = taken_pass_pcs[edge];
      auto& ps = pass_states[header];
      if (ps.active) {
        for (uint64_t pc : ps.pcs) pcs.insert(pc);
        ps.active = false;
        ps.saw_outside_all = false;
        ps.pcs.clear();
      }
      pcs.insert(edge.source_addr);
    };

    for (size_t i = 0; i < wave.instructions_size; i++) {
      const auto& inst = wave.instructions_array[i];
      if (is_null_pc(inst)) {
        if (inst.category != ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT) {
          seen_exit.clear();
          pass_states.clear();
        }
        in_gap = true;
        continue;
      }
      if (in_gap) {
        if (last_jump_before_gap &&
            last_jump_before_gap->code_object_id == inst.pc.code_object_id &&
            inst.pc.address <= last_jump_before_gap->address) {
          BackEdge candidate{last_jump_before_gap->code_object_id,
                             last_jump_before_gap->address, inst.pc.address};
          if (loop_map.count(candidate)) {
            HeaderKey h{candidate.code_object_id, candidate.target_addr};
            if (auto it = edges_by_header.find(h);
                it != edges_by_header.end() && it->second.size() >= 2) {
              record_taken_pass(candidate, h);
            }
          }
        }
        in_gap = false;
      }

      auto taken = back_edge_at(i);
      const size_t next_i = successor_index_after(i);
      const bool jump_unknown_target =
          inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP &&
          (next_i >= wave.instructions_size ||
           is_null_pc(wave.instructions_array[next_i]));

      for (const auto& [header, edges] : edges_by_header) {
        if (edges.size() < 2) continue;
        auto& ps = pass_states[header];
        const bool at_header = (header.first == inst.pc.code_object_id &&
                                header.second == inst.pc.address);
        bool in_any_edge = at_header;
        if (at_header) {
          if (auto it = seen_exit.find(header); it != seen_exit.end())
            it->second.clear();
          if (ps.active && ps.saw_outside_all) {
            auto& exit_set = exit_pass_pcs[header];
            for (uint64_t pc : ps.pcs) exit_set.insert(pc);
          }
          ps.active = true;
          ps.saw_outside_all = false;
          ps.pcs.clear();
          ps.pcs.insert(inst.pc.address);
        } else {
          for (const auto& edge : edges) {
            if (edge.contains(inst.pc)) {
              in_any_edge = true;
              break;
            }
          }
          if (ps.active) {
            if (in_any_edge)
              ps.pcs.insert(inst.pc.address);
            else
              ps.saw_outside_all = true;
          }
          if (in_any_edge) {
            if (auto it = seen_exit.find(header); it != seen_exit.end()) {
              for (const auto& prev_edge : it->second)
                post_exit_pcs[prev_edge].insert(inst.pc.address);
            }
          }
        }

        if (header.first != inst.pc.code_object_id) continue;
        for (const auto& edge : edges) {
          if (inst.pc.address != edge.source_addr) continue;
          auto& exited = seen_exit[header];
          for (const auto& prev_edge : exited) {
            if (!(prev_edge == edge) && !is_exits_into(prev_edge, edge))
              exits_into.emplace_back(prev_edge, edge);
          }
          if (taken && *taken == edge) {
            record_taken_pass(edge, header);
          } else if (!jump_unknown_target) {
            non_taken_counts[edge]++;
            if (std::find(exited.begin(), exited.end(), edge) == exited.end())
              exited.push_back(edge);
          }
        }
      }
      if (inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP)
        last_jump_before_gap = inst.pc;
      else
        last_jump_before_gap.reset();
    }

    for (const auto& [header, ps] : pass_states) {
      if (ps.active && ps.saw_outside_all) {
        auto& exit_set = exit_pass_pcs[header];
        for (uint64_t pc : ps.pcs) exit_set.insert(pc);
      }
    }

    // For unordered pairs sharing a header where direct closing-branch exit
    // order (prev_edge -> edge.source_addr) observed neither direction:
    //  1. Direct post-exit transition into an exclusive PC of the other edge's
    //     taken passes (e.g. an inner closing branch falling through into an
    //     outer exit guard PC that belongs only to the outer loop).
    //  2. Confirmed loop-exit pass (a pass leaving all edges of this header
    //     without taking a back-edge) containing a PC exclusive to one edge's
    //     taken passes (identifies that edge as outer regardless of trip
    //     order).
    //  3. Asymmetric closing-branch fallthrough (one closing branch executed
    //     non-taken while the other never did).
    //  4. For partial waves cut off before any exit (where two unconditional
    //     shared-header layouts can produce identical record sequences), fall
    //     back deterministically to back-edge source-address order, treating
    //     the higher-address out-of-line back-edge as inner.
    auto has_exclusive_pc =
        [&](const llvm::SmallDenseSet<uint64_t, 16>& observed,
            const BackEdge& target, const BackEdge& excluded) {
          const auto it_t = taken_pass_pcs.find(target);
          if (it_t == taken_pass_pcs.end()) return false;
          const auto it_e = taken_pass_pcs.find(excluded);
          for (uint64_t pc : observed) {
            if (it_t->second.count(pc) != 0 &&
                (it_e == taken_pass_pcs.end() || it_e->second.count(pc) == 0))
              return true;
          }
          return false;
        };

    for (const auto& [header, edges] : edges_by_header) {
      if (edges.size() < 2) continue;
      const auto exit_it = exit_pass_pcs.find(header);
      for (size_t a = 0; a < edges.size(); ++a) {
        for (size_t b = a + 1; b < edges.size(); ++b) {
          const BackEdge& ea = edges[a];
          const BackEdge& eb = edges[b];
          if (is_exits_into(ea, eb) || is_exits_into(eb, ea)) continue;

          // Tier 1b: post-exit PCs after ea/eb non-taken into exclusive PC.
          const auto post_a = post_exit_pcs.find(ea);
          const auto post_b = post_exit_pcs.find(eb);
          const bool a_exits_to_b = post_a != post_exit_pcs.end() &&
                                    has_exclusive_pc(post_a->second, eb, ea);
          const bool b_exits_to_a = post_b != post_exit_pcs.end() &&
                                    has_exclusive_pc(post_b->second, ea, eb);
          if (a_exits_to_b && !b_exits_to_a) {
            exits_into.emplace_back(ea, eb);
            continue;
          }
          if (b_exits_to_a && !a_exits_to_b) {
            exits_into.emplace_back(eb, ea);
            continue;
          }

          // Tier 2a: confirmed exit-pass exclusive PC.
          if (exit_it != exit_pass_pcs.end()) {
            const bool b_only_on_exit =
                has_exclusive_pc(exit_it->second, eb, ea);
            const bool a_only_on_exit =
                has_exclusive_pc(exit_it->second, ea, eb);
            if (b_only_on_exit && !a_only_on_exit) {
              exits_into.emplace_back(ea, eb);
              continue;
            }
            if (a_only_on_exit && !b_only_on_exit) {
              exits_into.emplace_back(eb, ea);
              continue;
            }
          }

          // Tier 2b: asymmetric closing-branch non-taken.
          const uint64_t nta = non_taken_counts.lookup(ea);
          const uint64_t ntb = non_taken_counts.lookup(eb);
          if (nta == 0 && ntb > 0) {
            exits_into.emplace_back(ea, eb);
          } else if (ntb == 0 && nta > 0) {
            exits_into.emplace_back(eb, ea);
          } else if (nta == 0 && ntb == 0) {
            // Tier 3: unexited partial-wave fallback.
            if (ea.source_addr > eb.source_addr)
              exits_into.emplace_back(ea, eb);
            else if (eb.source_addr > ea.source_addr)
              exits_into.emplace_back(eb, ea);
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
