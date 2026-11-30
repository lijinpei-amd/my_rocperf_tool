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

  // Pass 1: discover all back-edges and record the last taken index per header.
  using HeaderKey = std::pair<uint64_t, uint64_t>;
  llvm::DenseMap<BackEdge, LoopStats> loop_map;
  llvm::DenseMap<HeaderKey, size_t> last_taken_by_header;
  for (size_t i = 0; i + 1 < wave.instructions_size; i++) {
    if (is_null_pc(wave.instructions_array[i])) continue;
    if (auto edge = back_edge_at(i)) {
      loop_map.try_emplace(*edge, LoopStats{});
      last_taken_by_header[{edge->code_object_id, edge->target_addr}] = i;
    }
  }

  if (loop_map.empty()) return result;

  // When two or more discovered loops share the same header (code_object_id,
  // target_addr), determine dynamic nesting: record (inner, outer) whenever
  // inner's closing branch executes without taking its back-edge and execution
  // then reaches outer's closing branch before returning to the shared header.
  // This distinguishes an inner closing branch laid out after an outer closing
  // branch from an outer back-edge re-entering a shared header after an inner
  // early exit.
  llvm::DenseMap<HeaderKey, llvm::SmallVector<BackEdge, 2>> edges_by_header;
  llvm::DenseMap<HeaderKey, uint64_t> max_source_by_header;
  llvm::DenseMap<HeaderKey, llvm::SmallVector<BackEdge, 1>>
      shared_edges_by_source;
  bool has_shared_header = false;
  for (const auto& [edge, _] : loop_map) {
    const HeaderKey h{edge.code_object_id, edge.target_addr};
    auto& list = edges_by_header[h];
    list.push_back(edge);
    auto& max_src = max_source_by_header[h];
    if (edge.source_addr > max_src) max_src = edge.source_addr;
    if (list.size() > 1) has_shared_header = true;
  }
  llvm::SmallVector<HeaderKey, 4> shared_headers;
  llvm::DenseSet<HeaderKey> shared_header_set;
  if (has_shared_header) {
    for (const auto& [header, edges] : edges_by_header) {
      if (edges.size() < 2) continue;
      shared_headers.push_back(header);
      shared_header_set.insert(header);
      for (const auto& edge : edges)
        shared_edges_by_source[{edge.code_object_id, edge.source_addr}]
            .push_back(edge);
    }
  }
  llvm::DenseSet<std::pair<BackEdge, BackEdge>> exits_into;
  llvm::DenseMap<BackEdge, uint64_t> non_taken_counts;
  auto is_exits_into = [&exits_into, &non_taken_counts](const BackEdge& inner,
                                                        const BackEdge& outer) {
    if (exits_into.count({inner, outer}) != 0) return true;
    if (exits_into.count({outer, inner}) != 0) return false;
    // Tier 3 (lazy O(1) evaluation): for unexited partial-wave pairs sharing a
    // header with no Tier 1/2 evidence and non_taken == 0 for both, treat the
    // higher-address out-of-line back-edge as inner without materializing
    // O(k^2) fallback pairs.
    return inner.code_object_id == outer.code_object_id &&
           inner.target_addr == outer.target_addr &&
           inner.source_addr > outer.source_addr &&
           non_taken_counts.lookup(inner) == 0 &&
           non_taken_counts.lookup(outer) == 0;
  };
  if (has_shared_header) {
    using EdgeKey = std::pair<uint64_t, uint64_t>;
    struct HeaderPassState {
      bool saw_outside_all = false;
      bool exit_frozen = false;
      std::optional<uint64_t> last_pc;
      llvm::SmallDenseSet<uint64_t, 16> pcs;
      llvm::SmallDenseSet<uint64_t, 16> exit_pcs;
      llvm::SmallDenseSet<EdgeKey, 4> outside_edges;
    };
    llvm::DenseMap<HeaderKey, llvm::SmallVector<BackEdge, 4>> seen_exit;
    llvm::DenseMap<HeaderKey, HeaderPassState> pass_states;
    llvm::DenseMap<HeaderKey, llvm::SmallDenseSet<uint64_t, 16>> exit_pass_pcs;
    llvm::DenseMap<HeaderKey, llvm::SmallDenseSet<EdgeKey, 4>>
        union_outside_edges;
    llvm::DenseMap<BackEdge, llvm::SmallDenseSet<uint64_t, 16>> taken_pass_pcs;
    llvm::DenseMap<BackEdge, llvm::SmallDenseSet<uint64_t, 16>> post_exit_pcs;
    std::optional<rocprofiler_thread_trace_decoder_pc_t> last_jump_before_gap;
    bool in_gap = false;

    auto record_taken_pass = [&](const BackEdge& edge,
                                 const HeaderKey& header) {
      auto& pcs = taken_pass_pcs[edge];
      if (auto ps_it = pass_states.find(header); ps_it != pass_states.end()) {
        for (uint64_t pc : ps_it->second.pcs) pcs.insert(pc);
        if (!ps_it->second.outside_edges.empty()) {
          auto& u_edges = union_outside_edges[header];
          for (const auto& oe : ps_it->second.outside_edges) u_edges.insert(oe);
        }
        pass_states.erase(ps_it);
      }
      pcs.insert(edge.source_addr);
    };

    llvm::SmallVector<HeaderKey, 4> to_retire;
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
            if (shared_header_set.count(h) != 0)
              record_taken_pass(candidate, h);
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

      const HeaderKey inst_key{inst.pc.code_object_id, inst.pc.address};
      const bool is_shared_hdr = shared_header_set.count(inst_key) != 0;
      if (is_shared_hdr) {
        seen_exit.erase(inst_key);
        auto& ps = pass_states[inst_key];
        if (ps.saw_outside_all) {
          auto& exit_set = exit_pass_pcs[inst_key];
          const auto& src = ps.exit_frozen ? ps.exit_pcs : ps.pcs;
          for (uint64_t pc : src) exit_set.insert(pc);
        }
        ps.saw_outside_all = false;
        ps.exit_frozen = false;
        ps.last_pc = inst.pc.address;
        ps.pcs.clear();
        ps.exit_pcs.clear();
        ps.outside_edges.clear();
        ps.pcs.insert(inst.pc.address);
      }

      to_retire.clear();
      for (auto& [header, ps] : pass_states) {
        if (is_shared_hdr && header == inst_key) continue;
        const bool same_co = (header.first == inst.pc.code_object_id);
        const bool in_any_edge =
            same_co && inst.pc.address >= header.second &&
            inst.pc.address <= max_source_by_header.lookup(header);
        bool in_taken_outside_edge = false;
        if (!in_any_edge && same_co && ps.last_pc) {
          const auto u_it = union_outside_edges.find(header);
          in_taken_outside_edge =
              u_it != union_outside_edges.end() &&
              u_it->second.count({*ps.last_pc, inst.pc.address}) != 0;
        }
        if (i > last_taken_by_header.lookup(header)) {
          // After the header's final taken back-edge, union_outside_edges is
          // complete. Continue collecting while inside any edge range or
          // following an out-of-range transition seen on a taken pass (e.g.
          // header -> cold guard 0x120), and retire permanently at the first
          // out-of-range transition not seen on a taken pass so epilogue
          // helpers (even jumped to directly from an outer exit guard) cannot
          // contaminate nesting or retain trailing PCs, while an in-body
          // partial cutoff never fabricates an exit pass.
          if (!in_any_edge && !in_taken_outside_edge) {
            auto& exit_set = exit_pass_pcs[header];
            for (uint64_t pc : ps.pcs) exit_set.insert(pc);
            seen_exit.erase(header);
            to_retire.push_back(header);
            continue;
          }
          if (!in_any_edge) ps.saw_outside_all = true;
          ps.pcs.insert(inst.pc.address);
          ps.last_pc = inst.pc.address;
          if (auto it = seen_exit.find(header); it != seen_exit.end()) {
            for (const auto& prev_edge : it->second)
              post_exit_pcs[prev_edge].insert(inst.pc.address);
          }
        } else {
          if (!ps.exit_frozen) {
            if (!in_any_edge && !in_taken_outside_edge) {
              ps.exit_frozen = true;
              ps.exit_pcs = ps.pcs;
            } else if (same_co) {
              if (auto it = seen_exit.find(header); it != seen_exit.end()) {
                for (const auto& prev_edge : it->second)
                  post_exit_pcs[prev_edge].insert(inst.pc.address);
              }
            }
          }
          if (same_co) {
            if (!in_any_edge && ps.last_pc)
              ps.outside_edges.insert({*ps.last_pc, inst.pc.address});
            ps.pcs.insert(inst.pc.address);
            ps.last_pc = inst.pc.address;
          } else {
            ps.last_pc.reset();
          }
          if (!in_any_edge) ps.saw_outside_all = true;
        }
      }
      for (const HeaderKey& h : to_retire) pass_states.erase(h);

      if (auto src_it = shared_edges_by_source.find(inst_key);
          src_it != shared_edges_by_source.end()) {
        for (const auto& edge : src_it->second) {
          const HeaderKey header{edge.code_object_id, edge.target_addr};
          auto& exited = seen_exit[header];
          for (const auto& prev_edge : exited) {
            if (!(prev_edge == edge)) exits_into.insert({prev_edge, edge});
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
      if (ps.saw_outside_all) {
        auto& exit_set = exit_pass_pcs[header];
        const auto& src = ps.exit_frozen ? ps.exit_pcs : ps.pcs;
        for (uint64_t pc : src) exit_set.insert(pc);
      }
    }

    // For unordered pairs sharing a header where direct closing-branch exit
    // order (prev_edge -> edge.source_addr) observed neither direction:
    //  1. Direct post-exit transition into an exclusive PC of the other edge's
    //     taken passes (e.g. an inner closing branch falling through into an
    //     outer exit guard PC that belongs only to the outer loop).
    //  2. Confirmed loop-exit pass (a pass leaving all edges of this header
    //     without taking a back-edge) containing a PC exclusive to one edge's
    //     taken passes (identifies that edge as outer regardless of trip order
    //     or whether the guard lies inside or beyond the back-edge range).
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

    for (const HeaderKey& header : shared_headers) {
      const auto& edges = edges_by_header[header];
      bool any_post_exit = false;
      bool any_non_taken = false;
      for (const auto& edge : edges) {
        if (post_exit_pcs.count(edge) != 0) any_post_exit = true;
        if (non_taken_counts.lookup(edge) > 0) any_non_taken = true;
      }
      // Only exit-pass PCs present in some (but not all) edges' taken_pass_pcs
      // can distinguish an exclusive exit guard between two edges.
      llvm::SmallDenseSet<uint64_t, 16> discriminating_exit_pcs;
      if (const auto exit_it = exit_pass_pcs.find(header);
          exit_it != exit_pass_pcs.end()) {
        for (uint64_t pc : exit_it->second) {
          size_t count = 0;
          for (const auto& edge : edges) {
            const auto it_e = taken_pass_pcs.find(edge);
            if (it_e != taken_pass_pcs.end() && it_e->second.count(pc) != 0)
              ++count;
          }
          if (count > 0 && count < edges.size())
            discriminating_exit_pcs.insert(pc);
        }
      }
      if (!any_post_exit && discriminating_exit_pcs.empty() && !any_non_taken)
        continue;

      for (size_t a = 0; a < edges.size(); ++a) {
        for (size_t b = a + 1; b < edges.size(); ++b) {
          const BackEdge& ea = edges[a];
          const BackEdge& eb = edges[b];
          if (exits_into.count({ea, eb}) != 0 ||
              exits_into.count({eb, ea}) != 0)
            continue;

          // Tier 1b: post-exit PCs after ea/eb non-taken into exclusive PC.
          if (any_post_exit) {
            const auto post_a = post_exit_pcs.find(ea);
            const auto post_b = post_exit_pcs.find(eb);
            const bool a_exits_to_b = post_a != post_exit_pcs.end() &&
                                      has_exclusive_pc(post_a->second, eb, ea);
            const bool b_exits_to_a = post_b != post_exit_pcs.end() &&
                                      has_exclusive_pc(post_b->second, ea, eb);
            if (a_exits_to_b && !b_exits_to_a) {
              exits_into.insert({ea, eb});
              continue;
            }
            if (b_exits_to_a && !a_exits_to_b) {
              exits_into.insert({eb, ea});
              continue;
            }
          }

          // Tier 2a: confirmed exit-pass exclusive PC.
          if (!discriminating_exit_pcs.empty()) {
            const bool b_only_on_exit =
                has_exclusive_pc(discriminating_exit_pcs, eb, ea);
            const bool a_only_on_exit =
                has_exclusive_pc(discriminating_exit_pcs, ea, eb);
            if (b_only_on_exit && !a_only_on_exit) {
              exits_into.insert({ea, eb});
              continue;
            }
            if (a_only_on_exit && !b_only_on_exit) {
              exits_into.insert({eb, ea});
              continue;
            }
          }

          // Tier 2b: asymmetric closing-branch non-taken.
          if (any_non_taken) {
            const uint64_t nta = non_taken_counts.lookup(ea);
            const uint64_t ntb = non_taken_counts.lookup(eb);
            if (nta == 0 && ntb > 0)
              exits_into.insert({ea, eb});
            else if (ntb == 0 && nta > 0)
              exits_into.insert({eb, ea});
          }
        }
      }
    }
  }

  // The pass in progress through each loop's body, plus boundary tracking so
  // re-entered inner loops flush each invocation's final pass upon header
  // re-entry without overcounting temporary excursions (from either mid-body
  // or a closing-branch fall-through) that return to mid-body.
  struct ActivePass {
    LoopStats stats;
    bool prev_in_body = false;
    bool prev_at_closing_branch = false;
  };
  llvm::DenseMap<BackEdge, ActivePass> active_iters;
  for (const auto& [edge, _] : loop_map) active_iters[edge] = ActivePass{};
  auto flush = [&loop_map](const BackEdge& edge, ActivePass& active) {
    if (active.stats.total_inst_count == 0) return;
    active.stats.iteration_count = 1;
    loop_map[edge] += active.stats;
    active.stats = LoopStats{};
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
        // Defer flushing until execution shows where it resumes: returning to
        // the loop header closes the pending pass, while returning mid-body
        // (even after a closing-branch fall-through) keeps the pass intact.
        active.prev_in_body = false;
        active.prev_at_closing_branch = false;
        continue;
      }

      // Re-entering the loop header from outside (or from an enclosing
      // shared-header outer back-edge) closes the pending pass before counting
      // the new header execution. Suppress this flush when the jump came from
      // an inner loop's back-edge laid out after this loop's closing branch.
      const bool from_inner_back_edge =
          prev_taken_back_edge && is_exits_into(*prev_taken_back_edge, edge);
      const bool from_outer_back_edge =
          prev_taken_back_edge && is_exits_into(edge, *prev_taken_back_edge);
      if (inst.pc.address == edge.target_addr &&
          active.stats.total_inst_count > 0 &&
          ((!active.prev_in_body && !from_inner_back_edge) ||
           from_outer_back_edge)) {
        flush(edge, active);
      }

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
  // a final pass ending at wave end).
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
