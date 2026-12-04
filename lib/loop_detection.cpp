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
namespace {
thread_local uint64_t g_last_reachability_visits = 0;
thread_local uint64_t g_last_transitive_visits = 0;
thread_local uint64_t g_last_shared_header_pair_checks = 0;
thread_local uint64_t g_last_pending_exit_candidate_checks = 0;
thread_local uint64_t g_last_entry_discovery_visits = 0;
}  // namespace

namespace detail {
uint64_t last_detect_loops_reachability_visits() {
  return g_last_reachability_visits;
}
uint64_t last_detect_loops_transitive_visits() {
  return g_last_transitive_visits;
}
uint64_t last_detect_loops_shared_header_pair_checks() {
  return g_last_shared_header_pair_checks;
}
uint64_t last_detect_loops_pending_exit_checks() {
  return g_last_pending_exit_candidate_checks;
}
uint64_t last_detect_loops_entry_discovery_visits() {
  return g_last_entry_discovery_visits;
}
}  // namespace detail

WaveLoopInfo detect_loops(const rocprofiler_thread_trace_decoder_wave_t& wave) {
  return detect_loops(wave, /*wave_complete=*/true);
}

WaveLoopInfo detect_loops(const rocprofiler_thread_trace_decoder_wave_t& wave,
                          bool wave_complete) {
  g_last_reachability_visits = 0;
  g_last_transitive_visits = 0;
  g_last_shared_header_pair_checks = 0;
  g_last_pending_exit_candidate_checks = 0;
  g_last_entry_discovery_visits = 0;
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
  auto is_context_save =
      [](const rocprofiler_thread_trace_decoder_inst_t& inst) {
        return is_null_pc(inst) &&
               inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT;
      };
  auto successor_index_after = [&wave, &is_context_save](size_t i) -> size_t {
    size_t next_i = i + 1;
    while (next_i < wave.instructions_size &&
           is_context_save(wave.instructions_array[next_i])) {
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
  using HeaderKey = std::pair<uint64_t, uint64_t>;
  llvm::DenseMap<BackEdge, LoopStats> loop_map;
  llvm::DenseMap<BackEdge, size_t> first_back_edge_index;
  for (size_t i = 0; i + 1 < wave.instructions_size; i++) {
    if (is_null_pc(wave.instructions_array[i])) continue;
    if (auto edge = back_edge_at(i)) {
      if (loop_map.try_emplace(*edge, LoopStats{}).second)
        first_back_edge_index.try_emplace(*edge, i);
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
    using PcKey = std::pair<uint64_t, uint64_t>;
    using EdgeKey = std::pair<PcKey, PcKey>;
    auto in_header_range = [&max_source_by_header](const HeaderKey& header,
                                                   const PcKey& pc) {
      return pc.first == header.first && pc.second >= header.second &&
             pc.second <= max_source_by_header.lookup(header);
    };

    llvm::DenseMap<BackEdge, llvm::SmallDenseSet<PcKey, 16>> taken_pass_pcs;
    llvm::DenseMap<HeaderKey, llvm::DenseSet<PcKey>> union_taken_pcs;
    llvm::DenseMap<HeaderKey, llvm::DenseMap<PcKey, uint8_t>> taken_branch_cats;
    llvm::DenseMap<BackEdge, std::pair<uint32_t, uint32_t>> taken_span_ord;
    llvm::DenseMap<HeaderKey, llvm::SmallDenseSet<EdgeKey, 16>>
        union_taken_edges;
    llvm::DenseMap<HeaderKey,
                   llvm::DenseMap<PcKey, llvm::SmallVector<PcKey, 2>>>
        taken_adj;
    llvm::DenseMap<HeaderKey,
                   llvm::DenseMap<PcKey, llvm::SmallVector<PcKey, 2>>>
        taken_rev_adj;
    llvm::DenseMap<PcKey, llvm::SmallVector<HeaderKey, 2>>
        taken_headers_by_target;

    // Sub-pass A: collect taken-pass PC sets and wave-wide consecutive
    // (code_object_id, address) transitions strictly from actual taken passes
    // [header_idx, back_edge_idx], without retaining any state across exits or
    // between invocations.
    {
      llvm::DenseMap<HeaderKey, size_t> last_header_index;
      llvm::DenseMap<HeaderKey, uint32_t> header_taken_ord;

      auto ingest_taken_span = [&](const BackEdge& edge,
                                   const HeaderKey& header,
                                   std::optional<size_t> start_idx,
                                   size_t end_idx) {
        auto& pcs = taken_pass_pcs[edge];
        auto& u_pcs = union_taken_pcs[header];
        if (start_idx) {
          std::optional<PcKey> last_pc;
          for (size_t k = *start_idx; k <= end_idx; ++k) {
            const auto& rec = wave.instructions_array[k];
            if (is_null_pc(rec)) continue;
            const PcKey pc_k{rec.pc.code_object_id, rec.pc.address};
            pcs.insert(pc_k);
            u_pcs.insert(pc_k);
            if (rec.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP)
              taken_branch_cats[header][pc_k] |= 1u;
            else if (rec.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_NEXT)
              taken_branch_cats[header][pc_k] |= 2u;
            if (last_pc &&
                union_taken_edges[header].insert({*last_pc, pc_k}).second &&
                pc_k != header) {
              taken_adj[header][*last_pc].push_back(pc_k);
              taken_rev_adj[header][pc_k].push_back(*last_pc);
              auto& hdrs = taken_headers_by_target[pc_k];
              if (std::find(hdrs.begin(), hdrs.end(), header) == hdrs.end())
                hdrs.push_back(header);
            }
            last_pc = pc_k;
          }
        }
        const PcKey src_pc{edge.code_object_id, edge.source_addr};
        pcs.insert(src_pc);
        u_pcs.insert(src_pc);
      };

      for (size_t i = 0; i < wave.instructions_size; ++i) {
        const auto& inst = wave.instructions_array[i];
        if (is_null_pc(inst)) {
          if (inst.category != ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT)
            last_header_index.clear();
          continue;
        }

        const HeaderKey inst_key{inst.pc.code_object_id, inst.pc.address};
        if (shared_header_set.count(inst_key) != 0)
          last_header_index[inst_key] = i;

        if (auto taken = back_edge_at(i)) {
          const HeaderKey header{taken->code_object_id, taken->target_addr};
          if (shared_header_set.count(header) != 0) {
            const uint32_t ord = header_taken_ord[header]++;
            auto [so_it, so_ins] = taken_span_ord.try_emplace(*taken, ord, ord);
            if (!so_ins) so_it->second.second = ord;
            std::optional<size_t> start_idx;
            if (auto it = last_header_index.find(header);
                it != last_header_index.end()) {
              start_idx = it->second;
              last_header_index.erase(it);
            }
            ingest_taken_span(*taken, header, start_idx, i);
          }
        }
      }
    }

    // Precompute per-header discriminating taken PCs (present in some, but not
    // all, edges' taken_pass_pcs) in linear time so confirmed exit passes store
    // only tiny ordered discriminating entries.
    llvm::DenseMap<HeaderKey, llvm::DenseSet<PcKey>> discriminating_taken_pcs;
    for (const HeaderKey& header : shared_headers) {
      const auto& edges = edges_by_header[header];
      llvm::SmallDenseMap<PcKey, size_t, 32> pc_edge_counts;
      for (const BackEdge& edge : edges) {
        if (const auto it = taken_pass_pcs.find(edge);
            it != taken_pass_pcs.end()) {
          for (const PcKey& pc : it->second) pc_edge_counts[pc]++;
        }
      }
      auto& disc = discriminating_taken_pcs[header];
      for (const auto& [pc, cnt] : pc_edge_counts) {
        if (cnt > 0 && cnt < edges.size()) disc.insert(pc);
      }
    }

    // Sub-pass B: track closing-branch exit order, post-exit PCs, and ordered
    // confirmed exit-pass discriminating PCs using the complete wave-wide
    // taken-pass graph. Leaving via an unseen out-of-range transition (or an
    // unseen in-range IMMED such as s_endpgm laid out before an outer latch)
    // moves the header out of active pass_states into dormant pending_exits
    // (doing zero work across intervening code or epilogues). A dormant header
    // wakes back up when execution rejoins a target PC reachable from its
    // pre-detour origin `last_pc` / `last_taken_pc` in `taken_adj[header]`
    // without crossing the header (or crosses from an inner edge's taken PC
    // into a strictly enclosing larger-source_addr edge's taken PC while
    // `seen_exit` is empty), preventing epilogue helper calls from reopening a
    // completed pass. Pending exits confirmed by header re-entry go into
    // `reentry_exit_passes` (Tier 2a-strong), while wave-end exits go into
    // `wave_end_exit_passes` (Tier 2a-weak); incomplete waves,
    // WAVE_NOT_FINISHED cutoffs, and active `pass_states` at wave end never
    // fabricate an exit.
    struct HeaderPassState {
      PcKey last_pc;
      PcKey last_taken_pc;
      bool last_was_exit_guard = false;
      uint32_t step = 0;
      llvm::SmallDenseMap<PcKey, uint32_t, 16> pcs;
    };
    struct PendingExit {
      PcKey last_pc;
      PcKey last_taken_pc;
      uint32_t step = 0;
      llvm::SmallDenseMap<PcKey, uint32_t, 16> pcs;
      llvm::SmallVector<BackEdge, 4> seen_exit;
      // Tentative direct entry into an out-of-range taken PC (not reachable
      // from last_pc in taken_adj, while seen_exit is empty). Confirmed only if
      // the contiguous taken-pass block reaches a conditional exit-guard branch
      // (layout-independent), and discarded for straight-line epilogue helpers.
      bool probing_outside = false;
      PcKey probe_last_pc;
      llvm::SmallVector<PcKey, 4> probe_pcs;
    };
    llvm::DenseMap<HeaderKey, llvm::DenseMap<EdgeKey, bool>> detour_guard_cache;
    // Evaluates whether a cross-edge transition `from_pc -> to_pc` (absent from
    // `taken_adj`, while `seen_exit` is empty) can enter a tentative exit-guard
    // probe: rejects transitions back into an edge whose taken passes strictly
    // bracket `from_pc`'s edge (e.g. an epilogue branching into an inner helper
    // in standard or inverted layouts), and permits transitions out of a
    // bracketing inner edge or into a strictly enclosing larger-source_addr
    // edge.
    auto can_probe_detour_guard = [&](const HeaderKey& header,
                                      const PcKey& from_pc,
                                      const PcKey& to_pc) -> bool {
      auto& cache = detour_guard_cache[header];
      if (auto c_it = cache.find({from_pc, to_pc}); c_it != cache.end())
        return c_it->second;
      const auto e_it = edges_by_header.find(header);
      if (e_it == edges_by_header.end()) {
        cache[{from_pc, to_pc}] = false;
        return false;
      }
      llvm::SmallVector<BackEdge, 4> from_edges;
      llvm::SmallVector<BackEdge, 4> to_edges;
      uint64_t max_from_src = 0;
      uint64_t max_to_src = 0;
      for (const auto& edge : e_it->second) {
        const auto t_it = taken_pass_pcs.find(edge);
        if (t_it == taken_pass_pcs.end()) continue;
        const bool in_from = t_it->second.count(from_pc) != 0;
        const bool in_to = t_it->second.count(to_pc) != 0;
        if (in_from && in_to) {
          cache[{from_pc, to_pc}] = false;
          return false;
        }
        if (in_from) {
          from_edges.push_back(edge);
          max_from_src = std::max(max_from_src, edge.source_addr);
        }
        if (in_to) {
          to_edges.push_back(edge);
          max_to_src = std::max(max_to_src, edge.source_addr);
        }
      }
      if (from_edges.empty() || to_edges.empty()) {
        cache[{from_pc, to_pc}] = false;
        return false;
      }
      bool from_brackets_to = false;
      bool to_brackets_from = false;
      bool from_starts_before_to = false;
      for (const auto& ef : from_edges) {
        const auto sf = taken_span_ord.find(ef);
        if (sf == taken_span_ord.end()) continue;
        for (const auto& et : to_edges) {
          const auto st = taken_span_ord.find(et);
          if (st == taken_span_ord.end()) continue;
          if (sf->second.first < st->second.first) from_starts_before_to = true;
          if (st->second.first < sf->second.first &&
              st->second.second > sf->second.second)
            to_brackets_from = true;
          if (sf->second.first < st->second.first &&
              sf->second.second > st->second.second)
            from_brackets_to = true;
        }
      }
      bool to_in_own_body = false;
      const rocprofiler_thread_trace_decoder_pc_t to_dec_pc{to_pc.second,
                                                            to_pc.first};
      for (const auto& et : to_edges) {
        if (et.contains(to_dec_pc)) {
          to_in_own_body = true;
          break;
        }
      }
      const bool ok = !to_brackets_from &&
                      (from_brackets_to ||
                       (from_starts_before_to &&
                        (!in_header_range(header, to_pc) || to_in_own_body)) ||
                       max_to_src > max_from_src);
      cache[{from_pc, to_pc}] = ok;
      return ok;
    };
    auto is_exit_guard_branch = [&](const HeaderKey& header, const PcKey& pc,
                                    uint8_t cat,
                                    std::optional<PcKey> next_pc) -> bool {
      const uint8_t bit =
          cat == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP
              ? 1u
              : (cat == ROCPROFILER_THREAD_TRACE_DECODER_INST_NEXT ? 2u : 0u);
      if (bit == 0u) return false;
      const auto h_it = taken_branch_cats.find(header);
      if (h_it == taken_branch_cats.end()) return false;
      const auto p_it = h_it->second.find(pc);
      if (p_it == h_it->second.end() || p_it->second == 0u) return false;
      if ((p_it->second & bit) == 0u) return true;
      if (next_pc) {
        const auto u_it = union_taken_edges.find(header);
        if (u_it != union_taken_edges.end() &&
            u_it->second.count({pc, *next_pc}) == 0)
          return true;
      }
      return false;
    };
    using ExitPassOrder = llvm::SmallVector<std::pair<PcKey, uint32_t>, 4>;
    struct BlockReachState {
      llvm::SmallDenseSet<uint32_t, 8> visited;
      llvm::SmallVector<uint32_t, 8> queue;
      size_t head = 0;
    };
    struct HeaderReachIndex {
      llvm::DenseMap<PcKey, uint32_t> pc_to_id;
      std::vector<uint32_t> scc_id;
      std::vector<uint32_t> scc_size;
      std::vector<uint32_t> block_id;
      std::vector<uint32_t> block_pos;
      std::vector<uint32_t> chain_id;
      std::vector<uint32_t> chain_pos;
      uint32_t num_chains = 0;
      bool has_exact_chain_reach = false;
      std::vector<uint32_t> reach_min;
      std::vector<llvm::SmallVector<uint32_t, 2>> block_adj;
      std::vector<llvm::SmallVector<uint32_t, 2>> block_rev_adj;
      std::vector<uint32_t> post1;
      std::vector<uint32_t> min_post1;
      std::vector<uint32_t> post2;
      std::vector<uint32_t> min_post2;
      llvm::DenseMap<uint32_t, BlockReachState> fwd_bfs;
      llvm::DenseMap<uint32_t, BlockReachState> bwd_bfs;
    };
    llvm::DenseMap<HeaderKey, HeaderReachIndex> reach_indices;
    // Shared iterative Tarjan SCC condensation emitting SCC IDs in reverse
    // topological order (every cross-SCC edge a -> b satisfies a > b) while
    // attributing edge visits to the caller's counter.
    auto condense_sccs = [](const auto& adj, std::vector<uint32_t>& scc_id,
                            std::vector<uint32_t>* scc_size,
                            uint64_t& edge_visits) -> uint32_t {
      const uint32_t num_v = static_cast<uint32_t>(adj.size());
      std::vector<uint32_t> disc(num_v, 0);
      std::vector<uint32_t> low(num_v, 0);
      std::vector<uint8_t> on_stack(num_v, 0);
      std::vector<uint32_t> tarjan_stack;
      tarjan_stack.reserve(num_v);
      scc_id.assign(num_v, 0);
      if (scc_size) scc_size->clear();
      uint32_t timer = 0;
      uint32_t num_sccs = 0;
      struct TarjanFrame {
        uint32_t u;
        size_t edge_idx;
      };
      std::vector<TarjanFrame> call_stack;
      call_stack.reserve(num_v);
      for (uint32_t start = 0; start < num_v; ++start) {
        if (disc[start] != 0) continue;
        disc[start] = low[start] = ++timer;
        tarjan_stack.push_back(start);
        on_stack[start] = 1;
        call_stack.push_back({start, 0});
        while (!call_stack.empty()) {
          auto& f = call_stack.back();
          const uint32_t u = f.u;
          if (f.edge_idx < adj[u].size()) {
            const uint32_t w = static_cast<uint32_t>(adj[u][f.edge_idx++]);
            ++edge_visits;
            if (disc[w] == 0) {
              disc[w] = low[w] = ++timer;
              tarjan_stack.push_back(w);
              on_stack[w] = 1;
              call_stack.push_back({w, 0});
            } else if (on_stack[w]) {
              low[u] = std::min(low[u], disc[w]);
            }
          } else {
            if (low[u] == disc[u]) {
              const uint32_t cid = num_sccs++;
              uint32_t sz = 0;
              for (;;) {
                const uint32_t x = tarjan_stack.back();
                tarjan_stack.pop_back();
                on_stack[x] = 0;
                scc_id[x] = cid;
                ++sz;
                if (x == u) break;
              }
              if (scc_size) scc_size->push_back(sz);
            }
            const uint32_t low_u = low[u];
            call_stack.pop_back();
            if (!call_stack.empty()) {
              auto& parent = call_stack.back();
              low[parent.u] = std::min(low[parent.u], low_u);
            }
          }
        }
      }
      return num_sccs;
    };
    auto taken_reachable = [&](const HeaderKey& header, const PcKey& from_pc,
                               const PcKey& to_pc) -> bool {
      const auto u_it = union_taken_edges.find(header);
      if (u_it == union_taken_edges.end()) return false;
      if (u_it->second.count({from_pc, to_pc}) != 0) return true;
      const auto adj_h = taken_adj.find(header);
      if (adj_h == taken_adj.end()) return false;
      if (adj_h->second.find(from_pc) == adj_h->second.end()) return false;
      const auto rev_h = taken_rev_adj.find(header);
      if (rev_h == taken_rev_adj.end()) return false;
      if (rev_h->second.find(to_pc) == rev_h->second.end()) return false;

      auto [idx_it, idx_inserted] = reach_indices.try_emplace(header);
      HeaderReachIndex& idx = idx_it->second;
      if (idx_inserted) {
        std::vector<llvm::SmallVector<uint32_t, 2>> adj;
        auto get_id = [&](const PcKey& pk) -> uint32_t {
          auto [it, ins] =
              idx.pc_to_id.try_emplace(pk, static_cast<uint32_t>(adj.size()));
          if (ins) adj.emplace_back();
          return it->second;
        };
        for (const auto& [src, dsts] : adj_h->second) {
          const uint32_t u = get_id(src);
          for (const PcKey& dst : dsts) {
            const uint32_t v = get_id(dst);
            adj[u].push_back(v);
          }
        }
        const uint32_t num_v = static_cast<uint32_t>(adj.size());
        const uint32_t num_sccs = condense_sccs(adj, idx.scc_id, &idx.scc_size,
                                                g_last_reachability_visits);

        // Build deduplicated SCC DAG in O(V + E) using vertex buckets.
        std::vector<llvm::SmallVector<uint32_t, 1>> scc_members(num_sccs);
        for (uint32_t u = 0; u < num_v; ++u)
          scc_members[idx.scc_id[u]].push_back(u);
        std::vector<llvm::SmallVector<uint32_t, 2>> scc_adj(num_sccs);
        std::vector<uint32_t> scc_in_deg(num_sccs, 0);
        std::vector<uint32_t> seen_mark(num_sccs, ~0u);
        for (uint32_t su = 0; su < num_sccs; ++su) {
          for (uint32_t u : scc_members[su]) {
            for (uint32_t w : adj[u]) {
              const uint32_t sw = idx.scc_id[w];
              if (su != sw && seen_mark[sw] != su) {
                seen_mark[sw] = su;
                scc_adj[su].push_back(sw);
                ++scc_in_deg[sw];
              }
            }
          }
        }

        // Contract maximal linear chains (out_deg == 1 && in_deg == 1) in
        // topological order (num_sccs - 1 down to 0) so block IDs are also
        // strictly topologically ordered (every block edge bu -> bv has
        // bu < bv).
        idx.block_id.assign(num_sccs, ~0u);
        idx.block_pos.assign(num_sccs, 0);
        std::vector<uint32_t> block_tail;
        uint32_t num_blocks = 0;
        for (uint32_t s = num_sccs; s-- > 0;) {
          if (idx.block_id[s] != ~0u) continue;
          const uint32_t bid = num_blocks++;
          uint32_t cur = s;
          uint32_t pos = 0;
          for (;;) {
            idx.block_id[cur] = bid;
            idx.block_pos[cur] = pos++;
            if (scc_adj[cur].size() == 1 && scc_in_deg[scc_adj[cur][0]] == 1) {
              cur = scc_adj[cur][0];
              continue;
            }
            block_tail.push_back(cur);
            break;
          }
        }

        std::vector<llvm::SmallVector<uint32_t, 2>> block_adj(num_blocks);
        std::vector<uint32_t> blk_mark(num_blocks, ~0u);
        for (uint32_t bu = 0; bu < num_blocks; ++bu) {
          for (uint32_t sw : scc_adj[block_tail[bu]]) {
            const uint32_t bv = idx.block_id[sw];
            if (blk_mark[bv] != bu) {
              blk_mark[bv] = bu;
              block_adj[bu].push_back(bv);
            }
          }
        }

        // Greedy chain decomposition of the contracted block DAG.
        idx.chain_id.assign(num_blocks, ~0u);
        idx.chain_pos.assign(num_blocks, 0);
        uint32_t num_chains = 0;
        for (uint32_t b = 0; b < num_blocks; ++b) {
          if (idx.chain_id[b] != ~0u) continue;
          const uint32_t cid = num_chains++;
          uint32_t cur = b;
          uint32_t pos = 0;
          for (;;) {
            idx.chain_id[cur] = cid;
            idx.chain_pos[cur] = pos++;
            uint32_t nxt = ~0u;
            for (uint32_t nb : block_adj[cur]) {
              if (idx.chain_id[nb] == ~0u) {
                nxt = nb;
                break;
              }
            }
            if (nxt == ~0u) break;
            cur = nxt;
          }
        }
        idx.num_chains = num_chains;

        constexpr uint32_t kMaxExactChains = 64;
        constexpr uint64_t kMaxExactCells = 262144;
        if (num_chains <= kMaxExactChains &&
            static_cast<uint64_t>(num_blocks) * num_chains <= kMaxExactCells) {
          idx.has_exact_chain_reach = true;
          constexpr uint32_t kInf = ~0u;
          idx.reach_min.assign(static_cast<size_t>(num_blocks) * num_chains,
                               kInf);
          for (uint32_t bu = num_blocks; bu-- > 0;) {
            uint32_t* row =
                idx.reach_min.data() + static_cast<size_t>(bu) * num_chains;
            for (uint32_t bv : block_adj[bu]) {
              ++g_last_reachability_visits;
              const uint32_t vc = idx.chain_id[bv];
              row[vc] = std::min(row[vc], idx.chain_pos[bv]);
              const uint32_t* vrow =
                  idx.reach_min.data() + static_cast<size_t>(bv) * num_chains;
              for (uint32_t c = 0; c < num_chains; ++c)
                row[c] = std::min(row[c], vrow[c]);
            }
          }
        } else {
          idx.block_adj = std::move(block_adj);
          idx.block_rev_adj.resize(num_blocks);
          for (uint32_t bu = 0; bu < num_blocks; ++bu) {
            for (uint32_t bv : idx.block_adj[bu])
              idx.block_rev_adj[bv].push_back(bu);
          }
          auto compute_grail_pass = [&](bool reverse_order,
                                        std::vector<uint32_t>& post,
                                        std::vector<uint32_t>& min_post) {
            post.assign(num_blocks, 0);
            min_post.assign(num_blocks, 0);
            std::vector<uint8_t> vis(num_blocks, 0);
            uint32_t p_timer = 0;
            struct DfsFrame {
              uint32_t b;
              size_t edge_idx;
            };
            std::vector<DfsFrame> stack;
            stack.reserve(num_blocks);
            for (uint32_t root = 0; root < num_blocks; ++root) {
              if (vis[root]) continue;
              vis[root] = 1;
              stack.push_back({root, 0});
              while (!stack.empty()) {
                auto& f = stack.back();
                const uint32_t b = f.b;
                const auto& out = idx.block_adj[b];
                if (f.edge_idx < out.size()) {
                  const size_t pos = reverse_order
                                         ? (out.size() - 1 - f.edge_idx)
                                         : f.edge_idx;
                  ++f.edge_idx;
                  const uint32_t nb = out[pos];
                  ++g_last_reachability_visits;
                  if (!vis[nb]) {
                    vis[nb] = 1;
                    stack.push_back({nb, 0});
                  }
                } else {
                  post[b] = ++p_timer;
                  uint32_t mp = post[b];
                  for (uint32_t nb : out) mp = std::min(mp, min_post[nb]);
                  min_post[b] = mp;
                  stack.pop_back();
                }
              }
            }
          };
          compute_grail_pass(false, idx.post1, idx.min_post1);
          compute_grail_pass(true, idx.post2, idx.min_post2);
        }
      }

      const auto u_id_it = idx.pc_to_id.find(from_pc);
      const auto v_id_it = idx.pc_to_id.find(to_pc);
      if (u_id_it == idx.pc_to_id.end() || v_id_it == idx.pc_to_id.end())
        return false;
      const uint32_t u_id = u_id_it->second;
      const uint32_t v_id = v_id_it->second;
      const uint32_t su = idx.scc_id[u_id];
      const uint32_t sv = idx.scc_id[v_id];
      if (su == sv) return (u_id != v_id) || (idx.scc_size[su] >= 2u);
      const uint32_t bu = idx.block_id[su];
      const uint32_t bv = idx.block_id[sv];
      if (bu == bv) return idx.block_pos[su] < idx.block_pos[sv];
      if (bu > bv) return false;
      if (idx.has_exact_chain_reach) {
        return idx.reach_min[static_cast<size_t>(bu) * idx.num_chains +
                             idx.chain_id[bv]] <= idx.chain_pos[bv];
      }
      if (idx.chain_id[bu] == idx.chain_id[bv] &&
          idx.chain_pos[bu] < idx.chain_pos[bv])
        return true;
      if (idx.post1[bv] > idx.post1[bu] ||
          idx.min_post1[bv] < idx.min_post1[bu] ||
          idx.post2[bv] > idx.post2[bu] ||
          idx.min_post2[bv] < idx.min_post2[bu])
        return false;

      if (auto bt_it = idx.bwd_bfs.find(bv); bt_it != idx.bwd_bfs.end()) {
        if (bt_it->second.visited.count(bu) != 0) return true;
        if (bt_it->second.head >= bt_it->second.queue.size()) return false;
      }
      auto [f_it, f_ins] = idx.fwd_bfs.try_emplace(bu);
      auto& st = f_it->second;
      if (f_ins) {
        for (uint32_t nxt : idx.block_adj[bu]) {
          ++g_last_reachability_visits;
          if (st.visited.insert(nxt).second) st.queue.push_back(nxt);
        }
      }
      if (st.visited.count(bv) != 0) return true;
      if (st.head >= st.queue.size()) return false;
      auto [b_it, b_ins] = idx.bwd_bfs.try_emplace(bv);
      auto& bst = b_it->second;
      if (b_ins) {
        for (uint32_t prev : idx.block_rev_adj[bv]) {
          ++g_last_reachability_visits;
          if (bst.visited.insert(prev).second) bst.queue.push_back(prev);
        }
      }
      if (bst.visited.count(bu) != 0) return true;
      while (st.head < st.queue.size() && bst.head < bst.queue.size()) {
        bool found = false;
        {
          const uint32_t cur = st.queue[st.head++];
          for (uint32_t nxt : idx.block_adj[cur]) {
            ++g_last_reachability_visits;
            if (st.visited.insert(nxt).second) st.queue.push_back(nxt);
            if (nxt == bv || bst.visited.count(nxt) != 0) found = true;
          }
        }
        if (!found) {
          const uint32_t cur = bst.queue[bst.head++];
          for (uint32_t prev : idx.block_rev_adj[cur]) {
            ++g_last_reachability_visits;
            if (bst.visited.insert(prev).second) bst.queue.push_back(prev);
            if (prev == bu || st.visited.count(prev) != 0) found = true;
          }
        }
        if (found) return true;
      }
      return false;
    };

    llvm::DenseMap<HeaderKey, llvm::SmallVector<BackEdge, 4>> seen_exit;
    llvm::DenseMap<HeaderKey, size_t> header_exits_into_count;
    auto record_exits_into = [&](const HeaderKey& header, const BackEdge& inner,
                                 const BackEdge& outer) {
      if (exits_into.insert({inner, outer}).second)
        ++header_exits_into_count[header];
    };
    llvm::DenseMap<HeaderKey, HeaderPassState> pass_states;
    llvm::DenseMap<HeaderKey, PendingExit> pending_exits;
    llvm::DenseSet<HeaderKey> wakeable_pending_exits;
    llvm::DenseMap<HeaderKey, llvm::DenseMap<PcKey, bool>> can_ever_probe_cache;
    auto can_ever_probe_detour = [&](const HeaderKey& header,
                                     const PcKey& from_pc) -> bool {
      auto& cache = can_ever_probe_cache[header];
      if (auto c_it = cache.find(from_pc); c_it != cache.end())
        return c_it->second;
      const auto e_it = edges_by_header.find(header);
      if (e_it == edges_by_header.end() || e_it->second.size() < 2) {
        cache[from_pc] = false;
        return false;
      }
      llvm::SmallVector<BackEdge, 4> from_edges;
      llvm::SmallVector<BackEdge, 4> other_edges;
      uint64_t max_from_src = 0;
      for (const auto& edge : e_it->second) {
        const auto t_it = taken_pass_pcs.find(edge);
        if (t_it == taken_pass_pcs.end()) continue;
        if (t_it->second.count(from_pc) != 0) {
          from_edges.push_back(edge);
          max_from_src = std::max(max_from_src, edge.source_addr);
        } else {
          other_edges.push_back(edge);
        }
      }
      if (from_edges.empty() || other_edges.empty()) {
        cache[from_pc] = false;
        return false;
      }
      bool ok = false;
      for (const auto& et : other_edges) {
        const auto st = taken_span_ord.find(et);
        bool to_brackets_from = false;
        bool from_brackets_to = false;
        bool from_starts_before_to = false;
        if (st != taken_span_ord.end()) {
          for (const auto& ef : from_edges) {
            const auto sf = taken_span_ord.find(ef);
            if (sf == taken_span_ord.end()) continue;
            if (sf->second.first < st->second.first)
              from_starts_before_to = true;
            if (st->second.first < sf->second.first &&
                st->second.second > sf->second.second)
              to_brackets_from = true;
            if (sf->second.first < st->second.first &&
                sf->second.second > st->second.second)
              from_brackets_to = true;
          }
        }
        if (!to_brackets_from && (from_brackets_to || from_starts_before_to ||
                                  et.source_addr > max_from_src)) {
          ok = true;
          break;
        }
      }
      cache[from_pc] = ok;
      return ok;
    };
    auto is_wakeable_pending_exit = [&](const HeaderKey& header,
                                        const PendingExit& pe) -> bool {
      if (pe.probing_outside) return false;
      if (const auto adj_h = taken_adj.find(header); adj_h != taken_adj.end()) {
        if (adj_h->second.count(pe.last_pc) != 0 ||
            adj_h->second.count(pe.last_taken_pc) != 0)
          return true;
      }
      return can_ever_probe_detour(header, pe.last_taken_pc);
    };
    llvm::DenseSet<HeaderKey> header_seen_or_started;
    llvm::DenseMap<HeaderKey, llvm::SmallVector<ExitPassOrder, 2>>
        reentry_exit_passes;
    llvm::DenseMap<HeaderKey, llvm::SmallVector<ExitPassOrder, 2>>
        wave_end_exit_passes;
    llvm::DenseMap<BackEdge, llvm::SmallDenseSet<PcKey, 16>> post_exit_pcs;
    llvm::SmallVector<HeaderKey, 4> to_retire;
    llvm::SmallVector<HeaderKey, 4> probing_headers;
    llvm::SmallVector<HeaderKey, 4> next_probing_headers;
    llvm::SmallDenseSet<HeaderKey, 4> just_woken;
    auto flush_pending_exit =
        [&](const HeaderKey& header, PendingExit& pe,
            llvm::DenseMap<HeaderKey, llvm::SmallVector<ExitPassOrder, 2>>&
                dst) {
          const auto d_it = discriminating_taken_pcs.find(header);
          if (d_it == discriminating_taken_pcs.end() || d_it->second.empty())
            return;
          ExitPassOrder order;
          for (const auto& [pc, step] : pe.pcs) {
            if (d_it->second.count(pc) != 0) order.push_back({pc, step});
          }
          if (!order.empty()) dst[header].push_back(std::move(order));
        };
    for (size_t i = 0; i < wave.instructions_size; i++) {
      const auto& inst = wave.instructions_array[i];
      if (is_null_pc(inst)) {
        if (inst.category != ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT) {
          // An interior unattributed record or WAVE_NOT_FINISHED cutoff breaks
          // active pass continuity; never promote its pending detours to
          // wave-end exit passes (reserved strictly for actual wave end).
          pending_exits.clear();
          wakeable_pending_exits.clear();
          probing_headers.clear();
          seen_exit.clear();
          pass_states.clear();
          header_seen_or_started.clear();
        }
        continue;
      }

      auto taken = back_edge_at(i);
      const size_t next_i = successor_index_after(i);
      const bool jump_unknown_target =
          inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP &&
          (next_i >= wave.instructions_size ||
           is_null_pc(wave.instructions_array[next_i]));
      std::optional<PcKey> next_pc;
      if (next_i < wave.instructions_size &&
          !is_null_pc(wave.instructions_array[next_i])) {
        const auto& nxt = wave.instructions_array[next_i];
        next_pc = PcKey{nxt.pc.code_object_id, nxt.pc.address};
      }

      const PcKey inst_key{inst.pc.code_object_id, inst.pc.address};
      const bool is_shared_hdr = shared_header_set.count(inst_key) != 0;
      if (is_shared_hdr) {
        header_seen_or_started.insert(inst_key);
        if (auto p_it = pending_exits.find(inst_key);
            p_it != pending_exits.end()) {
          flush_pending_exit(inst_key, p_it->second, reentry_exit_passes);
          pending_exits.erase(p_it);
          wakeable_pending_exits.erase(inst_key);
        }
        seen_exit.erase(inst_key);
        auto& ps = pass_states[inst_key];
        ps.last_pc = inst_key;
        ps.last_taken_pc = inst_key;
        ps.last_was_exit_guard =
            is_exit_guard_branch(inst_key, inst_key, inst.category, next_pc);
        ps.step = 1;
        ps.pcs.clear();
        ps.pcs[inst_key] = 1;
      }

      just_woken.clear();
      if (!probing_headers.empty()) {
        next_probing_headers.clear();
        for (const HeaderKey& header : probing_headers) {
          auto p_it = pending_exits.find(header);
          if (p_it == pending_exits.end() || !p_it->second.probing_outside)
            continue;
          auto& pe = p_it->second;
          if (taken_reachable(header, pe.probe_last_pc, inst_key)) {
            pe.probe_pcs.push_back(inst_key);
            pe.probe_last_pc = inst_key;
            if (is_exit_guard_branch(header, inst_key, inst.category,
                                     next_pc)) {
              auto& ps = pass_states[header];
              ps.pcs = std::move(pe.pcs);
              ps.step = pe.step;
              for (const PcKey& pk : pe.probe_pcs) ps.pcs[pk] = ++ps.step;
              ps.last_pc = inst_key;
              ps.last_taken_pc = inst_key;
              ps.last_was_exit_guard = true;
              if (!pe.seen_exit.empty()) {
                auto& exited = seen_exit[header];
                exited = std::move(pe.seen_exit);
                for (const auto& prev_edge : exited) {
                  for (const PcKey& pk : pe.probe_pcs)
                    post_exit_pcs[prev_edge].insert(pk);
                }
              }
              pending_exits.erase(p_it);
              wakeable_pending_exits.erase(header);
              just_woken.insert(header);
            } else {
              next_probing_headers.push_back(header);
            }
          } else {
            pe.probing_outside = false;
            pe.probe_pcs.clear();
            if (is_wakeable_pending_exit(header, pe))
              wakeable_pending_exits.insert(header);
          }
        }
        probing_headers.swap(next_probing_headers);
      }

      if (!wakeable_pending_exits.empty()) {
        if (auto t_it = taken_headers_by_target.find(inst_key);
            t_it != taken_headers_by_target.end()) {
          llvm::SmallVector<HeaderKey, 4> wake_candidates;
          const auto& target_hdrs = t_it->second;
          if (wakeable_pending_exits.size() < target_hdrs.size()) {
            for (const HeaderKey& header : wakeable_pending_exits) {
              ++g_last_pending_exit_candidate_checks;
              const auto rev_h = taken_rev_adj.find(header);
              if (rev_h != taken_rev_adj.end() &&
                  rev_h->second.count(inst_key) != 0)
                wake_candidates.push_back(header);
            }
          } else {
            for (const HeaderKey& header : target_hdrs) {
              ++g_last_pending_exit_candidate_checks;
              if (wakeable_pending_exits.count(header) != 0)
                wake_candidates.push_back(header);
            }
          }
          for (const HeaderKey& header : wake_candidates) {
            auto p_it = pending_exits.find(header);
            if (p_it == pending_exits.end() || p_it->second.probing_outside)
              continue;
            const bool reachable =
                taken_reachable(header, p_it->second.last_pc, inst_key) ||
                (p_it->second.last_taken_pc != p_it->second.last_pc &&
                 taken_reachable(header, p_it->second.last_taken_pc, inst_key));
            const bool detour_guard_candidate =
                !reachable && can_probe_detour_guard(
                                  header, p_it->second.last_taken_pc, inst_key);
            const bool wake_now =
                reachable || (detour_guard_candidate &&
                              is_exit_guard_branch(header, inst_key,
                                                   inst.category, next_pc));
            if (wake_now) {
              auto& ps = pass_states[header];
              ps.pcs = std::move(p_it->second.pcs);
              ps.step = p_it->second.step;
              ps.pcs[inst_key] = ++ps.step;
              ps.last_pc = inst_key;
              ps.last_taken_pc = inst_key;
              ps.last_was_exit_guard = is_exit_guard_branch(
                  header, inst_key, inst.category, next_pc);
              if (!p_it->second.seen_exit.empty()) {
                auto& exited = seen_exit[header];
                exited = std::move(p_it->second.seen_exit);
                for (const auto& prev_edge : exited)
                  post_exit_pcs[prev_edge].insert(inst_key);
              }
              pending_exits.erase(p_it);
              wakeable_pending_exits.erase(header);
              just_woken.insert(header);
            } else if (detour_guard_candidate) {
              auto& pe = p_it->second;
              pe.probing_outside = true;
              wakeable_pending_exits.erase(header);
              pe.probe_last_pc = inst_key;
              pe.probe_pcs.clear();
              pe.probe_pcs.push_back(inst_key);
              if (std::find(probing_headers.begin(), probing_headers.end(),
                            header) == probing_headers.end())
                probing_headers.push_back(header);
            }
          }
        }
      }

      to_retire.clear();
      for (auto& [header, ps] : pass_states) {
        if ((is_shared_hdr && header == inst_key) ||
            just_woken.count(header) != 0)
          continue;
        const bool in_any_edge = in_header_range(header, inst_key);
        const auto up_it = union_taken_pcs.find(header);
        const bool in_taken_pc = up_it != union_taken_pcs.end() &&
                                 up_it->second.count(inst_key) != 0;
        bool should_retire = false;
        bool start_probe = false;
        if (in_taken_pc) {
          if (!in_any_edge || ps.last_was_exit_guard) {
            const bool reachable_from_pass =
                taken_reachable(header, ps.last_pc, inst_key) ||
                (ps.last_taken_pc != ps.last_pc &&
                 taken_reachable(header, ps.last_taken_pc, inst_key));
            if (!reachable_from_pass) {
              const bool has_seen_exit = seen_exit.count(header) != 0;
              const bool guard_candidate =
                  !has_seen_exit &&
                  can_probe_detour_guard(header, ps.last_taken_pc, inst_key);
              if (guard_candidate &&
                  is_exit_guard_branch(header, inst_key, inst.category,
                                       next_pc)) {
                // Immediate 1-instruction exit guard confirmed.
              } else if (has_seen_exit && in_any_edge &&
                         can_probe_detour_guard(header, ps.last_taken_pc,
                                                inst_key)) {
                // Inner closing-branch fallthrough into an in-range outer
                // guard stays active so Tier 1b records post_exit_pcs.
              } else {
                should_retire = true;
                start_probe = guard_candidate;
              }
            }
          }
        } else {
          const bool is_in_range_forward_jump =
              inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP &&
              next_pc && next_pc->first == inst_key.first &&
              next_pc->second > inst_key.second &&
              in_header_range(header, *next_pc);
          should_retire =
              !in_any_edge || ps.last_was_exit_guard ||
              (inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP &&
               !is_in_range_forward_jump) ||
              ((inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED ||
                inst.category ==
                    ROCPROFILER_THREAD_TRACE_DECODER_INST_MESSAGE) &&
               !next_pc);
        }
        if (should_retire) {
          PendingExit& pe = pending_exits[header];
          pe.last_pc = ps.last_pc;
          pe.last_taken_pc = ps.last_taken_pc;
          pe.step = ps.step;
          pe.pcs = std::move(ps.pcs);
          pe.seen_exit.clear();
          pe.probing_outside = false;
          pe.probe_pcs.clear();
          if (auto s_it = seen_exit.find(header); s_it != seen_exit.end()) {
            pe.seen_exit = std::move(s_it->second);
            seen_exit.erase(s_it);
          } else if (start_probe) {
            pe.probing_outside = true;
            pe.probe_last_pc = inst_key;
            pe.probe_pcs.push_back(inst_key);
            if (std::find(probing_headers.begin(), probing_headers.end(),
                          header) == probing_headers.end())
              probing_headers.push_back(header);
          }
          if (is_wakeable_pending_exit(header, pe))
            wakeable_pending_exits.insert(header);
          else
            wakeable_pending_exits.erase(header);
          to_retire.push_back(header);
          continue;
        }
        ps.pcs[inst_key] = ++ps.step;
        ps.last_pc = inst_key;
        if (in_taken_pc) ps.last_taken_pc = inst_key;
        ps.last_was_exit_guard =
            in_taken_pc &&
            is_exit_guard_branch(header, inst_key, inst.category, next_pc);
        if (auto it = seen_exit.find(header); it != seen_exit.end()) {
          for (const auto& prev_edge : it->second)
            post_exit_pcs[prev_edge].insert(inst_key);
        }
      }
      for (const HeaderKey& h : to_retire) pass_states.erase(h);

      if (auto src_it = shared_edges_by_source.find(inst_key);
          src_it != shared_edges_by_source.end()) {
        for (const auto& edge : src_it->second) {
          ++g_last_shared_header_pair_checks;
          const HeaderKey header{edge.code_object_id, edge.target_addr};
          if (pass_states.count(header) == 0) {
            if (header_seen_or_started.count(header) != 0) {
              if (auto p_it = pending_exits.find(header);
                  p_it != pending_exits.end()) {
                const bool edge_taken = taken && *taken == edge;
                const auto& prev_exited = p_it->second.seen_exit;
                const bool edge_not_seen =
                    std::find(prev_exited.begin(), prev_exited.end(), edge) ==
                    prev_exited.end();
                if (edge_taken) {
                  if (edge_not_seen) {
                    for (const auto& prev_edge : prev_exited)
                      record_exits_into(header, prev_edge, edge);
                  }
                  pending_exits.erase(p_it);
                  wakeable_pending_exits.erase(header);
                } else if (inst.category ==
                               ROCPROFILER_THREAD_TRACE_DECODER_INST_NEXT &&
                           !prev_exited.empty() && edge_not_seen) {
                  bool contradicts = false;
                  for (const auto& prev_edge : prev_exited) {
                    if (exits_into.count({edge, prev_edge}) != 0) {
                      contradicts = true;
                      break;
                    }
                  }
                  if (!contradicts) {
                    auto& ps = pass_states[header];
                    ps.pcs = std::move(p_it->second.pcs);
                    ps.step = p_it->second.step;
                    ps.pcs[inst_key] = ++ps.step;
                    ps.last_pc = inst_key;
                    ps.last_taken_pc = inst_key;
                    ps.last_was_exit_guard = false;
                    auto& exited = seen_exit[header];
                    exited = std::move(p_it->second.seen_exit);
                    for (const auto& prev_edge : exited) {
                      record_exits_into(header, prev_edge, edge);
                      post_exit_pcs[prev_edge].insert(inst_key);
                    }
                    non_taken_counts[edge]++;
                    exited.push_back(edge);
                    pending_exits.erase(p_it);
                    wakeable_pending_exits.erase(header);
                  }
                }
              }
              continue;
            }
            // Wave started mid-loop before ever seeing `header`; open an
            // initial active pass so closing-branch fallthrough evidence is
            // preserved while post-retirement epilogue revisits remain ignored.
            header_seen_or_started.insert(header);
            auto& ps = pass_states[header];
            ps.last_pc = inst_key;
            ps.last_taken_pc = inst_key;
            ps.step = 1;
            ps.pcs[inst_key] = 1;
          }
          auto& exited = seen_exit[header];
          for (const auto& prev_edge : exited) {
            if (!(prev_edge == edge))
              record_exits_into(header, prev_edge, edge);
          }
          if (taken && *taken == edge) {
            pass_states.erase(header);
            pending_exits.erase(header);
            wakeable_pending_exits.erase(header);
          } else if (inst.category ==
                     ROCPROFILER_THREAD_TRACE_DECODER_INST_NEXT) {
            non_taken_counts[edge]++;
            if (std::find(exited.begin(), exited.end(), edge) == exited.end())
              exited.push_back(edge);
            // Falling through a closing branch of `header` transitions toward
            // an enclosing loop's closing branch rather than exiting `header`
            // into an epilogue; clear `last_was_exit_guard` so in-range scalar
            // work between the inner and outer latches keeps the pass active.
            if (auto ps_it = pass_states.find(header);
                ps_it != pass_states.end()) {
              ps_it->second.last_was_exit_guard = false;
            }
          }
        }
      }
    }

    if (wave_complete) {
      for (auto& [header, pe] : pending_exits)
        flush_pending_exit(header, pe, wave_end_exit_passes);
    }

    // For unordered pairs sharing a header where direct closing-branch exit
    // order (prev_edge -> edge.source_addr, closed transitively) observed
    // neither direction:
    //  1. Direct post-exit transition into an exclusive PC of the other edge's
    //     taken passes (e.g. an inner closing branch falling through into an
    //     outer exit guard PC that belongs only to the outer loop).
    //  2. Confirmed loop-exit pass (a pass leaving all edges of this header
    //     without taking a back-edge): compare each edge's last exclusive PC on
    //     the pass, identifying the edge whose exclusive exit guard ran last
    //     before exiting as outer even when an optional inner-body instruction
    //     also executed earlier on the final pass.
    //  3. Asymmetric closing-branch fallthrough (one closing branch executed
    //     non-taken while the other never did).
    //  4. For partial waves cut off before any exit (where two unconditional
    //     shared-header layouts can produce identical record sequences), fall
    //     back deterministically to back-edge source-address order, treating
    //     the higher-address out-of-line back-edge as inner.
    auto has_exclusive_pc = [&](const llvm::SmallDenseSet<PcKey, 16>& observed,
                                const BackEdge& target,
                                const BackEdge& excluded) {
      const auto it_t = taken_pass_pcs.find(target);
      if (it_t == taken_pass_pcs.end()) return false;
      const auto it_e = taken_pass_pcs.find(excluded);
      for (const PcKey& pc : observed) {
        if (it_t->second.count(pc) != 0 &&
            (it_e == taken_pass_pcs.end() || it_e->second.count(pc) == 0))
          return true;
      }
      return false;
    };

    auto close_transitively =
        [&](const HeaderKey& header,
            const llvm::SmallVector<BackEdge, 2>& edges) -> bool {
      const size_t n = edges.size();
      if (n < 3 || header_exits_into_count.lookup(header) < 2) return false;
      const size_t words = (n + 63u) / 64u;
      std::vector<uint64_t> ordered_bits(n * words, 0);
      std::vector<llvm::SmallVector<size_t, 2>> adj(n);
      size_t edge_count = 0;
      size_t missing_pairs = 0;
      for (size_t u = 0; u < n; ++u) {
        ordered_bits[u * words + (u >> 6)] |= uint64_t{1} << (u & 63u);
        for (size_t v = u + 1; v < n; ++v) {
          ++g_last_shared_header_pair_checks;
          const bool uv = exits_into.count({edges[u], edges[v]}) != 0;
          const bool vu = exits_into.count({edges[v], edges[u]}) != 0;
          if (uv) {
            adj[u].push_back(v);
            ++edge_count;
          }
          if (vu) {
            adj[v].push_back(u);
            ++edge_count;
          }
          if (uv || vu) {
            ordered_bits[u * words + (v >> 6)] |= uint64_t{1} << (v & 63u);
            ordered_bits[v * words + (u >> 6)] |= uint64_t{1} << (u & 63u);
          } else {
            ++missing_pairs;
          }
        }
      }
      if (missing_pairs == 0) return true;
      if (edge_count < 2) return false;

      std::vector<uint32_t> scc_id;
      const uint32_t num_sccs =
          condense_sccs(adj, scc_id, nullptr, g_last_transitive_visits);

      // Compute vertex-level reachability bitsets per SCC in reverse
      // topological order (su = 0 .. num_sccs - 1), sorting outgoing SCC edges
      // by decreasing SCC ID (topological order) so transitive shortcuts skip
      // redundant bitset ORs in O(1).
      std::vector<llvm::SmallVector<uint32_t, 1>> scc_members(num_sccs);
      for (size_t u = 0; u < n; ++u)
        scc_members[scc_id[u]].push_back(static_cast<uint32_t>(u));
      const size_t scc_words = (num_sccs + 63u) / 64u;
      std::vector<uint64_t> scc_reach(num_sccs * scc_words, 0);
      std::vector<uint64_t> vert_reach(num_sccs * words, 0);
      std::vector<uint32_t> seen_mark(num_sccs, ~0u);
      llvm::SmallVector<uint32_t, 8> scc_out;
      for (uint32_t su = 0; su < num_sccs; ++su) {
        uint64_t* srow = scc_reach.data() + static_cast<size_t>(su) * scc_words;
        uint64_t* vrow = vert_reach.data() + static_cast<size_t>(su) * words;
        for (uint32_t u : scc_members[su])
          vrow[u >> 6] |= uint64_t{1} << (u & 63u);
        scc_out.clear();
        for (uint32_t u : scc_members[su]) {
          for (size_t w : adj[u]) {
            const uint32_t sw = scc_id[w];
            if (su != sw && seen_mark[sw] != su) {
              seen_mark[sw] = su;
              scc_out.push_back(sw);
            }
          }
        }
        std::sort(scc_out.begin(), scc_out.end(), std::greater<uint32_t>());
        for (uint32_t sw : scc_out) {
          ++g_last_transitive_visits;
          if ((srow[sw >> 6] & (uint64_t{1} << (sw & 63u))) != 0) continue;
          srow[sw >> 6] |= uint64_t{1} << (sw & 63u);
          const uint64_t* sw_srow =
              scc_reach.data() + static_cast<size_t>(sw) * scc_words;
          for (size_t k = 0; k < scc_words; ++k) srow[k] |= sw_srow[k];
          const uint64_t* sw_vrow =
              vert_reach.data() + static_cast<size_t>(sw) * words;
          for (size_t k = 0; k < words; ++k) vrow[k] |= sw_vrow[k];
        }
      }

      for (size_t src = 0; src < n; ++src) {
        const uint64_t* vrow =
            vert_reach.data() + static_cast<size_t>(scc_id[src]) * words;
        const uint64_t* orow = ordered_bits.data() + src * words;
        for (size_t k = 0; k < words; ++k) {
          uint64_t cand = vrow[k] & ~orow[k];
          while (cand != 0) {
            const unsigned bit = static_cast<unsigned>(__builtin_ctzll(cand));
            cand &= cand - 1u;
            const size_t dst = (k << 6) + bit;
            if (exits_into.count({edges[dst], edges[src]}) == 0) {
              record_exits_into(header, edges[src], edges[dst]);
              ordered_bits[src * words + (dst >> 6)] |= uint64_t{1}
                                                        << (dst & 63u);
              ordered_bits[dst * words + (src >> 6)] |= uint64_t{1}
                                                        << (src & 63u);
              --missing_pairs;
            }
          }
        }
      }
      return missing_pairs == 0;
    };

    for (const HeaderKey& header : shared_headers) {
      const auto& edges = edges_by_header[header];
      if (close_transitively(header, edges)) continue;

      bool any_post_exit = false;
      bool any_non_taken = false;
      for (const auto& edge : edges) {
        if (post_exit_pcs.count(edge) != 0) any_post_exit = true;
        if (non_taken_counts.lookup(edge) > 0) any_non_taken = true;
      }
      const auto reentry_it = reentry_exit_passes.find(header);
      const bool has_reentry_passes = reentry_it != reentry_exit_passes.end() &&
                                      !reentry_it->second.empty();
      const auto wave_end_it = wave_end_exit_passes.find(header);
      const bool has_wave_end_passes =
          wave_end_it != wave_end_exit_passes.end() &&
          !wave_end_it->second.empty();
      if (!any_post_exit && !has_reentry_passes && !has_wave_end_passes &&
          !any_non_taken)
        continue;

      // Tier 1b: post-exit PCs after ea/eb non-taken into exclusive PC.
      if (any_post_exit) {
        bool added_1b = false;
        for (size_t a = 0; a < edges.size(); ++a) {
          for (size_t b = a + 1; b < edges.size(); ++b) {
            ++g_last_shared_header_pair_checks;
            const BackEdge& ea = edges[a];
            const BackEdge& eb = edges[b];
            if (exits_into.count({ea, eb}) != 0 ||
                exits_into.count({eb, ea}) != 0)
              continue;
            const auto post_a = post_exit_pcs.find(ea);
            const auto post_b = post_exit_pcs.find(eb);
            const bool a_exits_to_b = post_a != post_exit_pcs.end() &&
                                      has_exclusive_pc(post_a->second, eb, ea);
            const bool b_exits_to_a = post_b != post_exit_pcs.end() &&
                                      has_exclusive_pc(post_b->second, ea, eb);
            if (a_exits_to_b && !b_exits_to_a) {
              record_exits_into(header, ea, eb);
              added_1b = true;
            } else if (b_exits_to_a && !a_exits_to_b) {
              record_exits_into(header, eb, ea);
              added_1b = true;
            }
          }
        }
        if (added_1b) close_transitively(header, edges);
      }

      // Tier 2a: confirmed exit-pass last exclusive PC. Evaluate passes
      // confirmed by an observed header re-entry ahead of wave-end pending
      // exits so an incomplete cutoff on an unseen path cannot overturn
      // nesting already established by an earlier completed invocation.
      auto apply_exit_pass_tier =
          [&](const llvm::SmallVector<ExitPassOrder, 2>& passes) {
            bool added = false;
            for (size_t a = 0; a < edges.size(); ++a) {
              for (size_t b = a + 1; b < edges.size(); ++b) {
                ++g_last_shared_header_pair_checks;
                const BackEdge& ea = edges[a];
                const BackEdge& eb = edges[b];
                if (exits_into.count({ea, eb}) != 0 ||
                    exits_into.count({eb, ea}) != 0)
                  continue;
                const auto it_a = taken_pass_pcs.find(ea);
                const auto it_b = taken_pass_pcs.find(eb);
                bool a_before_b = false;
                bool b_before_a = false;
                for (const auto& pass : passes) {
                  uint32_t last_a = 0;
                  uint32_t last_b = 0;
                  for (const auto& [pc, step] : pass) {
                    const bool in_a = it_a != taken_pass_pcs.end() &&
                                      it_a->second.count(pc) != 0;
                    const bool in_b = it_b != taken_pass_pcs.end() &&
                                      it_b->second.count(pc) != 0;
                    if (in_a && !in_b && step > last_a) last_a = step;
                    if (in_b && !in_a && step > last_b) last_b = step;
                  }
                  if (last_b > last_a) a_before_b = true;
                  if (last_a > last_b) b_before_a = true;
                }
                if (a_before_b && !b_before_a) {
                  record_exits_into(header, ea, eb);
                  added = true;
                } else if (b_before_a && !a_before_b) {
                  record_exits_into(header, eb, ea);
                  added = true;
                }
              }
            }
            if (added) close_transitively(header, edges);
          };
      if (has_reentry_passes) apply_exit_pass_tier(reentry_it->second);
      if (has_wave_end_passes) apply_exit_pass_tier(wave_end_it->second);

      // Tier 2b: asymmetric closing-branch non-taken.
      if (any_non_taken) {
        bool added_2b = false;
        for (size_t a = 0; a < edges.size(); ++a) {
          for (size_t b = a + 1; b < edges.size(); ++b) {
            ++g_last_shared_header_pair_checks;
            const BackEdge& ea = edges[a];
            const BackEdge& eb = edges[b];
            if (exits_into.count({ea, eb}) != 0 ||
                exits_into.count({eb, ea}) != 0)
              continue;
            const uint64_t nta = non_taken_counts.lookup(ea);
            const uint64_t ntb = non_taken_counts.lookup(eb);
            if (nta == 0 && ntb > 0) {
              record_exits_into(header, ea, eb);
              added_2b = true;
            } else if (ntb == 0 && nta > 0) {
              record_exits_into(header, eb, ea);
              added_2b = true;
            }
          }
        }
        if (added_2b) close_transitively(header, edges);
      }
    }
  }

  // The pass in progress through each loop's body. Re-entry at a confirmed
  // invocation boundary closes the pending pass after a loop exits.
  using PassPcKey = std::pair<uint64_t, uint64_t>;
  using EntryEdgeKey = std::pair<PassPcKey, uint64_t>;
  struct ActivePass {
    LoopStats stats;
    bool prev_in_body = false;
    bool prev_at_closing_branch = false;
    bool saw_rotated_entry = false;
    std::optional<uint64_t> rotated_entry;
    std::vector<size_t> rotated_reentries;
    size_t next_rotated_reentry = 0;
  };
  llvm::DenseMap<BackEdge, ActivePass> active_iters;
  for (const auto& [edge, _] : loop_map) active_iters[edge] = ActivePass{};

  // An observed transition from outside the loop to its header rules out
  // rotated-entry discovery for that loop. Probe the first contiguous pass
  // backward from its taken back-edge to find the usual header entry cheaply.
  auto has_header_entry = [&](const BackEdge& edge) {
    size_t first_in_body = first_back_edge_index.lookup(edge);
    for (size_t i = first_in_body; i > 0;) {
      const auto& prev = wave.instructions_array[--i];
      ++g_last_entry_discovery_visits;
      if (is_context_save(prev)) continue;
      if (is_null_pc(prev)) return false;
      if (edge.contains(prev.pc)) {
        first_in_body = i;
        continue;
      }
      if (wave.instructions_array[first_in_body].pc.address != edge.target_addr)
        return false;
      const auto taken = back_edge_at(i);
      return !taken || !is_exits_into(*taken, edge);
    }
    return false;
  };

  struct Excursion {
    size_t last_in_body;
    size_t first_outside;
  };
  struct EntryObservation {
    EntryEdgeKey entry;
    size_t index;
    std::optional<Excursion> excursion;
  };
  struct EntryDiscovery {
    BackEdge edge;
    bool seen_any = false;
    bool in_body = false;
    bool prev_at_closing_branch = false;
    bool has_external_header_entry = false;
    std::optional<EntryEdgeKey> initial_entry;
    std::optional<Excursion> excursion;
    llvm::SmallDenseSet<uint64_t, 8> pass_seen_addrs;
    llvm::SmallDenseSet<PassPcKey, 8> candidate_preds;
    llvm::SmallDenseSet<PassPcKey, 8> terminal_preds;
    std::vector<EntryObservation> observations;
  };
  std::vector<EntryDiscovery> discovery;
  for (const auto& [edge, _] : loop_map) {
    if (edge.source_addr != edge.target_addr && !has_header_entry(edge)) {
      auto& candidate = discovery.emplace_back();
      candidate.edge = edge;
    }
  }

  if (!discovery.empty()) {
    auto pc_at = [&wave](size_t i) -> PassPcKey {
      const auto& pc = wave.instructions_array[i].pc;
      return {pc.code_object_id, pc.address};
    };
    auto diverges_at_conditional_branch = [&](const EntryObservation& obs,
                                              const Excursion& terminal) {
      size_t candidate = obs.excursion->first_outside;
      size_t final_exit = terminal.first_outside;
      // Compare the shared prefix up to this re-entry. A change from JUMP to
      // NEXT at the first divergence identifies a conditional detour. A
      // return to a different caller address retains its transfer category.
      while (candidate < obs.index) {
        const size_t candidate_next = successor_index_after(candidate);
        const size_t final_next = successor_index_after(final_exit);
        if (final_next >= wave.instructions_size ||
            is_null_pc(wave.instructions_array[candidate_next]) ||
            is_null_pc(wave.instructions_array[final_next]))
          return false;
        if (pc_at(candidate_next) != pc_at(final_next)) {
          const auto a = wave.instructions_array[candidate].category;
          const auto b = wave.instructions_array[final_exit].category;
          constexpr auto kJump = ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP;
          constexpr auto kNext = ROCPROFILER_THREAD_TRACE_DECODER_INST_NEXT;
          return (a == kJump && b == kNext) || (a == kNext && b == kJump);
        }
        candidate = candidate_next;
        final_exit = final_next;
      }
      return false;
    };

    std::optional<BackEdge> scan_prev_taken;
    std::optional<rocprofiler_thread_trace_decoder_pc_t> scan_last_jump;
    std::optional<size_t> scan_prev_index;
    bool scan_in_null_gap = false;

    for (size_t i = 0; i < wave.instructions_size; ++i) {
      const auto& inst = wave.instructions_array[i];
      if (is_context_save(inst)) continue;
      if (is_null_pc(inst)) {
        for (auto& d : discovery) {
          ++g_last_entry_discovery_visits;
          if (d.prev_at_closing_branch) d.in_body = false;
        }
        scan_prev_taken.reset();
        scan_prev_index.reset();
        scan_in_null_gap = true;
        continue;
      }
      if (scan_in_null_gap) {
        if (scan_last_jump &&
            scan_last_jump->code_object_id == inst.pc.code_object_id &&
            inst.pc.address <= scan_last_jump->address) {
          BackEdge candidate{scan_last_jump->code_object_id,
                             scan_last_jump->address, inst.pc.address};
          if (loop_map.count(candidate)) scan_prev_taken = candidate;
        }
        scan_in_null_gap = false;
      }
      auto taken_back_edge = back_edge_at(i);
      const auto prev_pc = scan_prev_index
                               ? std::optional{pc_at(*scan_prev_index)}
                               : std::nullopt;

      for (auto& d : discovery) {
        ++g_last_entry_discovery_visits;
        if (d.has_external_header_entry) continue;
        if (!d.edge.contains(inst.pc)) {
          if (d.in_body) {
            d.in_body = false;
            d.prev_at_closing_branch = false;
            d.terminal_preds.clear();
            d.excursion = scan_prev_index
                              ? std::optional{Excursion{*scan_prev_index, i}}
                              : std::nullopt;
          } else if (d.excursion && prev_pc &&
                     d.candidate_preds.count(*prev_pc)) {
            d.terminal_preds.insert(*prev_pc);
          }
          continue;
        }

        const bool from_inner_back_edge =
            scan_prev_taken && is_exits_into(*scan_prev_taken, d.edge);
        const bool from_outer_back_edge =
            scan_prev_taken && is_exits_into(d.edge, *scan_prev_taken);

        if (inst.pc.address == d.edge.target_addr) {
          if (!d.in_body && prev_pc && !from_inner_back_edge) {
            d.has_external_header_entry = true;
            continue;
          }
          if (!d.in_body || from_outer_back_edge) d.pass_seen_addrs.clear();
        } else if (!d.in_body && prev_pc && !from_inner_back_edge) {
          if (!d.seen_any) {
            d.initial_entry = EntryEdgeKey{*prev_pc, inst.pc.address};
          } else if (d.pass_seen_addrs.count(inst.pc.address)) {
            d.observations.push_back(
                {{*prev_pc, inst.pc.address}, i, d.excursion});
            d.candidate_preds.insert(*prev_pc);
          }
        }

        d.seen_any = true;
        d.in_body = true;
        d.excursion.reset();
        const bool took_edge = taken_back_edge && *taken_back_edge == d.edge;
        d.prev_at_closing_branch =
            !took_edge && inst.pc.address == d.edge.source_addr;
        if (took_edge)
          d.pass_seen_addrs.clear();
        else
          d.pass_seen_addrs.insert(inst.pc.address);
      }

      scan_prev_taken = taken_back_edge;
      scan_prev_index = i;
      if (inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP)
        scan_last_jump = inst.pc;
      else
        scan_last_jump.reset();
    }

    for (const auto& d : discovery) {
      if (d.has_external_header_entry || d.observations.empty()) continue;

      auto& active = active_iters[d.edge];
      const bool cut_off_before_entry =
          !wave_complete && d.initial_entry &&
          !d.pass_seen_addrs.count(d.initial_entry->second);
      if (!d.excursion || cut_off_before_entry) {
        // A partial capture can end during a helper excursion before the
        // current pass reaches the rotated entry. Earlier observations of the
        // initial entry edge still establish those invocation boundaries.
        auto first = d.observations.begin();
        if (d.initial_entry) {
          const auto initial = std::find_if(
              first, d.observations.end(), [&](const EntryObservation& obs) {
                return obs.entry == *d.initial_entry;
              });
          if (initial != d.observations.end()) {
            first = initial;
          } else if (d.excursion) {
            continue;
          }
        }
        active.rotated_entry = first->entry.second;
        for (const auto& obs : d.observations) {
          if (obs.entry == first->entry)
            active.rotated_reentries.push_back(obs.index);
        }
        continue;
      }

      const PassPcKey exit_from = pc_at(d.excursion->last_in_body);
      const PassPcKey exit_to = pc_at(d.excursion->first_outside);
      for (const auto& obs : d.observations) {
        if (!obs.excursion || pc_at(obs.excursion->last_in_body) != exit_from ||
            pc_at(obs.excursion->first_outside) != exit_to ||
            d.terminal_preds.count(obs.entry.first) ||
            diverges_at_conditional_branch(obs, *d.excursion))
          continue;
        if (!active.rotated_entry) active.rotated_entry = obs.entry.second;
        if (active.rotated_entry == obs.entry.second)
          active.rotated_reentries.push_back(obs.index);
      }
    }
  }

  auto flush = [&loop_map](const BackEdge& edge, ActivePass& active) {
    if (active.stats.total_inst_count == 0) return;
    active.stats.iteration_count = 1;
    loop_map[edge] += active.stats;
    active.stats = LoopStats{};
    active.saw_rotated_entry = false;
  };

  // Pass 2: accumulate stats, flushing on each loop pass boundary.
  int64_t last_time = wave.begin_time;
  std::optional<BackEdge> prev_taken_back_edge;
  std::optional<rocprofiler_thread_trace_decoder_pc_t> last_jump_pc;
  bool in_null_gap = false;

  for (size_t i = 0; i < wave.instructions_size; i++) {
    const auto& inst = wave.instructions_array[i];
    if (is_context_save(inst)) continue;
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

    uint64_t idle = compute_idle_cycles(inst, last_time);
    if (in_null_gap) {
      // Recover an already discovered back-edge across an unattributed gap
      // so an enclosing shared-header loop keeps its pending pass.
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
        // keeps the pass intact unless execution re-enters a non-header-entered
        // loop via its observed or recovered invocation-entry edge.
        active.prev_in_body = false;
        active.prev_at_closing_branch = false;
        continue;
      }

      // Re-entering the loop header (or a non-header-entered loop's observed
      // or recovered invocation-entry edge) from outside, or re-entering from
      // an enclosing shared-header outer back-edge, closes the pending pass
      // before counting the new invocation. Suppress this flush when the jump
      // came from an inner loop's back-edge laid out after this loop's closing
      // branch.
      const bool from_inner_back_edge =
          prev_taken_back_edge && is_exits_into(*prev_taken_back_edge, edge);
      const bool from_outer_back_edge =
          prev_taken_back_edge && is_exits_into(edge, *prev_taken_back_edge);
      const bool reentered_nonheader_entry =
          active.next_rotated_reentry < active.rotated_reentries.size() &&
          active.rotated_reentries[active.next_rotated_reentry] == i;
      if (reentered_nonheader_entry) ++active.next_rotated_reentry;
      const bool new_invocation_entry =
          !active.prev_in_body && !from_inner_back_edge &&
          (inst.pc.address == edge.target_addr ||
           (reentered_nonheader_entry && active.saw_rotated_entry));
      if (active.stats.total_inst_count > 0 &&
          (new_invocation_entry ||
           (inst.pc.address == edge.target_addr && from_outer_back_edge))) {
        flush(edge, active);
      }

      active.stats.total_inst_count++;
      active.stats.total_duration += duration_cycles(inst);
      active.stats.total_stall += inst.stall;
      active.stats.total_idle += idle;
      active.saw_rotated_entry |= active.rotated_entry == inst.pc.address;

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
