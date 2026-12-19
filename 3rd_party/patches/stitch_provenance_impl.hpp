// Tracked C++17 implementation of the provenance-instrumented AMDGPU
// stitcher (spliced into the build-tree copy of pinned stitch.cpp after
// SHA-256 verification by apply_stitch_provenance.cmake).

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <set>
#include <unordered_set>
#include "stitch_provenance.h"

extern "C" {
static thread_local my_rocperf_tool_stitch_provenance_observer_t
    g_my_rocperf_tool_stitch_observer{nullptr, nullptr, nullptr};
static thread_local my_rocperf_tool_stitch_estimated_wait_observer_t
    g_my_rocperf_tool_estimated_wait_observer{nullptr, nullptr, nullptr};
static thread_local uint64_t g_my_rocperf_tool_wait_lookahead_steps = 0;
static thread_local uint64_t g_my_rocperf_tool_wait_bound_steps = 0;
static thread_local uint64_t g_my_rocperf_tool_barrier_dedup_checks = 0;
static thread_local uint64_t g_my_rocperf_tool_gfx9_align_states = 0;

my_rocperf_tool_stitch_provenance_observer_t
my_rocperf_tool_set_stitch_provenance_observer(
    my_rocperf_tool_stitch_provenance_observer_t observer) {
  auto prev = g_my_rocperf_tool_stitch_observer;
  g_my_rocperf_tool_stitch_observer = observer;
  return prev;
}

my_rocperf_tool_stitch_estimated_wait_observer_t
my_rocperf_tool_set_stitch_estimated_wait_observer(
    my_rocperf_tool_stitch_estimated_wait_observer_t observer) {
  auto prev = g_my_rocperf_tool_estimated_wait_observer;
  g_my_rocperf_tool_estimated_wait_observer = observer;
  return prev;
}

uint64_t my_rocperf_tool_last_stitch_wait_lookahead_steps(void) {
  return g_my_rocperf_tool_wait_lookahead_steps;
}

uint64_t my_rocperf_tool_last_stitch_wait_bound_steps(void) {
  return g_my_rocperf_tool_wait_bound_steps;
}

uint64_t my_rocperf_tool_last_stitch_barrier_dedup_checks(void) {
  return g_my_rocperf_tool_barrier_dedup_checks;
}

uint64_t my_rocperf_tool_last_stitch_gfx9_align_states(void) {
  return g_my_rocperf_tool_gfx9_align_states;
}
}

namespace {
inline void notify_stitch_wave_begin(int is_complete) {
  if (g_my_rocperf_tool_stitch_observer.on_wave_begin)
    g_my_rocperf_tool_stitch_observer.on_wave_begin(
        is_complete, g_my_rocperf_tool_stitch_observer.userdata);
}

inline void notify_stitch_required_failure(pcinfo_t pc) {
  if (g_my_rocperf_tool_stitch_observer.on_required_failure)
    g_my_rocperf_tool_stitch_observer.on_required_failure(
        pc, g_my_rocperf_tool_stitch_observer.userdata);
}

inline void notify_stitch_estimated_wait_split(const pcinfo_t* pcs,
                                               size_t count,
                                               int64_t total_cycles) {
  if (g_my_rocperf_tool_estimated_wait_observer.on_estimated_split)
    g_my_rocperf_tool_estimated_wait_observer.on_estimated_split(
        pcs, count, total_cycles,
        g_my_rocperf_tool_estimated_wait_observer.userdata);
}

inline void notify_stitch_ambiguous_wait(const pcinfo_t* pcs, size_t count) {
  if (g_my_rocperf_tool_estimated_wait_observer.on_ambiguous_wait)
    g_my_rocperf_tool_estimated_wait_observer.on_ambiguous_wait(
        pcs, count, g_my_rocperf_tool_estimated_wait_observer.userdata);
}

inline bool is_skipped_category(InstCategory cat) {
  return cat == InstCategory::DONT_KNOW || cat == InstCategory::SKIP;
}

inline bool is_opt_wait_line(const assemblyLinePtr& cur) {
  return cur && cur->cat == InstCategory::IMMED &&
         cur->line.find("s_barrier_wait") == 0;
}

inline bool can_emit_msg_line(const assemblyLinePtr& cur) {
  if (!cur || cur->cat != InstCategory::IMMED) return false;
  const auto& s = cur->line;
  if (s.find("s_barrier_wait") == 0) return false;
  return s.find("s_endpgm") == 0 || s.find("s_sendmsg") == 0 ||
         s.find("s_ttrace") == 0 || s.find("s_barrier") == 0 ||
         s.find("s_wakeup_barrier") == 0;
}

inline bool is_direct_call_line(const assemblyLinePtr& cur) {
  return cur && cur->line.find("s_call") == 0 && bValid(cur->to_line);
}

inline bool is_indirect_transfer_line(const assemblyLinePtr& cur,
                                      int inst2cat) {
  if (!cur) return false;
  if (cur->cat == InstCategory::BRANCH && inst2cat == WaveInstCategory::JUMP &&
      !bValid(cur->to_line))
    return true;
  const auto& s = cur->line;
  if (s.find("s_call") == 0) return !bValid(cur->to_line);
  return s.find("s_setpc") == 0 || s.find("s_set_pc") == 0 ||
         s.find("s_swappc") == 0 || s.find("s_swap_pc") == 0 ||
         s.find("s_rfe") == 0;
}
}  // namespace

namespace {

struct StitchWavePatched {
  static std::pair<size_t, barrier_list_t> run(
      WaveDataInternal& wave, const std::unique_ptr<PCTranslator>& pctranslator,
      uint64_t gfxip) {
    auto& insts = wave.instructions;

    int num_failed_stitches = 0;
    int inst_index = 0;
    int skipped_stitchs = 0;
    int skipped_immed = 0;
    int pc_info_index = 0;

    assemblyLinePtr line = nullptr;
    assemblyLinePtr next = nullptr;
    std::optional<pcinfo_t> next_failed_pc;
    bool in_mismatch_scan = false;
    std::optional<int> first_trap_index;
    bool prev_was_indirect_transfer = false;
    bool prev_was_direct_call = false;

    barrier_list_t barrier_gap{};
    struct WaitLookKey {
      size_t idx;
      uint64_t coid;
      uint64_t addr;
      bool check_anchor;
      bool operator==(const WaitLookKey& o) const {
        return idx == o.idx && coid == o.coid && addr == o.addr &&
               check_anchor == o.check_anchor;
      }
    };
    struct WaitLookKeyHash {
      size_t operator()(const WaitLookKey& s) const noexcept {
        size_t h = std::hash<size_t>{}(s.idx);
        h ^= std::hash<uint64_t>{}(s.coid) + 0x9e3779b97f4a7c15ULL + (h << 6) +
             (h >> 2);
        h ^= std::hash<uint64_t>{}(s.addr) + 0x9e3779b97f4a7c15ULL + (h << 6) +
             (h >> 2);
        h ^= std::hash<bool>{}(s.check_anchor) + 0x9e3779b97f4a7c15ULL +
             (h << 6) + (h >> 2);
        return h;
      }
    };
    // Wave-scoped memoization for gfx12 barrier-wait lookahead: 0=active,
    // 1=false, 2=true.
    std::unordered_map<WaitLookKey, uint8_t, WaitLookKeyHash>
        wait_lookahead_memo;
    std::unordered_map<WaitLookKey, uint8_t, WaitLookKeyHash> gfx9_align_memo;
    g_my_rocperf_tool_wait_lookahead_steps = 0;
    g_my_rocperf_tool_wait_bound_steps = 0;
    g_my_rocperf_tool_barrier_dedup_checks = 0;
    g_my_rocperf_tool_gfx9_align_states = 0;
    struct ImmedChainInfo {
      assemblyLinePtr end_la;
      uint64_t chain_id = 0;
      size_t min_req = 0;
      size_t max_opt = 0;
    };
    uint64_t next_immed_chain_id = 1;
    struct RunEndKey {
      uint64_t coid;
      uint64_t addr;
      size_t end_idx;
      bool operator==(const RunEndKey& o) const {
        return coid == o.coid && addr == o.addr && end_idx == o.end_idx;
      }
    };
    struct RunEndKeyHash {
      size_t operator()(const RunEndKey& k) const noexcept {
        size_t h = std::hash<uint64_t>{}(k.coid);
        h ^= std::hash<uint64_t>{}(k.addr) + 0x9e3779b97f4a7c15ULL + (h << 6) +
             (h >> 2);
        h ^= std::hash<size_t>{}(k.end_idx) + 0x9e3779b97f4a7c15ULL + (h << 6) +
             (h >> 2);
        return h;
      }
    };
    struct RunEndCache {
      std::map<size_t, size_t> checked;
      std::set<size_t> true_ranks;

      bool has_true_in(size_t lo, size_t hi) const {
        auto it = true_ranks.lower_bound(lo);
        return it != true_ranks.end() && *it <= hi;
      }

      std::optional<size_t> next_unchecked(size_t lo, size_t hi) const {
        if (lo > hi) return std::nullopt;
        auto it = checked.upper_bound(hi);
        if (it != checked.begin()) {
          --it;
          if (it->second >= hi) {
            if (it->first <= lo) return std::nullopt;
            return it->first - 1;
          }
        }
        return hi;
      }

      void mark_checked(size_t r, bool is_true) {
        if (is_true) true_ranks.insert(r);
        size_t L = r;
        size_t R = r;
        auto it = checked.upper_bound(r);
        if (it != checked.begin()) {
          auto prev = std::prev(it);
          if (prev->second >= r) return;
          if (prev->second + 1 == r) {
            L = prev->first;
            checked.erase(prev);
          }
        }
        if (it != checked.end() && it->first == R + 1) {
          R = it->second;
          checked.erase(it);
        }
        checked.emplace(L, R);
      }
    };
    std::unordered_map<pcinfo_t, ImmedChainInfo> immed_chain_cache;
    std::unordered_map<RunEndKey, RunEndCache, RunEndKeyHash> run_end_cache;
    struct Gfx12TokenCounts {
      uint32_t min_tok = 0;
      uint32_t max_tok = 0;
      std::array<uint32_t, 8> max_cat{};

      void add_instruction(size_t category) {
        ++min_tok;
        ++max_tok;
        ++max_cat[category];
      }

      void add(const Gfx12TokenCounts& whole,
               const Gfx12TokenCounts* suffix = nullptr) {
        min_tok += whole.min_tok - (suffix ? suffix->min_tok : 0);
        max_tok += whole.max_tok - (suffix ? suffix->max_tok : 0);
        for (size_t c = 0; c < max_cat.size(); ++c)
          max_cat[c] += whole.max_cat[c] - (suffix ? suffix->max_cat[c] : 0);
      }
    };
    struct Gfx12BoundVals {
      bool bounded = false;
      bool require_min_tok = false;
      Gfx12TokenCounts counts;
    };
    enum class Gfx12TermKind : uint8_t {
      kNull,
      kEndpgm,
      kBranch,
      kDirectCall,
      kIndirectXfer,
      kUnbounded,
    };
    struct Gfx12StaticSeg {
      uint64_t seg_id = 0;
      uint32_t dist_to_term = 0;
      Gfx12TermKind term_kind = Gfx12TermKind::kNull;
      assemblyLinePtr term_la = nullptr;
      Gfx12TokenCounts to_term;
      std::optional<pcinfo_t> prev_pc;
    };
    struct Gfx12CallSuffix {
      Gfx12TermKind term_kind = Gfx12TermKind::kUnbounded;
      Gfx12TokenCounts counts;
    };
    uint64_t next_gfx12_seg_id = 1;
    std::unordered_map<pcinfo_t, Gfx12StaticSeg> gfx12_static_seg_cache;
    std::unordered_map<pcinfo_t, Gfx12CallSuffix> gfx12_call_suffix_cache;
    std::unordered_map<pcinfo_t, assemblyLinePtr> gfx12_anchor_cache;
    std::unordered_map<size_t, pcinfo_t> gfx12_filled_pc_infos;
    bool immed_index_built = false;
    std::vector<uint8_t> gfx12_has_pc;
    std::vector<size_t> immed_next_stop;
    std::vector<size_t> immed_rank;
    std::vector<size_t> immed_idx_of_rank;
    std::vector<size_t> gfx12_next_cfg_stop;
    std::vector<size_t> gfx12_prev_non_trap;
    std::vector<uint32_t> gfx12_non_trap_prefix;
    std::vector<std::array<uint32_t, 8>> gfx12_cat_prefix;
    struct AmbiguousSpanKey {
      uint64_t chain_id;
      size_t end_idx;
      bool operator==(const AmbiguousSpanKey& o) const {
        return chain_id == o.chain_id && end_idx == o.end_idx;
      }
    };
    struct AmbiguousSpanKeyHash {
      size_t operator()(const AmbiguousSpanKey& k) const noexcept {
        size_t h = std::hash<uint64_t>{}(k.chain_id);
        h ^= std::hash<size_t>{}(k.end_idx) + 0x9e3779b97f4a7c15ULL + (h << 6) +
             (h >> 2);
        return h;
      }
    };
    struct AmbiguousRangeKey {
      uint64_t start_co;
      uint64_t start_addr;
      uint64_t stop_co;
      uint64_t stop_addr;
      bool has_stop;
      bool operator==(const AmbiguousRangeKey& o) const {
        return start_co == o.start_co && start_addr == o.start_addr &&
               stop_co == o.stop_co && stop_addr == o.stop_addr &&
               has_stop == o.has_stop;
      }
    };
    struct AmbiguousRangeKeyHash {
      size_t operator()(const AmbiguousRangeKey& k) const noexcept {
        size_t h = std::hash<uint64_t>{}(k.start_co);
        h ^= std::hash<uint64_t>{}(k.start_addr) + 0x9e3779b97f4a7c15ULL +
             (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(k.stop_co) + 0x9e3779b97f4a7c15ULL +
             (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(k.stop_addr) + 0x9e3779b97f4a7c15ULL +
             (h << 6) + (h >> 2);
        h ^= std::hash<bool>{}(k.has_stop) + 0x9e3779b97f4a7c15ULL + (h << 6) +
             (h >> 2);
        return h;
      }
    };
    std::unordered_set<AmbiguousSpanKey, AmbiguousSpanKeyHash>
        reported_ambiguous_spans;
    std::unordered_set<AmbiguousRangeKey, AmbiguousRangeKeyHash>
        reported_ambiguous_ranges;
    struct Gfx9BarrierChainInfo {
      assemblyLinePtr end_la;
      uint64_t chain_id = 0;
      size_t count = 0;
    };
    uint64_t next_gfx9_barrier_chain_id = 1;
    std::unordered_map<pcinfo_t, Gfx9BarrierChainInfo> gfx9_barrier_chain_cache;
    std::unordered_map<RunEndKey, std::pair<size_t, size_t>, RunEndKeyHash>
        gfx9_bwd_bounds_cache;
    std::unordered_map<RunEndKey, RunEndCache, RunEndKeyHash>
        gfx9_run_end_cache;
    std::unordered_set<RunEndKey, RunEndKeyHash> reported_gfx9_ambiguous_spans;
    std::unordered_set<AmbiguousRangeKey, AmbiguousRangeKeyHash>
        reported_gfx9_ambiguous_ranges;
    bool gfx9_index_built = false;
    std::vector<uint8_t> gfx9_has_pc;
    std::vector<size_t> gfx9_next_stop;
    std::vector<size_t> gfx9_next_cfg_stop;
    std::vector<size_t> gfx9_tok_rank;
    std::vector<size_t> gfx9_tok_idx_of_rank;
    std::vector<size_t> gfx9_pair_starts;
    std::vector<size_t> gfx9_next_immed_rank;
    std::vector<size_t> gfx9_prev_immed_rank;

    auto explicit_pc_at = [&](int idx) -> std::optional<pcinfo_t> {
      if (bValid(insts.at(idx).pc)) return insts.at(idx).pc;
      const size_t uidx = static_cast<size_t>(idx);
      auto it = std::lower_bound(
          wave.pc_infos.begin() + pc_info_index, wave.pc_infos.end(), uidx,
          [](const std::pair<size_t, pcinfo_t>& entry, size_t target) {
            return entry.first < target;
          });
      for (; it != wave.pc_infos.end() && it->first == uidx; ++it)
        if (bValid(it->second)) return it->second;
      return std::nullopt;
    };

    auto has_any_explicit_pc = [&](int idx) -> bool {
      if (bValid(insts.at(idx).pc)) return true;
      const size_t uidx = static_cast<size_t>(idx);
      auto it = std::lower_bound(
          wave.pc_infos.begin() + pc_info_index, wave.pc_infos.end(), uidx,
          [](const std::pair<size_t, pcinfo_t>& entry, size_t target) {
            return entry.first < target;
          });
      return it != wave.pc_infos.end() && it->first == uidx;
    };

    auto successor_needs_target = [&](int idx) -> bool {
      while (idx < static_cast<int>(insts.size()) &&
             insts.at(idx).category == WaveInstCategory::TRAP)
        idx++;
      if (idx >= static_cast<int>(insts.size())) return false;
      if (insts.at(idx).category == WaveInstCategory::WAVE_NOT_FINISHED)
        return false;
      return !has_any_explicit_pc(idx);
    };

    auto successor_needs_direct_call_target = [&](int idx) -> bool {
      while (idx < static_cast<int>(insts.size()) &&
             insts.at(idx).category == WaveInstCategory::TRAP)
        idx++;
      if (idx >= static_cast<int>(insts.size())) return false;
      if (insts.at(idx).category == WaveInstCategory::WAVE_NOT_FINISHED)
        return false;
      return !explicit_pc_at(idx).has_value();
    };

    auto next_code_safe = [&](const assemblyLinePtr& cur,
                              bool taken_branch) -> assemblyLinePtr {
      try {
        if (taken_branch) return pctranslator->jump(*cur);
        auto nxt = pctranslator->getcode(cur->next);
        if (nxt && nxt->addr.code_object_id == cur->addr.code_object_id &&
            nxt->addr.address == cur->addr.address)
          return nullptr;
        return nxt;
      } catch (...) {
        return nullptr;
      }
    };

    auto resolve_gfx12_anchor = [&](pcinfo_t pc) -> assemblyLinePtr {
      std::vector<assemblyLinePtr*> skipped;
      assemblyLinePtr target;
      for (;;) {
        auto [it, inserted] = gfx12_anchor_cache.try_emplace(pc);
        if (!inserted) {
          target = it->second;
          break;
        }
        try {
          target = pctranslator->getcode(pc);
        } catch (...) {
          target = nullptr;
        }
        if (!target || !is_skipped_category(target->cat)) {
          it->second = target;
          break;
        }
        ++g_my_rocperf_tool_wait_bound_steps;
        // The null entry also terminates cycles through skipped instructions.
        skipped.push_back(&it->second);
        pc = target->next;
      }
      for (auto* entry : skipped) *entry = target;
      return target;
    };

    auto anchor_matches_safe = [&](pcinfo_t anchor, pcinfo_t la_addr) -> bool {
      if (anchor == la_addr) return true;
      if (gfxip == 12 && wave.exclude_barrier_wait) {
        const auto target = resolve_gfx12_anchor(anchor);
        return target && target->addr == la_addr;
      }
      try {
        auto a = pctranslator->getcode(anchor);
        while (a && is_skipped_category(a->cat)) a = next_code_safe(a, false);
        return a && a->addr.code_object_id == la_addr.code_object_id &&
               a->addr.address == la_addr.address;
      } catch (...) {
        return false;
      }
    };

    auto gfx9_barrier_can_pair_raw = [&](size_t first_idx,
                                         pcinfo_t barrier_pc) -> bool {
      const size_t sec_idx = first_idx + 1;
      if (sec_idx >= insts.size()) return false;
      const Instruction& first_i = insts.at(first_idx);
      const Instruction& second_i = insts.at(sec_idx);
      if (first_i.category != WaveInstCategory::MSG ||
          second_i.category != WaveInstCategory::IMMED)
        return false;
      if (second_i.time !=
          first_i.time + static_cast<int64_t>(first_i.duration))
        return false;
      if (bValid(second_i.pc) &&
          (second_i.pc.code_object_id != barrier_pc.code_object_id ||
           second_i.pc.address != barrier_pc.address))
        return false;
      if (auto anchor = explicit_pc_at(static_cast<int>(sec_idx))) {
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
    auto get_gfx9_barrier_chain =
        [&](const assemblyLinePtr& start_la) -> Gfx9BarrierChainInfo {
      if (auto c_it = gfx9_barrier_chain_cache.find(start_la->addr);
          c_it != gfx9_barrier_chain_cache.end())
        return c_it->second;
      std::vector<assemblyLinePtr> chain_lines;
      std::unordered_set<pcinfo_t> in_walk;
      assemblyLinePtr cur = start_la;
      Gfx9BarrierChainInfo info{};
      for (;;) {
        if (!cur) {
          info = {nullptr, next_gfx9_barrier_chain_id++, 0};
          break;
        }
        if (auto c_it = gfx9_barrier_chain_cache.find(cur->addr);
            c_it != gfx9_barrier_chain_cache.end()) {
          info = c_it->second;
          break;
        }
        if (!is_skipped_category(cur->cat) &&
            cur->cat != InstCategory::GFX9_BARRIER) {
          info = {cur, next_gfx9_barrier_chain_id++, 0};
          break;
        }
        if (!in_walk.insert(cur->addr).second) {
          info = {nullptr, next_gfx9_barrier_chain_id++, 0};
          break;
        }
        chain_lines.push_back(cur);
        cur = next_code_safe(cur, false);
      }
      for (size_t i = chain_lines.size(); i-- > 0;) {
        const auto& ln = chain_lines[i];
        if (ln->cat == InstCategory::GFX9_BARRIER) info.count++;
        gfx9_barrier_chain_cache[ln->addr] = info;
      }
      return info;
    };

    auto gfx9_aligns = [&](size_t start_idx, assemblyLinePtr start_la) -> bool {
      if (!gfx9_index_built) {
        gfx9_index_built = true;
        const size_t n_inst = insts.size();
        gfx9_has_pc.assign(n_inst, 0);
        for (size_t i = 0; i < n_inst; ++i)
          if (bValid(insts.at(i).pc)) gfx9_has_pc[i] = 1;
        for (const auto& entry : wave.pc_infos)
          if (entry.first < n_inst) gfx9_has_pc[entry.first] = 1;
        gfx9_tok_rank.assign(n_inst + 1, 0);
        gfx9_tok_idx_of_rank.clear();
        for (size_t i = 0; i < n_inst; ++i) {
          const auto cat = insts.at(i).category;
          const bool is_btok =
              (cat == WaveInstCategory::MSG || cat == WaveInstCategory::IMMED);
          gfx9_tok_rank[i + 1] = gfx9_tok_rank[i] + (is_btok ? 1 : 0);
          if (is_btok) gfx9_tok_idx_of_rank.push_back(i);
        }
        const size_t n_tok = gfx9_tok_idx_of_rank.size();
        gfx9_pair_starts.assign(n_tok + 1, 0);
        for (size_t r = 0; r < n_tok; ++r) {
          const size_t t = gfx9_tok_idx_of_rank[r];
          bool pairable = false;
          if (r + 1 < n_tok) {
            const size_t t2 = gfx9_tok_idx_of_rank[r + 1];
            if (t2 == t + 1 && !gfx9_has_pc[t2] &&
                insts.at(t).category == WaveInstCategory::MSG &&
                insts.at(t2).category == WaveInstCategory::IMMED &&
                insts.at(t2).time ==
                    insts.at(t).time +
                        static_cast<int64_t>(insts.at(t).duration))
              pairable = true;
          }
          gfx9_pair_starts[r + 1] = gfx9_pair_starts[r] + (pairable ? 1 : 0);
        }
        gfx9_next_immed_rank.assign(n_tok + 1, n_tok);
        gfx9_prev_immed_rank.assign(n_tok + 1, ~size_t{0});
        size_t next_im = n_tok;
        for (size_t r = n_tok; r-- > 0;) {
          if (insts.at(gfx9_tok_idx_of_rank[r]).category ==
              WaveInstCategory::IMMED)
            next_im = r;
          gfx9_next_immed_rank[r] = next_im;
        }
        size_t prev_im = ~size_t{0};
        for (size_t r = 0; r < n_tok; ++r) {
          if (insts.at(gfx9_tok_idx_of_rank[r]).category ==
              WaveInstCategory::IMMED)
            prev_im = r;
          gfx9_prev_immed_rank[r] = prev_im;
        }
        gfx9_prev_immed_rank[n_tok] = prev_im;
        gfx9_next_stop.assign(n_inst, n_inst);
        size_t stop = n_inst;
        for (size_t i = n_inst; i-- > 0;) {
          gfx9_next_stop[i] = stop;
          const auto cat = insts.at(i).category;
          if ((cat != WaveInstCategory::MSG && cat != WaveInstCategory::IMMED &&
               cat != WaveInstCategory::TRAP) ||
              gfx9_has_pc[i])
            stop = i;
        }
        gfx9_next_cfg_stop.assign(n_inst, n_inst);
        size_t astop = n_inst;
        for (size_t i = n_inst; i-- > 0;) {
          gfx9_next_cfg_stop[i] = astop;
          const auto cat = insts.at(i).category;
          if (gfx9_has_pc[i] || cat == WaveInstCategory::WAVE_NOT_FINISHED ||
              cat == WaveInstCategory::JUMP || cat == WaveInstCategory::NEXT)
            astop = i;
        }
      }
      auto gfx9_rank_to_idx = [&](size_t r, size_t end_idx) -> size_t {
        return r >= gfx9_tok_rank[end_idx] ? end_idx : gfx9_tok_idx_of_rank[r];
      };
      auto get_gfx9_bwd_bounds =
          [&](const assemblyLinePtr& start_la,
              size_t end_idx) -> std::pair<size_t, size_t> {
        const size_t r_end = gfx9_tok_rank[end_idx];
        const bool partial_end = (end_idx < insts.size() &&
                                  insts.at(end_idx).category ==
                                      WaveInstCategory::WAVE_NOT_FINISHED) ||
                                 (end_idx >= insts.size() && !wave.bIsComplete);
        if (!start_la || partial_end) return {0, r_end};
        const RunEndKey start_key{start_la->addr.code_object_id,
                                  start_la->addr.address, end_idx};
        if (auto c_it = gfx9_bwd_bounds_cache.find(start_key);
            c_it != gfx9_bwd_bounds_cache.end())
          return c_it->second;

        assemblyLinePtr anchor_la = nullptr;
        bool has_wildcard_anchor = false;
        if (end_idx < insts.size() && gfx9_has_pc[end_idx]) {
          if (auto anchor = explicit_pc_at(static_cast<int>(end_idx))) {
            try {
              anchor_la = pctranslator->getcode(*anchor);
              while (anchor_la && is_skipped_category(anchor_la->cat))
                anchor_la = next_code_safe(anchor_la, false);
            } catch (...) {
              anchor_la = nullptr;
            }
          } else {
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
        for (;;) {
          if (!cur) {
            unbounded = true;
            break;
          }
          const RunEndKey ck{cur->addr.code_object_id, cur->addr.address,
                             end_idx};
          if (auto c_it = gfx9_bwd_bounds_cache.find(ck);
              c_it != gfx9_bwd_bounds_cache.end()) {
            lo = c_it->second.first;
            hi = c_it->second.second;
            break;
          }
          if (anchor_la &&
              cur->addr.code_object_id == anchor_la->addr.code_object_id &&
              cur->addr.address == anchor_la->addr.address) {
            if (anchor_la->cat == InstCategory::GFX9_BARRIER &&
                insts.at(end_idx).category == WaveInstCategory::IMMED &&
                r_end > 0) {
              lo = r_end - 1;
              hi = r_end;
            } else {
              lo = r_end;
              hi = r_end;
            }
            gfx9_bwd_bounds_cache[ck] = {lo, hi};
            break;
          }
          if (cur->line.find("s_endpgm") == 0) {
            if (end_idx >= insts.size() && wave.bIsComplete) {
              if (r_end > 0) {
                lo = r_end - 1;
                hi = r_end - 1;
              } else {
                lo = 1;
                hi = 0;
              }
            } else {
              lo = 1;
              hi = 0;
            }
            gfx9_bwd_bounds_cache[ck] = {lo, hi};
            break;
          }
          if (!is_skipped_category(cur->cat) &&
              ((cur->cat != InstCategory::GFX9_BARRIER &&
                cur->cat != InstCategory::IMMED) ||
               is_indirect_transfer_line(cur, 0) || is_direct_call_line(cur))) {
            if (end_idx < insts.size() && gfx9_has_pc[end_idx]) {
              if (cur->cat != InstCategory::IMMED ||
                  !is_indirect_transfer_line(cur, 0)) {
                lo = 1;
                hi = 0;
              } else {
                unbounded = true;
              }
            } else if (end_idx < insts.size()) {
              if (cur->cat == InstCategory::BRANCH) {
                lo = r_end;
                hi = r_end;
              } else if (cur->cat != InstCategory::IMMED) {
                const bool can_swap_from_before =
                    end_idx > 0 &&
                    insts.at(end_idx - 1).category == WaveInstCategory::IMMED;
                can_swap_into_after =
                    end_idx + 1 < insts.size() && !gfx9_has_pc[end_idx + 1] &&
                    insts.at(end_idx + 1).category == WaveInstCategory::IMMED;
                lo = (can_swap_from_before && r_end > 0) ? (r_end - 1) : r_end;
                hi = r_end;
              } else {
                unbounded = true;
              }
            } else {
              if (cur->cat != InstCategory::IMMED ||
                  !is_indirect_transfer_line(cur, 0)) {
                lo = 1;
                hi = 0;
              } else {
                unbounded = true;
              }
            }
            if (!unbounded) gfx9_bwd_bounds_cache[ck] = {lo, hi};
            break;
          }
          if (!in_walk.insert(cur->addr).second) {
            unbounded = true;
            break;
          }
          seg.push_back(cur);
          cur = next_code_safe(cur, false);
        }

        if (unbounded) {
          for (const auto& ln : seg)
            gfx9_bwd_bounds_cache[{ln->addr.code_object_id, ln->addr.address,
                                   end_idx}] = {0, r_end};
          return {0, r_end};
        }

        bool at_stop_pred = true;
        for (size_t i = seg.size(); i-- > 0;) {
          const auto& ln = seg[i];
          if (!is_skipped_category(ln->cat)) {
            const bool swap_skip = at_stop_pred && can_swap_into_after &&
                                   ln->cat == InstCategory::IMMED;
            at_stop_pred = false;
            if (lo <= hi) {
              if (ln->cat == InstCategory::GFX9_BARRIER) {
                if (hi == 0) {
                  lo = 1;
                  hi = 0;
                } else {
                  hi = hi - 1;
                  if (lo >= 2 && lo - 1 < r_end &&
                      gfx9_pair_starts[lo - 1] > gfx9_pair_starts[lo - 2])
                    lo = lo - 2;
                  else if (lo >= 1)
                    lo = lo - 1;
                  else
                    lo = 0;
                }
              } else {
                size_t nlo = 1;
                size_t nhi = 0;
                if (hi > 0) {
                  nlo = lo > 0 ? (lo - 1) : 0;
                  nhi = hi - 1;
                  if (!can_emit_msg_line(ln)) {
                    nlo = gfx9_next_immed_rank[nlo];
                    nhi = gfx9_prev_immed_rank[nhi];
                    if (nhi == ~size_t{0} || nlo > nhi) {
                      nlo = 1;
                      nhi = 0;
                    }
                  }
                }
                if (swap_skip) {
                  if (nlo > nhi) {
                    nlo = r_end;
                    nhi = r_end;
                  } else {
                    nhi = r_end;
                  }
                }
                lo = nlo;
                hi = nhi;
              }
            } else if (swap_skip) {
              lo = r_end;
              hi = r_end;
            }
          }
          gfx9_bwd_bounds_cache[{ln->addr.code_object_id, ln->addr.address,
                                 end_idx}] = {lo, hi};
        }
        return {lo, hi};
      };
      struct Gfx9Frame {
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
      for (;;) {
        bool have_result = false;
        while (idx < insts.size() &&
               insts.at(idx).category == WaveInstCategory::TRAP)
          idx++;
        while (la && is_skipped_category(la->cat))
          la = next_code_safe(la, false);
        if (idx >= insts.size() ||
            insts.at(idx).category == WaveInstCategory::WAVE_NOT_FINISHED) {
          if (idx < insts.size() &&
              insts.at(idx).category == WaveInstCategory::WAVE_NOT_FINISHED)
            result = true;
          else
            result = !wave.bIsComplete || !la;
          have_result = true;
        } else if (!la) {
          result = false;
          have_result = true;
        }

        if (!have_result) {
          WaitLookKey key{idx, la->addr.code_object_id, la->addr.address,
                          check_anchor};
          auto [it, inserted] = gfx9_align_memo.emplace(key, uint8_t{0});
          if (!inserted) {
            result = (it->second == 2);
            have_result = true;
          } else if (check_anchor &&
                     has_any_explicit_pc(static_cast<int>(idx))) {
            if (auto anchor = explicit_pc_at(static_cast<int>(idx)))
              result = anchor_matches_safe(*anchor, la->addr);
            else
              result = true;
            it->second = result ? 2 : 1;
            have_result = true;
          } else {
            const auto inst2cat = insts.at(idx).category;
            const auto line2cat = la->cat;
            if (line2cat == InstCategory::GFX9_BARRIER) {
              if (inst2cat != WaveInstCategory::MSG &&
                  inst2cat != WaveInstCategory::IMMED) {
                it->second = 1;
                result = false;
                have_result = true;
              } else {
                const Gfx9BarrierChainInfo bchain = get_gfx9_barrier_chain(la);
                if (bchain.count >= 2) {
                  const size_t end_idx = gfx9_next_stop[idx];
                  const size_t r_base = gfx9_tok_rank[idx];
                  const size_t r_end = gfx9_tok_rank[end_idx];
                  const size_t avail = r_end - r_base;
                  bool anchor_resolved = false;
                  if (end_idx < insts.size() &&
                      has_any_explicit_pc(static_cast<int>(end_idx))) {
                    if (auto anchor =
                            explicit_pc_at(static_cast<int>(end_idx))) {
                      assemblyLinePtr anchor_la = nullptr;
                      try {
                        anchor_la = pctranslator->getcode(*anchor);
                        while (anchor_la && is_skipped_category(anchor_la->cat))
                          anchor_la = next_code_safe(anchor_la, false);
                      } catch (...) {
                        anchor_la = nullptr;
                      }
                      if (anchor_la &&
                          anchor_la->cat == InstCategory::GFX9_BARRIER) {
                        const Gfx9BarrierChainInfo achain =
                            get_gfx9_barrier_chain(anchor_la);
                        if (achain.chain_id == bchain.chain_id &&
                            achain.count <= bchain.count) {
                          const size_t b_need = bchain.count - achain.count;
                          const size_t pairs =
                              avail >= 2 ? (gfx9_pair_starts[r_end - 1] -
                                            gfx9_pair_starts[r_base])
                                         : 0;
                          bool match_ok =
                              (avail - pairs <= b_need && b_need <= avail);
                          if (!match_ok && avail >= 1 &&
                              insts.at(end_idx).category ==
                                  WaveInstCategory::IMMED) {
                            const size_t prev_idx =
                                gfx9_tok_idx_of_rank[r_end - 1];
                            if (prev_idx + 1 == end_idx &&
                                insts.at(prev_idx).category ==
                                    WaveInstCategory::MSG &&
                                insts.at(end_idx).time ==
                                    insts.at(prev_idx).time +
                                        static_cast<int64_t>(
                                            insts.at(prev_idx).duration)) {
                              const size_t avail_before = avail - 1;
                              const size_t pairs_before =
                                  avail_before >= 2
                                      ? (gfx9_pair_starts[r_end - 2] -
                                         gfx9_pair_starts[r_base])
                                      : 0;
                              match_ok =
                                  (avail_before - pairs_before <= b_need &&
                                   b_need <= avail_before);
                            }
                          }
                          anchor_resolved = true;
                          result = match_ok;
                          it->second = result ? 2 : 1;
                          have_result = true;
                        }
                      }
                    } else {
                      const size_t pairs = avail >= 2
                                               ? (gfx9_pair_starts[r_end - 1] -
                                                  gfx9_pair_starts[r_base])
                                               : 0;
                      if (avail - pairs <= bchain.count) {
                        anchor_resolved = true;
                        it->second = 2;
                        result = true;
                        have_result = true;
                      }
                    }
                  }
                  if (!anchor_resolved) {
                    const bool at_partial_end =
                        (end_idx < insts.size() &&
                         insts.at(end_idx).category ==
                             WaveInstCategory::WAVE_NOT_FINISHED) ||
                        (end_idx >= insts.size() && !wave.bIsComplete);
                    const size_t all_pairs =
                        avail >= 2 ? (gfx9_pair_starts[r_end - 1] -
                                      gfx9_pair_starts[r_base])
                                   : 0;
                    if (at_partial_end && avail - all_pairs <= bchain.count) {
                      it->second = 2;
                      result = true;
                      have_result = true;
                    } else if (avail < bchain.count) {
                      it->second = 1;
                      result = false;
                      have_result = true;
                    } else {
                      size_t r_lo = r_base + bchain.count;
                      size_t lo = r_lo;
                      size_t hi = r_end;
                      while (lo < hi) {
                        const size_t mid = lo + (hi - lo + 1) / 2;
                        const size_t c = mid - r_base;
                        const size_t p = c >= 2 ? (gfx9_pair_starts[mid - 1] -
                                                   gfx9_pair_starts[r_base])
                                                : 0;
                        if (c - p <= bchain.count)
                          lo = mid;
                        else
                          hi = mid - 1;
                      }
                      size_t r_hi = lo;
                      if (!bchain.end_la) {
                        const bool at_end =
                            end_idx >= insts.size() ||
                            insts.at(end_idx).category ==
                                WaveInstCategory::WAVE_NOT_FINISHED;
                        result = at_end && r_hi == r_end;
                        it->second = result ? 2 : 1;
                        have_result = true;
                      } else {
                        const auto [bwd_lo, bwd_hi] =
                            get_gfx9_bwd_bounds(bchain.end_la, end_idx);
                        if (bwd_lo > bwd_hi) {
                          r_lo = r_hi + 1;
                        } else {
                          r_lo = std::max(r_lo, bwd_lo);
                          r_hi = std::min(r_hi, bwd_hi);
                        }
                        if (r_lo > r_hi) {
                          it->second = 1;
                          result = false;
                          have_result = true;
                        } else {
                          const RunEndKey rc_key{
                              bchain.end_la->addr.code_object_id,
                              bchain.end_la->addr.address, end_idx};
                          auto& rc = gfx9_run_end_cache[rc_key];
                          if (rc.has_true_in(r_lo, r_hi)) {
                            it->second = 2;
                            result = true;
                            have_result = true;
                          } else if (auto next_rank =
                                         rc.next_unchecked(r_lo, r_hi)) {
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
                          } else {
                            it->second = 1;
                            result = false;
                            have_result = true;
                          }
                        }
                      }
                    }
                  }
                } else if (inst2cat == WaveInstCategory::MSG) {
                  auto next_la = next_code_safe(la, false);
                  bool allow_pair = gfx9_barrier_can_pair_raw(idx, la->addr);
                  bool allow_single = true;
                  if (bchain.count == 1 && next_la) {
                    const size_t end_idx = gfx9_next_stop[idx];
                    const size_t r_base = gfx9_tok_rank[idx];
                    const auto [bwd_lo, bwd_hi] =
                        get_gfx9_bwd_bounds(next_la, end_idx);
                    if (idx + 1 <= end_idx &&
                        (bwd_lo > bwd_hi || r_base + 1 < bwd_lo ||
                         r_base + 1 > bwd_hi))
                      allow_single = false;
                    if (allow_pair && idx + 2 <= end_idx &&
                        (bwd_lo > bwd_hi || r_base + 2 < bwd_lo ||
                         r_base + 2 > bwd_hi))
                      allow_pair = false;
                  }
                  if (!allow_pair && !allow_single) {
                    it->second = 1;
                    result = false;
                    have_result = true;
                  } else if (allow_pair) {
                    Gfx9Frame frame{key};
                    if (allow_single) {
                      frame.has_alt = true;
                      frame.alt_idx = idx + 1;
                      frame.alt_la = next_la;
                      frame.alt_check_anchor = true;
                    }
                    frames.push_back(std::move(frame));
                    idx = idx + 2;
                    la = std::move(next_la);
                    check_anchor = true;
                    continue;
                  } else {
                    frames.push_back(Gfx9Frame{key});
                    idx = idx + 1;
                    la = std::move(next_la);
                    check_anchor = true;
                    continue;
                  }
                } else {
                  auto next_la = next_code_safe(la, false);
                  bool allow_single = true;
                  if (bchain.count == 1 && next_la) {
                    const size_t end_idx = gfx9_next_stop[idx];
                    const size_t r_base = gfx9_tok_rank[idx];
                    const auto [bwd_lo, bwd_hi] =
                        get_gfx9_bwd_bounds(next_la, end_idx);
                    if (idx + 1 <= end_idx &&
                        (bwd_lo > bwd_hi || r_base + 1 < bwd_lo ||
                         r_base + 1 > bwd_hi))
                      allow_single = false;
                  }
                  if (!allow_single) {
                    it->second = 1;
                    result = false;
                    have_result = true;
                  } else {
                    frames.push_back(Gfx9Frame{key});
                    idx = idx + 1;
                    la = std::move(next_la);
                    check_anchor = true;
                    continue;
                  }
                }
              }
            } else if ((inst2cat == WaveInstCategory::MSG &&
                        can_emit_msg_line(la)) ||
                       (inst2cat != WaveInstCategory::MSG &&
                        (is_trivial_match(inst2cat, line2cat) ||
                         (line2cat == InstCategory::BRANCH &&
                          inst2cat == WaveInstCategory::JUMP) ||
                         (is_direct_call_line(la) &&
                          (inst2cat == WaveInstCategory::SALU ||
                           inst2cat == WaveInstCategory::JUMP)) ||
                         (line2cat == InstCategory::MFMA_SCALE &&
                          inst2cat == WaveInstCategory::VALU)))) {
              size_t next_idx = idx + 1;
              if (la->line.find("s_endpgm") == 0) {
                while (next_idx < insts.size() &&
                       insts.at(next_idx).category == WaveInstCategory::TRAP)
                  next_idx++;
                result = next_idx >= insts.size() ||
                         insts.at(next_idx).category ==
                             WaveInstCategory::WAVE_NOT_FINISHED;
                it->second = result ? 2 : 1;
                have_result = true;
              } else {
                bool followed_indirect = false;
                if (is_indirect_transfer_line(la, inst2cat)) {
                  size_t target_idx = next_idx;
                  while (target_idx < insts.size() &&
                         insts.at(target_idx).category ==
                             WaveInstCategory::TRAP)
                    target_idx++;
                  if (target_idx >= insts.size() ||
                      insts.at(target_idx).category ==
                          WaveInstCategory::WAVE_NOT_FINISHED) {
                    it->second = 2;
                    result = true;
                    have_result = true;
                    followed_indirect = true;
                  } else if (has_any_explicit_pc(
                                 static_cast<int>(target_idx))) {
                    followed_indirect = true;
                    if (auto target =
                            explicit_pc_at(static_cast<int>(target_idx))) {
                      assemblyLinePtr target_la = nullptr;
                      try {
                        target_la = pctranslator->getcode(*target);
                      } catch (...) {
                        target_la = nullptr;
                      }
                      if (!target_la) {
                        it->second = 2;
                        result = true;
                        have_result = true;
                      } else {
                        frames.push_back(Gfx9Frame{key});
                        idx = target_idx;
                        la = std::move(target_la);
                        check_anchor = false;
                        continue;
                      }
                    } else {
                      it->second = 2;
                      result = true;
                      have_result = true;
                    }
                  }
                }
                if (!followed_indirect) {
                  auto next_la =
                      next_code_safe(la, (line2cat == InstCategory::BRANCH &&
                                          inst2cat == WaveInstCategory::JUMP) ||
                                             is_direct_call_line(la));
                  frames.push_back(Gfx9Frame{key});
                  idx = next_idx;
                  la = std::move(next_la);
                  check_anchor = true;
                  continue;
                }
              }
            } else {
              bool swapped = false;
              if (idx + 1 < insts.size() &&
                  !has_any_explicit_pc(static_cast<int>(idx + 1)) &&
                  la->line.find("s_endpgm") != 0 && !is_direct_call_line(la)) {
                auto next_la = next_code_safe(la, false);
                if (next_la && insts.at(idx + 1).category == la->cat &&
                    inst2cat == next_la->cat) {
                  size_t next_idx = idx + 2;
                  if (next_la->line.find("s_endpgm") == 0) {
                    while (next_idx < insts.size() &&
                           insts.at(next_idx).category ==
                               WaveInstCategory::TRAP)
                      next_idx++;
                    result = next_idx >= insts.size() ||
                             insts.at(next_idx).category ==
                                 WaveInstCategory::WAVE_NOT_FINISHED;
                    it->second = result ? 2 : 1;
                    have_result = true;
                    swapped = true;
                  } else if (is_indirect_transfer_line(next_la, inst2cat)) {
                    size_t target_idx = next_idx;
                    while (target_idx < insts.size() &&
                           insts.at(target_idx).category ==
                               WaveInstCategory::TRAP)
                      target_idx++;
                    if (target_idx >= insts.size() ||
                        insts.at(target_idx).category ==
                            WaveInstCategory::WAVE_NOT_FINISHED) {
                      it->second = 2;
                      result = true;
                      have_result = true;
                      swapped = true;
                    } else if (has_any_explicit_pc(
                                   static_cast<int>(target_idx))) {
                      swapped = true;
                      if (auto target =
                              explicit_pc_at(static_cast<int>(target_idx))) {
                        assemblyLinePtr target_la = nullptr;
                        try {
                          target_la = pctranslator->getcode(*target);
                        } catch (...) {
                          target_la = nullptr;
                        }
                        if (!target_la) {
                          it->second = 2;
                          result = true;
                          have_result = true;
                        } else {
                          frames.push_back(Gfx9Frame{key});
                          idx = target_idx;
                          la = std::move(target_la);
                          check_anchor = false;
                          continue;
                        }
                      } else {
                        it->second = 2;
                        result = true;
                        have_result = true;
                      }
                    } else {
                      auto after_la = next_code_safe(next_la, false);
                      frames.push_back(Gfx9Frame{key});
                      idx = next_idx;
                      la = std::move(after_la);
                      check_anchor = true;
                      continue;
                    }
                  } else {
                    auto after_la =
                        next_code_safe(next_la, is_direct_call_line(next_la));
                    frames.push_back(Gfx9Frame{key});
                    idx = next_idx;
                    la = std::move(after_la);
                    check_anchor = true;
                    continue;
                  }
                }
              }
              if (!swapped) {
                it->second = 1;
                result = false;
                have_result = true;
              }
            }
          }
        }

        while (!frames.empty()) {
          Gfx9Frame& top = frames.back();
          if (top.is_chain) {
            auto& rc = gfx9_run_end_cache[top.rc_key];
            rc.mark_checked(top.rc_cur_rank, result);
            if (result || rc.has_true_in(top.rc_lo_rank, top.rc_hi_rank)) {
              result = true;
              gfx9_align_memo[top.key] = 2;
              frames.pop_back();
            } else if (auto next_rank =
                           rc.next_unchecked(top.rc_lo_rank, top.rc_hi_rank)) {
              top.rc_cur_rank = *next_rank;
              idx = gfx9_rank_to_idx(top.rc_cur_rank, top.rc_key.end_idx);
              la = top.rc_end_la;
              check_anchor = true;
              have_result = false;
              break;
            } else {
              gfx9_align_memo[top.key] = 1;
              result = false;
              frames.pop_back();
            }
          } else if (result) {
            gfx9_align_memo[top.key] = 2;
            frames.pop_back();
          } else if (top.has_alt) {
            top.has_alt = false;
            idx = top.alt_idx;
            la = std::move(top.alt_la);
            check_anchor = top.alt_check_anchor;
            have_result = false;
            break;
          } else {
            gfx9_align_memo[top.key] = 1;
            frames.pop_back();
          }
        }
        if (have_result) break;
      }
      g_my_rocperf_tool_gfx9_align_states = gfx9_align_memo.size();
      return result;
    };

    auto pair_gfx9_barrier_second_token =
        [&](const Instruction& first, int next_idx,
            const assemblyLine& barrier_line) -> bool {
      const pcinfo_t barrier_pc = barrier_line.addr;
      if (first.category != WaveInstCategory::MSG) return false;
      if (next_idx >= static_cast<int>(insts.size())) return false;
      const Instruction& second = insts.at(next_idx);
      if (second.category != WaveInstCategory::IMMED) return false;
      if (second.time != first.time + static_cast<int64_t>(first.duration))
        return false;
      if (bValid(second.pc) &&
          (second.pc.code_object_id != barrier_pc.code_object_id ||
           second.pc.address != barrier_pc.address))
        return false;
      for (size_t k = pc_info_index; k < wave.pc_infos.size(); ++k) {
        if (wave.pc_infos.at(k).first > next_idx) break;
        if (wave.pc_infos.at(k).first == next_idx &&
            (wave.pc_infos.at(k).second.code_object_id !=
                 barrier_pc.code_object_id ||
             wave.pc_infos.at(k).second.address != barrier_pc.address))
          return false;
      }
      assemblyLinePtr after_barrier = nullptr;
      try {
        if (bValid(barrier_line.next)) {
          after_barrier = pctranslator->getcode(barrier_line.next);
          while (after_barrier && is_skipped_category(after_barrier->cat))
            after_barrier = next_code_safe(after_barrier, false);
        }
      } catch (...) {
        after_barrier = nullptr;
      }
      bool need_lookahead = false;
      if (after_barrier) {
        if (after_barrier->cat == InstCategory::IMMED ||
            after_barrier->cat == InstCategory::GFX9_BARRIER) {
          need_lookahead = true;
        } else if (static_cast<size_t>(next_idx + 1) < insts.size() &&
                   !has_any_explicit_pc(next_idx + 1) &&
                   insts.at(next_idx + 1).category == after_barrier->cat) {
          auto after_next = next_code_safe(after_barrier, false);
          if (after_next && after_next->cat == InstCategory::IMMED)
            need_lookahead = true;
        }
      }
      if (need_lookahead) {
        const bool paired_ok =
            gfx9_aligns(static_cast<size_t>(next_idx + 1), after_barrier);
        if (!paired_ok &&
            gfx9_aligns(static_cast<size_t>(next_idx), after_barrier))
          return false;
        if (paired_ok && !in_mismatch_scan && next_idx > 0 &&
            static_cast<size_t>(next_idx) < insts.size()) {
          const size_t first_idx = static_cast<size_t>(next_idx - 1);
          const size_t stop_idx = gfx9_next_stop[first_idx];
          const bool prefix_closed =
              wave.bIsComplete || (stop_idx < insts.size() &&
                                   insts.at(stop_idx).category !=
                                       WaveInstCategory::WAVE_NOT_FINISHED);
          if (prefix_closed) {
            const size_t cfg_end_idx = gfx9_next_cfg_stop[first_idx];
            bool has_anchor_stop = false;
            pcinfo_t anchor_stop_pc{0, 0};
            if (cfg_end_idx < insts.size() && gfx9_has_pc[cfg_end_idx]) {
              if (auto anchor = explicit_pc_at(static_cast<int>(cfg_end_idx))) {
                assemblyLinePtr anchor_la = nullptr;
                try {
                  anchor_la = pctranslator->getcode(*anchor);
                  while (anchor_la && is_skipped_category(anchor_la->cat))
                    anchor_la = next_code_safe(anchor_la, false);
                } catch (...) {
                  anchor_la = nullptr;
                }
                if (anchor_la) {
                  has_anchor_stop = true;
                  anchor_stop_pc = anchor_la->addr;
                }
              }
            }
            const RunEndKey fast_span_key{anchor_stop_pc.code_object_id,
                                          anchor_stop_pc.address, stop_idx};
            if (reported_gfx9_ambiguous_spans.count(fast_span_key) == 0 &&
                gfx9_aligns(static_cast<size_t>(next_idx), after_barrier)) {
              std::vector<pcinfo_t> ambig_pcs;
              std::unordered_set<pcinfo_t> seen_walk;
              std::vector<size_t> crossed_stops;
              ambig_pcs.push_back(barrier_pc);
              seen_walk.insert(barrier_pc);
              size_t tok_stop = stop_idx;
              crossed_stops.push_back(tok_stop);
              bool prev_plain_immed = false;
              bool has_walk_stop = has_anchor_stop;
              pcinfo_t walk_stop_pc = anchor_stop_pc;
              assemblyLinePtr cur = after_barrier;
              while (cur) {
                while (cur && is_skipped_category(cur->cat))
                  cur = next_code_safe(cur, false);
                if (!cur) break;
                if (cur->line.find("s_endpgm") == 0) {
                  has_walk_stop = true;
                  walk_stop_pc = cur->addr;
                  break;
                }
                if (cur->cat == InstCategory::BRANCH ||
                    is_indirect_transfer_line(cur, 0) ||
                    is_direct_call_line(cur)) {
                  has_walk_stop = true;
                  walk_stop_pc = cur->addr;
                  break;
                }
                if (has_anchor_stop &&
                    cur->addr.code_object_id == anchor_stop_pc.code_object_id &&
                    cur->addr.address == anchor_stop_pc.address) {
                  if (cur->cat == InstCategory::GFX9_BARRIER &&
                      insts.at(cfg_end_idx).category ==
                          WaveInstCategory::IMMED &&
                      seen_walk.insert(cur->addr).second)
                    ambig_pcs.push_back(cur->addr);
                  break;
                }
                if (cur->cat != InstCategory::GFX9_BARRIER &&
                    cur->cat != InstCategory::IMMED) {
                  auto nxt_non_skip = next_code_safe(cur, false);
                  while (nxt_non_skip && is_skipped_category(nxt_non_skip->cat))
                    nxt_non_skip = next_code_safe(nxt_non_skip, false);
                  const bool next_plain_immed =
                      nxt_non_skip &&
                      nxt_non_skip->cat == InstCategory::IMMED &&
                      nxt_non_skip->line.find("s_endpgm") != 0 &&
                      !is_indirect_transfer_line(nxt_non_skip, 0);
                  const bool tok_can_swap =
                      tok_stop < insts.size() && !gfx9_has_pc[tok_stop] &&
                      ((prev_plain_immed && tok_stop + 1 < insts.size() &&
                        !gfx9_has_pc[tok_stop + 1] &&
                        insts.at(tok_stop + 1).category ==
                            WaveInstCategory::IMMED) ||
                       (next_plain_immed && tok_stop > 0 &&
                        insts.at(tok_stop - 1).category ==
                            WaveInstCategory::IMMED));
                  if (!tok_can_swap) {
                    has_walk_stop = true;
                    walk_stop_pc = cur->addr;
                    break;
                  }
                  if (tok_stop + 1 < insts.size())
                    tok_stop = gfx9_next_stop[tok_stop + 1];
                  else
                    tok_stop = insts.size();
                  crossed_stops.push_back(tok_stop);
                  prev_plain_immed = false;
                  if (!seen_walk.insert(cur->addr).second) break;
                  cur = next_code_safe(cur, false);
                  continue;
                }
                if (!seen_walk.insert(cur->addr).second) break;
                if (cur->cat == InstCategory::GFX9_BARRIER) {
                  ambig_pcs.push_back(cur->addr);
                  prev_plain_immed = false;
                } else {
                  prev_plain_immed = true;
                }
                cur = next_code_safe(cur, false);
              }
              for (size_t sidx : crossed_stops) {
                reported_gfx9_ambiguous_spans.insert(
                    {anchor_stop_pc.code_object_id, anchor_stop_pc.address,
                     sidx});
              }
              const AmbiguousRangeKey range_key{
                  barrier_pc.code_object_id, barrier_pc.address,
                  walk_stop_pc.code_object_id, walk_stop_pc.address,
                  has_walk_stop};
              if (ambig_pcs.size() > 1 &&
                  reported_gfx9_ambiguous_ranges.insert(range_key).second)
                notify_stitch_ambiguous_wait(ambig_pcs.data(),
                                             ambig_pcs.size());
            }
          }
        }
      }
      insts.at(next_idx).pc = barrier_pc;
      return true;
    };

    auto reconstruct_skipped_waits = [&](const assemblyLinePtr& from_line,
                                         const assemblyLinePtr& target_line,
                                         int insert_idx) {
      if (!from_line || !target_line) return;
      std::vector<pcinfo_t> skipped_waits;
      std::unordered_set<pcinfo_t> seen_walk;
      assemblyLinePtr cur = from_line;
      bool reached_target = false;
      while (cur) {
        while (cur && is_skipped_category(cur->cat))
          cur = next_code_safe(cur, false);
        if (!cur) break;
        if (cur->addr.code_object_id == target_line->addr.code_object_id &&
            cur->addr.address == target_line->addr.address) {
          reached_target = true;
          break;
        }
        if (!is_opt_wait_line(cur) || !seen_walk.insert(cur->addr).second)
          break;
        skipped_waits.push_back(cur->addr);
        cur = next_code_safe(cur, false);
      }
      if (reached_target && !skipped_waits.empty()) {
        for (const pcinfo_t& wpc : skipped_waits)
          barrier_gap.push_back({insert_idx, wpc});
      }
    };

    auto matched_count = [&]() -> size_t {
      return inst_index > skipped_stitchs
                 ? static_cast<size_t>(inst_index - skipped_stitchs)
                 : 0u;
    };

    auto resume_at_next_pc_info = [&]() -> bool {
      while (pc_info_index < wave.pc_infos.size() &&
             wave.pc_infos.at(pc_info_index).first <= inst_index)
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

    auto validate_remaining_pc_infos = [&]() {
      for (size_t k = pc_info_index; k < wave.pc_infos.size(); ++k) {
        const auto& entry = wave.pc_infos.at(k);
        if (entry.first >= static_cast<int>(insts.size())) continue;
        const auto pc = entry.second;
        if (!bValid(pc)) continue;
        try {
          auto result = pctranslator->getcode(pc);
          if (!result) throw std::exception();
        } catch (const std::exception&) {
          notify_stitch_required_failure(pc);
        }
      }
    };

    bool wave_not_finished = false;
    for (;;) {
      while (inst_index < insts.size() &&
             num_failed_stitches < MAX_FAILED_STTICHES) {
        if (insts.at(inst_index).category ==
            WaveInstCategory::WAVE_NOT_FINISHED) {
          wave_not_finished = true;
          break;
        }
        while (pc_info_index < wave.pc_infos.size() &&
               wave.pc_infos.at(pc_info_index).first <= inst_index) {
          if (wave.pc_infos.at(pc_info_index).first == inst_index) {
            auto pc = wave.pc_infos.at(pc_info_index).second;
            if (!bValid(pc)) {
              if (prev_was_direct_call && next) {
                // Hardware left the NEW_PC placeholder unfilled after an
                // immediate s_call_b64 whose target is already resolved in
                // `next`.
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
              if (pc_info_index + 1 < wave.pc_infos.size()) {
                auto next_inst = wave.pc_infos.at(pc_info_index + 1).first;
                if (next_inst > inst_index) skipped_immed = 0;
                skipped_stitchs += next_inst - inst_index;
                inst_index = next_inst;
                if (inst_index >= insts.size()) {
                  pc_info_index++;
                  validate_remaining_pc_infos();
                  return {matched_count(), barrier_gap};
                }
              }
              pc_info_index++;
              continue;
            }
            try {
              auto result = pctranslator->getcode(pc);
              if (!result) throw std::exception();

              insts.at(inst_index).pc = wave.pc_infos.at(pc_info_index).second;
            } catch (const std::exception&) {
              next = nullptr;
              next_failed_pc.reset();
              in_mismatch_scan = false;
              first_trap_index.reset();
              prev_was_indirect_transfer = false;
              prev_was_direct_call = false;
              notify_stitch_required_failure(pc);
              if (pc_info_index + 1 < wave.pc_infos.size()) {
                auto next_inst = wave.pc_infos.at(pc_info_index + 1).first;
                if (next_inst > inst_index) skipped_immed = 0;
                skipped_stitchs += next_inst - inst_index;
                inst_index = next_inst;
                if (inst_index >= insts.size()) {
                  pc_info_index++;
                  validate_remaining_pc_infos();
                  return {matched_count(), barrier_gap};
                }
              }
            }
          }
          pc_info_index++;
        }

        if (insts.at(inst_index).category ==
            WaveInstCategory::WAVE_NOT_FINISHED) {
          wave_not_finished = true;
          break;
        }

        Instruction& inst = insts.at(inst_index);

        if (inst.category == WaveInstCategory::TRAP) {
          if (bValid(inst.pc)) {
            assemblyLinePtr trap_target = nullptr;
            try {
              trap_target = pctranslator->getcode(inst.pc);
              while (trap_target && is_skipped_category(trap_target->cat))
                trap_target = next_code_safe(trap_target, false);
            } catch (...) {
              trap_target = nullptr;
            }
            if (gfxip == 12 && wave.exclude_barrier_wait && next &&
                trap_target && !prev_was_indirect_transfer &&
                !in_mismatch_scan) {
              const int insert_idx =
                  first_trap_index ? *first_trap_index : inst_index;
              reconstruct_skipped_waits(next, trap_target, insert_idx);
            }
            next = std::move(trap_target);
            first_trap_index = inst_index;
            prev_was_indirect_transfer = false;
            prev_was_direct_call = false;
            in_mismatch_scan = false;
            next_failed_pc.reset();
            inst.pc = pcinfo_t{0, 0};
          } else if (!first_trap_index) {
            first_trap_index = inst_index;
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
          try {
            line = pctranslator->getcode(inst.pc);
            if (line) try {
                while (line && bValid(line->next) &&
                       is_skipped_category(line->cat)) {
                  inst.pc = line->next;
                  try {
                    line = pctranslator->getcode(line->next);
                  } catch (...) {
                    notify_stitch_required_failure(inst.pc);
                    throw;
                  }
                }

                if (can_reconstruct_waits && line) {
                  const int insert_idx =
                      trap_before ? *trap_before : cur_inst_index;
                  reconstruct_skipped_waits(prev_next, line, insert_idx);
                }

                if (line && gfxip == 12 && wave.exclude_barrier_wait &&
                    is_opt_wait_line(line)) {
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
                    pair_gfx9_barrier_second_token(inst, inst_index, *line)) {
                  inst_index++;
                }

                prev_was_indirect_transfer =
                    is_indirect_transfer_line(line, inst.category);
                prev_was_direct_call = is_direct_call_line(line);

                if ((line->cat == InstCategory::BRANCH &&
                     inst.category == WaveInstCategory::JUMP) ||
                    is_direct_call_line(line)) {
                  const bool needs_target =
                      is_direct_call_line(line)
                          ? successor_needs_direct_call_target(inst_index)
                          : successor_needs_target(inst_index);
                  if (needs_target) {
                    try {
                      next = pctranslator->jump(*line);
                    } catch (...) {
                      notify_stitch_required_failure(
                          bValid(line->to_line) ? line->to_line : line->addr);
                      throw;
                    }
                  } else if (gfxip == 12 && wave.exclude_barrier_wait &&
                             bValid(line->to_line)) {
                    next = next_code_safe(line, true);
                  }
                } else {
                  try {
                    next = pctranslator->getcode(line->next);
                  } catch (...) {
                    next_failed_pc = line->next;
                    throw;
                  }
                }
              } catch (...) {
              }
          } catch (...) {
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

        if (!line || inst.category == WaveInstCategory::WAVE_NOT_FINISHED) {
          if (inst.category == WaveInstCategory::WAVE_NOT_FINISHED)
            wave_not_finished = true;
          else if (!line && cur_failed_pc && !in_mismatch_scan)
            notify_stitch_required_failure(*cur_failed_pc);
          break;
        }

        try {
          next = pctranslator->getcode(line->next);
        } catch (...) {
          next_failed_pc = line->next;
        }

        if (is_skipped_category(line->cat)) continue;

        bool bMatched = true;

        if (wave.exclude_barrier_wait && line->cat == InstCategory::IMMED &&
            line->line.find("s_barrier_wait") == 0) {
          // If barrier wait was excluded, it can send an IMMED or send nothing.
          // Look ahead per wave to find which.
          bool addEntry = true;
          if (inst.category == WaveInstCategory::IMMED) {
            auto is_msg_only_gfx12 = [](const assemblyLinePtr& cur) -> bool {
              if (!cur || cur->cat != InstCategory::IMMED) return false;
              const auto& s = cur->line;
              return s.find("s_barrier_signal") == 0 ||
                     s.find("s_barrier_join") == 0 ||
                     s.find("s_sendmsg") == 0 || s.find("s_endpgm") == 0;
            };
            auto is_plain_immed_code = [&](const assemblyLinePtr& cur) -> bool {
              return cur && cur->cat == InstCategory::IMMED &&
                     cur->line.find("s_endpgm") != 0 &&
                     !can_emit_msg_line(cur) && !is_msg_only_gfx12(cur);
            };
            auto lookahead_inst_matches =
                [&](int inst2cat, const assemblyLinePtr& cur) -> bool {
              if (inst2cat == WaveInstCategory::MSG)
                return can_emit_msg_line(cur);
              if (gfxip == 12 && inst2cat == WaveInstCategory::IMMED &&
                  is_msg_only_gfx12(cur))
                return false;
              if (is_direct_call_line(cur) &&
                  (inst2cat == WaveInstCategory::SALU ||
                   inst2cat == WaveInstCategory::JUMP))
                return true;
              if (is_elaborate_match(inst2cat, cur->cat)) return true;
              return gfxip == 12 && cur->cat == InstCategory::V_MOV_B64 &&
                     inst2cat == WaveInstCategory::VALU;
            };
            if (!immed_index_built) {
              immed_index_built = true;
              const size_t n_inst = wave.instructions.size();
              gfx12_has_pc.assign(n_inst, 0);
              for (size_t i = 0; i < n_inst; ++i)
                if (bValid(wave.instructions.at(i).pc)) gfx12_has_pc[i] = 1;
              for (const auto& [idx, pc] : wave.pc_infos) {
                if (idx >= n_inst) continue;
                gfx12_has_pc[idx] = 1;
                if (bValid(pc)) gfx12_filled_pc_infos.try_emplace(idx, pc);
              }
              immed_rank.assign(n_inst + 1, 0);
              immed_idx_of_rank.clear();
              gfx12_non_trap_prefix.assign(n_inst + 1, 0);
              gfx12_cat_prefix.assign(n_inst + 1, std::array<uint32_t, 8>{});
              for (size_t i = 0; i < n_inst; ++i) {
                const auto cat = wave.instructions.at(i).category;
                const bool is_im = (cat == WaveInstCategory::IMMED);
                immed_rank[i + 1] = immed_rank[i] + (is_im ? 1 : 0);
                if (is_im) immed_idx_of_rank.push_back(i);
                gfx12_non_trap_prefix[i + 1] =
                    gfx12_non_trap_prefix[i] +
                    ((cat != WaveInstCategory::TRAP &&
                      cat != WaveInstCategory::WAVE_NOT_FINISHED)
                         ? 1u
                         : 0u);
                gfx12_cat_prefix[i + 1] = gfx12_cat_prefix[i];
                int slot = -1;
                switch (cat) {
                  case WaveInstCategory::VALU:
                    slot = 0;
                    break;
                  case WaveInstCategory::SALU:
                    slot = 1;
                    break;
                  case WaveInstCategory::SMEM:
                    slot = 2;
                    break;
                  case WaveInstCategory::VMEM:
                    slot = 3;
                    break;
                  case WaveInstCategory::FLAT:
                    slot = 4;
                    break;
                  case WaveInstCategory::LDS:
                    slot = 5;
                    break;
                  case WaveInstCategory::MSG:
                    slot = 6;
                    break;
                  case WaveInstCategory::BVH:
                    slot = 7;
                    break;
                  default:
                    break;
                }
                if (slot >= 0) gfx12_cat_prefix[i + 1][slot] += 1u;
              }
              immed_next_stop.assign(n_inst, n_inst);
              size_t stop = n_inst;
              for (size_t i = n_inst; i-- > 0;) {
                immed_next_stop[i] = stop;
                const auto cat = wave.instructions.at(i).category;
                if ((cat != WaveInstCategory::IMMED &&
                     cat != WaveInstCategory::TRAP) ||
                    gfx12_has_pc[i])
                  stop = i;
              }
              gfx12_next_cfg_stop.assign(n_inst, n_inst);
              size_t astop = n_inst;
              for (size_t i = n_inst; i-- > 0;) {
                gfx12_next_cfg_stop[i] = astop;
                const auto cat = wave.instructions.at(i).category;
                if ((gfx12_has_pc[i] && cat != WaveInstCategory::TRAP) ||
                    cat == WaveInstCategory::WAVE_NOT_FINISHED ||
                    cat == WaveInstCategory::JUMP ||
                    cat == WaveInstCategory::NEXT)
                  astop = i;
              }
              gfx12_prev_non_trap.assign(n_inst + 1, n_inst);
              size_t prev_nt = n_inst;
              for (size_t i = 0; i < n_inst; ++i) {
                gfx12_prev_non_trap[i] = prev_nt;
                const auto cat = wave.instructions.at(i).category;
                if (cat != WaveInstCategory::TRAP &&
                    cat != WaveInstCategory::WAVE_NOT_FINISHED)
                  prev_nt = i;
              }
              gfx12_prev_non_trap[n_inst] = prev_nt;
            }
            // Endpoints are strictly ahead of the record being stitched, so
            // their PC markers have yet to be consumed.
            auto gfx12_endpoint_pc =
                [&](size_t idx) -> std::optional<pcinfo_t> {
              if (bValid(insts[idx].pc)) return insts[idx].pc;
              auto it = gfx12_filled_pc_infos.find(idx);
              if (it == gfx12_filled_pc_infos.end()) return std::nullopt;
              return it->second;
            };
            auto get_gfx12_static_seg =
                [&](const assemblyLinePtr& start_la) -> const Gfx12StaticSeg* {
              if (!start_la) return nullptr;
              if (auto c_it = gfx12_static_seg_cache.find(start_la->addr);
                  c_it != gfx12_static_seg_cache.end())
                return &c_it->second;
              std::vector<assemblyLinePtr> walk;
              std::unordered_set<pcinfo_t> in_walk;
              assemblyLinePtr cur = start_la;
              Gfx12StaticSeg base{};
              for (;;) {
                ++g_my_rocperf_tool_wait_bound_steps;
                if (!cur) {
                  base.seg_id = next_gfx12_seg_id++;
                  base.term_kind = Gfx12TermKind::kNull;
                  break;
                }
                if (auto c_it = gfx12_static_seg_cache.find(cur->addr);
                    c_it != gfx12_static_seg_cache.end()) {
                  base = c_it->second;
                  if (!walk.empty()) {
                    const pcinfo_t pred = walk.back()->addr;
                    if (c_it->second.prev_pc && *c_it->second.prev_pc != pred) {
                      base.seg_id = next_gfx12_seg_id++;
                    } else {
                      c_it->second.prev_pc = pred;
                    }
                  }
                  break;
                }
                if (cur->line.find("s_endpgm") == 0) {
                  base.seg_id = next_gfx12_seg_id++;
                  base.term_kind = Gfx12TermKind::kEndpgm;
                  base.term_la = cur;
                  gfx12_static_seg_cache[cur->addr] = base;
                  break;
                }
                if (cur->cat == InstCategory::BRANCH) {
                  base.seg_id = next_gfx12_seg_id++;
                  base.term_kind = Gfx12TermKind::kBranch;
                  base.term_la = cur;
                  gfx12_static_seg_cache[cur->addr] = base;
                  break;
                }
                const bool is_dcall = is_direct_call_line(cur);
                const bool is_ind = is_indirect_transfer_line(cur, 0);
                if (is_dcall || is_ind) {
                  base.seg_id = next_gfx12_seg_id++;
                  base.term_kind =
                      (cur->cat != InstCategory::SALU)
                          ? Gfx12TermKind::kUnbounded
                          : (is_dcall ? Gfx12TermKind::kDirectCall
                                      : Gfx12TermKind::kIndirectXfer);
                  base.term_la = cur;
                  gfx12_static_seg_cache[cur->addr] = base;
                  break;
                }
                if (!in_walk.insert(cur->addr).second) {
                  base.seg_id = next_gfx12_seg_id++;
                  base.term_kind = Gfx12TermKind::kUnbounded;
                  break;
                }
                walk.push_back(cur);
                cur = next_code_safe(cur, false);
              }
              for (size_t i = walk.size(); i-- > 0;) {
                ++g_my_rocperf_tool_wait_bound_steps;
                const auto& ln = walk[i];
                base.dist_to_term += 1;
                if (!is_skipped_category(ln->cat)) {
                  auto& counts = base.to_term;
                  ++counts.max_tok;
                  if (!is_opt_wait_line(ln)) ++counts.min_tok;
                  switch (ln->cat) {
                    case InstCategory::VALU:
                    case InstCategory::V_MOV_B64:
                      ++counts.max_cat[0];
                      break;
                    case InstCategory::SALU:
                      ++counts.max_cat[1];
                      break;
                    case InstCategory::SMEM:
                      ++counts.max_cat[2];
                      break;
                    case InstCategory::VMEM:
                      ++counts.max_cat[3];
                      ++counts.max_cat[4];
                      break;
                    case InstCategory::FLAT:
                      ++counts.max_cat[4];
                      break;
                    case InstCategory::LDS:
                      ++counts.max_cat[5];
                      break;
                    case InstCategory::BVH:
                      ++counts.max_cat[7];
                      break;
                    default:
                      break;
                  }
                  if (can_emit_msg_line(ln)) ++counts.max_cat[6];
                }
                base.prev_pc = (i > 0)
                                   ? std::optional<pcinfo_t>{walk[i - 1]->addr}
                                   : std::nullopt;
                gfx12_static_seg_cache[ln->addr] = base;
              }
              return &gfx12_static_seg_cache.at(start_la->addr);
            };
            auto get_gfx12_call_suffix = [&](assemblyLinePtr call) {
              std::vector<std::pair<Gfx12CallSuffix*, const Gfx12StaticSeg*>>
                  pending;
              Gfx12CallSuffix suffix;
              // A cached suffix gives an upper bound even if an anchor stops
              // alignment before the end of this path. Stop at the first
              // indirect transfer, branch or end of program.
              for (;;) {
                auto [it, inserted] =
                    gfx12_call_suffix_cache.try_emplace(call->addr);
                if (!inserted) {
                  // An in-progress call still has the default unbounded value.
                  suffix = it->second;
                  break;
                }
                ++g_my_rocperf_tool_wait_bound_steps;
                const auto* target =
                    get_gfx12_static_seg(next_code_safe(call, true));
                pending.emplace_back(&it->second, target);
                if (target && target->term_kind == Gfx12TermKind::kDirectCall) {
                  call = target->term_la;
                  continue;
                }
                suffix.term_kind =
                    target ? target->term_kind : Gfx12TermKind::kNull;
                if (suffix.term_kind == Gfx12TermKind::kEndpgm)
                  suffix.counts.add_instruction(6);  // MSG
                if (suffix.term_kind == Gfx12TermKind::kIndirectXfer)
                  suffix.counts.add_instruction(1);  // SALU
                break;
              }
              if (suffix.term_kind != Gfx12TermKind::kUnbounded) {
                for (auto it = pending.rbegin(); it != pending.rend(); ++it) {
                  ++g_my_rocperf_tool_wait_bound_steps;
                  suffix.counts.add_instruction(1);  // SALU
                  if (it->second) suffix.counts.add(it->second->to_term);
                  *it->first = suffix;
                }
              }
              return suffix;
            };
            auto get_gfx12_stop_bounds = [&](const assemblyLinePtr& start_la,
                                             size_t idx,
                                             size_t end_idx) -> Gfx12BoundVals {
              if (!start_la) return Gfx12BoundVals{};
              const bool end_is_wave_end =
                  end_idx >= wave.instructions.size() ||
                  wave.instructions.at(end_idx).category ==
                      WaveInstCategory::WAVE_NOT_FINISHED;
              const bool end_has_pc = !end_is_wave_end && gfx12_has_pc[end_idx];
              const auto anchor =
                  end_has_pc ? gfx12_endpoint_pc(end_idx) : std::nullopt;
              const auto anchor_la =
                  anchor ? resolve_gfx12_anchor(*anchor) : nullptr;
              const bool end_is_branch_tok =
                  !end_is_wave_end && !end_has_pc &&
                  (wave.instructions.at(end_idx).category ==
                       WaveInstCategory::JUMP ||
                   wave.instructions.at(end_idx).category ==
                       WaveInstCategory::NEXT);
              const bool end_is_jump_tok =
                  !end_is_wave_end && !end_has_pc &&
                  wave.instructions.at(end_idx).category ==
                      WaveInstCategory::JUMP;
              const size_t last_nt = gfx12_prev_non_trap[end_idx];
              const uint32_t salu_in_seg =
                  gfx12_cat_prefix[end_idx][1] - gfx12_cat_prefix[idx][1];
              const uint32_t salu_before_last =
                  (last_nt >= idx && last_nt < end_idx)
                      ? (gfx12_cat_prefix[last_nt][1] -
                         gfx12_cat_prefix[idx][1])
                      : 0u;

              Gfx12BoundVals acc{};
              acc.bounded = true;
              acc.require_min_tok = true;
              assemblyLinePtr cur_start = start_la;
              constexpr size_t kMaxCallHops = 8;
              std::array<pcinfo_t, kMaxCallHops> visited_calls{};
              for (size_t hop = 0; hop <= kMaxCallHops; ++hop) {
                const Gfx12StaticSeg* seg = get_gfx12_static_seg(cur_start);
                if (!seg || seg->term_kind == Gfx12TermKind::kUnbounded) {
                  acc.bounded = false;
                  break;
                }
                if (anchor_la) {
                  const bool anchor_at_term =
                      seg->term_la && seg->term_la->addr == anchor_la->addr;
                  const Gfx12TokenCounts* after_anchor = nullptr;
                  if (auto a_it = gfx12_static_seg_cache.find(anchor_la->addr);
                      a_it != gfx12_static_seg_cache.end() &&
                      a_it->second.seg_id == seg->seg_id &&
                      (hop > 0
                           ? (a_it->second.dist_to_term <= seg->dist_to_term)
                           : (a_it->second.dist_to_term < seg->dist_to_term)))
                    after_anchor = &a_it->second.to_term;
                  if (anchor_at_term || after_anchor) {
                    const bool term_is_salu_xfer =
                        seg->term_kind == Gfx12TermKind::kDirectCall ||
                        seg->term_kind == Gfx12TermKind::kIndirectXfer;
                    const uint32_t salu_to_hit_term =
                        acc.counts.max_cat[1] + seg->to_term.max_cat[1] + 1u;
                    if (!term_is_salu_xfer || salu_in_seg < salu_to_hit_term) {
                      acc.counts.add(seg->to_term, after_anchor);
                      break;
                    }
                    acc.require_min_tok = false;
                  }
                }
                acc.counts.add(seg->to_term);

                if (seg->term_kind == Gfx12TermKind::kNull) {
                  acc.require_min_tok = false;
                  break;
                }
                if (seg->term_kind == Gfx12TermKind::kEndpgm) {
                  acc.counts.add_instruction(6);  // MSG
                  acc.require_min_tok = false;
                  break;
                }
                if (seg->term_kind == Gfx12TermKind::kBranch) {
                  acc.require_min_tok =
                      acc.require_min_tok && end_is_branch_tok;
                  break;
                }
                const uint32_t salu_needed = acc.counts.max_cat[1] + 1u;
                if (salu_before_last < salu_needed) {
                  acc.counts.add_instruction(1);  // SALU
                  acc.require_min_tok =
                      acc.require_min_tok && anchor.has_value();
                  break;
                }
                if (seg->term_kind == Gfx12TermKind::kIndirectXfer) {
                  acc.bounded = false;
                  break;
                }
                if (hop == kMaxCallHops) {
                  const auto suffix = get_gfx12_call_suffix(seg->term_la);
                  acc.counts.add(suffix.counts);
                  // An indirect transfer can invalidate the upper bound only
                  // if a SALU record can reach it before the last record.
                  acc.bounded =
                      suffix.term_kind != Gfx12TermKind::kUnbounded &&
                      (suffix.term_kind != Gfx12TermKind::kIndirectXfer ||
                       salu_before_last < acc.counts.max_cat[1]);
                  acc.require_min_tok =
                      acc.require_min_tok &&
                      suffix.term_kind == Gfx12TermKind::kBranch &&
                      end_is_branch_tok;
                  break;
                }
                const auto seen_end = visited_calls.begin() + hop;
                if (std::find(visited_calls.begin(), seen_end,
                              seg->term_la->addr) != seen_end) {
                  acc.bounded = false;
                  break;
                }
                visited_calls[hop] = seg->term_la->addr;
                ++g_my_rocperf_tool_wait_bound_steps;
                acc.counts.add_instruction(1);  // SALU
                if (end_is_wave_end || end_has_pc || end_is_jump_tok) {
                  acc.require_min_tok = false;
                }
                cur_start = next_code_safe(seg->term_la, true);
                if (!cur_start) {
                  acc.require_min_tok = false;
                  break;
                }
              }
              return acc;
            };
            auto rank_to_token_idx = [&](size_t r, size_t end_idx) -> size_t {
              return r >= immed_rank[end_idx] ? end_idx : immed_idx_of_rank[r];
            };
            auto get_immed_chain =
                [&](const assemblyLinePtr& start_la) -> ImmedChainInfo {
              if (auto c_it = immed_chain_cache.find(start_la->addr);
                  c_it != immed_chain_cache.end())
                return c_it->second;
              std::vector<assemblyLinePtr> chain_lines;
              std::unordered_map<pcinfo_t, bool> in_walk;
              assemblyLinePtr cur = start_la;
              ImmedChainInfo info{};
              for (;;) {
                if (!cur) {
                  info = {nullptr, next_immed_chain_id++, 0, 0};
                  break;
                }
                if (auto c_it = immed_chain_cache.find(cur->addr);
                    c_it != immed_chain_cache.end()) {
                  info = c_it->second;
                  break;
                }
                if (!is_skipped_category(cur->cat) &&
                    !is_plain_immed_code(cur)) {
                  info = {cur, next_immed_chain_id++, 0, 0};
                  break;
                }
                if (!in_walk.emplace(cur->addr, true).second) {
                  info = {nullptr, next_immed_chain_id++, 0, 0};
                  break;
                }
                chain_lines.push_back(cur);
                cur = next_code_safe(cur, false);
              }
              for (size_t i = chain_lines.size(); i-- > 0;) {
                const auto& ln = chain_lines[i];
                if (is_skipped_category(ln->cat)) {
                } else if (is_opt_wait_line(ln))
                  info.max_opt++;
                else
                  info.min_req++;
                immed_chain_cache[ln->addr] = info;
              }
              return info;
            };
            struct WaitFrame {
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
            auto gfx12_wait_aligns = [&](size_t start_idx,
                                         assemblyLinePtr start_la,
                                         bool start_check_anchor) -> bool {
              std::vector<WaitFrame> frames;
              size_t idx = start_idx;
              assemblyLinePtr la = std::move(start_la);
              bool check_anchor = start_check_anchor;
              bool result = false;

              for (;;) {
                ++g_my_rocperf_tool_wait_lookahead_steps;
                bool have_result = false;
                while (idx < wave.instructions.size() &&
                       wave.instructions.at(idx).category ==
                           WaveInstCategory::TRAP)
                  idx++;
                if (idx >= wave.instructions.size() ||
                    wave.instructions.at(idx).category ==
                        WaveInstCategory::WAVE_NOT_FINISHED) {
                  result = true;
                  have_result = true;
                } else {
                  if (la && is_skipped_category(la->cat))
                    la = resolve_gfx12_anchor(la->addr);
                  if (!la) {
                    result = false;
                    have_result = true;
                  }
                }

                if (!have_result) {
                  WaitLookKey key{idx, la->addr.code_object_id,
                                  la->addr.address, check_anchor};
                  auto [it, inserted] =
                      wait_lookahead_memo.emplace(key, uint8_t{0});
                  if (!inserted) {
                    result = (it->second == 2);
                    have_result = true;
                  } else if (check_anchor &&
                             has_any_explicit_pc(static_cast<int>(idx))) {
                    if (auto anchor = explicit_pc_at(static_cast<int>(idx))) {
                      if (anchor_matches_safe(*anchor, la->addr)) {
                        it->second = 2;
                        result = true;
                        have_result = true;
                      } else if (is_opt_wait_line(la)) {
                        frames.push_back(WaitFrame{key});
                        la = next_code_safe(la, false);
                        continue;
                      } else {
                        it->second = 1;
                        result = false;
                        have_result = true;
                      }
                    } else {
                      it->second = 2;
                      result = true;
                      have_result = true;
                    }
                  } else if (is_plain_immed_code(la) &&
                             wave.instructions.at(idx).category ==
                                 WaveInstCategory::IMMED) {
                    const size_t end_idx = immed_next_stop[idx];
                    const size_t r_base = immed_rank[idx];
                    const size_t avail = immed_rank[end_idx] - r_base;
                    const ImmedChainInfo chain = get_immed_chain(la);
                    bool anchor_resolved = false;
                    if (end_idx < wave.instructions.size() &&
                        gfx12_has_pc[end_idx]) {
                      if (auto anchor = gfx12_endpoint_pc(end_idx)) {
                        const auto anchor_la = resolve_gfx12_anchor(*anchor);
                        if (anchor_la && is_plain_immed_code(anchor_la)) {
                          const ImmedChainInfo anchor_chain =
                              get_immed_chain(anchor_la);
                          if (anchor_chain.chain_id == chain.chain_id &&
                              anchor_chain.min_req <= chain.min_req &&
                              anchor_chain.max_opt <= chain.max_opt) {
                            const size_t min_a =
                                chain.min_req - anchor_chain.min_req;
                            const size_t max_a =
                                chain.max_opt - anchor_chain.max_opt;
                            anchor_resolved = true;
                            result = (min_a <= avail && avail <= min_a + max_a);
                            it->second = result ? 2 : 1;
                            have_result = true;
                          }
                        }
                      } else if (avail <= chain.min_req + chain.max_opt) {
                        anchor_resolved = true;
                        it->second = 2;
                        result = true;
                        have_result = true;
                      }
                    }
                    if (!anchor_resolved) {
                      const bool at_wave_end =
                          end_idx >= wave.instructions.size() ||
                          wave.instructions.at(end_idx).category ==
                              WaveInstCategory::WAVE_NOT_FINISHED;
                      if (at_wave_end &&
                          avail <= chain.min_req + chain.max_opt) {
                        it->second = 2;
                        result = true;
                        have_result = true;
                      } else if (avail < chain.min_req) {
                        it->second = 1;
                        result = false;
                        have_result = true;
                      } else if (!chain.end_la) {
                        result = false;
                        it->second = 1;
                        have_result = true;
                      } else {
                        const size_t r_hi =
                            r_base +
                            std::min(avail, chain.min_req + chain.max_opt);
                        const bool need_zero_alt =
                            (chain.min_req == 0 && !check_anchor);
                        const size_t r_lo = need_zero_alt
                                                ? (r_base + 1)
                                                : (r_base + chain.min_req);
                        if (r_lo > r_hi) {
                          frames.push_back(WaitFrame{key});
                          la = chain.end_la;
                          check_anchor = false;
                          continue;
                        }
                        const RunEndKey rc_key{
                            chain.end_la->addr.code_object_id,
                            chain.end_la->addr.address, end_idx};
                        auto& rc = run_end_cache[rc_key];
                        if (rc.has_true_in(r_lo, r_hi)) {
                          it->second = 2;
                          result = true;
                          have_result = true;
                        } else if (auto next_rank =
                                       rc.next_unchecked(r_lo, r_hi)) {
                          WaitFrame frame{key};
                          frame.is_chain = true;
                          frame.rc_key = rc_key;
                          frame.rc_end_la = chain.end_la;
                          frame.rc_lo_rank = r_lo;
                          frame.rc_hi_rank = r_hi;
                          frame.rc_cur_rank = *next_rank;
                          if (need_zero_alt) {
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
                        } else if (need_zero_alt) {
                          frames.push_back(WaitFrame{key});
                          la = chain.end_la;
                          check_anchor = false;
                          continue;
                        } else {
                          it->second = 1;
                          result = false;
                          have_result = true;
                        }
                      }
                    }
                  } else if (is_opt_wait_line(la)) {
                    auto after_wait = next_code_safe(la, false);
                    frames.push_back(WaitFrame{key});
                    la = std::move(after_wait);
                    continue;
                  } else {
                    auto inst2cat = wave.instructions.at(idx).category;
                    auto line2cat = la->cat;
                    bool pruned = false;
                    if (line2cat != InstCategory::BRANCH &&
                        !is_indirect_transfer_line(la, 0) &&
                        !is_direct_call_line(la)) {
                      const size_t seg_end = gfx12_next_cfg_stop[idx];
                      const Gfx12BoundVals bv =
                          get_gfx12_stop_bounds(la, idx, seg_end);
                      if (bv.bounded) {
                        const uint32_t rem_tok =
                            gfx12_non_trap_prefix[seg_end] -
                            gfx12_non_trap_prefix[idx];
                        if (rem_tok > bv.counts.max_tok ||
                            (bv.require_min_tok &&
                             rem_tok < bv.counts.min_tok)) {
                          pruned = true;
                        } else {
                          for (size_t c = 0; c < 8; ++c) {
                            if (gfx12_cat_prefix[seg_end][c] -
                                    gfx12_cat_prefix[idx][c] >
                                bv.counts.max_cat[c]) {
                              pruned = true;
                              break;
                            }
                          }
                        }
                      }
                    }
                    if (pruned || !lookahead_inst_matches(inst2cat, la)) {
                      it->second = 1;
                      result = false;
                      have_result = true;
                    } else {
                      size_t next_idx = idx + 1;
                      if (la->line.find("s_endpgm") == 0) {
                        while (next_idx < wave.instructions.size() &&
                               wave.instructions.at(next_idx).category ==
                                   WaveInstCategory::TRAP)
                          next_idx++;
                        result = next_idx >= wave.instructions.size() ||
                                 wave.instructions.at(next_idx).category ==
                                     WaveInstCategory::WAVE_NOT_FINISHED;
                        it->second = result ? 2 : 1;
                        have_result = true;
                      } else {
                        bool followed_indirect = false;
                        if (is_indirect_transfer_line(la, inst2cat)) {
                          size_t target_idx = next_idx;
                          while (target_idx < wave.instructions.size() &&
                                 wave.instructions.at(target_idx).category ==
                                     WaveInstCategory::TRAP)
                            target_idx++;
                          if (target_idx >= wave.instructions.size() ||
                              wave.instructions.at(target_idx).category ==
                                  WaveInstCategory::WAVE_NOT_FINISHED) {
                            it->second = 2;
                            result = true;
                            have_result = true;
                            followed_indirect = true;
                          } else if (has_any_explicit_pc(
                                         static_cast<int>(target_idx))) {
                            followed_indirect = true;
                            if (auto target = explicit_pc_at(
                                    static_cast<int>(target_idx))) {
                              assemblyLinePtr target_la = nullptr;
                              try {
                                target_la = pctranslator->getcode(*target);
                              } catch (...) {
                                target_la = nullptr;
                              }
                              if (!target_la) {
                                it->second = 2;
                                result = true;
                                have_result = true;
                              } else {
                                frames.push_back(WaitFrame{key});
                                idx = target_idx;
                                la = std::move(target_la);
                                check_anchor = false;
                                continue;
                              }
                            } else {
                              it->second = 2;
                              result = true;
                              have_result = true;
                            }
                          }
                        }
                        if (!followed_indirect) {
                          auto next_la = next_code_safe(
                              la, (line2cat == InstCategory::BRANCH &&
                                   inst2cat == WaveInstCategory::JUMP) ||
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

                while (!frames.empty()) {
                  WaitFrame& top = frames.back();
                  if (top.is_chain) {
                    auto& rc = run_end_cache[top.rc_key];
                    rc.mark_checked(top.rc_cur_rank, result);
                    if (result ||
                        rc.has_true_in(top.rc_lo_rank, top.rc_hi_rank)) {
                      result = true;
                      wait_lookahead_memo[top.key] = 2;
                      frames.pop_back();
                    } else if (auto next_rank = rc.next_unchecked(
                                   top.rc_lo_rank, top.rc_hi_rank)) {
                      top.rc_cur_rank = *next_rank;
                      idx = rank_to_token_idx(top.rc_cur_rank,
                                              top.rc_key.end_idx);
                      la = top.rc_end_la;
                      check_anchor = true;
                      have_result = false;
                      break;
                    } else if (top.has_alt) {
                      top.is_chain = false;
                      top.has_alt = false;
                      idx = top.alt_idx;
                      la = std::move(top.alt_la);
                      check_anchor = top.alt_check_anchor;
                      have_result = false;
                      break;
                    } else {
                      wait_lookahead_memo[top.key] = 1;
                      result = false;
                      frames.pop_back();
                    }
                  } else if (result) {
                    wait_lookahead_memo[top.key] = 2;
                    frames.pop_back();
                  } else if (top.has_alt) {
                    top.has_alt = false;
                    idx = top.alt_idx;
                    la = std::move(top.alt_la);
                    check_anchor = top.alt_check_anchor;
                    have_result = false;
                    break;
                  } else {
                    wait_lookahead_memo[top.key] = 1;
                    frames.pop_back();
                  }
                }
                if (have_result) break;
              }
              return result;
            };
            addEntry =
                gfx12_wait_aligns(static_cast<size_t>(inst_index), next, false);
            if (addEntry && !in_mismatch_scan) {
              const size_t ambig_end_idx =
                  immed_next_stop[static_cast<size_t>(inst_index)];
              const ImmedChainInfo ambig_chain = get_immed_chain(line);
              const AmbiguousSpanKey span_key{ambig_chain.chain_id,
                                              ambig_end_idx};
              if (reported_ambiguous_spans.count(span_key) == 0 &&
                  gfx12_wait_aligns(static_cast<size_t>(inst_index + 1), next,
                                    true)) {
                reported_ambiguous_spans.insert(span_key);
                bool has_stop_pc = false;
                pcinfo_t stop_pc{0, 0};
                if (ambig_end_idx < wave.instructions.size() &&
                    gfx12_has_pc[ambig_end_idx]) {
                  if (auto anchor = gfx12_endpoint_pc(ambig_end_idx)) {
                    const auto anchor_la = resolve_gfx12_anchor(*anchor);
                    if (anchor_la && is_plain_immed_code(anchor_la)) {
                      const ImmedChainInfo anchor_chain =
                          get_immed_chain(anchor_la);
                      if (anchor_chain.chain_id == ambig_chain.chain_id &&
                          anchor_chain.min_req <= ambig_chain.min_req &&
                          anchor_chain.max_opt <= ambig_chain.max_opt &&
                          (anchor_chain.min_req < ambig_chain.min_req ||
                           anchor_chain.max_opt < ambig_chain.max_opt)) {
                        has_stop_pc = true;
                        stop_pc = anchor_la->addr;
                      }
                    }
                  }
                }
                const AmbiguousRangeKey range_key{
                    line->addr.code_object_id, line->addr.address,
                    stop_pc.code_object_id, stop_pc.address, has_stop_pc};
                if (reported_ambiguous_ranges.insert(range_key).second) {
                  std::vector<pcinfo_t> ambig_pcs;
                  std::unordered_set<pcinfo_t> seen_walk;
                  ambig_pcs.push_back(line->addr);
                  seen_walk.insert(line->addr);
                  assemblyLinePtr cur = next;
                  while (cur) {
                    while (cur && is_skipped_category(cur->cat))
                      cur = next_code_safe(cur, false);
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
                    notify_stitch_ambiguous_wait(ambig_pcs.data(),
                                                 ambig_pcs.size());
                }
              }
            }
          }

          if (addEntry) {
            if (!in_mismatch_scan || barrier_gap.empty() ||
                barrier_gap.back().first != inst_index)
              barrier_gap.push_back({inst_index, line->addr});
            continue;
          }
        }

        if (is_direct_call_line(line) &&
            (inst.category == WaveInstCategory::SALU ||
             inst.category == WaveInstCategory::JUMP)) {
          next_failed_pc.reset();
          if (successor_needs_direct_call_target(inst_index + 1)) {
            try {
              next = pctranslator->jump(*line);
            } catch (...) {
              notify_stitch_required_failure(
                  bValid(line->to_line) ? line->to_line : line->addr);
              throw;
            }
          } else if (gfxip == 12 && wave.exclude_barrier_wait &&
                     bValid(line->to_line)) {
            next = next_code_safe(line, true);
          } else {
            next = nullptr;
          }
        } else if (is_trivial_match(inst.category, line->cat)) {
          // line->print();
        } else if (line->cat == InstCategory::BRANCH) {
          if (inst.category != WaveInstCategory::JUMP) break;
          next_failed_pc.reset();
          if (successor_needs_target(inst_index + 1)) {
            try {
              next = pctranslator->jump(*line);
            } catch (...) {
              notify_stitch_required_failure(
                  bValid(line->to_line) ? line->to_line : line->addr);
              throw;
            }
          } else if (gfxip == 12 && wave.exclude_barrier_wait &&
                     bValid(line->to_line)) {
            next = next_code_safe(line, true);
          } else {
            next = nullptr;
          }
        } else if (gfxip == 12 && line->cat == InstCategory::V_MOV_B64 &&
                   inst.category == WaveInstCategory::VALU) {
          inst.duration = std::max(inst.duration, inst.stall + 2);
        } else if (gfxip == 9 && line->cat == InstCategory::MFMA_SCALE &&
                   inst.category == WaveInstCategory::VALU) {
          // MFMA_SCALE requires manual intervation for the scale part
          int64_t prev_min_time = wave.begin_time;
          int64_t next_min_time = wave.end_time;
          if (inst_index > 0)
            prev_min_time = insts.at(inst_index - 1).time +
                            insts.at(inst_index - 1).duration;
          if (inst_index < insts.size() - 1)
            next_min_time = insts.at(inst_index + 1).time;

          // LD_SCALE part should start 4 cycles earlier and end at same point
          inst.duration += 4;
          if (inst.time > prev_min_time) {
            inst.time -= 4;
            // LD_SCALE tends to have a 4-cycle gap with LDS, so we add another
            // 4 cycles
            if (inst.time + inst.duration < next_min_time) inst.duration += 4;
          } else if (inst.time + inst.duration > next_min_time) {
            // If we cant fit in the trace, then dont increase duration
            inst.duration -= 4;
          }
        } else if (gfxip == 9 && line->cat == InstCategory::GFX9_BARRIER) {
          // GFX9 Barriers can emit 2 tokens: MSG for entry and IMMED for exit.
          if (inst.category == WaveInstCategory::MSG) {
            if (pair_gfx9_barrier_second_token(inst, inst_index + 1, *line))
              inst_index++;
          } else
            bMatched = inst.category == WaveInstCategory::IMMED;
        } else {
          bMatched = false;
          if (gfxip == 9 && next && insts.size() > inst_index + 1 &&
              !has_any_explicit_pc(inst_index + 1) &&
              line->line.find("s_endpgm") != 0 && !is_direct_call_line(line) &&
              insts.at(inst_index + 1).category == line->cat &&
              inst.category == next->cat) {
            inst.pc = next->addr;
            insts.at(inst_index + 1).pc = line->addr;
            line->parsed = true;
            next->parsed = true;
            prev_was_indirect_transfer =
                is_indirect_transfer_line(next, inst.category);
            prev_was_direct_call = is_direct_call_line(next);
            inst_index += 2;
            num_failed_stitches = 0;
            in_mismatch_scan = false;
            first_trap_index.reset();
            next_failed_pc.reset();
            if (is_direct_call_line(next)) {
              if (successor_needs_direct_call_target(inst_index)) {
                try {
                  next = pctranslator->jump(*next);
                } catch (...) {
                  notify_stitch_required_failure(
                      bValid(next->to_line) ? next->to_line : next->addr);
                  throw;
                }
              } else {
                next = nullptr;
              }
            } else {
              const pcinfo_t after_pc = next->next;
              try {
                next = pctranslator->getcode(after_pc);
              } catch (...) {
                next = nullptr;
                next_failed_pc = after_pc;
              }
            }
            continue;
          } else if (gfxip != 9 && inst.category == WaveInstCategory::IMMED &&
                     skippable(line->cat)) {
            bMatched = true;
            skipped_immed++;
          } else if (line->line.find("s_waitcnt") == 0 ||
                     line->line.find("_load_") != std::string::npos) {
            if (skipped_immed > 0 && line->line.find("s_waitcnt") == 0) {
              bMatched = true;
              skipped_immed -= 1;
            } else if (line->line.find("scratch_") == std::string::npos) {
              break;
            }
          }
        }

        // std::cout << bMatched << " " << inst.category << " " <<
        // int(line->cat) << " " << line->line << std::endl;

        if (bMatched) {
          inst.pc = line->addr;
          inst_index++;
          num_failed_stitches = 0;
          in_mismatch_scan = false;
          first_trap_index.reset();
          prev_was_indirect_transfer =
              is_indirect_transfer_line(line, inst.category);
          prev_was_direct_call = is_direct_call_line(line);
          line->parsed = true;
        } else {
          num_failed_stitches++;
          in_mismatch_scan = true;
        }
      }

      if (wave_not_finished || !resume_at_next_pc_info()) break;
    }
    validate_remaining_pc_infos();
    return {matched_count(), barrier_gap};
  }
};

void insert_gfx12_barrier_wait_patched(WaveDataInternal& wave,
                                       const barrier_list_t& barriers) {
  if (wave.instructions.empty() || barriers.empty()) return;

  std::vector<Instruction> insts{};
  std::vector<att_wave_state_t> wstates{};

  insts.reserve(barriers.size() + wave.instructions.size());
  wstates.reserve(barriers.size() + wave.timeline.size());

  size_t prev_index = 0;
  bool has_prev = false;
  size_t timeline_index = 0;
  int64_t current_time = wave.begin_time;

  for (size_t b = 0; b < barriers.size();) {
    const size_t index = barriers[b].first;
    size_t b_end = b + 1;
    while (b_end < barriers.size() && barriers[b_end].first == index) ++b_end;

    if (has_prev && index <= prev_index) {
      b = b_end;
      continue;
    }
    has_prev = true;

    std::vector<pcinfo_t> group_pcs;
    std::unordered_set<pcinfo_t> seen_pcs;
    const size_t group_span = b_end - b;
    if (group_span > 1) {
      group_pcs.reserve(group_span);
      seen_pcs.reserve(group_span);
    }
    for (size_t k = b; k < b_end; ++k) {
      const pcinfo_t pc = barriers[k].second;
      ++g_my_rocperf_tool_barrier_dedup_checks;
      if (group_span == 1 || seen_pcs.insert(pc).second)
        group_pcs.push_back(pc);
    }
    b = b_end;
    if (group_pcs.empty()) continue;

    insts.insert(insts.end(), wave.instructions.begin() + prev_index,
                 wave.instructions.begin() + index);

    auto prev_end = index ? wave.instructions.at(index - 1).time +
                                wave.instructions.at(index - 1).duration
                          : wave.begin_time;
    auto& current = wave.instructions.at(index);

    int64_t gap_start = std::min(prev_end, current.time);
    int64_t total_dur = current.time - gap_start;

    while (current_time <= gap_start && timeline_index < wave.timeline.size()) {
      current_time += wave.timeline[timeline_index].duration;
      wstates.push_back(wave.timeline[timeline_index]);
      timeline_index++;
    }

    constexpr int64_t kMaxI32Dur = std::numeric_limits<int32_t>::max();
    if (total_dur > 0 && wave.timeline.size() && !wstates.empty() &&
        wstates.back().duration >= current_time - gap_start &&
        current_time >= current.time &&
        total_dur <= std::numeric_limits<int>::max() &&
        current_time - gap_start <= std::numeric_limits<int>::max()) {
      wstates.back().duration -= current_time - gap_start;
      int type = wstates.back().type;
      wstates.push_back(att_wave_state_t{.type = WaveslotState::WS_WAIT,
                                         .duration = int(total_dur)});
      wstates.push_back(att_wave_state_t{
          .type = type, .duration = int(current_time - gap_start - total_dur)});
    }

    const size_t n = group_pcs.size();
    const bool any_clamped =
        total_dur > 0 && ((total_dur + static_cast<int64_t>(n) - 1) /
                          static_cast<int64_t>(n)) > kMaxI32Dur;
    if ((n > 1 && total_dur > 0) || any_clamped)
      notify_stitch_estimated_wait_split(group_pcs.data(), n, total_dur);
    int64_t cursor = gap_start;
    for (size_t g = 0; g < n; ++g) {
      int64_t seg_dur = 0;
      if (total_dur > 0)
        seg_dur =
            total_dur / static_cast<int64_t>(n) +
            (static_cast<int64_t>(g) < (total_dur % static_cast<int64_t>(n))
                 ? 1
                 : 0);
      else if (g == 0)
        seg_dur = total_dur;
      const int64_t clamped_dur =
          seg_dur > kMaxI32Dur ? kMaxI32Dur : (seg_dur < 0 ? 0 : seg_dur);
      Instruction inst{};
      inst.category = WaveInstCategory::IMMED;
      inst.pc = group_pcs[g];
      inst.time = cursor;
      inst.duration = static_cast<int32_t>(clamped_dur);
      inst.stall = 0;
      cursor += seg_dur;
      insts.push_back(std::move(inst));
    }
    prev_index = index;
  }

  insts.insert(insts.end(), wave.instructions.begin() + prev_index,
               wave.instructions.end());
  while (timeline_index < wave.timeline.size()) {
    wstates.push_back(wave.timeline[timeline_index]);
    timeline_index++;
  }

  wave.instructions = std::move(insts);
  wave.timeline = std::move(wstates);
}

}  // namespace
