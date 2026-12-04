#pragma once

#include "llvm/ADT/DenseMapInfo.h"
#include "llvm/ADT/Hashing.h"

#include "trace_decoder_types.h"

#include <cstdint>
#include <vector>

namespace my_rocperf_tool {

struct BackEdge {
  uint64_t code_object_id;
  uint64_t source_addr;  // branch PC (end of loop body)
  uint64_t target_addr;  // loop header PC (start of loop)

  bool operator==(const BackEdge& other) const {
    return code_object_id == other.code_object_id &&
           source_addr == other.source_addr && target_addr == other.target_addr;
  }

  // Whether `pc` lies in the loop body, header and branch included.
  bool contains(const rocprofiler_thread_trace_decoder_pc_t& pc) const {
    return pc.code_object_id == code_object_id && pc.address >= target_addr &&
           pc.address <= source_addr;
  }
};

struct LoopStats {
  uint32_t iteration_count = 0;
  uint64_t total_inst_count = 0;
  uint64_t total_duration = 0;
  uint64_t total_stall = 0;
  uint64_t total_idle = 0;

  // Adds the passes `other` covers. The one merge: of a pass into its wave's
  // loop, and of a wave's loop into an aggregate over waves.
  LoopStats& operator+=(const LoopStats& other) {
    iteration_count += other.iteration_count;
    total_inst_count += other.total_inst_count;
    total_duration += other.total_duration;
    total_stall += other.total_stall;
    total_idle += other.total_idle;
    return *this;
  }
};

struct DetectedLoop {
  BackEdge back_edge;
  LoopStats stats;
};

struct WaveLoopInfo {
  uint8_t cu;
  uint8_t simd;
  uint8_t wave_id;
  // The wave's position among those its trace's WaveAnalysis analyzed, which
  // tells apart waves that ran in the same slot. detect_loops cannot know it
  // and leaves 0.
  uint64_t wave_index = 0;
  std::vector<DetectedLoop> loops;
};

/// Non-negative duration cycles for unsigned totals. Preserves negative signed
/// durations on the record itself for DurationBelowStall diagnostics.
inline uint64_t duration_cycles(
    const rocprofiler_thread_trace_decoder_inst_t& inst) {
  return inst.duration > 0 ? static_cast<uint64_t>(inst.duration) : 0;
}

/// Compute idle time (wide 64-bit cycles) for an instruction given the previous
/// instruction's end time. Returns the idle value and updates last_time.
inline uint64_t compute_idle_cycles(
    const rocprofiler_thread_trace_decoder_inst_t& inst, int64_t& last_time) {
  uint64_t idle = 0;
  if (inst.time >= last_time)
    idle = static_cast<uint64_t>(inst.time - last_time);
  last_time = inst.time + static_cast<int64_t>(duration_cycles(inst));
  return idle;
}

/// Compute idle time for an instruction given the previous instruction's
/// end time. Returns the idle value and updates last_time.
inline uint32_t compute_idle(
    const rocprofiler_thread_trace_decoder_inst_t& inst, int64_t& last_time) {
  return static_cast<uint32_t>(compute_idle_cycles(inst, last_time));
}

/// Returns true if this instruction should be skipped (null PC).
inline bool is_null_pc(const rocprofiler_thread_trace_decoder_inst_t& inst) {
  return inst.pc.code_object_id == 0 && inst.pc.address == 0;
}

/// Detect loops in a wave's instruction trace via back-edge analysis.
///
/// Expects each s_barrier's MSG+IMMED token pair coalesced into one record,
/// as WaveAnalysis does before calling this; uncoalesced, every pass through
/// a body holding a barrier counts it as two instructions.
///
/// When multiple discovered back-edges share a loop header, dynamic nesting is
/// inferred from closing-branch exit order, non-taken closing branches, and
/// exclusive PCs observed on confirmed loop-exit passes. For partial waves cut
/// off before any shared-header exit (where two unconditional shared-header
/// layouts can produce identical record sequences), the detector falls back
/// deterministically to back-edge source-address order (treating the higher-
/// address out-of-line back-edge as inner).
WaveLoopInfo detect_loops(const rocprofiler_thread_trace_decoder_wave_t& wave);
WaveLoopInfo detect_loops(const rocprofiler_thread_trace_decoder_wave_t& wave,
                          bool wave_complete);

namespace detail {
/// Number of graph-search edge expansions performed by `taken_reachable` during
/// the current thread's most recent `detect_loops` call (for deterministic
/// algorithmic-complexity testing without widening public result structs).
uint64_t last_detect_loops_reachability_visits();
/// Number of edge visits performed by `close_transitively` during the current
/// thread's most recent `detect_loops` call.
uint64_t last_detect_loops_transitive_visits();
/// Number of indexed closing-branch lookups and directed-pair nesting checks
/// performed for shared-header loops during the current thread's most recent
/// `detect_loops` call.
uint64_t last_detect_loops_shared_header_pair_checks();
/// Number of candidate pending-exit header lookups evaluated during the current
/// thread's most recent `detect_loops` call.
uint64_t last_detect_loops_pending_exit_checks();
/// Number of records examined per loop during invocation-entry discovery in
/// the current thread's most recent `detect_loops` call.
uint64_t last_detect_loops_entry_discovery_visits();
}  // namespace detail

}  // namespace my_rocperf_tool

namespace llvm {
template <>
struct DenseMapInfo<my_rocperf_tool::BackEdge> {
  using UInt64Info = DenseMapInfo<uint64_t>;

  static my_rocperf_tool::BackEdge getEmptyKey() {
    return {UInt64Info::getEmptyKey(), UInt64Info::getEmptyKey(),
            UInt64Info::getEmptyKey()};
  }

  static my_rocperf_tool::BackEdge getTombstoneKey() {
    return {UInt64Info::getTombstoneKey(), UInt64Info::getTombstoneKey(),
            UInt64Info::getTombstoneKey()};
  }

  static unsigned getHashValue(const my_rocperf_tool::BackEdge& val) {
    return hash_combine(UInt64Info::getHashValue(val.code_object_id),
                        UInt64Info::getHashValue(val.source_addr),
                        UInt64Info::getHashValue(val.target_addr));
  }

  static bool isEqual(const my_rocperf_tool::BackEdge& lhs,
                      const my_rocperf_tool::BackEdge& rhs) {
    return lhs == rhs;
  }
};
}  // namespace llvm
