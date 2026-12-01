#include "load_issue_stall.h"

#include "my_rocperf_tool/att_output_dir.h"
#include "my_rocperf_tool/disassembler.h"
#include "my_rocperf_tool/inst_report.h"
#include "my_rocperf_tool/loop_detection.h"
#include "my_rocperf_tool/loop_profile.h"
#include "my_rocperf_tool/loop_report.h"
#include "my_rocperf_tool/report_document.h"
#include "my_rocperf_tool/wave_analysis.h"

#include "stitch_provenance.h"
#include "trace_decoder_api.h"
#include "trace_decoder_types.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"

#include "fmt/base.h"
#include "fmt/format.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#ifdef ENABLE_TIMERS
#include "llvm/Support/TimeProfiler.h"

static constexpr unsigned kTimeTraceGranularityUs = 0;

#define PHASE_TIMER_CONCAT_(a, b) a##b
#define PHASE_TIMER_CONCAT(a, b) PHASE_TIMER_CONCAT_(a, b)
#define PHASE_TIMER(name) \
  llvm::TimeTraceScope PHASE_TIMER_CONCAT(_phase_timer_, __LINE__)(name)

// The profiler instance is per-thread: a worker's scopes are silently dropped
// unless it initializes one, and they reach the output only if it hands the
// instance back before the main thread writes. Declare this first in a thread
// body so it outlives everything it is meant to time.
struct WorkerPhaseTimers {
  WorkerPhaseTimers() {
    llvm::timeTraceProfilerInitialize(kTimeTraceGranularityUs, "worker");
  }
  ~WorkerPhaseTimers() { llvm::timeTraceProfilerFinishThread(); }
};
#define WORKER_PHASE_TIMERS() WorkerPhaseTimers _worker_phase_timers
#else
#define PHASE_TIMER(name) ((void)0)
#define WORKER_PHASE_TIMERS() ((void)0)
#endif

namespace my_rocperf_tool {

bool triggers_decoder_classifier_init(std::string_view inst_text) {
  if (inst_text.empty()) return false;
  if (inst_text.find("branch") != std::string_view::npos) return false;
  if (inst_text.rfind("v_", 0) == 0) return false;
  return true;
}

namespace {

// What the decoder's callbacks share through their void* userdata while one
// trace decodes: the trace, handed over on the first se_data call; the run's
// code objects, which answer ISA queries; and the analysis each decoded wave
// is forwarded to.
struct trace_decoder_context {
  bool first_run = true;
  bool classifier_initialized = false;
  std::unique_ptr<llvm::MemoryBuffer> att_data;
  const Disassembler& disas;
  WaveAnalysis& analysis;
  // The first code object id the decoder asked about that the run lacks.
  std::optional<uint64_t> unknown_code_object_id;
  // The first raw address (code_object_id == 0) that could not be mapped to a
  // code object (from an ISA query or a nonzero raw-PC wave record).
  std::optional<uint64_t> unresolved_raw_pc_addr;
  // The first code-object disassembly/lookup error encountered during decode
  // (shared with WaveAnalysis's classifier).
  std::optional<std::string>& code_object_decode_error;
  // Failed ISA lookups (out-of-range PC or failed decode of a section)
  // observed while stitching the current wave, cleared on each RECORD_WAVE
  // batch. The provenance-instrumented Stitcher reports required failures via
  // on_stitch_required_isa_failure; keeping the error text here lets it report
  // the exact LLVM diagnostic (and preserves the error if parse_data aborts
  // before RECORD_WAVE).
  struct FailedIsaLookup {
    rocprofiler_thread_trace_decoder_pc_t pc;
    std::string error;
  };
  std::vector<FailedIsaLookup> wave_failed_isa_lookups;
  // Native wave completion flag from Stitcher::stitch (defaults to true for
  // callbacks that do not go through Stitcher).
  bool current_wave_complete = true;
  // Consecutive omitted gfx12 s_barrier_wait groups whose shared gap was
  // split into estimated per-PC durations.
  struct EstimatedWaitKey {
    std::vector<rocprofiler_thread_trace_decoder_pc_t> pcs;
    bool operator==(const EstimatedWaitKey& o) const {
      if (pcs.size() != o.pcs.size()) return false;
      for (size_t k = 0; k < pcs.size(); ++k) {
        if (pcs[k].code_object_id != o.pcs[k].code_object_id ||
            pcs[k].address != o.pcs[k].address)
          return false;
      }
      return true;
    }
  };
  struct EstimatedWaitKeyHash {
    size_t operator()(const EstimatedWaitKey& k) const noexcept {
      size_t h = std::hash<size_t>{}(k.pcs.size());
      for (const auto& pc : k.pcs) {
        h ^= std::hash<uint64_t>{}(pc.code_object_id) + 0x9e3779b97f4a7c15ULL +
             (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(pc.address) + 0x9e3779b97f4a7c15ULL +
             (h << 6) + (h >> 2);
      }
      return h;
    }
  };
  struct EstimatedWaitSplit {
    std::vector<rocprofiler_thread_trace_decoder_pc_t> pcs;
    int64_t total_cycles = 0;
    uint64_t occurrences = 0;
    bool clamped_i32 = false;
  };
  std::vector<EstimatedWaitSplit> pending_wave_estimated_splits;
  std::vector<EstimatedWaitSplit> estimated_wait_splits;
  std::unordered_map<EstimatedWaitKey, size_t, EstimatedWaitKeyHash>
      estimated_wait_split_index;
  struct AmbiguousWaitGroup {
    std::vector<rocprofiler_thread_trace_decoder_pc_t> pcs;
    uint64_t occurrences = 0;
  };
  std::vector<AmbiguousWaitGroup> pending_wave_ambiguous_waits;
  std::vector<AmbiguousWaitGroup> ambiguous_wait_groups;
  std::unordered_map<EstimatedWaitKey, size_t, EstimatedWaitKeyHash>
      ambiguous_wait_group_index;
  // Distinct non-NONE decoder INFO notifications in first-seen order.
  std::vector<rocprofiler_thread_trace_decoder_info_t> decoder_infos;
  int target_simd = -1;

  trace_decoder_context(const Disassembler& disas, WaveAnalysis& analysis,
                        std::optional<std::string>& code_object_decode_error,
                        int target_simd)
      : disas(disas),
        analysis(analysis),
        code_object_decode_error(code_object_decode_error),
        target_simd(target_simd) {}
};

std::optional<uint64_t> parse_dispatch_id_from_path(const std::string& path) {
  auto name = std::filesystem::path(path).filename().string();
  const std::string marker = "_dispatch_";
  auto marker_pos = name.rfind(marker);
  if (marker_pos == std::string::npos) return std::nullopt;
  auto digit_pos = marker_pos + marker.size();
  if (digit_pos >= name.size() ||
      !std::isdigit(static_cast<unsigned char>(name[digit_pos])))
    return std::nullopt;
  return std::stoull(name.substr(digit_pos));
}

uint64_t att_decoder_se_data_callback(uint8_t** buffer, uint64_t* buffer_size,
                                      void* userdata) {
  auto& ctx = *reinterpret_cast<trace_decoder_context*>(userdata);
  if (!ctx.first_run) {
    return 0;
  }
  ctx.first_run = false;
  uint64_t data_size = ctx.att_data->getBufferSize();
  *buffer_size = data_size;
  // The decoder only reads the trace through this pointer (it parses a
  // const uint8_t*); its callback type is just not const-qualified.
  *buffer = reinterpret_cast<uint8_t*>(
      const_cast<char*>(ctx.att_data->getBufferStart()));
  return data_size;
}

void record_wave_isa_failure(trace_decoder_context& ctx,
                             rocprofiler_thread_trace_decoder_pc_t pc,
                             llvm::Error err) {
  auto it =
      std::find_if(ctx.wave_failed_isa_lookups.begin(),
                   ctx.wave_failed_isa_lookups.end(), [&](const auto& entry) {
                     return entry.pc.code_object_id == pc.code_object_id &&
                            entry.pc.address == pc.address;
                   });
  if (it != ctx.wave_failed_isa_lookups.end()) {
    llvm::consumeError(std::move(err));
    return;
  }
  ctx.wave_failed_isa_lookups.push_back({pc, llvm::toString(std::move(err))});
}

void on_stitch_wave_begin(int is_complete, void* userdata) {
  auto& ctx = *reinterpret_cast<trace_decoder_context*>(userdata);
  ctx.current_wave_complete = (is_complete != 0);
  ctx.pending_wave_estimated_splits.clear();
  ctx.pending_wave_ambiguous_waits.clear();
}

void on_stitch_estimated_wait_split(
    const rocprofiler_thread_trace_decoder_pc_t* pcs, size_t pc_count,
    int64_t total_cycles, void* userdata) {
  auto& ctx = *reinterpret_cast<trace_decoder_context*>(userdata);
  constexpr int64_t kMaxI32Dur = std::numeric_limits<int32_t>::max();
  if (!pcs || pc_count == 0 || total_cycles <= 0) return;
  const bool clamped = ((total_cycles + static_cast<int64_t>(pc_count) - 1) /
                        static_cast<int64_t>(pc_count)) > kMaxI32Dur;
  if (pc_count < 2 && !clamped) return;
  trace_decoder_context::EstimatedWaitSplit split;
  split.pcs.assign(pcs, pcs + pc_count);
  split.total_cycles = total_cycles;
  split.occurrences = 1;
  split.clamped_i32 = clamped;
  ctx.pending_wave_estimated_splits.push_back(std::move(split));
}

void on_stitch_ambiguous_wait(const rocprofiler_thread_trace_decoder_pc_t* pcs,
                              size_t pc_count, void* userdata) {
  auto& ctx = *reinterpret_cast<trace_decoder_context*>(userdata);
  if (!pcs || pc_count < 2) return;
  trace_decoder_context::AmbiguousWaitGroup group;
  group.pcs.assign(pcs, pcs + pc_count);
  group.occurrences = 1;
  ctx.pending_wave_ambiguous_waits.push_back(std::move(group));
}

void on_stitch_required_isa_failure(rocprofiler_thread_trace_decoder_pc_t pc,
                                    void* userdata) {
  auto& ctx = *reinterpret_cast<trace_decoder_context*>(userdata);
  if (ctx.code_object_decode_error) return;
  if (pc.code_object_id == 0) {
    if (!ctx.unresolved_raw_pc_addr) ctx.unresolved_raw_pc_addr = pc.address;
    return;
  }
  const auto* obj = ctx.disas.find_code_object(pc.code_object_id);
  if (!obj) {
    if (!ctx.unknown_code_object_id)
      ctx.unknown_code_object_id = pc.code_object_id;
    return;
  }
  for (const auto& entry : ctx.wave_failed_isa_lookups) {
    if (entry.pc.code_object_id == pc.code_object_id &&
        entry.pc.address == pc.address) {
      ctx.code_object_decode_error = entry.error;
      return;
    }
  }
  auto err = obj->try_size_at(pc.address);
  if (!err) {
    ctx.code_object_decode_error = llvm::toString(err.takeError());
    return;
  }
  // LLVM decoded the instruction cleanly, but the stitcher itself failed to
  // resolve/parse it (e.g. a branch instruction with a non-immediate operand
  // such as `s_cbranch_join s0` failing PCTranslator::getjump_loc). Never
  // discard a required stitcher failure.
  auto text = obj->try_text_at(pc.address);
  if (text) {
    ctx.code_object_decode_error = fmt::format(
        "trace decoder failed to parse instruction '{}' at vaddr 0x{:x} "
        "in code object id {}",
        *text, pc.address, pc.code_object_id);
  } else {
    ctx.code_object_decode_error = llvm::toString(text.takeError());
  }
}

struct ScopedStitchProvenanceObserver {
  explicit ScopedStitchProvenanceObserver(trace_decoder_context& ctx)
      : prev_(my_rocperf_tool_set_stitch_provenance_observer(
            {&on_stitch_wave_begin, &on_stitch_required_isa_failure, &ctx})),
        prev_est_(my_rocperf_tool_set_stitch_estimated_wait_observer(
            {&on_stitch_estimated_wait_split, &on_stitch_ambiguous_wait,
             &ctx})) {}
  ~ScopedStitchProvenanceObserver() {
    my_rocperf_tool_set_stitch_estimated_wait_observer(prev_est_);
    my_rocperf_tool_set_stitch_provenance_observer(prev_);
  }
  ScopedStitchProvenanceObserver(const ScopedStitchProvenanceObserver&) =
      delete;
  ScopedStitchProvenanceObserver& operator=(
      const ScopedStitchProvenanceObserver&) = delete;

 private:
  my_rocperf_tool_stitch_provenance_observer_t prev_;
  my_rocperf_tool_stitch_estimated_wait_observer_t prev_est_;
};

rocprofiler_thread_trace_decoder_status_t att_decoder_isa_callback(
    char* isa_instruction, uint64_t* isa_memory_size, uint64_t* isa_size,
    rocprofiler_thread_trace_decoder_pc_t pc, void* userdata) {
  auto& ctx = *reinterpret_cast<trace_decoder_context*>(userdata);
  if (pc.code_object_id == 0) {
    // The decoder uses code_object_id == 0 for an absolute address it could
    // not map to any code object. Record it so run_trace fails this trace even
    // if the stitcher catches the error and finishes parsing.
    if (!ctx.unresolved_raw_pc_addr) ctx.unresolved_raw_pc_addr = pc.address;
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT;
  }
  const auto* obj = ctx.disas.find_code_object(pc.code_object_id);
  if (!obj) {
    // The decoder takes an error as "cannot stitch this PC" and decodes on,
    // so run_trace fails the trace once the decode returns.
    if (!ctx.unknown_code_object_id)
      ctx.unknown_code_object_id = pc.code_object_id;
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT;
  }
  // The stitcher speculatively probes `line->next` after every instruction,
  // including the final `s_endpgm` at the end of a `.text` section (which may
  // land outside `.text` or inside an adjacent unexecuted `.text` section).
  // Defer any lookup/decode error per wave so Stitcher's provenance observer
  // (`on_stitch_required_isa_failure`) promotes only required failures with
  // their exact LLVM error; RECORD_WAVE independently validates every executed
  // wave PC with try_size_at, and --decode_all_insts decodes every section
  // eagerly.
  auto text_size = obj->try_copy_text_at(
      pc.address, llvm::MutableArrayRef<char>(isa_instruction, *isa_size));
  if (!text_size) {
    record_wave_isa_failure(ctx, pc, text_size.takeError());
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT;
  }
  if (*isa_size < *text_size) {
    *isa_size = *text_size;
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  auto inst_size = obj->try_size_at(pc.address);
  if (!inst_size) {
    record_wave_isa_failure(ctx, pc, inst_size.takeError());
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT;
  }
  *isa_size = *text_size;
  *isa_memory_size = *inst_size;
  if (triggers_decoder_classifier_init(
          std::string_view(isa_instruction, *text_size))) {
    ctx.classifier_initialized = true;
  }
  return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
}

rocprofiler_thread_trace_decoder_status_t att_decoder_trace_callback(
    rocprofiler_thread_trace_decoder_record_type_t record_type_id,
    void* trace_events, uint64_t trace_size, void* userdata) {
  auto& ctx = *reinterpret_cast<trace_decoder_context*>(userdata);
  switch (record_type_id) {
    default:
      break;
    case ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE: {
      // Once a trace-wide attribution or decode failure has occurred, keep
      // subsequent waves out of WaveAnalysis (which assumes non-null records
      // are attributed to loaded code objects) while still capturing
      // RECORD_INFO warnings. Validate every attributed wave record's code
      // object ID and section membership before report selection so errors
      // are consistent across all --report modes (including none/loop_summary).
      const bool wave_complete = ctx.current_wave_complete;
      ctx.current_wave_complete = true;
      auto wave_estimated_splits = std::move(ctx.pending_wave_estimated_splits);
      ctx.pending_wave_estimated_splits.clear();
      auto wave_ambiguous_waits = std::move(ctx.pending_wave_ambiguous_waits);
      ctx.pending_wave_ambiguous_waits.clear();
      ctx.wave_failed_isa_lookups.clear();
      if (ctx.unresolved_raw_pc_addr || ctx.unknown_code_object_id ||
          ctx.code_object_decode_error || !trace_events || trace_size == 0) {
        break;
      }
      const auto* waves =
          static_cast<const rocprofiler_thread_trace_decoder_wave_t*>(
              trace_events);
      uint64_t last_co_id = 0;
      const ObjectFileInfo* last_obj = nullptr;
      for (size_t wave_n = 0; wave_n < trace_size; wave_n++) {
        const auto& wave = waves[wave_n];
        for (uint64_t j = 0; j < wave.instructions_size; ++j) {
          const auto& pc = wave.instructions_array[j].pc;
          if (pc.code_object_id == 0) {
            if (pc.address != 0) {
              ctx.unresolved_raw_pc_addr = pc.address;
              break;
            }
            continue;
          }
          if (pc.code_object_id != last_co_id) {
            last_obj = ctx.disas.find_code_object(pc.code_object_id);
            if (!last_obj) {
              ctx.unknown_code_object_id = pc.code_object_id;
              break;
            }
            last_co_id = pc.code_object_id;
          }
          auto inst_size = last_obj->try_size_at(pc.address);
          if (!inst_size) {
            ctx.code_object_decode_error =
                llvm::toString(inst_size.takeError());
            break;
          }
        }
        if (ctx.unresolved_raw_pc_addr || ctx.unknown_code_object_id ||
            ctx.code_object_decode_error)
          break;
      }
      if (ctx.unresolved_raw_pc_addr || ctx.unknown_code_object_id ||
          ctx.code_object_decode_error)
        break;
      bool any_wave_selected = false;
      for (size_t wave_n = 0; wave_n < trace_size; wave_n++) {
        if (ctx.target_simd < 0 || waves[wave_n].simd == ctx.target_simd)
          any_wave_selected = true;
        ctx.analysis.add_wave(waves[wave_n], wave_complete);
      }
      if (!any_wave_selected) break;
      for (auto& split : wave_estimated_splits) {
        trace_decoder_context::EstimatedWaitKey key{split.pcs};
        auto [it, inserted] = ctx.estimated_wait_split_index.emplace(
            std::move(key), ctx.estimated_wait_splits.size());
        if (!inserted) {
          auto& existing = ctx.estimated_wait_splits[it->second];
          existing.total_cycles += split.total_cycles;
          existing.occurrences += split.occurrences;
          existing.clamped_i32 = existing.clamped_i32 || split.clamped_i32;
        } else {
          ctx.estimated_wait_splits.push_back(std::move(split));
        }
      }
      for (auto& group : wave_ambiguous_waits) {
        trace_decoder_context::EstimatedWaitKey key{group.pcs};
        auto [it, inserted] = ctx.ambiguous_wait_group_index.emplace(
            std::move(key), ctx.ambiguous_wait_groups.size());
        if (!inserted) {
          ctx.ambiguous_wait_groups[it->second].occurrences +=
              group.occurrences;
        } else {
          ctx.ambiguous_wait_groups.push_back(std::move(group));
        }
      }
      break;
    }
    case ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO: {
      if (!trace_events || trace_size == 0) break;
      const auto* infos =
          static_cast<const rocprofiler_thread_trace_decoder_info_t*>(
              trace_events);
      for (size_t i = 0; i < trace_size; ++i) {
        const auto info = infos[i];
        if (info == ROCPROFILER_THREAD_TRACE_DECODER_INFO_NONE) continue;
        if (std::find(ctx.decoder_infos.begin(), ctx.decoder_infos.end(),
                      info) == ctx.decoder_infos.end()) {
          ctx.decoder_infos.push_back(info);
        }
      }
      break;
    }
  }
  return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
}

// A trace's loop bodies, each listed once: listing prints every instruction,
// and every record of a loop -- one per wave that has it, and the aggregate --
// needs the loop's body. The report's rows view the bodies' text until it is
// rendered. Listing a body may grow the map, which moves the other bodies, but
// moving a vector leaves its elements, and so their text, where they are.
class LoopBodies {
 public:
  explicit LoopBodies(const Disassembler& disas) : disas(disas) {}

  llvm::Expected<const LoopBody*> of(const BackEdge& edge) {
    if (auto it = listed.find(edge); it != listed.end()) return &it->second;
    const auto* obj = disas.find_code_object(edge.code_object_id);
    if (!obj) {
      return llvm::createStringError(
          fmt::format("unknown code object id {}", edge.code_object_id));
    }
    auto vaddrs = obj->try_inst_vaddrs(edge.target_addr, edge.source_addr);
    if (!vaddrs) return vaddrs.takeError();
    LoopBody body;
    body.reserve(vaddrs->size());
    for (uint64_t vaddr : *vaddrs) {
      auto text = obj->try_text_at(vaddr);
      if (!text) return text.takeError();
      auto kind = obj->try_kind_at(vaddr);
      if (!kind) return kind.takeError();
      body.push_back({vaddr, std::move(*text), *kind});
    }
    auto [it, inserted] = listed.try_emplace(edge, std::move(body));
    (void)inserted;
    return &it->second;
  }

 private:
  const Disassembler& disas;
  llvm::DenseMap<BackEdge, LoopBody> listed;
};

// Cache each executed PC's text once per trace. Map nodes keep views valid
// when another instruction is listed, including small strings stored inline.
class InstTexts {
 public:
  explicit InstTexts(const Disassembler& disas) : disas(disas) {}

  llvm::Expected<std::string_view> of(
      const rocprofiler_thread_trace_decoder_pc_t& pc) {
    const std::pair<uint64_t, uint64_t> key{pc.code_object_id, pc.address};
    if (auto it = listed.find(key); it != listed.end()) return it->second;
    const auto* obj = disas.find_code_object(pc.code_object_id);
    if (!obj) {
      return llvm::createStringError(
          fmt::format("unknown code object id {}", pc.code_object_id));
    }
    auto text = obj->try_text_at(pc.address);
    if (!text) return text.takeError();
    auto [it, inserted] = listed.try_emplace(key, std::move(*text));
    (void)inserted;
    return it->second;
  }

 private:
  const Disassembler& disas;
  std::map<std::pair<uint64_t, uint64_t>, std::string> listed;
};

std::vector<LoopRecord> aggregate_loops_by_back_edge(
    const std::vector<WaveLoopInfo>& wave_loops,
    std::optional<WaveSlot> slot = std::nullopt) {
  std::vector<LoopRecord> result;
  llvm::DenseMap<BackEdge, size_t> index_by_edge;
  for (const auto& wl : wave_loops) {
    if (slot && WaveSlot{wl.cu, wl.simd, wl.wave_id} != *slot) continue;
    for (const auto& dl : wl.loops) {
      const auto& edge = dl.back_edge;
      auto it = index_by_edge.find(edge);
      if (it == index_by_edge.end()) {
        it = index_by_edge.try_emplace(edge, result.size()).first;
        result.push_back({edge, {}, 0, std::nullopt, slot});
      }

      auto& agg = result[it->second];
      agg.wave_count++;
      agg.stats += dl.stats;
    }
  }
  std::sort(result.begin(), result.end(),
            [](const LoopRecord& a, const LoopRecord& b) {
              return std::tie(a.back_edge.code_object_id,
                              a.back_edge.target_addr,
                              a.back_edge.source_addr) <
                     std::tie(b.back_edge.code_object_id,
                              b.back_edge.target_addr, b.back_edge.source_addr);
            });
  return result;
}

// Resolve records to plain data, in the selected scope's print order.
llvm::Expected<std::vector<LoopGroup>> build_loop_groups(
    const std::vector<WaveLoopInfo>& wave_loops, const LoopProfile& profile,
    LoopBodies& bodies, const ReportConfig& cfg) {
  auto resolve = [&](const LoopRecord& record) -> llvm::Expected<ReportedLoop> {
    auto body = bodies.of(record.back_edge);
    if (!body) return body.takeError();
    return ReportedLoop{record, profile.metrics(record, **body)};
  };
  std::vector<LoopGroup> groups;
  if (cfg.aggregate == AggregateScope::Wave) {
    for (const auto& wl : wave_loops) {
      LoopGroup g{AggregateScope::Wave, {wl.cu, wl.simd, wl.wave_id}, {}};
      g.loops.reserve(wl.loops.size());
      for (const auto& dl : wl.loops) {
        auto resolved = resolve({dl.back_edge, dl.stats, 1, wl.wave_index});
        if (!resolved) return resolved.takeError();
        g.loops.push_back(std::move(*resolved));
      }
      groups.push_back(std::move(g));
    }
  } else if (cfg.aggregate == AggregateScope::SimdSlot) {
    std::set<WaveSlot> slots;
    for (const auto& wl : wave_loops)
      if (!wl.loops.empty()) slots.insert({wl.cu, wl.simd, wl.wave_id});
    for (const auto& slot : slots) {
      LoopGroup g{AggregateScope::SimdSlot, slot, {}};
      for (const auto& record :
           aggregate_loops_by_back_edge(wave_loops, slot)) {
        auto resolved = resolve(record);
        if (!resolved) return resolved.takeError();
        g.loops.push_back(std::move(*resolved));
      }
      groups.push_back(std::move(g));
    }
  } else {
    LoopGroup g{AggregateScope::All, {}, {}};
    for (const auto& record : aggregate_loops_by_back_edge(wave_loops)) {
      auto resolved = resolve(record);
      if (!resolved) return resolved.takeError();
      g.loops.push_back(std::move(*resolved));
    }
    groups.push_back(std::move(g));
  }
  return groups;
}

// fmt::format_to for the stderr text, which is rare enough that how it is
// appended does not matter.
template <typename... T>
inline void writef(std::string& out, fmt::format_string<T...> f, T&&... args) {
  fmt::format_to(std::back_inserter(out), f, std::forward<T>(args)...);
}

// What one trace decoded, for the end-of-run summary on stderr. Written by
// run_trace, aggregated by run_cli.
struct TraceSummary {
  // Why the trace emitted nothing, if it failed. A failure is reported on
  // stderr (a code object load failure once per run), and is kept apart from
  // counts.waves == 0, which is a capture that was read and found empty.
  enum class Failure {
    None,
    Unreadable,          // the .att could not be read
    CodeObjectLoad,      // a code object of its run could not be loaded
    CodeObjectDecode,    // a code object .text section failed to decode
    UnknownCodeObject,   // it names a code object its run lacks
    UnresolvedRawPc,     // it names a raw PC (code_object_id == 0)
    DecoderError,        // rocprof_trace_decoder_parse_data returned an error
    DurationBelowStall,  // rejected by --verify_trace_duration=error
  };
  Failure failure = Failure::None;
  std::string prefix;
  uint64_t dispatch_id = 0;
  uint64_t se_id = 0;  // one .att per shader engine per dispatch
  WaveCounts counts;
  // The trace's stderr text, which run_cli prints in trace order. Most
  // traces have none, and an empty string, unlike a ReportChunk,
  // reserves nothing. Printed only once every worker has joined: an abort in
  // a later trace loses the lines buffered so far, and under
  // --verify_trace_duration=warn every warning stays in memory until the end.
  std::string diagnostics;
};

// Renders the analysis' diagnostics as stderr lines.
struct DiagnosticWriter {
  std::string& out;

  void operator()(const DurationBelowStall& d) const {
    writef(out,
           "WARNING: duration < stall at PC 0x{:x} code_object={}: "
           "duration={} stall={}\n",
           d.pc.address, d.pc.code_object_id, d.duration, d.stall);
  }
  void operator()(const MfmaShadowOverlap& o) const {
    writef(out,
           "WARNING: MFMA shadow overlap at PC 0x{:x} code_object={}: "
           "issues at {}, previous shadow ends at {} (overlap={} cycles)\n",
           o.pc.address, o.pc.code_object_id, o.issue_point, o.shadow_end,
           o.shadow_end - o.issue_point);
  }
};

// `disas` is null when a code object of the trace's run failed to load.
// Returns true iff the trace succeeded and caused the decoder to classify an
// instruction that initializes its shared instruction-category trie.
bool run_trace(ReportChunk& out, TraceSummary& summary,
               const AttOutputDir& out_dir, const AttPath& att_path,
               Disassembler* disas, const ReportConfig& cfg,
               const WaveAnalysisOptions& options,
               std::optional<uint64_t> dispatch_id_override,
               const CliRunOptions& run_options) {
  // Keyed before the read, so an unreadable trace still names the dispatch
  // whose loop-free verdict it leaves open.
  summary.prefix = att_path.prefix;
  summary.dispatch_id = dispatch_id_override.value_or(att_path.dispatch_id);
  summary.se_id = att_path.se_id;
  if (!disas) {
    // Its run's load errors are reported with the run's first trace; the
    // trace itself is not.
    summary.failure = TraceSummary::Failure::CodeObjectLoad;
    return false;
  }
  // First code-object disassembly/lookup error seen during decode or analysis.
  std::optional<std::string> code_object_decode_error;
  auto record_decode_error = [&](llvm::Error err) {
    if (!code_object_decode_error)
      code_object_decode_error = llvm::toString(std::move(err));
    else
      llvm::consumeError(std::move(err));
  };
  // A PC in a code object the run lacks is none of the kinds: the decoder,
  // unable to read the instruction, cannot have taken it for anything. The
  // ISA callback has failed the trace for it anyway.
  WaveAnalysis analysis(
      options, [disas, &record_decode_error](
                   const rocprofiler_thread_trace_decoder_pc_t& pc) {
        const auto* obj = disas->find_code_object(pc.code_object_id);
        if (!obj) return InstKind{};
        auto kind = obj->try_kind_at(pc.address);
        if (!kind) {
          record_decode_error(kind.takeError());
          return InstKind{};
        }
        return *kind;
      });
  trace_decoder_context decoder_ctx(*disas, analysis, code_object_decode_error,
                                    options.simd);
  {
    PHASE_TIMER("trace setup + I/O");
    auto att_data = out_dir.read_att_data(att_path);
    if (!att_data) {
      // One bad file should not cost the rest of the capture: report it, emit
      // nothing for it, and leave failing the run to run_cli.
      writef(summary.diagnostics, "error: {}\n",
             llvm::toString(att_data.takeError()));
      summary.failure = TraceSummary::Failure::Unreadable;
      return false;
    }
    decoder_ctx.att_data = std::move(*att_data);
  }

  rocprofiler_thread_trace_decoder_status_t parse_res;
  {
    PHASE_TIMER("trace decode");
    ScopedStitchProvenanceObserver provenance_guard(decoder_ctx);
    if (run_options.decode_fn) {
      parse_res = run_options.decode_fn(att_decoder_se_data_callback,
                                        att_decoder_trace_callback,
                                        att_decoder_isa_callback, &decoder_ctx);
    } else {
      parse_res = rocprof_trace_decoder_parse_data(
          att_decoder_se_data_callback, att_decoder_trace_callback,
          att_decoder_isa_callback, &decoder_ctx);
    }
  }
  auto result = std::move(analysis).finish();
  // Found during the decode, so they precede any verdict on the trace.
  for (auto info : decoder_ctx.decoder_infos) {
    const char* msg = rocprof_trace_decoder_get_info_string(info);
    writef(summary.diagnostics, "WARNING: {}: {}\n", att_path.path,
           msg ? msg : "Unknown info parameter.");
  }
  for (const auto& split : decoder_ctx.estimated_wait_splits) {
    std::string pc_list;
    constexpr size_t kMaxListedPcs = 8;
    const size_t show = std::min(split.pcs.size(), kMaxListedPcs);
    for (size_t k = 0; k < show; ++k) {
      if (k > 0) pc_list += ", ";
      writef(pc_list, "0x{:x} (code_object={})", split.pcs[k].address,
             split.pcs[k].code_object_id);
    }
    if (split.pcs.size() > kMaxListedPcs) {
      writef(pc_list, ", ... (+{} more)", split.pcs.size() - kMaxListedPcs);
    }
    const char* clamp_note =
        split.clamped_i32
            ? "; per-record duration clamped to int32_t max (2147483647) with "
              "excess cycles accounted as idle"
            : "";
    if (split.pcs.size() == 1) {
      writef(summary.diagnostics,
             "WARNING: {}: reconstructed omitted s_barrier_wait duration of "
             "{} cycles across {} occurrence(s) ({}){}\n",
             att_path.path, split.total_cycles, split.occurrences, pc_list,
             clamp_note);
    } else if (split.occurrences == 1) {
      writef(summary.diagnostics,
             "WARNING: {}: estimated per-PC durations for {} consecutive "
             "omitted s_barrier_wait instructions sharing a {}-cycle gap "
             "({}){}\n",
             att_path.path, split.pcs.size(), split.total_cycles, pc_list,
             clamp_note);
    } else {
      writef(summary.diagnostics,
             "WARNING: {}: estimated per-PC durations for {} consecutive "
             "omitted s_barrier_wait instructions sharing {} cycles across "
             "{} occurrence(s) ({}){}\n",
             att_path.path, split.pcs.size(), split.total_cycles,
             split.occurrences, pc_list, clamp_note);
    }
  }
  for (const auto& group : decoder_ctx.ambiguous_wait_groups) {
    std::string pc_list;
    constexpr size_t kMaxListedPcs = 8;
    const size_t show = std::min(group.pcs.size(), kMaxListedPcs);
    for (size_t k = 0; k < show; ++k) {
      if (k > 0) pc_list += ", ";
      writef(pc_list, "0x{:x} (code_object={})", group.pcs[k].address,
             group.pcs[k].code_object_id);
    }
    if (group.pcs.size() > kMaxListedPcs) {
      writef(pc_list, ", ... (+{} more)", group.pcs.size() - kMaxListedPcs);
    }
    bool is_classic_barrier = false;
    if (!group.pcs.empty()) {
      if (const auto* obj =
              disas->find_code_object(group.pcs[0].code_object_id)) {
        if (auto kind = obj->try_kind_at(group.pcs[0].address)) {
          is_classic_barrier = (kind->cls == InstClass::ClassicBarrier);
        } else {
          llvm::consumeError(kind.takeError());
        }
      }
    }
    if (is_classic_barrier) {
      writef(summary.diagnostics,
             "WARNING: {}: ambiguous barrier-token pairing across {} "
             "s_barrier instructions ({}); per-PC barrier timing attribution "
             "is an estimate\n",
             att_path.path, group.pcs.size(), pc_list);
    } else {
      writef(summary.diagnostics,
             "WARNING: {}: ambiguous IMMED wait-token assignment across {} "
             "s_barrier_wait instructions ({}); per-PC wait/stall attribution "
             "is an estimate\n",
             att_path.path, group.pcs.size(), pc_list);
    }
  }
  if (!code_object_decode_error &&
      parse_res != ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS &&
      !decoder_ctx.wave_failed_isa_lookups.empty()) {
    code_object_decode_error =
        decoder_ctx.wave_failed_isa_lookups.front().error;
  }
  for (const auto& diagnostic : result.diagnostics)
    std::visit(DiagnosticWriter{summary.diagnostics}, diagnostic);

  // Emit all callback and parser failure causes so combined failures never
  // drop either diagnostic. A non-success parser return is categorized once
  // under DecoderError; missing-object and unresolved-raw-PC categories cover
  // traces where the parser itself returned success.
  if (decoder_ctx.unknown_code_object_id) {
    writef(summary.diagnostics,
           "error: {}: names code object id {}, which its run does not "
           "have\n",
           att_path.path, *decoder_ctx.unknown_code_object_id);
  }
  if (decoder_ctx.unresolved_raw_pc_addr) {
    writef(summary.diagnostics,
           "error: {}: names unresolved raw PC 0x{:x} (code object id 0)\n",
           att_path.path, *decoder_ctx.unresolved_raw_pc_addr);
  }
  if (code_object_decode_error) {
    writef(summary.diagnostics, "error: {}: code object decode failed: {}\n",
           att_path.path, *code_object_decode_error);
  }
  if (parse_res != ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS) {
    const char* status_str = rocprof_trace_decoder_get_status_string(parse_res);
    writef(summary.diagnostics,
           "error: {}: trace decoder failed ({}, status={})\n", att_path.path,
           status_str ? status_str : "STATUS_UNKNOWN",
           static_cast<int>(parse_res));
    summary.failure = TraceSummary::Failure::DecoderError;
    return false;
  }
  if (decoder_ctx.unknown_code_object_id) {
    summary.failure = TraceSummary::Failure::UnknownCodeObject;
    return false;
  }
  if (decoder_ctx.unresolved_raw_pc_addr) {
    summary.failure = TraceSummary::Failure::UnresolvedRawPc;
    return false;
  }
  if (code_object_decode_error) {
    summary.failure = TraceSummary::Failure::CodeObjectDecode;
    return false;
  }

  if (result.duration_check_failure) {
    // Fails like an unreadable trace: emit nothing for it and leave failing
    // the run to run_cli.
    const auto& failure = *result.duration_check_failure;
    writef(summary.diagnostics,
           "error: {}: {} record(s) with duration < stall, the first at "
           "PC 0x{:x} code_object={}: duration={} stall={}\n",
           att_path.path, failure.records, failure.first.pc.address,
           failure.first.pc.code_object_id, failure.first.duration,
           failure.first.stall);
    summary.failure = TraceSummary::Failure::DurationBelowStall;
    return false;
  }

  if (run_options.decode_all_insts) {
    PHASE_TIMER("decode_all_insts");
    if (auto err = disas->try_decode_all()) {
      writef(summary.diagnostics, "error: {}: code object decode failed: {}\n",
             att_path.path, llvm::toString(std::move(err)));
      summary.failure = TraceSummary::Failure::CodeObjectDecode;
      return false;
    }
  }

  {
    PHASE_TIMER("sort wave_loops");
    std::sort(result.wave_loops.begin(), result.wave_loops.end(),
              [](const WaveLoopInfo& a, const WaveLoopInfo& b) {
                return std::tie(a.cu, a.simd, a.wave_id, a.wave_index) <
                       std::tie(b.cu, b.simd, b.wave_id, b.wave_index);
              });
  }

  {
    PHASE_TIMER("loop report");
    if (options.detect_loops) {
      LoopBodies bodies(*disas);
      auto groups =
          build_loop_groups(result.wave_loops, result.profile, bodies, cfg);
      if (!groups) {
        writef(summary.diagnostics,
               "error: {}: code object decode failed: {}\n", att_path.path,
               llvm::toString(groups.takeError()));
        summary.failure = TraceSummary::Failure::CodeObjectDecode;
        return false;
      }
      TraceLoopReport report;
      report.prefix = att_path.prefix;
      report.dispatch_id = summary.dispatch_id;
      report.se_id = att_path.se_id;
      report.counts = result.counts;
      report.simd_filter = options.simd;
      report.groups = std::move(*groups);
      render_loop_report(out, cfg, report);
    } else if (result.inst_profile) {
      InstTexts texts(*disas);
      TraceInstReport report;
      report.prefix = att_path.prefix;
      report.dispatch_id = summary.dispatch_id;
      report.se_id = att_path.se_id;
      report.counts = result.counts;
      report.simd_filter = options.simd;
      report.groups = std::move(*result.inst_profile).groups();
      for (auto& group : report.groups) {
        for (auto& row : group.rows) {
          auto text = texts.of(row.pc);
          if (!text) {
            writef(summary.diagnostics,
                   "error: {}: code object decode failed: {}\n", att_path.path,
                   llvm::toString(text.takeError()));
            summary.failure = TraceSummary::Failure::CodeObjectDecode;
            return false;
          }
          row.text = *text;
        }
      }
      render_inst_report(out, cfg, report);
    }
  }
  summary.counts = result.counts;
  return decoder_ctx.classifier_initialized;
}

}  // namespace

// `cfg` lacks only show_prefix, which run_cli sets from the directory.
int run_cli(const std::string& att_output_dir_path, ReportConfig cfg,
            const WaveAnalysisOptions& options,
            const CliRunOptions& run_options) {
  PHASE_TIMER("TOTAL");

  auto write_stdout = [&](std::string_view piece) {
    if (piece.empty()) return;
    if (run_options.stdout_sink) {
      run_options.stdout_sink(piece);
    } else {
      std::fwrite(piece.data(), 1, piece.size(), stdout);
    }
  };
  auto write_stderr = [&](std::string_view piece) {
    if (piece.empty()) return;
    if (run_options.stderr_sink) {
      run_options.stderr_sink(piece);
    } else {
      std::fwrite(piece.data(), 1, piece.size(), stderr);
    }
  };
  auto flush_stdout = [&]() {
    if (run_options.flush_stdout) {
      run_options.flush_stdout();
    } else if (!run_options.stdout_sink) {
      std::fflush(stdout);
    }
  };

  auto scanned = AttOutputDir::scan(att_output_dir_path);
  if (!scanned) {
    write_stderr(
        fmt::format("error: {}\n", llvm::toString(scanned.takeError())));
    return 2;
  }
  const auto& out_dir = *scanned;
  if (out_dir.att_paths.empty()) {
    write_stderr(
        fmt::format("no ATT trace files found in {}\n", att_output_dir_path));
    return 2;
  }

  // Code object ids restart in every run, so a trace can only be decoded
  // against code objects carrying its own prefix.
  std::set<std::string> code_object_prefixes;
  for (const auto& obj_file : out_dir.code_objects)
    code_object_prefixes.insert(obj_file.prefix);
  std::set<std::string> trace_prefixes;
  for (const auto& att_path : out_dir.att_paths)
    trace_prefixes.insert(att_path.prefix);
  for (const auto& prefix : trace_prefixes) {
    if (!code_object_prefixes.count(prefix)) {
      write_stderr(fmt::format(
          "no code objects found for ATT traces with prefix '{}' in {}\n",
          prefix, att_output_dir_path));
      return 2;
    }
  }

  cfg.show_prefix = trace_prefixes.size() > 1;
  auto dispatch_id_override =
      out_dir.att_paths.size() == 1
          ? parse_dispatch_id_from_path(att_output_dir_path)
          : std::optional<uint64_t>{};
  const size_t n_traces = out_dir.att_paths.size();

  // Past ~64 workers, contention/scheduling overhead dominates the
  // per-trace decode (~55ms) on this workload.
  constexpr size_t kAutoJobsCap = 64;
  size_t jobs;
  if (run_options.jobs != 0) {
    jobs = std::min<size_t>(n_traces, run_options.jobs);
  } else {
    auto hw = std::thread::hardware_concurrency();
    jobs = std::min<size_t>({n_traces, hw ? hw : 1u, kAutoJobsCap});
  }

  // One Disassembler per run, built on a worker's first trace from that run
  // and holding only that run's code objects. A Disassembler cannot move (its
  // MC objects keep the address of its MC options), so it is built in place by
  // try_emplace in a node-based map, which never relocates its values.
  struct RunDisassembler {
    Disassembler disas;
    // One "error: <path>: <reason>" line per code object of the run that
    // failed to load. Any fails all the run's traces: their PCs may land in
    // it.
    std::string load_errors;
  };
  using DisasByPrefix = std::map<std::string, RunDisassembler>;
  auto run_for = [&](DisasByPrefix& by_prefix,
                     const std::string& prefix) -> RunDisassembler& {
    auto [it, inserted] = by_prefix.try_emplace(prefix);
    auto& run = it->second;
    if (inserted) {
      for (const auto& obj_file : out_dir.code_objects) {
        if (obj_file.prefix != prefix) continue;
        if (auto err = run.disas.add_code_object(obj_file.id, obj_file.path))
          writef(run.load_errors, "error: {}\n",
                 llvm::toString(std::move(err)));
      }
    }
    return run;
  };

  // Per-trace output buffers. Indexed in (prefix, dispatch_id) order; workers
  // may complete out of order. fmt::memory_buffer owns its storage (RAII), so
  // exceptions between fill and emit don't leak.
  // Memory note: chunks hold all per-trace output until emit. For
  // --aggregate=all loop summaries this is small; detailed per-wave
  // reports over thousands of traces can reach hundreds of MB or more.
  std::vector<ReportChunk> chunks(n_traces);
  // Same indexing as chunks; each worker writes only its own slot.
  std::vector<TraceSummary> summaries(n_traces);

  // Returns whether the trace succeeded and proved that the decoder's shared
  // instruction classifier has been initialized.
  auto process_one = [&](DisasByPrefix& by_prefix, size_t i) {
    const auto& att_path = out_dir.att_paths[i];
    auto& run = run_for(by_prefix, att_path.prefix);
    // Every worker that loads a run meets the same errors. Traces are sorted
    // by prefix, so the run's first trace is the one after a prefix change:
    // it alone reports them, once and in trace order.
    if (i == 0 || out_dir.att_paths[i - 1].prefix != att_path.prefix)
      summaries[i].diagnostics = run.load_errors;
    return run_trace(chunks[i], summaries[i], out_dir, att_path,
                     run.load_errors.empty() ? &run.disas : nullptr, cfg,
                     options, dispatch_id_override, run_options);
  };

  // Always process traces serially until one succeeds after initializing the
  // decoder's process-wide classifier trie (Trie::root_trie in
  // rocprof-trace-decoder/source/trie.cpp). Two reasons:
  // 1. Trie::root_trie is lazily populated behind a non-atomic bool on the
  //    first classified instruction that neither contains "branch" nor starts
  //    with "v_". An empty, unreadable, failed, or vector/branch-only trace
  //    leaves it uninitialized, so starting workers then races on its
  //    std::unordered_map writes. Once a serial trace succeeds after serving a
  //    trie-initializing instruction through the ISA callback, std::thread
  //    construction publishes the completed trie to workers, which then only
  //    read.
  // 2. The serial Disassembler then becomes the main thread's worker, so
  //    no per-worker setup work is wasted.
  DisasByPrefix main_disas;
  size_t next_serial = 0;
  {
    PHASE_TIMER("load code objects + warmup");
    while (next_serial < n_traces) {
      if (process_one(main_disas, next_serial++)) break;
    }
  }

  if (next_serial < n_traces) {
    PHASE_TIMER("parallel decode");
    if (run_options.on_parallel_start)
      run_options.on_parallel_start(next_serial);
    std::atomic<size_t> next{next_serial};
    auto worker_loop = [&](DisasByPrefix& by_prefix) {
      while (true) {
        size_t i = next.fetch_add(1, std::memory_order_relaxed);
        if (i >= n_traces) break;
        process_one(by_prefix, i);
      }
    };
    const size_t parallel_jobs = std::min(jobs, n_traces - next_serial);
    std::vector<std::thread> workers;
    workers.reserve(parallel_jobs - 1);
    for (size_t w = 1; w < parallel_jobs; w++) {
      workers.emplace_back([&]() {
        WORKER_PHASE_TIMERS();
        DisasByPrefix local_disas;
        worker_loop(local_disas);
      });
    }
    worker_loop(main_disas);
    for (auto& t : workers) t.join();
  }

  // In trace order whatever order the workers ran in, so stderr reads the
  // same for any --jobs. Ahead of stdout's payload, like the decode that
  // found them.
  for (const auto& s : summaries) write_stderr(s.diagnostics);

  write_report_document(cfg, chunks, write_stdout);

  // Run summary on stderr. stdout is fully buffered when redirected, so flush
  // it first: otherwise, under `2>&1`, the unbuffered stderr text lands ahead
  // of (or inside) the csv/json payload it is meant to sit after.
  flush_stdout();

  // Reports what was decoded, not just what was found, so an empty result set
  // is visibly a loop-free capture rather than a silent decode failure. Note
  // a trace here is one .att file = one shader engine of one dispatch.
  {
    uint64_t tot_waves = 0, tot_insts = 0, tot_loop_waves = 0, tot_loops = 0;
    uint64_t tot_filtered = 0;
    uint64_t no_wave_traces = 0, filtered_only_traces = 0;
    uint64_t unreadable_traces = 0, rejected_traces = 0;
    uint64_t code_object_load_traces = 0, code_object_decode_traces = 0;
    uint64_t unknown_code_object_traces = 0, unresolved_raw_pc_traces = 0;
    uint64_t decoder_error_traces = 0;
    // A dispatch is loop-free only if some SE decoded waves, none found a
    // loop, and no SE failed; per-SE slots would otherwise report the same
    // dispatch repeatedly, including dispatches whose loops all landed in
    // another SE's trace.
    struct DispatchAgg {
      uint64_t waves = 0;
      uint64_t loops = 0;
      // An SE trace failed, so its loops (if any) are unknown.
      bool failed = false;
    };
    // Keyed by run too: the same dispatch id in two runs is two dispatches.
    std::map<std::pair<std::string, uint64_t>, DispatchAgg> by_dispatch;
    for (const auto& s : summaries) {
      auto& d = by_dispatch[{s.prefix, s.dispatch_id}];
      switch (s.failure) {
        case TraceSummary::Failure::None:
          break;
        case TraceSummary::Failure::Unreadable:
          unreadable_traces++;
          break;
        case TraceSummary::Failure::CodeObjectLoad:
          code_object_load_traces++;
          break;
        case TraceSummary::Failure::CodeObjectDecode:
          code_object_decode_traces++;
          break;
        case TraceSummary::Failure::UnknownCodeObject:
          unknown_code_object_traces++;
          break;
        case TraceSummary::Failure::UnresolvedRawPc:
          unresolved_raw_pc_traces++;
          break;
        case TraceSummary::Failure::DecoderError:
          decoder_error_traces++;
          break;
        case TraceSummary::Failure::DurationBelowStall:
          rejected_traces++;
          break;
      }
      // Never reported, so not an empty capture: it adds nothing to the
      // totals, but leaves its dispatch's verdict open.
      if (s.failure != TraceSummary::Failure::None) {
        d.failed = true;
        continue;
      }
      tot_waves += s.counts.waves;
      tot_insts += s.counts.insts;
      tot_loop_waves += s.counts.loop_waves;
      tot_loops += s.counts.loops;
      tot_filtered += s.counts.waves_filtered;
      if (s.counts.waves == 0) {
        if (s.counts.waves_filtered > 0)
          filtered_only_traces++;
        else
          no_wave_traces++;
      }
      d.waves += s.counts.waves;
      d.loops += s.counts.loops;
    }
    const uint64_t failed_traces =
        unreadable_traces + code_object_load_traces +
        code_object_decode_traces + unknown_code_object_traces +
        unresolved_raw_pc_traces + decoder_error_traces + rejected_traces;
    const uint64_t n_reported = n_traces - failed_traces;

    std::string summary_out;
    if (options.detect_loops)
      writef(summary_out,
             "[summary] {} trace(s), {} waves, {} instructions decoded; "
             "{} loop instance(s) in {} wave(s)\n",
             n_reported, tot_waves, tot_insts, tot_loops, tot_loop_waves);
    else
      writef(summary_out,
             "[summary] {} trace(s), {} waves, {} instructions decoded\n",
             n_reported, tot_waves, tot_insts);
    if (unreadable_traces)
      writef(summary_out, "[summary] {} of {} trace(s) could not be read\n",
             unreadable_traces, n_traces);
    if (code_object_load_traces)
      writef(summary_out,
             "[summary] {} of {} trace(s) not decoded: a code object of "
             "their run could not be loaded\n",
             code_object_load_traces, n_traces);
    if (code_object_decode_traces)
      writef(summary_out,
             "[summary] {} of {} trace(s) failed to decode a code object\n",
             code_object_decode_traces, n_traces);
    if (unknown_code_object_traces)
      writef(summary_out,
             "[summary] {} of {} trace(s) name a code object their run "
             "does not have\n",
             unknown_code_object_traces, n_traces);
    if (unresolved_raw_pc_traces)
      writef(summary_out,
             "[summary] {} of {} trace(s) referenced an unresolved raw PC\n",
             unresolved_raw_pc_traces, n_traces);
    if (decoder_error_traces)
      writef(summary_out, "[summary] {} of {} trace(s) failed to decode\n",
             decoder_error_traces, n_traces);
    if (rejected_traces)
      writef(summary_out,
             "[summary] {} of {} trace(s) rejected by "
             "--verify_trace_duration=error\n",
             rejected_traces, n_traces);

    // Decoding nothing is a different fact from finding no loop -- keep the
    // two apart, or the loop-free report makes a claim about a capture whose
    // instruction stream was never read.
    if (no_wave_traces)
      writef(summary_out,
             "[summary] {} of {} trace(s) decoded no waves "
             "(empty, truncated, or wrong-agent capture)\n",
             no_wave_traces, n_reported);
    if (options.simd >= 0) {
      writef(summary_out,
             "[summary] --simd={}: {} wave(s) on other SIMDs skipped\n",
             options.simd, tot_filtered);
      if (filtered_only_traces)
        writef(summary_out,
               "[summary] {} of {} trace(s) had waves only on other "
               "SIMDs\n",
               filtered_only_traces, n_reported);
    }

    if (options.detect_loops) {
      // detect_loops keeps a loop at iteration_count >= 2, and one taken
      // back-edge already yields 2 (the flush at the edge plus the trailing
      // partial iteration) -- so the criterion is "taken", not "taken twice".
      // Dispatches with a failed trace stay in the "of M" count, like those
      // that decoded no waves: M is every dispatch in the capture, the
      // verdict only the ones that could be judged.
      std::vector<std::pair<std::string, uint64_t>> loop_free;
      for (const auto& [key, d] : by_dispatch)
        if (d.waves > 0 && d.loops == 0 && !d.failed) loop_free.push_back(key);
      if (!loop_free.empty()) {
        writef(summary_out,
               "[summary] {} of {} dispatch(es) contained no loop "
               "(no back-edge was taken)\n",
               loop_free.size(), by_dispatch.size());
        if (loop_free.size() < by_dispatch.size()) {
          writef(summary_out, "[summary] loop-free dispatch ids:");
          for (const auto& [prefix, id] : loop_free) {
            if (cfg.show_prefix)
              writef(summary_out, " {}:{}", prefix, id);
            else
              writef(summary_out, " {}", id);
          }
          writef(summary_out, "\n");
        }
      }
    }
    write_stderr(summary_out);
    // Each failed trace was reported above; the exit status keeps a script
    // from taking the partial result for the whole capture.
    if (failed_traces) return 1;
  }
  return 0;
}

}  // namespace my_rocperf_tool
