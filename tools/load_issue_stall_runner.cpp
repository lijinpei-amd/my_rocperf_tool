#include "load_issue_stall.h"

#include "my_rocperf_tool/att_output_dir.h"
#include "my_rocperf_tool/disassembler.h"
#include "my_rocperf_tool/inst_report.h"
#include "my_rocperf_tool/loop_detection.h"
#include "my_rocperf_tool/loop_profile.h"
#include "my_rocperf_tool/loop_report.h"
#include "my_rocperf_tool/report_document.h"
#include "my_rocperf_tool/trace_pc.h"
#include "my_rocperf_tool/wave_analysis.h"

#include "trace_decoder_api.h"
#include "trace_decoder_types.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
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

extern "C" {
typedef void (*my_rocperf_tool_stitch_wave_begin_fn)(void* userdata);
typedef void (*my_rocperf_tool_stitch_required_isa_failure_fn)(
    rocprofiler_thread_trace_decoder_pc_t pc, void* userdata);
struct my_rocperf_tool_stitch_provenance_observer_t {
  my_rocperf_tool_stitch_wave_begin_fn on_wave_begin;
  my_rocperf_tool_stitch_required_isa_failure_fn on_required_failure;
  void* userdata;
};

my_rocperf_tool_stitch_provenance_observer_t
my_rocperf_tool_set_stitch_provenance_observer(
    my_rocperf_tool_stitch_provenance_observer_t observer);
}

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
  // Failed ISA lookups (out-of-range PC or failed decode of an adjacent
  // section) observed while stitching the current wave, cleared on each
  // RECORD_WAVE batch. A failed lookup is promoted to code_object_decode_error
  // if it was not yet a known sequential fall-through of a decoded instruction
  // at lookup time (e.g. an explicit NEW_PC/pc_info or branch target), if an
  // attributed instruction in the wave fell through directly into it (across
  // any number of decoder SKIP/DONT_KNOW instructions) before an unattributed
  // record, if a wave had zero attributed records with unattributed records,
  // if lookup count exceeds attributed benign lookaheads plus at most one
  // reachable mismatch-recovery tail scan per wave, or if it remains
  // unconsumed when parse_data returns.
  struct FailedIsaLookup {
    rocprofiler_thread_trace_decoder_pc_t pc;
    std::string error;
    uint64_t count = 0;
    uint64_t benign_attributed_count = 0;
    uint64_t benign_tail_mismatch_count = 0;
    bool saw_unknown_fallthrough = false;
    bool matched_unattributed_fallthrough = false;
  };
  std::vector<FailedIsaLookup> wave_failed_isa_lookups;
  // PCs known to be the immediate sequential fall-through (pc + size) of a
  // successfully decoded instruction cached by the decoder in this trace.
  llvm::DenseSet<rocprofiler_thread_trace_decoder_pc_t> known_fallthrough_pcs;
  // Decoder SKIP and DONT_KNOW instructions (skipped without wave attribution
  // in stitch.cpp) -> their next PC.
  llvm::DenseMap<rocprofiler_thread_trace_decoder_pc_t,
                 rocprofiler_thread_trace_decoder_pc_t>
      known_skip_next;
  // Successfully decoded instructions that do not unconditionally terminate
  // stitchWave's mismatch-recovery scan -> their next PC.
  llvm::DenseMap<rocprofiler_thread_trace_decoder_pc_t,
                 rocprofiler_thread_trace_decoder_pc_t>
      known_mismatch_scan_next;
  // True once our provenance-instrumented Stitcher has started stitching at
  // least one wave for this trace. When true, Stitcher directly reports every
  // required ISA lookup failure at its call site via on_required_failure, so
  // RECORD_WAVE does not apply the mock-decode_fn fallback heuristic.
  bool used_provenance_stitcher = false;
  // Distinct non-NONE decoder INFO notifications in first-seen order.
  std::vector<rocprofiler_thread_trace_decoder_info_t> decoder_infos;

  trace_decoder_context(const Disassembler& disas, WaveAnalysis& analysis,
                        std::optional<std::string>& code_object_decode_error)
      : disas(disas),
        analysis(analysis),
        code_object_decode_error(code_object_decode_error) {}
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

// Matches rocprof-trace-decoder's InstCategory::SKIP and
// InstCategory::DONT_KNOW classification (trie.cpp / trie.h), both of which
// stitch.cpp skips without emitting a wave record.
bool is_decoder_skipped_instruction(std::string_view inst_text) {
  if (inst_text.find("branch") != std::string_view::npos) return false;
  if (inst_text.rfind("v_", 0) == 0) return false;
  if (inst_text.rfind("s_", 0) == 0) {
    return inst_text.rfind("s_wait_dep", 0) == 0 ||
           inst_text.rfind("s_wait_alu", 0) == 0 ||
           inst_text.rfind("s_set_vgpr", 0) == 0 ||
           inst_text.rfind("s_delay", 0) == 0;
  }
  if (inst_text.rfind("buffer_nop", 0) == 0) return true;
  static constexpr std::string_view kKnownNonScalarPrefixes[] = {
      "buffer_l", "buffer_s", "buffer_a", "buffer_g", "buffer_i", "buffer_w",
      "buffer_p", "buffer_d", "tbuffer_", "flat_",    "global_",  "scratch_",
      "cluster_", "tensor_",  "ds_",      "lds_",     "dds_",     "image_bvh",
      "image_l",  "image_s",  "image_a",  "image_m",  "image_g",
  };
  for (std::string_view prefix : kKnownNonScalarPrefixes) {
    if (inst_text.rfind(prefix, 0) == 0) return false;
  }
  return true;
}

// Instructions that unconditionally terminate stitchWave's mismatch-recovery
// forward scan (stitch.cpp:213-275).
bool stops_decoder_mismatch_scan(std::string_view inst_text) {
  if (inst_text.find("branch") != std::string_view::npos) return true;
  if (inst_text.find("_load_") != std::string_view::npos &&
      inst_text.find("scratch_") == std::string_view::npos)
    return true;
  return false;
}

void record_wave_isa_failure(trace_decoder_context& ctx,
                             rocprofiler_thread_trace_decoder_pc_t pc,
                             llvm::Error err) {
  const bool unknown_fallthrough = ctx.known_fallthrough_pcs.count(pc) == 0;
  auto it =
      std::find_if(ctx.wave_failed_isa_lookups.begin(),
                   ctx.wave_failed_isa_lookups.end(), [&](const auto& entry) {
                     return entry.pc.code_object_id == pc.code_object_id &&
                            entry.pc.address == pc.address;
                   });
  if (it != ctx.wave_failed_isa_lookups.end()) {
    llvm::consumeError(std::move(err));
    it->count++;
    if (unknown_fallthrough) it->saw_unknown_fallthrough = true;
    return;
  }
  ctx.wave_failed_isa_lookups.push_back(
      {pc, llvm::toString(std::move(err)), /*count=*/1,
       /*benign_attributed_count=*/0, /*benign_tail_mismatch_count=*/0,
       /*saw_unknown_fallthrough=*/unknown_fallthrough,
       /*matched_unattributed_fallthrough=*/false});
}

void on_stitch_wave_begin(void* userdata) {
  auto& ctx = *reinterpret_cast<trace_decoder_context*>(userdata);
  ctx.used_provenance_stitcher = true;
}

void on_stitch_required_isa_failure(rocprofiler_thread_trace_decoder_pc_t pc,
                                    void* userdata) {
  auto& ctx = *reinterpret_cast<trace_decoder_context*>(userdata);
  ctx.used_provenance_stitcher = true;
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
            {&on_stitch_wave_begin, &on_stitch_required_isa_failure, &ctx})) {}
  ~ScopedStitchProvenanceObserver() {
    my_rocperf_tool_set_stitch_provenance_observer(prev_);
  }
  ScopedStitchProvenanceObserver(const ScopedStitchProvenanceObserver&) =
      delete;
  ScopedStitchProvenanceObserver& operator=(
      const ScopedStitchProvenanceObserver&) = delete;

 private:
  my_rocperf_tool_stitch_provenance_observer_t prev_;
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
  // Defer any lookup/decode error per wave until RECORD_WAVE verifies whether
  // the probed PC was harmless speculative lookahead or needed by a wave
  // instruction; RECORD_WAVE independently validates every executed wave PC
  // with try_size_at, and --decode_all_insts decodes every section eagerly.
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
  const std::string_view text_view(isa_instruction, *text_size);
  if (!ctx.used_provenance_stitcher) {
    const rocprofiler_thread_trace_decoder_pc_t next_pc{pc.address + *inst_size,
                                                        pc.code_object_id};
    ctx.known_fallthrough_pcs.insert(next_pc);
    if (is_decoder_skipped_instruction(text_view))
      ctx.known_skip_next[pc] = next_pc;
    if (!stops_decoder_mismatch_scan(text_view))
      ctx.known_mismatch_scan_next[pc] = next_pc;
  }
  if (triggers_decoder_classifier_init(text_view)) {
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
      if (ctx.unresolved_raw_pc_addr || ctx.unknown_code_object_id ||
          ctx.code_object_decode_error || !trace_events || trace_size == 0) {
        ctx.wave_failed_isa_lookups.clear();
        break;
      }
      const auto* waves =
          static_cast<const rocprofiler_thread_trace_decoder_wave_t*>(
              trace_events);
      uint64_t last_co_id = 0;
      const ObjectFileInfo* last_obj = nullptr;
      const bool check_isa_failures =
          !ctx.used_provenance_stitcher && !ctx.wave_failed_isa_lookups.empty();
      bool any_unattributed_inst = false;
      bool any_unattributed_only_wave = false;
      for (size_t wave_n = 0; wave_n < trace_size; wave_n++) {
        const auto& wave = waves[wave_n];
        uint64_t wave_attributed_count = 0;
        bool wave_has_unattributed_inst = false;
        bool wave_ends_unattributed = false;
        std::optional<size_t> pending_benign_idx;
        std::optional<rocprofiler_thread_trace_decoder_pc_t> prev_msg_pc;
        std::optional<rocprofiler_thread_trace_decoder_pc_t>
            prev_attrib_next_pc;
        std::optional<rocprofiler_thread_trace_decoder_pc_t> tail_start_next_pc;
        for (uint64_t j = 0; j < wave.instructions_size; ++j) {
          const auto& inst = wave.instructions_array[j];
          const auto& pc = inst.pc;
          if (pc.code_object_id == 0) {
            if (pc.address != 0) {
              ctx.unresolved_raw_pc_addr = pc.address;
              break;
            }
            // CONTEXT (CWSR/trap) and internal sentinel categories >= INST_LAST
            // (such as WAVE_NOT_FINISHED) are never attributed by the stitcher,
            // so they neither indicate failed attribution nor break fall-
            // through tracking from the preceding attributed instruction.
            if (inst.category !=
                    ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT &&
                inst.category < ROCPROFILER_THREAD_TRACE_DECODER_INST_LAST) {
              wave_has_unattributed_inst = true;
              any_unattributed_inst = true;
              wave_ends_unattributed = true;
              pending_benign_idx.reset();
              if (check_isa_failures && prev_attrib_next_pc) {
                tail_start_next_pc = prev_attrib_next_pc;
                rocprofiler_thread_trace_decoder_pc_t cur =
                    *prev_attrib_next_pc;
                for (;;) {
                  for (auto& entry : ctx.wave_failed_isa_lookups) {
                    if (entry.pc.code_object_id == cur.code_object_id &&
                        entry.pc.address == cur.address) {
                      entry.matched_unattributed_fallthrough = true;
                    }
                  }
                  auto skip_it = ctx.known_skip_next.find(cur);
                  if (skip_it == ctx.known_skip_next.end() ||
                      skip_it->second.address <= cur.address)
                    break;
                  cur = skip_it->second;
                }
              }
              prev_attrib_next_pc.reset();
            }
            prev_msg_pc.reset();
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
          wave_attributed_count++;
          wave_ends_unattributed = false;
          tail_start_next_pc.reset();
          if (check_isa_failures) {
            const rocprofiler_thread_trace_decoder_pc_t next_pc{
                pc.address + *inst_size, pc.code_object_id};
            // A classic gfx9 s_barrier emits two records (MESSAGE + IMMED) at
            // the same PC, for which the stitcher probes line->next only once.
            // Keep the pending lookahead open across the paired IMMED token.
            const bool is_barrier_second_half =
                prev_msg_pc &&
                inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED &&
                prev_msg_pc->code_object_id == pc.code_object_id &&
                prev_msg_pc->address == pc.address;
            if (!is_barrier_second_half) {
              if (pending_benign_idx) {
                ctx.wave_failed_isa_lookups[*pending_benign_idx]
                    .benign_attributed_count++;
                pending_benign_idx.reset();
              }
              for (size_t idx = 0; idx < ctx.wave_failed_isa_lookups.size();
                   ++idx) {
                const auto& entry = ctx.wave_failed_isa_lookups[idx];
                if (entry.pc.code_object_id == next_pc.code_object_id &&
                    entry.pc.address == next_pc.address) {
                  if (inst.category ==
                      ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP)
                    ctx.wave_failed_isa_lookups[idx].benign_attributed_count++;
                  else
                    pending_benign_idx = idx;
                  break;
                }
              }
            }
            if (inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_MESSAGE)
              prev_msg_pc = pc;
            else
              prev_msg_pc.reset();
            if (inst.category == ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP)
              prev_attrib_next_pc.reset();
            else
              prev_attrib_next_pc = next_pc;
          }
        }
        if (ctx.unresolved_raw_pc_addr || ctx.unknown_code_object_id ||
            ctx.code_object_decode_error)
          break;
        if (pending_benign_idx)
          ctx.wave_failed_isa_lookups[*pending_benign_idx]
              .benign_attributed_count++;
        if (check_isa_failures && wave_ends_unattributed &&
            tail_start_next_pc) {
          // stitchWave's mismatch-recovery scan can run forward from the last
          // attributed instruction before an unattributed wave tail at most
          // once per wave (breaking immediately on !line). Credit at most one
          // benign tail mismatch lookup for failed PCs reachable sequentially
          // from that point.
          rocprofiler_thread_trace_decoder_pc_t cur = *tail_start_next_pc;
          for (;;) {
            for (auto& entry : ctx.wave_failed_isa_lookups) {
              if (entry.pc.code_object_id == cur.code_object_id &&
                  entry.pc.address == cur.address) {
                entry.benign_tail_mismatch_count++;
              }
            }
            auto next_it = ctx.known_mismatch_scan_next.find(cur);
            if (next_it == ctx.known_mismatch_scan_next.end() ||
                next_it->second.address <= cur.address)
              break;
            cur = next_it->second;
          }
        }
        if (wave_attributed_count == 0 && wave_has_unattributed_inst)
          any_unattributed_only_wave = true;
      }
      if (!ctx.unresolved_raw_pc_addr && !ctx.unknown_code_object_id &&
          !ctx.code_object_decode_error && check_isa_failures) {
        for (const auto& entry : ctx.wave_failed_isa_lookups) {
          const uint64_t max_benign =
              entry.benign_attributed_count + entry.benign_tail_mismatch_count;
          if (entry.saw_unknown_fallthrough ||
              entry.matched_unattributed_fallthrough ||
              any_unattributed_only_wave || entry.count > max_benign) {
            ctx.code_object_decode_error = entry.error;
            break;
          }
        }
      }
      ctx.wave_failed_isa_lookups.clear();
      if (ctx.unresolved_raw_pc_addr || ctx.unknown_code_object_id ||
          ctx.code_object_decode_error)
        break;
      for (size_t wave_n = 0; wave_n < trace_size; wave_n++)
        ctx.analysis.add_wave(waves[wave_n]);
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
  trace_decoder_context decoder_ctx(*disas, analysis, code_object_decode_error);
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
  if (!code_object_decode_error &&
      !decoder_ctx.wave_failed_isa_lookups.empty() &&
      (!decoder_ctx.used_provenance_stitcher ||
       parse_res != ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS)) {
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
