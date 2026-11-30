#pragma once

#include "my_rocperf_tool/report_config.h"
#include "my_rocperf_tool/wave_analysis.h"

#include "trace_decoder_api.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace my_rocperf_tool {

// Returns true iff passing `inst_text` to rocprof-trace-decoder's ISA
// classifier reaches Trie::root_trie's lazy initialization (see
// rocprof-trace-decoder/source/trie.h and trie.cpp: instructions containing
// "branch" or starting with "v_" return before checking bInit).
bool triggers_decoder_classifier_init(std::string_view inst_text);

using DecodeTraceFn = std::function<rocprofiler_thread_trace_decoder_status_t(
    rocprof_trace_decoder_se_data_callback_t,
    rocprof_trace_decoder_trace_callback_t,
    rocprof_trace_decoder_isa_callback_t, void*)>;

struct CliRunOptions {
  uint32_t jobs = 0;
  bool decode_all_insts = false;
  // Null uses rocprof_trace_decoder_parse_data.
  DecodeTraceFn decode_fn;
  // Null writes to stdout / stderr and flushes stdout.
  std::function<void(std::string_view)> stdout_sink;
  std::function<void(std::string_view)> stderr_sink;
  std::function<void()> flush_stdout;
  // Optional observer called once on the main thread right before the parallel
  // decode phase starts, with the first trace index handed to it. Not called
  // when every trace completes during serial warmup.
  std::function<void(size_t)> on_parallel_start;
};

// `cfg` lacks only show_prefix, which run_cli sets from the directory.
int run_cli(const std::string& att_output_dir_path, ReportConfig cfg,
            const WaveAnalysisOptions& options,
            const CliRunOptions& run_options = {});

}  // namespace my_rocperf_tool
