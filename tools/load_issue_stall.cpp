#include "load_issue_stall.h"

#include "my_rocperf_tool/report_config.h"
#include "my_rocperf_tool/wave_analysis.h"

#include "absl/flags/commandlineflag.h"
#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/flags/reflection.h"
#include "absl/flags/usage.h"

#include "llvm/Support/InitLLVM.h"

#include "fmt/base.h"
#include "fmt/format.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Phase timing rides on LLVM's -ftime-trace machinery, already linked via
// libLLVM. Printing one line per scope was fine for the serial phases but not
// for the five inside run_trace: those run once per trace on up to 64 workers,
// so the interesting numbers are per-phase totals, not thousands of interleaved
// lines. TimeProfiler aggregates same-named scopes into "Total <name>" entries
// and keeps the nesting, viewable in perfetto.dev / speedscope.
#ifdef ENABLE_TIMERS
#include "llvm/Support/Error.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Support/raw_ostream.h"

ABSL_FLAG(std::string, time_trace_file, "",
          "path for the Chrome Trace Event JSON emitted by ENABLE_TIMERS "
          "builds; empty writes ./load_issue_stall.time-trace");

// 0 keeps every scope in the event list. Totals are accumulated before this
// threshold is applied, so raising it only thins the flame chart.
static constexpr unsigned kTimeTraceGranularityUs = 0;

// Owns the main thread's instance. The write asserts that every scope has
// closed, so this has to outlive run_cli's TOTAL scope -- hence main(), not
// run_cli().
struct PhaseTimerSession {
  PhaseTimerSession() {
    llvm::timeTraceProfilerInitialize(kTimeTraceGranularityUs,
                                      "load_issue_stall");
  }
  ~PhaseTimerSession() {
    auto path = absl::GetFlag(FLAGS_time_trace_file);
    if (auto err = llvm::timeTraceProfilerWrite(path, "load_issue_stall"))
      llvm::logAllUnhandledErrors(std::move(err), llvm::errs(), "[TIMER] ");
    else
      fmt::print(stderr, "[TIMER] wrote {}\n",
                 path.empty() ? "load_issue_stall.time-trace" : path);
    llvm::timeTraceProfilerCleanup();
  }
};
#define PHASE_TIMER_SESSION() PhaseTimerSession _phase_timer_session
#else
#define PHASE_TIMER_SESSION() ((void)0)
#endif

ABSL_FLAG(std::optional<std::string>, att_output_dir, std::nullopt,
          "output file dir");
// A help text's first line describes the flag; print_help lists each later
// line, one enum value with an optional ": note", on a line of its own.
ABSL_FLAG(std::string, report, "static_inst",
          "report to print. Waves caught mid-run in lossy traces are "
          "included, which skews their relative issue times and occurrences:\n"
          "loop_summary\n"
          "loop_detail\n"
          "static_inst\n"
          "dynamic_inst: memory grows with the longest wave's records per "
          "group\n"
          "none");
ABSL_FLAG(std::string, aggregate, "all",
          "group records by:\n"
          "wave\n"
          "simd_slot\n"
          "all");
ABSL_FLAG(bool, inst_stats, true, "show per-instruction stats");
ABSL_FLAG(bool, inst_addr, true, "show instruction addresses in text");
ABSL_FLAG(bool, inst_avg, true, "show average per-execution instruction stats");
ABSL_FLAG(std::string, output_format, "text",
          "output format:\n"
          "text\n"
          "csv\n"
          "json");
ABSL_FLAG(std::string, verify_trace_duration, "error",
          "check that each trace record's duration >= stall. true and false "
          "are accepted as warn and off:\n"
          "off\n"
          "warn: print a WARNING per offending record and continue\n"
          "error: print one error per offending trace with its count and "
          "first offending record, emit nothing for that trace, and exit 1 "
          "once the other traces are done");
ABSL_FLAG(bool, mfma_coexec, false,
          "analyze MFMA shadow coverage for reported instructions");
ABSL_FLAG(bool, color_mfma_bubble, false,
          "colorize instructions by bubble severity (text output only)");
ABSL_FLAG(bool, decode_all_insts, false,
          "decode every instruction in all code objects' .text sections "
          "(slow for large binaries)");
ABSL_FLAG(uint32_t, jobs, 0,
          "number of parallel decode workers; 0 = auto (min of trace count, "
          "hardware concurrency, and 64)");
ABSL_FLAG(int32_t, simd, -1,
          "analyze only waves on this SIMD ([0,3]); -1 analyzes all SIMDs");

// true and false were the values of the boolean flag this replaced; they stay
// accepted so existing invocations keep working.
std::optional<my_rocperf_tool::DurationCheck> parse_duration_check(
    const std::string& text) {
  using my_rocperf_tool::DurationCheck;
  if (text == "off" || text == "false") return DurationCheck::Off;
  if (text == "warn" || text == "true") return DurationCheck::Warn;
  if (text == "error") return DurationCheck::Error;
  return std::nullopt;
}

std::optional<my_rocperf_tool::ReportKind> parse_report_kind(
    const std::string& text) {
  using my_rocperf_tool::ReportKind;
  if (text == "loop_summary") return ReportKind::LoopSummary;
  if (text == "loop_detail") return ReportKind::LoopDetail;
  if (text == "static_inst") return ReportKind::StaticInst;
  if (text == "dynamic_inst") return ReportKind::DynamicInst;
  if (text == "none") return ReportKind::None;
  return std::nullopt;
}

std::optional<my_rocperf_tool::AggregateScope> parse_aggregate_scope(
    const std::string& text) {
  using my_rocperf_tool::AggregateScope;
  if (text == "wave") return AggregateScope::Wave;
  if (text == "simd_slot") return AggregateScope::SimdSlot;
  if (text == "all") return AggregateScope::All;
  return std::nullopt;
}

// show_prefix depends on the directory and is filled by run_cli.
my_rocperf_tool::ReportConfig report_config_from_flags() {
  my_rocperf_tool::ReportConfig cfg;
  cfg.report = *parse_report_kind(absl::GetFlag(FLAGS_report));
  cfg.aggregate = *parse_aggregate_scope(absl::GetFlag(FLAGS_aggregate));
  cfg.show_stats = absl::GetFlag(FLAGS_inst_stats);
  cfg.show_addr = absl::GetFlag(FLAGS_inst_addr);
  cfg.show_avg = absl::GetFlag(FLAGS_inst_avg);
  cfg.show_mfma_coexec = absl::GetFlag(FLAGS_mfma_coexec);
  cfg.color_mfma_bubble = absl::GetFlag(FLAGS_color_mfma_bubble);
  auto format = absl::GetFlag(FLAGS_output_format);
  if (format == "json")
    cfg.format = my_rocperf_tool::ReportFormat::Json;
  else if (format == "csv")
    cfg.format = my_rocperf_tool::ReportFormat::Csv;
  return cfg;
}

constexpr std::string_view kUsageMessage =
    "decodes each ATT trace under --att_output_dir and reports "
    "per-instruction stall and idle statistics, by loop or by instruction.\n"
    "Usage: load_issue_stall --att_output_dir=<dir> [flags]";

constexpr size_t kHelpWidth = 80;

// Appends `line`, which already holds its indent, followed by the words of
// `text`, wrapped at kHelpWidth columns onto lines indented by `wrap_indent`.
void append_wrapped(std::string& out, std::string line, std::string_view text,
                    size_t wrap_indent) {
  bool has_word = false;
  for (size_t pos = 0; pos <= text.size();) {
    size_t end = std::min(text.find(' ', pos), text.size());
    std::string_view word = text.substr(pos, end - pos);
    pos = end + 1;
    if (word.empty()) continue;
    if (has_word && line.size() + 1 + word.size() > kHelpWidth) {
      out += line;
      out += '\n';
      line.assign(wrap_indent, ' ');
      has_word = false;
    }
    if (has_word) line += ' ';
    line += word;
    has_word = true;
  }
  out += line;
  out += '\n';
}

// Abseil's --help wraps each flag's help in parentheses and runs its default
// on after it. This prints the flags defined in this file as the flag and its
// description, then one line per enum value, then the default.
void print_help() {
  // Abseil normalizes a flag's filename, so match --att_output_dir's.
  const std::string file =
      absl::FindCommandLineFlag("att_output_dir")->Filename();
  std::vector<absl::CommandLineFlag*> flags;
  for (const auto& [name, flag] : absl::GetAllFlags()) {
    if (flag->Filename() == file) flags.push_back(flag);
  }
  std::sort(flags.begin(), flags.end(),
            [](const absl::CommandLineFlag* a, const absl::CommandLineFlag* b) {
              return a->Name() < b->Name();
            });
  std::string out;
  std::string_view usage = kUsageMessage;
  size_t newline = usage.find('\n');
  append_wrapped(out, "load_issue_stall: ", usage.substr(0, newline), 0);
  append_wrapped(out, "", usage.substr(newline + 1), 0);
  out += "\nFlags:\n";
  for (const absl::CommandLineFlag* flag : flags) {
    const std::string help = flag->Help();
    std::string_view rest = help;
    newline = rest.find('\n');
    append_wrapped(out, fmt::format("  --{}  ", flag->Name()),
                   rest.substr(0, newline), 4);
    while (newline != std::string_view::npos) {
      rest.remove_prefix(newline + 1);
      newline = rest.find('\n');
      append_wrapped(out, std::string(6, ' '), rest.substr(0, newline), 8);
    }
    std::string default_value = flag->DefaultValue();
    if (flag->IsOfType<std::string>()) {
      out += fmt::format("    default: \"{}\"\n", default_value);
    } else if (default_value.empty()) {
      out += "    no default\n";
    } else {
      out += fmt::format("    default: {}\n", default_value);
    }
  }
  out += '\n';
  append_wrapped(out, "",
                 "Try --helpfull to list every flag, including abseil's, or "
                 "--help=substring for the flags whose name, description or "
                 "file contains substring.",
                 0);
  std::fwrite(out.data(), 1, out.size(), stdout);
}

// Only a bare --help (or -help) is ours; abseil serves its other help flags.
bool wants_help(int argc, char* argv[]) {
  for (int i = 1; i < argc; ++i) {
    std::string_view arg = argv[i];
    if (arg == "--") break;
    if (arg == "--help" || arg == "-help") return true;
  }
  return false;
}

int main(int argc, char* argv[]) {
  absl::SetProgramUsageMessage(kUsageMessage);
  // Exit 1 like abseil's own --help, so scripts see the same status.
  if (wants_help(argc, argv)) {
    print_help();
    return 1;
  }
  absl::ParseCommandLine(argc, argv);
  std::optional<std::string> att_output_dir =
      absl::GetFlag(FLAGS_att_output_dir);
  if (!att_output_dir.has_value()) {
    std::cerr << "--att_output_dir not specified\n";
    return 2;
  }
  if (int32_t simd = absl::GetFlag(FLAGS_simd); simd < -1 || simd > 3) {
    std::cerr << "--simd must be in [0,3], or -1 for all SIMDs; got " << simd
              << "\n";
    return 2;
  }
  const std::string duration_check_text =
      absl::GetFlag(FLAGS_verify_trace_duration);
  std::optional<my_rocperf_tool::DurationCheck> duration_check =
      parse_duration_check(duration_check_text);
  if (!duration_check) {
    std::cerr << "--verify_trace_duration must be off, warn or error (true "
                 "and false are accepted as warn and off); got '"
              << duration_check_text << "'\n";
    return 2;
  }
  const auto report_text = absl::GetFlag(FLAGS_report);
  if (!parse_report_kind(report_text)) {
    std::cerr << "--report must be one of loop_summary, loop_detail, "
                 "static_inst, dynamic_inst, none; got '"
              << report_text << "'\n";
    return 2;
  }
  const auto aggregate_text = absl::GetFlag(FLAGS_aggregate);
  if (!parse_aggregate_scope(aggregate_text)) {
    std::cerr << "--aggregate must be one of wave, simd_slot, all; got '"
              << aggregate_text << "'\n";
    return 2;
  }
  const auto cfg = report_config_from_flags();
  my_rocperf_tool::WaveAnalysisOptions options;
  options.simd = absl::GetFlag(FLAGS_simd);
  options.detect_loops =
      cfg.report == my_rocperf_tool::ReportKind::LoopSummary ||
      cfg.report == my_rocperf_tool::ReportKind::LoopDetail;
  options.aggregate = cfg.aggregate;
  if (cfg.report == my_rocperf_tool::ReportKind::StaticInst)
    options.inst_profile = my_rocperf_tool::InstProfileKind::Static;
  else if (cfg.report == my_rocperf_tool::ReportKind::DynamicInst)
    options.inst_profile = my_rocperf_tool::InstProfileKind::Dynamic;
  options.mfma_coexec = absl::GetFlag(FLAGS_mfma_coexec);
  // Only the loop detail of per-wave records print a wave's rows. Taken
  // from the report's options, so the analysis keeps what they print.
  options.wave_loop_rows =
      cfg.report == my_rocperf_tool::ReportKind::LoopDetail &&
      cfg.aggregate == my_rocperf_tool::AggregateScope::Wave;
  options.duration_check = *duration_check;
  my_rocperf_tool::CliRunOptions run_options;
  run_options.jobs = absl::GetFlag(FLAGS_jobs);
  run_options.decode_all_insts = absl::GetFlag(FLAGS_decode_all_insts);
  // For crash handlers and stack traces; a Disassembler registers its target
  // itself. After absl is done with argv: on some platforms InitLLVM rewrites
  // it.
  llvm::InitLLVM init_llvm(argc, argv);
  // Outlives run_cli so its TOTAL scope has closed by the time we write.
  PHASE_TIMER_SESSION();
  return my_rocperf_tool::run_cli(*att_output_dir, cfg, options, run_options);
}
