#include "load_issue_stall.h"

#include "my_rocperf_tool/disassembler.h"
#include "my_rocperf_tool/inst_profile.h"
#include "synthetic_wave.h"

#include "stitch/stitch.hpp"
#include "stitch_provenance.h"
#include "trace_parser.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace my_rocperf_tool {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t kAddrVNop = 0x00;
constexpr uint64_t kAddrSBranch = 0x04;
constexpr uint64_t kAddrSCBranch = 0x08;
constexpr uint64_t kAddrSEndpgm = 0x0c;

std::string fixture_code_object_path(const std::string& name) {
  return std::string(TEST_CODE_OBJECT_DIR) + "/" + name + ".o";
}

struct RunResult {
  int exit_code = 0;
  std::string out;
  std::string err;
};

// Queries the ISA callback like rocprof-trace-decoder's CodeService does,
// retrying once on OUT_OF_RESOURCES.
rocprofiler_thread_trace_decoder_status_t query_isa(
    rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata,
    rocprofiler_thread_trace_decoder_pc_t target_pc,
    uint64_t initial_buf_size = 64, bool retry_on_small_buf = true) {
  std::string buf(initial_buf_size, '\0');
  uint64_t mem_size = 0;
  uint64_t isa_size = buf.size();
  auto st = isa_cb(buf.data(), &mem_size, &isa_size, target_pc, userdata);
  if (st == ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_OUT_OF_RESOURCES &&
      retry_on_small_buf) {
    buf.resize(isa_size);
    st = isa_cb(buf.data(), &mem_size, &isa_size, target_pc, userdata);
  }
  return st;
}

// Reads the single-byte trace tag written into a synthetic .att file.
std::string read_se_bytes(rocprof_trace_decoder_se_data_callback_t se_cb,
                          void* userdata) {
  uint8_t* buf = nullptr;
  uint64_t size = 0;
  uint64_t remaining = se_cb(&buf, &size, userdata);
  if (remaining == 0 || !buf || size == 0) return {};
  return std::string(reinterpret_cast<const char*>(buf), size);
}

class NativeStitchCodeService : public ICodeServicer {
 public:
  NativeStitchCodeService(rocprof_trace_decoder_isa_callback_t isa_cb,
                          void* userdata)
      : isa_cb_(isa_cb), userdata_(userdata), buf_(64, '\0') {}

  assemblyLine GetInstruction(pcinfo_t pc, int gfxip) override {
    uint64_t isa_len = buf_.size();
    uint64_t memsize = 0;
    auto status = isa_cb_(buf_.data(), &memsize, &isa_len, pc, userdata_);
    if (status ==
        ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_OUT_OF_RESOURCES) {
      if (buf_.size() < isa_len) buf_.resize(isa_len);
      status = isa_cb_(buf_.data(), &memsize, &isa_len, pc, userdata_);
    }
    if (status != ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS)
      throw std::invalid_argument("ISA callback error");
    assemblyLine isa;
    isa.addr = pc;
    isa.line = buf_.substr(0, isa_len);
    isa.next = {isa.addr.address + memsize, isa.addr.code_object_id};
    isa.cat = Trie::inst_type(isa.line, gfxip);
    return isa;
  }

 private:
  rocprof_trace_decoder_isa_callback_t const isa_cb_;
  void* const userdata_;
  std::string buf_;
};

rocprofiler_thread_trace_decoder_status_t stitch_native_waves(
    rocprof_trace_decoder_trace_callback_t trace_cb,
    rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata, int gfxip,
    const std::function<void(Stitcher&)>& run_fn) {
  auto svc = std::make_shared<NativeStitchCodeService>(isa_cb, userdata);
  Stitcher stitcher(svc, trace_cb, userdata);
  stitcher.setgfxip(gfxip);
  try {
    run_fn(stitcher);
  } catch (const std::exception&) {
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_SHADER_DATA;
  }
  return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
}

struct InlineCodeSvc : ICodeServicer {
  std::vector<std::string> code;
  assemblyLine GetInstruction(pcinfo_t pc, int gfx) override {
    assemblyLine r;
    r.addr = pc;
    r.line = code.at(pc.address / 4);
    r.cat = Trie::inst_type(r.line, gfx);
    r.next = {pc.address + 4, pc.code_object_id};
    return r;
  }
};

rocprofiler_thread_trace_decoder_status_t noop_stitch_cb(
    rocprofiler_thread_trace_decoder_record_type_t, void*, uint64_t, void*) {
  return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
}

class LoadIssueStallTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::string dir = ::testing::TempDir() + "load_issue_stall_test.XXXXXX";
    ASSERT_NE(mkdtemp(dir.data()), nullptr) << std::strerror(errno);
    root_ = dir;
  }

  void TearDown() override {
    if (!root_.empty()) fs::remove_all(root_);
  }

  void add_code_object(const std::string& prefix, uint64_t id,
                       const std::string& fixture = "gfx942_classifier") {
    auto dst = root_ / (prefix + "_gfx942_code_object_id_" +
                        std::to_string(id) + ".out");
    fs::copy_file(fixture_code_object_path(fixture), dst,
                  fs::copy_options::overwrite_existing);
  }

  std::string add_trace(const std::string& prefix, uint64_t se,
                        uint64_t dispatch, std::string_view contents) {
    auto dst = root_ / (prefix + "_1_shader_engine_" + std::to_string(se) +
                        "_" + std::to_string(dispatch) + ".att");
    std::ofstream out(dst, std::ios::binary);
    out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    EXPECT_TRUE(out.good()) << dst;
    return dst.string();
  }

  RunResult invoke(ReportConfig cfg, const WaveAnalysisOptions& options,
                   CliRunOptions run_options) {
    RunResult res;
    run_options.stdout_sink = [&](std::string_view s) { res.out += s; };
    run_options.stderr_sink = [&](std::string_view s) { res.err += s; };
    run_options.flush_stdout = [] {};
    res.exit_code = run_cli(root_.string(), cfg, options, run_options);
    return res;
  }

  RunResult run_native(const std::string& fixture_name, int gfxip,
                       std::function<void(WaveDataInternal&)> build_wave,
                       ReportKind kind = ReportKind::StaticInst) {
    auto dir = root_ / ("native_" + fixture_name + "_" +
                        std::to_string(static_cast<int>(kind)));
    fs::remove_all(dir);
    fs::create_directories(dir);
    fs::copy_file(fixture_code_object_path(fixture_name),
                  dir / ("run_gfx942_code_object_id_1.out"));
    std::ofstream(dir / "run_1_shader_engine_0_1.att", std::ios::binary)
        << "ok";

    ReportConfig cfg;
    cfg.report = kind;
    cfg.aggregate = AggregateScope::All;
    cfg.format = ReportFormat::Json;
    WaveAnalysisOptions wopts;
    wopts.detect_loops =
        (kind == ReportKind::LoopSummary || kind == ReportKind::LoopDetail);
    wopts.aggregate = AggregateScope::All;
    if (kind == ReportKind::StaticInst)
      wopts.inst_profile = InstProfileKind::Static;
    else if (kind == ReportKind::DynamicInst)
      wopts.inst_profile = InstProfileKind::Dynamic;

    RunResult res;
    CliRunOptions opts;
    opts.jobs = 1;
    opts.stdout_sink = [&](std::string_view s) { res.out += s; };
    opts.stderr_sink = [&](std::string_view s) { res.err += s; };
    opts.flush_stdout = [] {};
    opts.decode_fn = [gfxip, &build_wave](
                         rocprof_trace_decoder_se_data_callback_t,
                         rocprof_trace_decoder_trace_callback_t trace_cb,
                         rocprof_trace_decoder_isa_callback_t isa_cb,
                         void* userdata) {
      auto svc = std::make_shared<NativeStitchCodeService>(isa_cb, userdata);
      Stitcher stitcher(svc, trace_cb, userdata);
      stitcher.setgfxip(gfxip);
      WaveDataInternal wave(0, 0, 0, 0, {0, 1}, false);
      wave.bIsComplete = true;
      build_wave(wave);
      try {
        stitcher.stitch(wave);
      } catch (const std::exception&) {
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_SHADER_DATA;
      }
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
    res.exit_code = run_cli(dir.string(), cfg, wopts, opts);
    fs::remove_all(dir);
    return res;
  }

  fs::path root_;
};

ReportConfig static_json_config() {
  ReportConfig cfg;
  cfg.report = ReportKind::StaticInst;
  cfg.aggregate = AggregateScope::All;
  cfg.format = ReportFormat::Json;
  return cfg;
}

WaveAnalysisOptions static_inst_options() {
  WaveAnalysisOptions opts;
  opts.detect_loops = false;
  opts.inst_profile = InstProfileKind::Static;
  opts.aggregate = AggregateScope::All;
  return opts;
}

TEST_F(LoadIssueStallTest, TriggersDecoderClassifierInitPredicate) {
  EXPECT_FALSE(triggers_decoder_classifier_init(""));
  EXPECT_FALSE(triggers_decoder_classifier_init("v_nop"));
  EXPECT_FALSE(triggers_decoder_classifier_init("v_add_f32 v0, v1, v2"));
  EXPECT_FALSE(triggers_decoder_classifier_init("s_branch 0"));
  EXPECT_FALSE(triggers_decoder_classifier_init("s_cbranch_scc0 0"));
  EXPECT_FALSE(triggers_decoder_classifier_init("custom_branch_op"));

  EXPECT_TRUE(triggers_decoder_classifier_init("s_endpgm"));
  EXPECT_TRUE(triggers_decoder_classifier_init("s_nop 0"));
  EXPECT_TRUE(triggers_decoder_classifier_init("s_barrier"));
  EXPECT_TRUE(triggers_decoder_classifier_init("s_mov_b32 s0, 0"));
  EXPECT_TRUE(
      triggers_decoder_classifier_init("s_load_dwordx2 s[0:1], s[2:3], 0x0"));
  EXPECT_TRUE(triggers_decoder_classifier_init("ds_read_b32 v0, v1"));
  EXPECT_TRUE(
      triggers_decoder_classifier_init("global_load_dword v0, v[1:2], off"));

  // Verify the predicate against LLVM's actual disassembly of our fixture.
  Disassembler disas;
  auto err =
      disas.add_code_object(1, fixture_code_object_path("gfx942_classifier"));
  ASSERT_FALSE(static_cast<bool>(err)) << llvm::toString(std::move(err));
  const auto* obj = disas.find_code_object(1);
  ASSERT_NE(obj, nullptr);
  auto text_or_fail = [&](uint64_t addr) -> std::string {
    auto res = obj->try_text_at(addr);
    if (!res) {
      ADD_FAILURE() << llvm::toString(res.takeError());
      return {};
    }
    return std::move(*res);
  };
  EXPECT_FALSE(triggers_decoder_classifier_init(text_or_fail(kAddrVNop)));
  EXPECT_FALSE(triggers_decoder_classifier_init(text_or_fail(kAddrSBranch)));
  EXPECT_FALSE(triggers_decoder_classifier_init(text_or_fail(kAddrSCBranch)));
  EXPECT_TRUE(triggers_decoder_classifier_init(text_or_fail(kAddrSEndpgm)));
}

struct HandoffRecorder {
  std::thread::id main_tid = std::this_thread::get_id();
  std::mutex mu;
  size_t handoff_calls = 0;
  std::optional<size_t> first_parallel_index;
  std::vector<std::string> completed_before_handoff;
  std::vector<std::string> completed_tags;
  bool all_serial_on_main = true;

  void attach(CliRunOptions& opts) {
    opts.on_parallel_start = [this](size_t first_idx) {
      std::lock_guard<std::mutex> lk(mu);
      handoff_calls++;
      first_parallel_index = first_idx;
      completed_before_handoff = completed_tags;
      if (std::this_thread::get_id() != main_tid) all_serial_on_main = false;
    };
  }

  void record_decode_done(const std::string& tag) {
    std::lock_guard<std::mutex> lk(mu);
    if (!first_parallel_index && std::this_thread::get_id() != main_tid)
      all_serial_on_main = false;
    completed_tags.push_back(tag);
  }
};

TEST_F(LoadIssueStallTest, WarmupDoesNotStartParallelOnEmptyFirstTrace) {
  add_code_object("run", 1);
  add_trace("run", 0, 1, "");   // empty
  add_trace("run", 1, 1, "1");  // initializes classifier
  add_trace("run", 2, 1, "2");
  add_trace("run", 3, 1, "3");
  add_trace("run", 4, 1, "4");
  add_trace("run", 5, 1, "5");

  HandoffRecorder handoff;
  CliRunOptions run_opts;
  run_opts.jobs = 4;
  handoff.attach(run_opts);
  run_opts.decode_fn = [&](rocprof_trace_decoder_se_data_callback_t se_cb,
                           rocprof_trace_decoder_trace_callback_t trace_cb,
                           rocprof_trace_decoder_isa_callback_t isa_cb,
                           void* userdata) {
    const std::string tag = read_se_bytes(se_cb, userdata);
    if (!tag.empty()) {
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      wb.inst(kAddrSEndpgm, kImmed);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
    }
    handoff.record_decode_done(tag);
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
  };

  auto res = invoke(static_json_config(), static_inst_options(), run_opts);
  EXPECT_EQ(res.exit_code, 0);
  EXPECT_TRUE(handoff.all_serial_on_main);
  EXPECT_EQ(handoff.handoff_calls, 1u);
  EXPECT_EQ(handoff.first_parallel_index, std::optional<size_t>(2));
  EXPECT_EQ(handoff.completed_before_handoff,
            (std::vector<std::string>{"", "1"}));
  EXPECT_NE(res.err.find("[summary] 6 trace(s), 5 waves, 5 instructions"),
            std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find("[summary] 1 of 6 trace(s) decoded no waves"),
            std::string::npos)
      << res.err;
}

TEST_F(LoadIssueStallTest,
       WarmupDoesNotStartParallelOnVectorAndBranchOnlyTrace) {
  add_code_object("run", 1);
  add_trace("run", 0, 1, "vb");  // vector + branch only: does not init trie
  add_trace("run", 1, 1, "init");
  add_trace("run", 2, 1, "p2");
  add_trace("run", 3, 1, "p3");
  add_trace("run", 4, 1, "p4");
  add_trace("run", 5, 1, "p5");

  HandoffRecorder handoff;
  CliRunOptions run_opts;
  run_opts.jobs = 4;
  handoff.attach(run_opts);
  run_opts.decode_fn = [&](rocprof_trace_decoder_se_data_callback_t se_cb,
                           rocprof_trace_decoder_trace_callback_t trace_cb,
                           rocprof_trace_decoder_isa_callback_t isa_cb,
                           void* userdata) {
    const std::string tag = read_se_bytes(se_cb, userdata);
    WaveBuilder wb;
    if (tag == "vb") {
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrVNop)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSBranch)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSCBranch)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      wb.inst(kAddrVNop, kValu)
          .inst(kAddrSBranch, kNext)
          .inst(kAddrSCBranch, kNext);
    } else {
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      wb.inst(kAddrSEndpgm, kImmed);
    }
    auto w = wb.wave();
    trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
    handoff.record_decode_done(tag);
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
  };

  auto res = invoke(static_json_config(), static_inst_options(), run_opts);
  EXPECT_EQ(res.exit_code, 0);
  EXPECT_TRUE(handoff.all_serial_on_main);
  EXPECT_EQ(handoff.handoff_calls, 1u);
  EXPECT_EQ(handoff.first_parallel_index, std::optional<size_t>(2));
  EXPECT_EQ(handoff.completed_before_handoff,
            (std::vector<std::string>{"vb", "init"}));
  EXPECT_NE(res.err.find("[summary] 6 trace(s), 6 waves, 8 instructions"),
            std::string::npos)
      << res.err;
}

TEST_F(LoadIssueStallTest, WarmupDoesNotStartParallelOnFailedOrRetrylessTrace) {
  add_code_object("run", 1);
  add_trace("run", 0, 1, "dec_err");
  add_trace("run", 1, 1, "unknown_co");
  add_trace("run", 2, 1, "raw_pc");
  add_trace("run", 3, 1, "dur_fail");
  add_trace("run", 4, 1, "small_buf");  // OUT_OF_RESOURCES without retry
  add_trace("run", 5, 1, "init_retry");
  add_trace("run", 6, 1, "p6");
  add_trace("run", 7, 1, "p7");
  add_trace("run", 8, 1, "p8");

  HandoffRecorder handoff;
  CliRunOptions run_opts;
  run_opts.jobs = 4;
  handoff.attach(run_opts);
  run_opts.decode_fn = [&](rocprof_trace_decoder_se_data_callback_t se_cb,
                           rocprof_trace_decoder_trace_callback_t trace_cb,
                           rocprof_trace_decoder_isa_callback_t isa_cb,
                           void* userdata) {
    const std::string tag = read_se_bytes(se_cb, userdata);
    auto finish = [&](rocprofiler_thread_trace_decoder_status_t st) {
      handoff.record_decode_done(tag);
      return st;
    };

    if (tag == "dec_err") {
      // Even if an instruction was queried before the decoder returned an
      // error, the failed trace must not end warmup.
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      return finish(
          ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_SHADER_DATA);
    }
    if (tag == "unknown_co") {
      EXPECT_EQ(query_isa(isa_cb, userdata, {kAddrSEndpgm, 99}),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT);
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      return finish(ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    }
    if (tag == "raw_pc") {
      EXPECT_EQ(query_isa(isa_cb, userdata, {0x4000, 0}),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT);
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      return finish(ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    }
    if (tag == "dur_fail") {
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      wb.at(kAddrSEndpgm, kImmed, 0, /*duration=*/2, /*stall=*/5);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return finish(ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    }
    if (tag == "small_buf") {
      EXPECT_EQ(
          query_isa(isa_cb, userdata, pc(kAddrSEndpgm), /*initial_buf_size=*/2,
                    /*retry_on_small_buf=*/false),
          ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_OUT_OF_RESOURCES);
      return finish(ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    }
    if (tag == "init_retry") {
      EXPECT_EQ(
          query_isa(isa_cb, userdata, pc(kAddrSEndpgm), /*initial_buf_size=*/2,
                    /*retry_on_small_buf=*/true),
          ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    } else {
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    }
    WaveBuilder wb;
    wb.inst(kAddrSEndpgm, kImmed);
    auto w = wb.wave();
    trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
    return finish(ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
  };

  auto opts = static_inst_options();
  opts.duration_check = DurationCheck::Error;
  auto res = invoke(static_json_config(), opts, run_opts);
  EXPECT_EQ(res.exit_code, 1);
  EXPECT_TRUE(handoff.all_serial_on_main);
  EXPECT_EQ(handoff.handoff_calls, 1u);
  EXPECT_EQ(handoff.first_parallel_index, std::optional<size_t>(6));
  EXPECT_EQ(handoff.completed_before_handoff,
            (std::vector<std::string>{"dec_err", "unknown_co", "raw_pc",
                                      "dur_fail", "small_buf", "init_retry"}));
  EXPECT_NE(res.err.find("[summary] 5 trace(s), 4 waves, 4 instructions"),
            std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find("[summary] 1 of 9 trace(s) failed to decode"),
            std::string::npos)
      << res.err;
  EXPECT_NE(
      res.err.find("[summary] 1 of 9 trace(s) name a code object their run"),
      std::string::npos)
      << res.err;
  EXPECT_NE(
      res.err.find("[summary] 1 of 9 trace(s) referenced an unresolved raw PC"),
      std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find("[summary] 1 of 9 trace(s) rejected by "
                         "--verify_trace_duration=error"),
            std::string::npos)
      << res.err;
}

TEST_F(LoadIssueStallTest,
       WarmupNeverStartsParallelWhenNoTraceInitializesClassifier) {
  add_code_object("run", 1);
  add_trace("run", 0, 1, "");
  add_trace("run", 1, 1, "vb");
  add_trace("run", 2, 1, "err");

  HandoffRecorder handoff;
  CliRunOptions run_opts;
  run_opts.jobs = 4;
  handoff.attach(run_opts);
  run_opts.decode_fn = [&](rocprof_trace_decoder_se_data_callback_t se_cb,
                           rocprof_trace_decoder_trace_callback_t trace_cb,
                           rocprof_trace_decoder_isa_callback_t isa_cb,
                           void* userdata) {
    const std::string tag = read_se_bytes(se_cb, userdata);
    if (tag == "vb") {
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrVNop)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      wb.inst(kAddrVNop, kValu);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
    }
    handoff.record_decode_done(tag);
    return tag == "err"
               ? ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_SHADER_DATA
               : ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
  };

  auto res = invoke(static_json_config(), static_inst_options(), run_opts);
  EXPECT_EQ(res.exit_code, 1);
  EXPECT_TRUE(handoff.all_serial_on_main);
  EXPECT_EQ(handoff.handoff_calls, 0u);
  EXPECT_EQ(handoff.first_parallel_index, std::nullopt);
}

TEST_F(LoadIssueStallTest, ParallelPhaseOverlapsDecodesAfterWarmup) {
  add_code_object("run", 1);
  add_trace("run", 0, 1, "init");
  add_trace("run", 1, 1, "p1");
  add_trace("run", 2, 1, "p2");
  add_trace("run", 3, 1, "p3");
  add_trace("run", 4, 1, "p4");

  HandoffRecorder handoff;
  std::mutex mu;
  std::condition_variable cv;
  int active = 0;
  int max_active = 0;

  CliRunOptions run_opts;
  run_opts.jobs = 4;
  handoff.attach(run_opts);
  run_opts.decode_fn = [&](rocprof_trace_decoder_se_data_callback_t se_cb,
                           rocprof_trace_decoder_trace_callback_t trace_cb,
                           rocprof_trace_decoder_isa_callback_t isa_cb,
                           void* userdata) {
    const std::string tag = read_se_bytes(se_cb, userdata);
    if (tag != "init") {
      std::unique_lock<std::mutex> lk(mu);
      active++;
      max_active = std::max(max_active, active);
      cv.notify_all();
      cv.wait_for(lk, std::chrono::seconds(2), [&] { return max_active >= 2; });
    }

    EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
              ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    WaveBuilder wb;
    wb.inst(kAddrSEndpgm, kImmed);
    auto w = wb.wave();
    trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);

    if (tag != "init") {
      std::lock_guard<std::mutex> lk(mu);
      active--;
    }
    handoff.record_decode_done(tag);
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
  };

  auto res = invoke(static_json_config(), static_inst_options(), run_opts);
  EXPECT_EQ(res.exit_code, 0);
  EXPECT_TRUE(handoff.all_serial_on_main);
  EXPECT_EQ(handoff.handoff_calls, 1u);
  EXPECT_EQ(handoff.first_parallel_index, std::optional<size_t>(1));
  EXPECT_EQ(handoff.completed_before_handoff,
            (std::vector<std::string>{"init"}));
  EXPECT_GE(max_active, 2);
}

TEST_F(LoadIssueStallTest, RealDecoderRejectsMalformedTracesWithoutAborting) {
  add_code_object("run", 1);

  struct Case {
    const char* name;
    std::string bytes;
  };
  const std::vector<Case> malformed_cases = {
      {"ascii", "not an ATT trace\n"},
      {"zeros", std::string(256, '\0')},
      {"ones", std::string(256, '\xff')},
  };

  for (const auto& tc : malformed_cases) {
    SCOPED_TRACE(tc.name);
    // Use a fresh subdirectory per case so only one trace exists.
    auto sub = root_ / tc.name;
    fs::create_directories(sub);
    fs::copy_file(fixture_code_object_path("gfx942_classifier"),
                  sub / "run_gfx942_code_object_id_1.out");
    auto att = sub / "run_1_shader_engine_0_1.att";
    {
      std::ofstream out(att, std::ios::binary);
      out.write(tc.bytes.data(), static_cast<std::streamsize>(tc.bytes.size()));
    }

    std::string stdout_buf;
    std::string stderr_buf;
    CliRunOptions run_opts;
    run_opts.jobs = 1;
    run_opts.stdout_sink = [&](std::string_view s) { stdout_buf += s; };
    run_opts.stderr_sink = [&](std::string_view s) { stderr_buf += s; };
    run_opts.flush_stdout = [] {};

    int rc = run_cli(sub.string(), static_json_config(), static_inst_options(),
                     run_opts);
    EXPECT_EQ(rc, 1);
    EXPECT_EQ(stdout_buf, "[\n\n]\n");
    EXPECT_NE(stderr_buf.find("error: " + att.string() +
                              ": trace decoder failed ("
                              "ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_"
                              "INVALID_SHADER_DATA, status=4)\n"),
              std::string::npos)
        << stderr_buf;
    EXPECT_NE(stderr_buf.find("[summary] 0 trace(s), 0 waves, 0 instructions"),
              std::string::npos)
        << stderr_buf;
    EXPECT_NE(stderr_buf.find("[summary] 1 of 1 trace(s) failed to decode\n"),
              std::string::npos)
        << stderr_buf;
    EXPECT_EQ(stderr_buf.find("decoded no waves"), std::string::npos)
        << stderr_buf;
  }

  // Positive control: a 0-byte trace still succeeds with 0 waves.
  {
    auto empty_dir = root_ / "empty";
    fs::create_directories(empty_dir);
    fs::copy_file(fixture_code_object_path("gfx942_classifier"),
                  empty_dir / "run_gfx942_code_object_id_1.out");
    std::ofstream out(empty_dir / "run_1_shader_engine_0_1.att",
                      std::ios::binary);
    ASSERT_TRUE(out.good());
    out.close();

    std::string stdout_buf;
    std::string stderr_buf;
    CliRunOptions empty_opts;
    empty_opts.jobs = 1;
    empty_opts.stdout_sink = [&](std::string_view s) { stdout_buf += s; };
    empty_opts.stderr_sink = [&](std::string_view s) { stderr_buf += s; };
    empty_opts.flush_stdout = [] {};
    int rc = run_cli(empty_dir.string(), static_json_config(),
                     static_inst_options(), empty_opts);
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(stdout_buf, "[\n\n]\n");
    EXPECT_NE(stderr_buf.find("[summary] 1 of 1 trace(s) decoded no waves"),
              std::string::npos)
        << stderr_buf;
  }
}

TEST_F(LoadIssueStallTest, BadTraceBetweenGoodTracesPreservesGoodReports) {
  add_code_object("run", 1);
  add_trace("run", 0, 1, "good0");
  const std::string bad_path = add_trace("run", 1, 1, "bad1");
  add_trace("run", 2, 1, "good2");

  auto make_decode_fn = [](bool delay_good) -> DecodeTraceFn {
    return [delay_good](rocprof_trace_decoder_se_data_callback_t se_cb,
                        rocprof_trace_decoder_trace_callback_t trace_cb,
                        rocprof_trace_decoder_isa_callback_t isa_cb,
                        void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      if (tag == "bad1") {
        // Even if the decoder delivered a wave before failing, that wave must
        // not leak into the report or summary counts.
        WaveBuilder wb;
        wb.inst(kAddrSEndpgm, kImmed);
        auto w = wb.wave();
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_SHADER_DATA;
      }
      if (delay_good && tag == "good2") {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      wb.inst(kAddrSEndpgm, kImmed);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  for (ReportFormat fmt :
       {ReportFormat::Json, ReportFormat::Csv, ReportFormat::Text}) {
    ReportConfig cfg = static_json_config();
    cfg.format = fmt;

    CliRunOptions serial_opts;
    serial_opts.jobs = 1;
    serial_opts.decode_fn = make_decode_fn(false);
    auto serial = invoke(cfg, static_inst_options(), serial_opts);

    CliRunOptions parallel_opts;
    parallel_opts.jobs = 4;
    parallel_opts.decode_fn = make_decode_fn(true);
    auto parallel = invoke(cfg, static_inst_options(), parallel_opts);

    EXPECT_EQ(serial.exit_code, 1);
    EXPECT_EQ(parallel.exit_code, 1);
    EXPECT_EQ(serial.out, parallel.out);
    EXPECT_EQ(serial.err, parallel.err);

    EXPECT_NE(serial.err.find("error: " + bad_path +
                              ": trace decoder failed ("
                              "ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_"
                              "INVALID_SHADER_DATA, status=4)\n"),
              std::string::npos)
        << serial.err;
    EXPECT_NE(serial.err.find(
                  "[summary] 2 trace(s), 2 waves, 2 instructions decoded\n"),
              std::string::npos)
        << serial.err;
    EXPECT_NE(serial.err.find("[summary] 1 of 3 trace(s) failed to decode\n"),
              std::string::npos)
        << serial.err;
    if (fmt == ReportFormat::Json) {
      EXPECT_NE(serial.out.find("\"se_id\":0"), std::string::npos)
          << serial.out;
      EXPECT_EQ(serial.out.find("\"se_id\":1"), std::string::npos)
          << serial.out;
      EXPECT_NE(serial.out.find("\"se_id\":2"), std::string::npos)
          << serial.out;
    } else if (fmt == ReportFormat::Text) {
      EXPECT_NE(serial.out.find("SE=0"), std::string::npos) << serial.out;
      EXPECT_EQ(serial.out.find("SE=1"), std::string::npos) << serial.out;
      EXPECT_NE(serial.out.find("SE=2"), std::string::npos) << serial.out;
    }
  }

  // In loop mode, a dispatch with a failed SE trace must not be declared
  // loop-free.
  ReportConfig loop_cfg;
  loop_cfg.report = ReportKind::LoopSummary;
  loop_cfg.aggregate = AggregateScope::All;
  loop_cfg.format = ReportFormat::Text;
  WaveAnalysisOptions loop_opts;
  loop_opts.detect_loops = true;
  CliRunOptions run_opts;
  run_opts.jobs = 2;
  run_opts.decode_fn = make_decode_fn(false);
  auto loop_res = invoke(loop_cfg, loop_opts, run_opts);
  EXPECT_EQ(loop_res.exit_code, 1);
  EXPECT_EQ(loop_res.err.find("contained no loop"), std::string::npos)
      << loop_res.err;
}

TEST_F(LoadIssueStallTest, DecoderInfoNotificationsAreOrderedAcrossWorkers) {
  add_code_object("run", 1);
  const std::string p0 = add_trace("run", 0, 1, "t0");
  add_trace("run", 1, 1, "t1");
  const std::string p2 = add_trace("run", 2, 1, "t2");
  const std::string p3 = add_trace("run", 3, 1, "t3");

  auto make_decode_fn = [](bool scramble) -> DecodeTraceFn {
    return [scramble](rocprof_trace_decoder_se_data_callback_t se_cb,
                      rocprof_trace_decoder_trace_callback_t trace_cb,
                      rocprof_trace_decoder_isa_callback_t isa_cb,
                      void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      if (scramble) {
        if (tag == "t1")
          std::this_thread::sleep_for(std::chrono::milliseconds(30));
        else if (tag == "t2")
          std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);

      if (tag == "t0") {
        auto info = ROCPROFILER_THREAD_TRACE_DECODER_INFO_WAVE_INCOMPLETE;
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO, &info, 1,
                 userdata);
      } else if (tag == "t2") {
        rocprofiler_thread_trace_decoder_info_t infos[] = {
            ROCPROFILER_THREAD_TRACE_DECODER_INFO_NONE,
            ROCPROFILER_THREAD_TRACE_DECODER_INFO_DATA_LOST,
            ROCPROFILER_THREAD_TRACE_DECODER_INFO_STITCH_INCOMPLETE,
            ROCPROFILER_THREAD_TRACE_DECODER_INFO_DATA_LOST,
        };
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO, infos, 4,
                 userdata);
      } else if (tag == "t3") {
        auto info = ROCPROFILER_THREAD_TRACE_DECODER_INFO_STITCH_INCOMPLETE;
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO, &info, 1,
                 userdata);
      }

      WaveBuilder wb;
      wb.inst(kAddrSEndpgm, kImmed);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  CliRunOptions serial_opts;
  serial_opts.jobs = 1;
  serial_opts.decode_fn = make_decode_fn(false);
  auto serial =
      invoke(static_json_config(), static_inst_options(), serial_opts);

  CliRunOptions parallel_opts;
  parallel_opts.jobs = 4;
  parallel_opts.decode_fn = make_decode_fn(true);
  auto parallel =
      invoke(static_json_config(), static_inst_options(), parallel_opts);

  EXPECT_EQ(serial.exit_code, 0);
  EXPECT_EQ(parallel.exit_code, 0);
  EXPECT_EQ(serial.out, parallel.out);
  EXPECT_EQ(serial.err, parallel.err);

  const std::string expected_err =
      "WARNING: " + p0 + ": " +
      rocprof_trace_decoder_get_info_string(
          ROCPROFILER_THREAD_TRACE_DECODER_INFO_WAVE_INCOMPLETE) +
      "\n"
      "WARNING: " +
      p2 + ": " +
      rocprof_trace_decoder_get_info_string(
          ROCPROFILER_THREAD_TRACE_DECODER_INFO_DATA_LOST) +
      "\n"
      "WARNING: " +
      p2 + ": " +
      rocprof_trace_decoder_get_info_string(
          ROCPROFILER_THREAD_TRACE_DECODER_INFO_STITCH_INCOMPLETE) +
      "\n"
      "WARNING: " +
      p3 + ": " +
      rocprof_trace_decoder_get_info_string(
          ROCPROFILER_THREAD_TRACE_DECODER_INFO_STITCH_INCOMPLETE) +
      "\n"
      "[summary] 4 trace(s), 4 waves, 4 instructions decoded\n";
  EXPECT_EQ(serial.err, expected_err);

  // All 4 traces (including partial waves) still appear in stdout.
  for (int se = 0; se < 4; ++se) {
    EXPECT_NE(serial.out.find("\"se_id\":" + std::to_string(se)),
              std::string::npos)
        << serial.out;
  }
}

TEST_F(LoadIssueStallTest, OrdinaryCaptureKeepsExistingStderrAndReportNone) {
  add_code_object("run", 1);
  add_trace("run", 0, 1, "ok0");
  add_trace("run", 1, 1, "ok1");

  CliRunOptions run_opts;
  run_opts.jobs = 2;
  run_opts.decode_fn = [](rocprof_trace_decoder_se_data_callback_t,
                          rocprof_trace_decoder_trace_callback_t trace_cb,
                          rocprof_trace_decoder_isa_callback_t isa_cb,
                          void* userdata) {
    EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
              ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    WaveBuilder wb;
    wb.inst(kAddrSEndpgm, kImmed);
    auto w = wb.wave();
    trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
  };

  ReportConfig none_cfg;
  none_cfg.report = ReportKind::None;
  WaveAnalysisOptions opts;
  opts.detect_loops = false;
  auto res = invoke(none_cfg, opts, run_opts);
  EXPECT_EQ(res.exit_code, 0);
  EXPECT_TRUE(res.out.empty());
  EXPECT_EQ(res.err, "[summary] 2 trace(s), 2 waves, 2 instructions decoded\n");
}

TEST_F(LoadIssueStallTest, ReportNoneEmitsZeroStdoutWithInfoAndDecoderError) {
  add_code_object("run", 1);
  const std::string p0 = add_trace("run", 0, 1, "info_ok");
  const std::string p1 = add_trace("run", 1, 1, "err");

  CliRunOptions run_opts;
  run_opts.jobs = 2;
  run_opts.decode_fn = [](rocprof_trace_decoder_se_data_callback_t se_cb,
                          rocprof_trace_decoder_trace_callback_t trace_cb,
                          rocprof_trace_decoder_isa_callback_t isa_cb,
                          void* userdata) {
    const std::string tag = read_se_bytes(se_cb, userdata);
    if (tag == "err") {
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR;
    }
    EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
              ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    auto info = ROCPROFILER_THREAD_TRACE_DECODER_INFO_DATA_LOST;
    trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO, &info, 1, userdata);
    WaveBuilder wb;
    wb.inst(kAddrSEndpgm, kImmed);
    auto w = wb.wave();
    trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
  };

  ReportConfig none_cfg;
  none_cfg.report = ReportKind::None;
  WaveAnalysisOptions opts;
  opts.detect_loops = false;
  auto res = invoke(none_cfg, opts, run_opts);
  EXPECT_EQ(res.exit_code, 1);
  EXPECT_TRUE(res.out.empty());
  EXPECT_NE(res.err.find("WARNING: " + p0 + ": Data Lost:"), std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find(
                "error: " + p1 +
                ": trace decoder failed ("
                "ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR, status=1)\n"),
            std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find("[summary] 1 trace(s), 1 waves, 1 instructions"),
            std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find("[summary] 1 of 2 trace(s) failed to decode\n"),
            std::string::npos)
      << res.err;
}

TEST_F(LoadIssueStallTest,
       WarmupDoesNotStartParallelAfterCodeObjectLoadOrUnreadableFailure) {
  // Run "a" has a corrupt code object, so its trace fails with CodeObjectLoad
  // before reaching the decoder. Run "b" has an unreadable first trace (a
  // dangling symlink, which fails to open at every privilege level including
  // root), a valid warmup trace, and parallel traces.
  {
    std::ofstream bad_co(root_ / "a_gfx942_code_object_id_1.out",
                         std::ios::binary);
    bad_co << "not an ELF";
  }
  add_trace("a", 0, 1, "a0");

  add_code_object("b", 1);
  fs::create_symlink(root_ / "missing_trace_target.att",
                     root_ / "b_1_shader_engine_0_1.att");
  add_trace("b", 1, 1, "init");
  add_trace("b", 2, 1, "p2");
  add_trace("b", 3, 1, "p3");
  add_trace("b", 4, 1, "p4");
  add_trace("b", 5, 1, "p5");

  HandoffRecorder handoff;
  CliRunOptions run_opts;
  run_opts.jobs = 4;
  handoff.attach(run_opts);
  run_opts.decode_fn = [&](rocprof_trace_decoder_se_data_callback_t se_cb,
                           rocprof_trace_decoder_trace_callback_t trace_cb,
                           rocprof_trace_decoder_isa_callback_t isa_cb,
                           void* userdata) {
    const std::string tag = read_se_bytes(se_cb, userdata);
    EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
              ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    WaveBuilder wb;
    wb.inst(kAddrSEndpgm, kImmed);
    auto w = wb.wave();
    trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
    handoff.record_decode_done(tag);
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
  };

  auto res = invoke(static_json_config(), static_inst_options(), run_opts);
  EXPECT_EQ(res.exit_code, 1);
  EXPECT_TRUE(handoff.all_serial_on_main);
  EXPECT_EQ(handoff.handoff_calls, 1u);
  EXPECT_EQ(handoff.first_parallel_index, std::optional<size_t>(3));
  EXPECT_EQ(handoff.completed_before_handoff,
            (std::vector<std::string>{"init"}));
  EXPECT_NE(res.err.find("a code object of their run could not be loaded"),
            std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find("1 of 7 trace(s) could not be read"),
            std::string::npos)
      << res.err;
}

TEST_F(LoadIssueStallTest,
       UnresolvedRawPcFailsTraceEvenWithParserSuccessAndSubsequentWave) {
  add_code_object("run", 1);
  add_trace("run", 0, 1, "good0");
  const std::string raw_path = add_trace("run", 1, 1, "raw_isa");
  const std::string raw_wave_path = add_trace("run", 2, 1, "raw_wave");
  add_trace("run", 3, 1, "good3_with_null_pc");

  auto make_decode_fn = []() -> DecodeTraceFn {
    return [](rocprof_trace_decoder_se_data_callback_t se_cb,
              rocprof_trace_decoder_trace_callback_t trace_cb,
              rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      if (tag == "raw_isa") {
        // Unresolved nonzero raw PC queried via ISA callback, followed by an
        // INFO notification, a subsequent wave carrying that raw PC, and
        // parser success. Must fail the trace cleanly without hitting
        // WaveAnalysis's code_object_id != 0 assertion.
        EXPECT_EQ(
            query_isa(isa_cb, userdata, {0x4000, 0}),
            ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT);
        auto info = ROCPROFILER_THREAD_TRACE_DECODER_INFO_STITCH_INCOMPLETE;
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO, &info, 1,
                 userdata);

        rocprofiler_thread_trace_decoder_inst_t raw_inst{};
        raw_inst.category = kSalu;
        raw_inst.duration = 4;
        raw_inst.stall = 1;
        raw_inst.time = 0;
        raw_inst.pc = {0x4000, 0};
        rocprofiler_thread_trace_decoder_wave_t w{};
        w.instructions_size = 1;
        w.instructions_array = &raw_inst;
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
      }
      if (tag == "raw_wave") {
        // Nonzero raw PC appearing in a wave record even without an ISA query.
        rocprofiler_thread_trace_decoder_inst_t raw_inst{};
        raw_inst.category = kSalu;
        raw_inst.duration = 4;
        raw_inst.stall = 1;
        raw_inst.time = 0;
        raw_inst.pc = {0x5000, 0};
        rocprofiler_thread_trace_decoder_wave_t w{};
        w.instructions_size = 1;
        w.instructions_array = &raw_inst;
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
      }

      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      if (tag == "good3_with_null_pc") {
        // Ordinary {0, 0} placeholder records remain valid and skipped.
        wb.null_pc();
      }
      wb.inst(kAddrSEndpgm, kImmed);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  CliRunOptions serial_opts;
  serial_opts.jobs = 1;
  serial_opts.decode_fn = make_decode_fn();
  auto serial =
      invoke(static_json_config(), static_inst_options(), serial_opts);

  CliRunOptions parallel_opts;
  parallel_opts.jobs = 4;
  parallel_opts.decode_fn = make_decode_fn();
  auto parallel =
      invoke(static_json_config(), static_inst_options(), parallel_opts);

  EXPECT_EQ(serial.exit_code, 1);
  EXPECT_EQ(parallel.exit_code, 1);
  EXPECT_EQ(serial.out, parallel.out);
  EXPECT_EQ(serial.err, parallel.err);

  const std::string expected_err =
      "WARNING: " + raw_path + ": " +
      rocprof_trace_decoder_get_info_string(
          ROCPROFILER_THREAD_TRACE_DECODER_INFO_STITCH_INCOMPLETE) +
      "\n"
      "error: " +
      raw_path +
      ": names unresolved raw PC 0x4000 (code object id 0)\n"
      "error: " +
      raw_wave_path +
      ": names unresolved raw PC 0x5000 (code object id 0)\n"
      "[summary] 2 trace(s), 2 waves, 2 instructions decoded\n"
      "[summary] 2 of 4 trace(s) referenced an unresolved raw PC\n";
  EXPECT_EQ(serial.err, expected_err);

  EXPECT_NE(serial.out.find("\"se_id\":0"), std::string::npos) << serial.out;
  EXPECT_EQ(serial.out.find("\"se_id\":1"), std::string::npos) << serial.out;
  EXPECT_EQ(serial.out.find("\"se_id\":2"), std::string::npos) << serial.out;
  EXPECT_NE(serial.out.find("\"se_id\":3"), std::string::npos) << serial.out;

  // Dispatch containing a failed raw-PC trace must not be declared loop-free.
  ReportConfig loop_cfg;
  loop_cfg.report = ReportKind::LoopSummary;
  loop_cfg.aggregate = AggregateScope::All;
  loop_cfg.format = ReportFormat::Text;
  WaveAnalysisOptions loop_opts;
  loop_opts.detect_loops = true;
  CliRunOptions loop_run_opts;
  loop_run_opts.jobs = 2;
  loop_run_opts.decode_fn = make_decode_fn();
  auto loop_res = invoke(loop_cfg, loop_opts, loop_run_opts);
  EXPECT_EQ(loop_res.exit_code, 1);
  EXPECT_EQ(loop_res.err.find("contained no loop"), std::string::npos)
      << loop_res.err;
}

TEST_F(LoadIssueStallTest,
       CombinedMissingCodeObjectAndParserFailureReportsBothAndCountsOnce) {
  add_code_object("run", 1);
  add_trace("run", 0, 1, "good0");
  const std::string missing_only = add_trace("run", 1, 1, "missing_ok");
  const std::string missing_and_err = add_trace("run", 2, 1, "missing_err");
  const std::string raw_and_err = add_trace("run", 3, 1, "raw_err");
  add_trace("run", 4, 1, "good4");

  auto make_decode_fn = []() -> DecodeTraceFn {
    return [](rocprof_trace_decoder_se_data_callback_t se_cb,
              rocprof_trace_decoder_trace_callback_t trace_cb,
              rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      if (tag == "missing_ok") {
        EXPECT_EQ(
            query_isa(isa_cb, userdata, {kAddrSEndpgm, 99}),
            ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT);
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
      }
      if (tag == "missing_err") {
        EXPECT_EQ(
            query_isa(isa_cb, userdata, {kAddrSEndpgm, 77}),
            ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT);
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_SHADER_DATA;
      }
      if (tag == "raw_err") {
        EXPECT_EQ(
            query_isa(isa_cb, userdata, {0x6000, 0}),
            ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT);
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR;
      }

      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      wb.inst(kAddrSEndpgm, kImmed);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  CliRunOptions serial_opts;
  serial_opts.jobs = 1;
  serial_opts.decode_fn = make_decode_fn();
  auto serial =
      invoke(static_json_config(), static_inst_options(), serial_opts);

  CliRunOptions parallel_opts;
  parallel_opts.jobs = 4;
  parallel_opts.decode_fn = make_decode_fn();
  auto parallel =
      invoke(static_json_config(), static_inst_options(), parallel_opts);

  EXPECT_EQ(serial.exit_code, 1);
  EXPECT_EQ(parallel.exit_code, 1);
  EXPECT_EQ(serial.out, parallel.out);
  EXPECT_EQ(serial.err, parallel.err);

  const std::string expected_err =
      "error: " + missing_only +
      ": names code object id 99, which its run does not have\n"
      "error: " +
      missing_and_err +
      ": names code object id 77, which its run does not have\n"
      "error: " +
      missing_and_err +
      ": trace decoder failed "
      "(ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_SHADER_DATA, "
      "status=4)\n"
      "error: " +
      raw_and_err +
      ": names unresolved raw PC 0x6000 (code object id 0)\n"
      "error: " +
      raw_and_err +
      ": trace decoder failed "
      "(ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR, status=1)\n"
      "[summary] 2 trace(s), 2 waves, 2 instructions decoded\n"
      "[summary] 1 of 5 trace(s) name a code object their run does not have\n"
      "[summary] 2 of 5 trace(s) failed to decode\n";
  EXPECT_EQ(serial.err, expected_err);

  EXPECT_NE(serial.out.find("\"se_id\":0"), std::string::npos) << serial.out;
  EXPECT_EQ(serial.out.find("\"se_id\":1"), std::string::npos) << serial.out;
  EXPECT_EQ(serial.out.find("\"se_id\":2"), std::string::npos) << serial.out;
  EXPECT_EQ(serial.out.find("\"se_id\":3"), std::string::npos) << serial.out;
  EXPECT_NE(serial.out.find("\"se_id\":4"), std::string::npos) << serial.out;
}

TEST_F(LoadIssueStallTest,
       PartialWaveWithInfoAndJumpBeforeNullPcReportsInLoopModes) {
  add_code_object("run", 1);
  const std::string partial_path = add_trace("run", 0, 1, "partial");
  add_trace("run", 1, 2, "good");

  auto make_decode_fn = []() -> DecodeTraceFn {
    return [](rocprof_trace_decoder_se_data_callback_t se_cb,
              rocprof_trace_decoder_trace_callback_t trace_cb,
              rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      if (tag == "partial") {
        // INFO precedes the partial wave whose final attributed JUMP lands on
        // an ordinary {0, 0} placeholder record.
        auto info = ROCPROFILER_THREAD_TRACE_DECODER_INFO_WAVE_INCOMPLETE;
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO, &info, 1,
                 userdata);
        WaveBuilder wb;
        wb.at(kAddrSBranch, kJump, /*time=*/0, /*duration=*/4, /*stall=*/0)
            .at(kAddrSBranch, kJump, /*time=*/4, /*duration=*/4, /*stall=*/0)
            .null_pc();
        auto w = wb.wave();
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
      }

      // Surviving good trace with a 2-iteration loop [kAddrVNop, kAddrSBranch].
      WaveBuilder wb;
      wb.at(kAddrVNop, kValu, /*time=*/0, /*duration=*/4, /*stall=*/0)
          .at(kAddrSBranch, kJump, /*time=*/4, /*duration=*/4, /*stall=*/0)
          .at(kAddrVNop, kValu, /*time=*/8, /*duration=*/4, /*stall=*/0)
          .at(kAddrSBranch, kNext, /*time=*/12, /*duration=*/4, /*stall=*/0)
          .at(kAddrSEndpgm, kImmed, /*time=*/16, /*duration=*/4, /*stall=*/0);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  for (ReportKind kind : {ReportKind::LoopSummary, ReportKind::LoopDetail}) {
    ReportConfig cfg;
    cfg.report = kind;
    cfg.aggregate = AggregateScope::All;
    cfg.format = ReportFormat::Json;

    WaveAnalysisOptions opts;
    opts.detect_loops = true;
    opts.aggregate = AggregateScope::All;
    opts.wave_loop_rows = false;

    CliRunOptions serial_opts;
    serial_opts.jobs = 1;
    serial_opts.decode_fn = make_decode_fn();
    auto serial = invoke(cfg, opts, serial_opts);

    CliRunOptions parallel_opts;
    parallel_opts.jobs = 4;
    parallel_opts.decode_fn = make_decode_fn();
    auto parallel = invoke(cfg, opts, parallel_opts);

    EXPECT_EQ(serial.exit_code, 0);
    EXPECT_EQ(parallel.exit_code, 0);
    EXPECT_EQ(serial.out, parallel.out);
    EXPECT_EQ(serial.err, parallel.err);

    const std::string expected_err =
        "WARNING: " + partial_path + ": " +
        rocprof_trace_decoder_get_info_string(
            ROCPROFILER_THREAD_TRACE_DECODER_INFO_WAVE_INCOMPLETE) +
        "\n"
        "[summary] 2 trace(s), 2 waves, 7 instructions decoded; "
        "2 loop instance(s) in 2 wave(s)\n";
    EXPECT_EQ(serial.err, expected_err);

    // Partial wave's self-loop (0x4..0x4, 2 iterations, 8 cycles) and good
    // trace's loop (0x0..0x4, 2 iterations, 16 cycles) both appear in stdout.
    EXPECT_NE(serial.out.find("\"target_addr\":\"0x4\",\"source_addr\":\"0x4\""
                              ",\"code_object\":1"),
              std::string::npos)
        << serial.out;
    EXPECT_NE(serial.out.find("\"iterations\":2,\"total_duration\":8"),
              std::string::npos)
        << serial.out;
    EXPECT_NE(serial.out.find("\"target_addr\":\"0x0\",\"source_addr\":\"0x4\""
                              ",\"code_object\":1"),
              std::string::npos)
        << serial.out;
    EXPECT_NE(serial.out.find("\"iterations\":2,\"total_duration\":16"),
              std::string::npos)
        << serial.out;
    if (kind == ReportKind::LoopDetail) {
      EXPECT_NE(serial.out.find("\"addr\":\"0x4\",\"inst\":\"s_branch 0\","
                                "\"n\":2,\"dur\":8"),
                std::string::npos)
          << serial.out;
    }
  }
}

TEST_F(LoadIssueStallTest,
       CodeObjectDecodeFailureInIsaAndWaveValidationPreservesHealthy) {
  constexpr uint64_t kValidAddr = 0x1000;
  constexpr uint64_t kBrokenAddr = 0x2000;
  add_code_object("run", 1, "gfx942_truncated_inst");
  const std::string co_path =
      (root_ / "run_gfx942_code_object_id_1.out").string();
  add_trace("run", 0, 1, "good0");
  const std::string isa_fail_path = add_trace("run", 1, 1, "isa_fail_recover");
  const std::string wave_fail_path = add_trace("run", 2, 1, "wave_fail");
  add_trace("run", 3, 1, "good3");

  auto make_decode_fn = []() -> DecodeTraceFn {
    return [](rocprof_trace_decoder_se_data_callback_t se_cb,
              rocprof_trace_decoder_trace_callback_t trace_cb,
              rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      if (tag == "isa_fail_recover") {
        // Explicit pc_info hits broken .text[1] (0x2000); Stitcher catches the
        // lookup error, emits STITCH_INCOMPLETE, delivers the wave, and returns
        // SUCCESS. The runner must preserve the INFO and fail this trace with
        // the code-object decode cause via Stitcher provenance.
        return stitch_native_waves(
            trace_cb, isa_cb, userdata, 9, [](Stitcher& stitcher) {
              WaveDataInternal w(0, 0, 0, 0, {kBrokenAddr, 1}, false);
              w.bIsComplete = true;
              w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
              stitcher.stitch(w);
            });
      }
      if (tag == "wave_fail") {
        // Queries only valid 0x1000 during ISA callbacks, then delivers a wave
        // referencing broken 0x2000 so RECORD_WAVE's try_size_at validation
        // catches the lazy decode error before WaveAnalysis or reporting.
        EXPECT_EQ(query_isa(isa_cb, userdata, {kValidAddr, 1}),
                  ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
        WaveBuilder wb;
        wb.inst(kBrokenAddr, kSalu);
        auto w = wb.wave();
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
      }

      EXPECT_EQ(query_isa(isa_cb, userdata, {kValidAddr, 1}),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      wb.inst(kValidAddr, kImmed);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  const std::string decode_reason =
      co_path +
      ": section .text[1] at vaddr 0x2000 offset 0x4: truncated instruction "
      "(decoded 8 bytes, remaining 4)";

  // Both ISA-callback and RECORD_WAVE lazy decode failures must behave
  // identically across all report modes (before report selection or loop-free
  // verdicts) and across worker counts.
  for (ReportKind kind :
       {ReportKind::StaticInst, ReportKind::DynamicInst,
        ReportKind::LoopSummary, ReportKind::LoopDetail, ReportKind::None}) {
    SCOPED_TRACE(static_cast<int>(kind));
    ReportConfig cfg;
    cfg.report = kind;
    cfg.aggregate = AggregateScope::All;
    cfg.format = ReportFormat::Json;

    WaveAnalysisOptions opts;
    opts.detect_loops =
        (kind == ReportKind::LoopSummary || kind == ReportKind::LoopDetail);
    opts.aggregate = AggregateScope::All;
    if (kind == ReportKind::StaticInst)
      opts.inst_profile = InstProfileKind::Static;
    else if (kind == ReportKind::DynamicInst)
      opts.inst_profile = InstProfileKind::Dynamic;

    const std::string expected_err =
        "WARNING: " + isa_fail_path + ": " +
        rocprof_trace_decoder_get_info_string(
            ROCPROFILER_THREAD_TRACE_DECODER_INFO_STITCH_INCOMPLETE) +
        "\n"
        "error: " +
        isa_fail_path + ": code object decode failed: " + decode_reason +
        "\n"
        "error: " +
        wave_fail_path + ": code object decode failed: " + decode_reason +
        "\n"
        "[summary] 2 trace(s), 2 waves, 2 instructions decoded" +
        std::string(opts.detect_loops ? "; 0 loop instance(s) in 0 wave(s)"
                                      : "") +
        "\n"
        "[summary] 2 of 4 trace(s) failed to decode a code object\n";

    CliRunOptions serial_opts;
    serial_opts.jobs = 1;
    serial_opts.decode_fn = make_decode_fn();
    auto serial = invoke(cfg, opts, serial_opts);

    CliRunOptions parallel_opts;
    parallel_opts.jobs = 4;
    parallel_opts.decode_fn = make_decode_fn();
    auto parallel = invoke(cfg, opts, parallel_opts);

    EXPECT_EQ(serial.exit_code, 1);
    EXPECT_EQ(parallel.exit_code, 1);
    EXPECT_EQ(serial.out, parallel.out);
    EXPECT_EQ(serial.err, parallel.err);
    EXPECT_EQ(serial.err, expected_err);

    if (kind == ReportKind::None) {
      EXPECT_TRUE(serial.out.empty());
    } else if (kind == ReportKind::StaticInst ||
               kind == ReportKind::DynamicInst) {
      EXPECT_NE(serial.out.find("\"se_id\":0"), std::string::npos)
          << serial.out;
      EXPECT_EQ(serial.out.find("\"se_id\":1"), std::string::npos)
          << serial.out;
      EXPECT_EQ(serial.out.find("\"se_id\":2"), std::string::npos)
          << serial.out;
      EXPECT_NE(serial.out.find("\"se_id\":3"), std::string::npos)
          << serial.out;
    }
  }
}

TEST_F(LoadIssueStallTest,
       DecodeAllInstsFailureSuppressesAffectedRunAndPreservesHealthyRun) {
  constexpr uint64_t kValidAddr = 0x1000;
  add_code_object("a", 1, "gfx942_truncated_inst");
  const std::string a_co_path =
      (root_ / "a_gfx942_code_object_id_1.out").string();
  const std::string a_trace_path = add_trace("a", 0, 1, "run_a");

  add_code_object("b", 1, "gfx942_classifier");
  add_trace("b", 0, 1, "run_b");

  auto make_decode_fn = []() -> DecodeTraceFn {
    return [](rocprof_trace_decoder_se_data_callback_t se_cb,
              rocprof_trace_decoder_trace_callback_t trace_cb,
              rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      const uint64_t addr = (tag == "run_a") ? kValidAddr : kAddrSEndpgm;
      EXPECT_EQ(query_isa(isa_cb, userdata, {addr, 1}),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      wb.inst(addr, kImmed);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  // Without --decode_all_insts, lazy decoding never touches run "a"'s broken
  // .text[1], so both runs succeed.
  {
    CliRunOptions lazy_opts;
    lazy_opts.jobs = 2;
    lazy_opts.decode_all_insts = false;
    lazy_opts.decode_fn = make_decode_fn();
    auto lazy = invoke(static_json_config(), static_inst_options(), lazy_opts);
    EXPECT_EQ(lazy.exit_code, 0);
    EXPECT_EQ(lazy.err,
              "[summary] 2 trace(s), 2 waves, 2 instructions decoded\n");
  }

  // With --decode_all_insts, run "a" fails before committing counts or output,
  // while healthy run "b" still reports cleanly across worker counts.
  CliRunOptions serial_opts;
  serial_opts.jobs = 1;
  serial_opts.decode_all_insts = true;
  serial_opts.decode_fn = make_decode_fn();
  auto serial =
      invoke(static_json_config(), static_inst_options(), serial_opts);

  CliRunOptions parallel_opts;
  parallel_opts.jobs = 4;
  parallel_opts.decode_all_insts = true;
  parallel_opts.decode_fn = make_decode_fn();
  auto parallel =
      invoke(static_json_config(), static_inst_options(), parallel_opts);

  EXPECT_EQ(serial.exit_code, 1);
  EXPECT_EQ(parallel.exit_code, 1);
  EXPECT_EQ(serial.out, parallel.out);
  EXPECT_EQ(serial.err, parallel.err);

  const std::string expected_err =
      "error: " + a_trace_path + ": code object decode failed: " + a_co_path +
      ": section .text[1] at vaddr 0x2000 offset 0x4: truncated instruction "
      "(decoded 8 bytes, remaining 4)\n"
      "[summary] 1 trace(s), 1 waves, 1 instructions decoded\n"
      "[summary] 1 of 2 trace(s) failed to decode a code object\n";
  EXPECT_EQ(serial.err, expected_err);
  EXPECT_EQ(serial.out.find("\"prefix\":\"a\""), std::string::npos)
      << serial.out;
  EXPECT_NE(serial.out.find("\"prefix\":\"b\""), std::string::npos)
      << serial.out;
}

TEST_F(LoadIssueStallTest,
       PartialTextCodeObjectFailsAtLoadAndPreservesHealthyRun) {
  add_code_object("a", 1, "gfx942_partial_text");
  const std::string a_co_path =
      (root_ / "a_gfx942_code_object_id_1.out").string();
  add_trace("a", 0, 1, "run_a");

  add_code_object("b", 1, "gfx942_classifier");
  add_trace("b", 0, 1, "run_b");

  CliRunOptions run_opts;
  run_opts.jobs = 2;
  run_opts.decode_fn = [](rocprof_trace_decoder_se_data_callback_t,
                          rocprof_trace_decoder_trace_callback_t trace_cb,
                          rocprof_trace_decoder_isa_callback_t isa_cb,
                          void* userdata) {
    EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
              ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
    WaveBuilder wb;
    wb.inst(kAddrSEndpgm, kImmed);
    auto w = wb.wave();
    trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
  };

  auto res = invoke(static_json_config(), static_inst_options(), run_opts);
  EXPECT_EQ(res.exit_code, 1);
  EXPECT_NE(
      res.err.find("error: " + a_co_path +
                   ": section .text[0] at vaddr 0x0 has size 5 bytes, which "
                   "is not a multiple of 4\n"),
      std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find("[summary] 1 trace(s), 1 waves, 1 instructions"),
            std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find("1 of 2 trace(s) not decoded: a code object of their "
                         "run could not be loaded"),
            std::string::npos)
      << res.err;
  EXPECT_EQ(res.out.find("\"prefix\":\"a\""), std::string::npos) << res.out;
  EXPECT_NE(res.out.find("\"prefix\":\"b\""), std::string::npos) << res.out;
}

TEST_F(LoadIssueStallTest,
       TruncatedLiteralCodeObjectFailsCleanlyThroughRunnerAndPreservesHealthy) {
  constexpr uint64_t kValidAddr = 0x1000;
  constexpr uint64_t kBrokenAddr = 0x2000;
  add_code_object("a", 1, "gfx942_truncated_literal");
  const std::string a_co_path =
      (root_ / "a_gfx942_code_object_id_1.out").string();
  const std::string a_bad_trace = add_trace("a", 0, 1, "bad_lit");
  add_trace("a", 1, 1, "good_lit");

  auto make_decode_fn = []() -> DecodeTraceFn {
    return [](rocprof_trace_decoder_se_data_callback_t se_cb,
              rocprof_trace_decoder_trace_callback_t trace_cb,
              rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      if (tag == "bad_lit") {
        // Exercises the exact truncated literal (0xBE8000FF) through the real
        // Stitcher + ISA callback with parser recovery: must not crash and must
        // fail trace 0 via Stitcher provenance.
        return stitch_native_waves(
            trace_cb, isa_cb, userdata, 9, [](Stitcher& stitcher) {
              WaveDataInternal w(0, 0, 0, 0, {kBrokenAddr, 1}, false);
              w.bIsComplete = true;
              w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
              stitcher.stitch(w);
            });
      }
      // Exercises the complete 8-byte literal at section end (.text[0]).
      EXPECT_EQ(query_isa(isa_cb, userdata, {kValidAddr, 1}),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      wb.inst(kValidAddr, kSalu);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  CliRunOptions opts;
  opts.jobs = 2;
  opts.decode_fn = make_decode_fn();
  auto res = invoke(static_json_config(), static_inst_options(), opts);
  EXPECT_EQ(res.exit_code, 1);
  EXPECT_NE(res.err.find("error: " + a_bad_trace +
                         ": code object decode failed: " + a_co_path +
                         ": section .text[1] at vaddr 0x2000 offset 0x4: "
                         "truncated instruction (decoded 8 bytes, remaining "
                         "4)\n"),
            std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find("[summary] 1 trace(s), 1 waves, 1 instructions "
                         "decoded\n"),
            std::string::npos)
      << res.err;
  EXPECT_NE(res.err.find("[summary] 1 of 2 trace(s) failed to decode a code "
                         "object\n"),
            std::string::npos)
      << res.err;
  EXPECT_EQ(res.out.find("\"se_id\":0"), std::string::npos) << res.out;
  EXPECT_NE(res.out.find("\"se_id\":1"), std::string::npos) << res.out;
  EXPECT_NE(res.out.find("s_mov_b32 s0, 0x12345678"), std::string::npos)
      << res.out;
}

TEST_F(LoadIssueStallTest,
       WaveOnlyUnknownCodeObjectFailsConsistentlyAcrossAllReportModes) {
  add_code_object("run", 1);
  add_trace("run", 0, 1, "good0");
  const std::string bad_path = add_trace("run", 1, 1, "missing_wave_only");
  add_trace("run", 2, 1, "good2");

  auto make_decode_fn = []() -> DecodeTraceFn {
    return [](rocprof_trace_decoder_se_data_callback_t se_cb,
              rocprof_trace_decoder_trace_callback_t trace_cb,
              rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      // Valid ISA query for all traces; only trace 1's WAVE record carries an
      // absent nonzero code object ID, which RECORD_WAVE must reject before
      // report selection across every --report mode.
      EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      rocprofiler_thread_trace_decoder_inst_t inst{};
      inst.category = kSalu;
      inst.duration = 4;
      inst.pc = {kAddrSEndpgm, tag == "missing_wave_only" ? 77u : 1u};
      rocprofiler_thread_trace_decoder_wave_t w{};
      w.instructions_size = 1;
      w.instructions_array = &inst;
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  for (ReportKind kind :
       {ReportKind::StaticInst, ReportKind::DynamicInst,
        ReportKind::LoopSummary, ReportKind::LoopDetail, ReportKind::None}) {
    SCOPED_TRACE(static_cast<int>(kind));
    ReportConfig cfg;
    cfg.report = kind;
    cfg.aggregate = AggregateScope::All;
    cfg.format = ReportFormat::Json;

    WaveAnalysisOptions opts;
    opts.detect_loops =
        (kind == ReportKind::LoopSummary || kind == ReportKind::LoopDetail);
    opts.aggregate = AggregateScope::All;
    opts.wave_loop_rows = false;
    if (kind == ReportKind::StaticInst)
      opts.inst_profile = InstProfileKind::Static;
    else if (kind == ReportKind::DynamicInst)
      opts.inst_profile = InstProfileKind::Dynamic;

    CliRunOptions serial_opts;
    serial_opts.jobs = 1;
    serial_opts.decode_fn = make_decode_fn();
    auto serial = invoke(cfg, opts, serial_opts);

    CliRunOptions parallel_opts;
    parallel_opts.jobs = 4;
    parallel_opts.decode_fn = make_decode_fn();
    auto parallel = invoke(cfg, opts, parallel_opts);

    EXPECT_EQ(serial.exit_code, 1);
    EXPECT_EQ(parallel.exit_code, 1);
    EXPECT_EQ(serial.out, parallel.out);
    EXPECT_EQ(serial.err, parallel.err);

    EXPECT_NE(serial.err.find("error: " + bad_path +
                              ": names code object id 77, which its run does "
                              "not have\n"),
              std::string::npos)
        << serial.err;
    EXPECT_NE(serial.err.find("[summary] 2 trace(s), 2 waves, 2 instructions"),
              std::string::npos)
        << serial.err;
    EXPECT_NE(serial.err.find("[summary] 1 of 3 trace(s) name a code object "
                              "their run does not have\n"),
              std::string::npos)
        << serial.err;
    // Dispatch must never be falsely declared loop-free when SE 1 failed.
    EXPECT_EQ(serial.err.find("contained no loop"), std::string::npos)
        << serial.err;

    if (kind == ReportKind::None) {
      EXPECT_TRUE(serial.out.empty());
    } else if (kind == ReportKind::StaticInst ||
               kind == ReportKind::DynamicInst) {
      EXPECT_NE(serial.out.find("\"se_id\":0"), std::string::npos)
          << serial.out;
      EXPECT_EQ(serial.out.find("\"se_id\":1"), std::string::npos)
          << serial.out;
      EXPECT_NE(serial.out.find("\"se_id\":2"), std::string::npos)
          << serial.out;
    }
  }
}

TEST_F(LoadIssueStallTest,
       StitcherLookaheadPastTextEndSucceedsWhileExecutedOutOfRangeFails) {
  constexpr uint64_t kOnePastTextEnd = 0x10;  // gfx942_classifier .text is 0x10
  add_code_object("run", 1);
  add_trace("run", 0, 1, "lookahead_ok");
  const std::string bad_exec_path = add_trace("run", 1, 1, "executed_oob");

  // First check: a partial trace mixing (a) a completed wave with speculative
  // lookahead past final s_endpgm + CONTEXT {0, 0}, (b) an incomplete wave
  // emitting WAVE_INCOMPLETE + a WAVE_NOT_FINISHED (>= INST_LAST) {0, 0} tail
  // with no OOB lookup of its own, and (c) a mid-run partial wave with leading
  // unattributed SALU {0, 0} records that finishes cleanly at final s_endpgm
  // with one harmless lookahead, must succeed across all report modes.
  {
    auto lookahead_dir = root_ / "lookahead_only";
    fs::create_directories(lookahead_dir);
    fs::copy_file(fixture_code_object_path("gfx942_classifier"),
                  lookahead_dir / "run_gfx942_code_object_id_1.out");
    const auto trace_path = lookahead_dir / "run_1_shader_engine_0_1.att";
    std::ofstream(trace_path, std::ios::binary) << "ok";

    for (ReportKind kind :
         {ReportKind::StaticInst, ReportKind::LoopSummary, ReportKind::None}) {
      SCOPED_TRACE(static_cast<int>(kind));
      ReportConfig cfg;
      cfg.report = kind;
      cfg.aggregate = AggregateScope::All;
      cfg.format = ReportFormat::Json;

      WaveAnalysisOptions wopts;
      wopts.detect_loops = (kind == ReportKind::LoopSummary);
      wopts.aggregate = AggregateScope::All;
      if (kind == ReportKind::StaticInst)
        wopts.inst_profile = InstProfileKind::Static;

      std::string out, err;
      CliRunOptions opts;
      opts.jobs = 1;
      opts.stdout_sink = [&](std::string_view s) { out += s; };
      opts.stderr_sink = [&](std::string_view s) { err += s; };
      opts.flush_stdout = [] {};
      opts.decode_fn = [](rocprof_trace_decoder_se_data_callback_t,
                          rocprof_trace_decoder_trace_callback_t trace_cb,
                          rocprof_trace_decoder_isa_callback_t isa_cb,
                          void* userdata) {
        return stitch_native_waves(
            trace_cb, isa_cb, userdata, 9, [](Stitcher& stitcher) {
              // Wave 0: completed wave with CWSR CONTEXT {0, 0} + final
              // s_endpgm speculative lookahead past .text end (0x10).
              {
                WaveDataInternal w(0, 0, 0, 0, {kAddrSEndpgm, 1}, false);
                w.bIsComplete = true;
                w.pc_infos.clear();
                w.pc_infos.emplace_back(1, pcinfo_t{kAddrSEndpgm, 1});
                w.instructions.emplace_back(0, WaveInstCategory::TRAP, 0, 0);
                w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 0);
                stitcher.stitch(w);
              }
              // Wave 1: cutoff wave (WAVE_INCOMPLETE) ending in
              // WAVE_NOT_FINISHED with no OOB lookup during this wave.
              {
                WaveDataInternal w(0, 0, 0, 1, {kAddrVNop, 1}, false);
                w.bIsComplete = false;
                w.instructions.emplace_back(0, WaveInstCategory::VALU, 4, 0);
                w.instructions.emplace_back(
                    4, WaveInstCategory::WAVE_NOT_FINISHED, 0, 0);
                stitcher.stitch(w);
              }
              // Wave 2: second completed wave finishing cleanly at final
              // s_endpgm with speculative lookahead past .text end (0x10) after
              // Wave 1 emitted WAVE_INCOMPLETE.
              {
                WaveDataInternal w(0, 0, 0, 2, {kAddrSEndpgm, 1}, false);
                w.bIsComplete = true;
                w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
                stitcher.stitch(w);
              }
            });
      };
      int rc = run_cli(lookahead_dir.string(), cfg, wopts, opts);
      EXPECT_EQ(rc, 0);
      EXPECT_NE(
          err.find("WARNING: " + trace_path.string() + ": " +
                   rocprof_trace_decoder_get_info_string(
                       ROCPROFILER_THREAD_TRACE_DECODER_INFO_WAVE_INCOMPLETE)),
          std::string::npos)
          << err;
      EXPECT_NE(err.find("[summary] 1 trace(s), 3 waves, 3 instructions"),
                std::string::npos)
          << err;
      EXPECT_EQ(err.find("error:"), std::string::npos) << err;
      if (kind == ReportKind::StaticInst)
        EXPECT_NE(out.find("s_endpgm"), std::string::npos) << out;
    }
    fs::remove_all(lookahead_dir);
  }

  // Second check: through the real Stitcher, an out-of-range ISA lookup for an
  // executed instruction (wave-only OOB PC, wrong-ELF explicit pc_info, or
  // missing final instruction after s_endpgm) must fail every report mode (and
  // never declare the dispatch loop-free) while preserving healthy traces.
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    for (ReportKind kind :
         {ReportKind::StaticInst, ReportKind::LoopSummary, ReportKind::None}) {
      SCOPED_TRACE(static_cast<int>(kind));
      ReportConfig cfg;
      cfg.report = kind;
      cfg.aggregate = AggregateScope::All;
      cfg.format = ReportFormat::Json;

      WaveAnalysisOptions opts;
      opts.detect_loops = (kind == ReportKind::LoopSummary);
      opts.aggregate = AggregateScope::All;
      if (kind == ReportKind::StaticInst)
        opts.inst_profile = InstProfileKind::Static;

      CliRunOptions run_opts;
      run_opts.jobs = 2;
      run_opts.decode_fn = [mode](
                               rocprof_trace_decoder_se_data_callback_t se_cb,
                               rocprof_trace_decoder_trace_callback_t trace_cb,
                               rocprof_trace_decoder_isa_callback_t isa_cb,
                               void* userdata) {
        const std::string tag = read_se_bytes(se_cb, userdata);
        if (tag == "executed_oob" && mode == 0) {
          // Wave-only OOB PC caught directly by RECORD_WAVE's try_size_at.
          EXPECT_EQ(query_isa(isa_cb, userdata, pc(kAddrSEndpgm)),
                    ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
          WaveBuilder wb;
          wb.inst(kOnePastTextEnd, kImmed);
          auto w = wb.wave();
          trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1,
                   userdata);
          return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
        }
        return stitch_native_waves(
            trace_cb, isa_cb, userdata, 9, [&](Stitcher& stitcher) {
              if (tag == "executed_oob") {
                if (mode == 1) {
                  // Wrong ELF: OOB initial pc_info.
                  WaveDataInternal w(0, 0, 0, 0, {kOnePastTextEnd, 1}, false);
                  w.bIsComplete = true;
                  w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
                  stitcher.stitch(w);
                } else {
                  // Missing final instruction after 0x0c (even with
                  // bIsComplete = false so WAVE_INCOMPLETE preempts
                  // STITCH_INCOMPLETE).
                  WaveDataInternal w(0, 0, 0, 0, {kAddrSEndpgm, 1}, false);
                  w.bIsComplete = false;
                  w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
                  w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 0);
                  stitcher.stitch(w);
                }
              } else {
                WaveDataInternal w(0, 0, 0, 0, {kAddrSEndpgm, 1}, false);
                w.bIsComplete = true;
                w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
                stitcher.stitch(w);
              }
            });
      };

      auto res = invoke(cfg, opts, run_opts);
      EXPECT_EQ(res.exit_code, 1);
      EXPECT_NE(res.err.find("error: " + bad_exec_path +
                             ": code object decode failed:"),
                std::string::npos)
          << res.err;
      EXPECT_NE(res.err.find("vaddr 0x10 is outside every .text section"),
                std::string::npos)
          << res.err;
      EXPECT_NE(res.err.find("[summary] 1 trace(s), 1 waves, 1 instructions"),
                std::string::npos)
          << res.err;
      EXPECT_NE(
          res.err.find("[summary] 1 of 2 trace(s) failed to decode a code"),
          std::string::npos)
          << res.err;
      EXPECT_EQ(res.err.find("contained no loop"), std::string::npos)
          << res.err;
    }
  }
}

TEST_F(LoadIssueStallTest,
       InvalidInstructionStartWavePcFailsConsistentlyAcrossAllReportModes) {
  // gfx942.o has an 8-byte MFMA at 0x04..0x0c (so 0x08 is its continuation
  // dword) and 0x0d is unaligned; both lie inside .text [0x0, 0x24).
  add_code_object("run", 1, "gfx942");
  add_trace("run", 0, 1, "good0");
  const std::string mid_inst_path = add_trace("run", 1, 1, "mid_inst");
  const std::string unaligned_path = add_trace("run", 2, 1, "unaligned");
  add_trace("run", 3, 1, "good3");

  auto make_decode_fn = []() -> DecodeTraceFn {
    return [](rocprof_trace_decoder_se_data_callback_t se_cb,
              rocprof_trace_decoder_trace_callback_t trace_cb,
              rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      // Valid ISA query for s_endpgm (0x18 in gfx942.o); invalid PCs arrive
      // only in trace 1 and trace 2 WAVE records.
      EXPECT_EQ(query_isa(isa_cb, userdata, {0x18, 1}),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      if (tag == "mid_inst") {
        wb.inst(0x08, kValu);
      } else if (tag == "unaligned") {
        wb.inst(0x0d, kSalu);
      } else {
        wb.inst(0x18, kImmed);
      }
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  for (ReportKind kind :
       {ReportKind::StaticInst, ReportKind::DynamicInst,
        ReportKind::LoopSummary, ReportKind::LoopDetail, ReportKind::None}) {
    SCOPED_TRACE(static_cast<int>(kind));
    ReportConfig cfg;
    cfg.report = kind;
    cfg.aggregate = AggregateScope::All;
    cfg.format = ReportFormat::Json;

    WaveAnalysisOptions opts;
    opts.detect_loops =
        (kind == ReportKind::LoopSummary || kind == ReportKind::LoopDetail);
    opts.aggregate = AggregateScope::All;
    opts.wave_loop_rows = false;
    if (kind == ReportKind::StaticInst)
      opts.inst_profile = InstProfileKind::Static;
    else if (kind == ReportKind::DynamicInst)
      opts.inst_profile = InstProfileKind::Dynamic;

    CliRunOptions serial_opts;
    serial_opts.jobs = 1;
    serial_opts.decode_fn = make_decode_fn();
    auto serial = invoke(cfg, opts, serial_opts);

    CliRunOptions parallel_opts;
    parallel_opts.jobs = 4;
    parallel_opts.decode_fn = make_decode_fn();
    auto parallel = invoke(cfg, opts, parallel_opts);

    EXPECT_EQ(serial.exit_code, 1);
    EXPECT_EQ(parallel.exit_code, 1);
    EXPECT_EQ(serial.out, parallel.out);
    EXPECT_EQ(serial.err, parallel.err);

    EXPECT_NE(serial.err.find("error: " + mid_inst_path +
                              ": code object decode failed:"),
              std::string::npos)
        << serial.err;
    EXPECT_NE(serial.err.find("vaddr 0x8 lies inside a multi-dword"),
              std::string::npos)
        << serial.err;
    EXPECT_NE(serial.err.find("error: " + unaligned_path +
                              ": code object decode failed:"),
              std::string::npos)
        << serial.err;
    EXPECT_NE(serial.err.find("vaddr 0xD is not dword-aligned"),
              std::string::npos)
        << serial.err;
    EXPECT_NE(serial.err.find("[summary] 2 trace(s), 2 waves, 2 instructions"),
              std::string::npos)
        << serial.err;
    EXPECT_NE(serial.err.find("[summary] 2 of 4 trace(s) failed to decode a "
                              "code object\n"),
              std::string::npos)
        << serial.err;
    EXPECT_EQ(serial.err.find("contained no loop"), std::string::npos)
        << serial.err;

    if (kind == ReportKind::None) {
      EXPECT_TRUE(serial.out.empty());
    } else if (kind == ReportKind::StaticInst ||
               kind == ReportKind::DynamicInst) {
      EXPECT_NE(serial.out.find("\"se_id\":0"), std::string::npos)
          << serial.out;
      EXPECT_EQ(serial.out.find("\"se_id\":1"), std::string::npos)
          << serial.out;
      EXPECT_EQ(serial.out.find("\"se_id\":2"), std::string::npos)
          << serial.out;
      EXPECT_NE(serial.out.find("\"se_id\":3"), std::string::npos)
          << serial.out;
    }
  }
}

TEST_F(LoadIssueStallTest,
       CombinedInfoCodeObjectDecodeAndParserFailureReportsAllAndCountsOnce) {
  constexpr uint64_t kValidAddr = 0x1000;
  constexpr uint64_t kBrokenAddr = 0x2000;
  add_code_object("run", 1, "gfx942_truncated_inst");
  const std::string co_path =
      (root_ / "run_gfx942_code_object_id_1.out").string();
  add_trace("run", 0, 1, "good0");
  const std::string bad_path = add_trace("run", 1, 1, "combined");
  add_trace("run", 2, 1, "good2");

  auto make_decode_fn = []() -> DecodeTraceFn {
    return [](rocprof_trace_decoder_se_data_callback_t se_cb,
              rocprof_trace_decoder_trace_callback_t trace_cb,
              rocprof_trace_decoder_isa_callback_t isa_cb, void* userdata) {
      const std::string tag = read_se_bytes(se_cb, userdata);
      if (tag == "combined") {
        auto info = ROCPROFILER_THREAD_TRACE_DECODER_INFO_STITCH_INCOMPLETE;
        trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO, &info, 1,
                 userdata);
        EXPECT_EQ(
            query_isa(isa_cb, userdata, {kBrokenAddr, 1}),
            ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT);
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_SHADER_DATA;
      }
      EXPECT_EQ(query_isa(isa_cb, userdata, {kValidAddr, 1}),
                ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS);
      WaveBuilder wb;
      wb.inst(kValidAddr, kImmed);
      auto w = wb.wave();
      trace_cb(ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE, &w, 1, userdata);
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
  };

  CliRunOptions serial_opts;
  serial_opts.jobs = 1;
  serial_opts.decode_fn = make_decode_fn();
  auto serial =
      invoke(static_json_config(), static_inst_options(), serial_opts);

  CliRunOptions parallel_opts;
  parallel_opts.jobs = 4;
  parallel_opts.decode_fn = make_decode_fn();
  auto parallel =
      invoke(static_json_config(), static_inst_options(), parallel_opts);

  EXPECT_EQ(serial.exit_code, 1);
  EXPECT_EQ(parallel.exit_code, 1);
  EXPECT_EQ(serial.out, parallel.out);
  EXPECT_EQ(serial.err, parallel.err);

  const std::string expected_err =
      "WARNING: " + bad_path + ": " +
      rocprof_trace_decoder_get_info_string(
          ROCPROFILER_THREAD_TRACE_DECODER_INFO_STITCH_INCOMPLETE) +
      "\n"
      "error: " +
      bad_path + ": code object decode failed: " + co_path +
      ": section .text[1] at vaddr 0x2000 offset 0x4: truncated instruction "
      "(decoded 8 bytes, remaining 4)\n"
      "error: " +
      bad_path +
      ": trace decoder failed "
      "(ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_SHADER_DATA, "
      "status=4)\n"
      "[summary] 2 trace(s), 2 waves, 2 instructions decoded\n"
      "[summary] 1 of 3 trace(s) failed to decode\n";
  EXPECT_EQ(serial.err, expected_err);
  EXPECT_NE(serial.out.find("\"se_id\":0"), std::string::npos) << serial.out;
  EXPECT_EQ(serial.out.find("\"se_id\":1"), std::string::npos) << serial.out;
  EXPECT_NE(serial.out.find("\"se_id\":2"), std::string::npos) << serial.out;
}

TEST_F(LoadIssueStallTest,
       AdjacentBrokenTextSectionLookaheadSucceedsLazilyAndFailsEagerlyOrExec) {
  constexpr uint64_t kEndpgmAddr = 0x1000;
  constexpr uint64_t kAdjacentBrokenAddr = 0x1004;
  add_code_object("run", 1, "gfx942_adjacent_truncated_inst");
  const std::string co_path =
      (root_ / "run_gfx942_code_object_id_1.out").string();
  const std::string trace_path = add_trace("run", 0, 1, "lookahead");

  const std::string expected_decode_err =
      co_path +
      ": section .text[1] at vaddr 0x1004 offset 0x4: truncated instruction "
      "(decoded 8 bytes, remaining 4)";

  // Speculative lookahead from s_endpgm (0x1000) into adjacent broken .text[1]
  // (0x1004) succeeds lazily across all five report modes when every wave
  // instruction is attributed (including mixed completed + cutoff waves).
  for (ReportKind kind :
       {ReportKind::StaticInst, ReportKind::DynamicInst,
        ReportKind::LoopSummary, ReportKind::LoopDetail, ReportKind::None}) {
    SCOPED_TRACE(static_cast<int>(kind));
    ReportConfig cfg;
    cfg.report = kind;
    cfg.aggregate = AggregateScope::All;
    cfg.format = ReportFormat::Json;

    WaveAnalysisOptions opts;
    opts.detect_loops =
        (kind == ReportKind::LoopSummary || kind == ReportKind::LoopDetail);
    opts.aggregate = AggregateScope::All;
    if (kind == ReportKind::StaticInst)
      opts.inst_profile = InstProfileKind::Static;
    else if (kind == ReportKind::DynamicInst)
      opts.inst_profile = InstProfileKind::Dynamic;

    CliRunOptions run_opts;
    run_opts.jobs = 1;
    run_opts.decode_all_insts = false;
    run_opts.decode_fn = [](rocprof_trace_decoder_se_data_callback_t,
                            rocprof_trace_decoder_trace_callback_t trace_cb,
                            rocprof_trace_decoder_isa_callback_t isa_cb,
                            void* userdata) {
      return stitch_native_waves(
          trace_cb, isa_cb, userdata, 9, [](Stitcher& stitcher) {
            WaveDataInternal w(0, 0, 0, 0, {kEndpgmAddr, 1}, false);
            w.bIsComplete = true;
            w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
            stitcher.stitch(w);
          });
    };

    auto res = invoke(cfg, opts, run_opts);
    EXPECT_EQ(res.exit_code, 0) << res.err;
    EXPECT_NE(res.err.find("[summary] 1 trace(s), 1 waves, 1 instructions"),
              std::string::npos)
        << res.err;
    EXPECT_EQ(res.err.find("error:"), std::string::npos) << res.err;
    if (kind == ReportKind::None)
      EXPECT_TRUE(res.out.empty());
    else if (kind == ReportKind::StaticInst || kind == ReportKind::DynamicInst)
      EXPECT_NE(res.out.find("s_endpgm"), std::string::npos) << res.out;
  }

  // With --decode_all_insts, the broken adjacent section still fails the trace.
  {
    CliRunOptions eager_opts;
    eager_opts.jobs = 1;
    eager_opts.decode_all_insts = true;
    eager_opts.decode_fn = [](rocprof_trace_decoder_se_data_callback_t,
                              rocprof_trace_decoder_trace_callback_t trace_cb,
                              rocprof_trace_decoder_isa_callback_t isa_cb,
                              void* userdata) {
      return stitch_native_waves(
          trace_cb, isa_cb, userdata, 9, [](Stitcher& stitcher) {
            WaveDataInternal w(0, 0, 0, 0, {kEndpgmAddr, 1}, false);
            w.bIsComplete = true;
            w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
            stitcher.stitch(w);
          });
    };
    auto res = invoke(static_json_config(), static_inst_options(), eager_opts);
    EXPECT_EQ(res.exit_code, 1);
    EXPECT_NE(
        res.err.find("error: " + trace_path +
                     ": code object decode failed: " + expected_decode_err),
        std::string::npos)
        << res.err;
  }

  // When execution actually falls through into broken .text[1] (leaving an
  // unattributed record after 0x1000), lazy decoding fails across report modes.
  for (ReportKind kind :
       {ReportKind::StaticInst, ReportKind::LoopSummary, ReportKind::None}) {
    SCOPED_TRACE(static_cast<int>(kind));
    ReportConfig cfg;
    cfg.report = kind;
    cfg.aggregate = AggregateScope::All;
    cfg.format = ReportFormat::Json;

    WaveAnalysisOptions opts;
    opts.detect_loops = (kind == ReportKind::LoopSummary);
    opts.aggregate = AggregateScope::All;
    if (kind == ReportKind::StaticInst)
      opts.inst_profile = InstProfileKind::Static;

    CliRunOptions exec_opts;
    exec_opts.jobs = 1;
    exec_opts.decode_fn = [](rocprof_trace_decoder_se_data_callback_t,
                             rocprof_trace_decoder_trace_callback_t trace_cb,
                             rocprof_trace_decoder_isa_callback_t isa_cb,
                             void* userdata) {
      return stitch_native_waves(
          trace_cb, isa_cb, userdata, 9, [](Stitcher& stitcher) {
            WaveDataInternal w(0, 0, 0, 0, {kEndpgmAddr, 1}, false);
            w.bIsComplete = true;
            w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
            w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 0);
            stitcher.stitch(w);
          });
    };
    auto res = invoke(cfg, opts, exec_opts);
    EXPECT_EQ(res.exit_code, 1);
    EXPECT_NE(
        res.err.find("error: " + trace_path +
                     ": code object decode failed: " + expected_decode_err),
        std::string::npos)
        << res.err;
    EXPECT_EQ(res.err.find("contained no loop"), std::string::npos) << res.err;
  }
}

TEST_F(LoadIssueStallTest,
       MismatchScanTailSucceedsWhileExplicitPcAtFallthroughAndSkipChainFail) {
  // Part 1: straight-line mismatch scan in gfx942.o (0x00..0x1c -> 0x24 OOB)
  // ending in a trailing unattributed SMEM record succeeds through real
  // Stitcher, while an explicit NEW_PC failure targeting known fall-through
  // 0x24 mid-wave (before or after 0x1c is cached, even when recovery
  // attributes every record) fails across all report modes.
  {
    constexpr uint64_t kOnePastGfx942 = 0x24;
    auto dir = root_ / "mismatch_and_setpc";
    fs::create_directories(dir);
    fs::copy_file(fixture_code_object_path("gfx942"),
                  dir / "run_gfx942_code_object_id_1.out");
    const auto trace_path = dir / "run_1_shader_engine_0_1.att";
    std::ofstream(trace_path, std::ios::binary) << "ok";

    // (a) Straight-line mismatch scan past unexecuted instructions to 0x24 OOB
    // leaving a trailing unattributed record succeeds cleanly.
    {
      std::string out, err;
      CliRunOptions opts;
      opts.jobs = 1;
      opts.stdout_sink = [&](std::string_view s) { out += s; };
      opts.stderr_sink = [&](std::string_view s) { err += s; };
      opts.flush_stdout = [] {};
      opts.decode_fn = [](rocprof_trace_decoder_se_data_callback_t,
                          rocprof_trace_decoder_trace_callback_t trace_cb,
                          rocprof_trace_decoder_isa_callback_t isa_cb,
                          void* userdata) {
        return stitch_native_waves(
            trace_cb, isa_cb, userdata, 9, [](Stitcher& stitcher) {
              WaveDataInternal w(0, 0, 0, 0, {0x00, 1}, false);
              w.bIsComplete = false;
              // 0x00 s_nop matches IMMED; SMEM mismatches 0x04..0x1c and scans
              // off .text at 0x24 with in_mismatch_scan == true.
              w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
              w.instructions.emplace_back(4, WaveInstCategory::SMEM, 4, 0);
              stitcher.stitch(w);
            });
      };
      int rc = run_cli(dir.string(), static_json_config(),
                       static_inst_options(), opts);
      EXPECT_EQ(rc, 0) << err;
      EXPECT_NE(err.find("[summary] 1 trace(s), 1 waves, 1 instructions"),
                std::string::npos)
          << err;
    }

    // (b) Explicit NEW_PC failure targeting known fall-through 0x24 mid-wave
    // (before or after Wave 0 cached 0x1c -> 0x24, both with unattributed
    // records and with wrong recovery attributing every record) must fail.
    for (int variant = 0; variant < 3; ++variant) {
      SCOPED_TRACE(variant);
      const bool cached_in_prior_wave = (variant > 0);
      const bool all_attributed_recovery = (variant == 2);
      for (ReportKind kind : {ReportKind::StaticInst, ReportKind::LoopSummary,
                              ReportKind::None}) {
        SCOPED_TRACE(static_cast<int>(kind));
        ReportConfig cfg;
        cfg.report = kind;
        cfg.aggregate = AggregateScope::All;
        cfg.format = ReportFormat::Json;
        WaveAnalysisOptions wopts;
        wopts.detect_loops = (kind == ReportKind::LoopSummary);
        wopts.aggregate = AggregateScope::All;
        if (kind == ReportKind::StaticInst)
          wopts.inst_profile = InstProfileKind::Static;

        std::string out, err;
        CliRunOptions opts;
        opts.jobs = 1;
        opts.stdout_sink = [&](std::string_view s) { out += s; };
        opts.stderr_sink = [&](std::string_view s) { err += s; };
        opts.flush_stdout = [] {};
        opts.decode_fn = [cached_in_prior_wave, all_attributed_recovery](
                             rocprof_trace_decoder_se_data_callback_t,
                             rocprof_trace_decoder_trace_callback_t trace_cb,
                             rocprof_trace_decoder_isa_callback_t isa_cb,
                             void* userdata) {
          return stitch_native_waves(
              trace_cb, isa_cb, userdata, 9, [&](Stitcher& stitcher) {
                if (cached_in_prior_wave) {
                  WaveDataInternal w0(0, 0, 0, 0, {0x1c, 1}, false);
                  w0.bIsComplete = true;
                  w0.instructions.emplace_back(0, WaveInstCategory::VALU, 4, 0);
                  stitcher.stitch(w0);
                }
                WaveDataInternal w1(0, 0, 0, 1, {0x00, 1}, false);
                w1.bIsComplete = true;
                w1.pc_infos.emplace_back(1, pcinfo_t{kOnePastGfx942, 1});
                if (!all_attributed_recovery) {
                  w1.pc_infos.emplace_back(2, pcinfo_t{0x1c, 1});
                  w1.instructions.emplace_back(0, WaveInstCategory::IMMED, 4,
                                               0);
                  w1.instructions.emplace_back(4, WaveInstCategory::SALU, 4, 0);
                  w1.instructions.emplace_back(8, WaveInstCategory::VALU, 4, 0);
                } else {
                  // No later pc_info: Stitcher falls through from 0x00 -> 0x04
                  // (VALU) and attributes every record despite 0x24 failing.
                  w1.instructions.emplace_back(0, WaveInstCategory::IMMED, 4,
                                               0);
                  w1.instructions.emplace_back(4, WaveInstCategory::VALU, 4, 0);
                }
                stitcher.stitch(w1);
              });
        };
        int rc = run_cli(dir.string(), cfg, wopts, opts);
        EXPECT_EQ(rc, 1) << err;
        EXPECT_NE(err.find("vaddr 0x24 is outside every .text section"),
                  std::string::npos)
            << err;
        EXPECT_EQ(err.find("contained no loop"), std::string::npos) << err;
      }
    }
    fs::remove_all(dir);
  }

  // Part 2: missing final s_endpgm after 34 s_delay_alu (SKIP) + export
  // (DONT_KNOW) instructions in gfx1200_skip_chain.o (0x00..0x94) fails through
  // the real Stitcher across all report modes.
  {
    auto dir = root_ / "skip_chain";
    fs::create_directories(dir);
    fs::copy_file(fixture_code_object_path("gfx1200_skip_chain"),
                  dir / "run_gfx1200_code_object_id_1.out");
    std::ofstream(dir / "run_1_shader_engine_0_1.att", std::ios::binary)
        << "ok";

    for (ReportKind kind :
         {ReportKind::StaticInst, ReportKind::LoopSummary, ReportKind::None}) {
      SCOPED_TRACE(static_cast<int>(kind));
      ReportConfig cfg;
      cfg.report = kind;
      cfg.aggregate = AggregateScope::All;
      cfg.format = ReportFormat::Json;
      WaveAnalysisOptions wopts;
      wopts.detect_loops = (kind == ReportKind::LoopSummary);
      wopts.aggregate = AggregateScope::All;
      if (kind == ReportKind::StaticInst)
        wopts.inst_profile = InstProfileKind::Static;

      std::string out, err;
      CliRunOptions opts;
      opts.jobs = 1;
      opts.stdout_sink = [&](std::string_view s) { out += s; };
      opts.stderr_sink = [&](std::string_view s) { err += s; };
      opts.flush_stdout = [] {};
      opts.decode_fn = [](rocprof_trace_decoder_se_data_callback_t,
                          rocprof_trace_decoder_trace_callback_t trace_cb,
                          rocprof_trace_decoder_isa_callback_t isa_cb,
                          void* userdata) {
        return stitch_native_waves(
            trace_cb, isa_cb, userdata, 12, [](Stitcher& stitcher) {
              WaveDataInternal w(0, 0, 0, 0, {0x00, 1}, false);
              w.bIsComplete = true;
              w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
              w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 0);
              stitcher.stitch(w);
            });
      };
      int rc = run_cli(dir.string(), cfg, wopts, opts);
      EXPECT_EQ(rc, 1) << err;
      EXPECT_NE(err.find("vaddr 0x94 is outside every .text section"),
                std::string::npos)
          << err;
      EXPECT_EQ(err.find("contained no loop"), std::string::npos) << err;
    }
    fs::remove_all(dir);
  }
}

// Drive the real provenance-instrumented Stitcher through run_cli so disabling
// production required-failure notifications fails committed unit tests.
TEST_F(
    LoadIssueStallTest,
    NativeStitcherReportsExplicitPcAndMissingInstFailuresWhilePreservingSpeculative) {
  // 1. Explicit pc_info pointing at `s_cbranch_join s0` (0x10: valid gfx942
  //    register branch) succeeds when falling through on a NEXT record
  //    (reporting 0x10 and 0x14), fails when taken on a JUMP record (where its
  //    register-derived target cannot be parsed), and explicit pc_info past
  //    .text (0x18) fails even though Stitcher recovers all 3 wave records.
  {
    auto ok =
        run_native("gfx942_explicit_reg_branch", 9, [](WaveDataInternal& w) {
          w.pc_infos.clear();
          w.pc_infos.emplace_back(0, pcinfo_t{0x04, 1});
          w.pc_infos.emplace_back(1, pcinfo_t{0x08, 1});
          w.instructions.emplace_back(0, WaveInstCategory::JUMP, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::NEXT, 4, 0);
          w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
        });
    EXPECT_EQ(ok.exit_code, 0) << ok.err;
    EXPECT_NE(ok.err.find("[summary] 1 trace(s), 1 waves, 3 instructions"),
              std::string::npos)
        << ok.err;

    // Valid register branch `s_cbranch_join s0` at 0x10 falling through on NEXT
    // succeeds and attributes both 0x10 and 0x14 (s_endpgm).
    auto ok_reg_next =
        run_native("gfx942_explicit_reg_branch", 9, [](WaveDataInternal& w) {
          w.pc_infos.clear();
          w.pc_infos.emplace_back(0, pcinfo_t{0x04, 1});
          w.pc_infos.emplace_back(1, pcinfo_t{0x10, 1});
          w.instructions.emplace_back(0, WaveInstCategory::JUMP, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::NEXT, 4, 0);
          w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
        });
    EXPECT_EQ(ok_reg_next.exit_code, 0) << ok_reg_next.err;
    EXPECT_NE(ok_reg_next.out.find(
                  "\"addr\":\"0x10\",\"inst\":\"s_cbranch_join s0\""),
              std::string::npos)
        << ok_reg_next.out;
    EXPECT_NE(ok_reg_next.out.find("\"addr\":\"0x14\",\"inst\":\"s_endpgm\""),
              std::string::npos)
        << ok_reg_next.out;

    // Taking `s_cbranch_join s0` as a terminal JUMP (partial wave) or with an
    // explicitly anchored successor (0x14) succeeds — both directly and across
    // an intervening zero-duration TRAP/CONTEXT record — while taking it with
    // an unanchored successor still fails cleanly.
    for (bool with_trap : {false, true}) {
      SCOPED_TRACE(with_trap ? "with_trap" : "direct");
      auto ok_reg_jump_terminal = run_native(
          "gfx942_explicit_reg_branch", 9, [with_trap](WaveDataInternal& w) {
            w.bIsComplete = false;
            w.pc_infos.clear();
            w.pc_infos.emplace_back(0, pcinfo_t{0x10, 1});
            w.instructions.emplace_back(4, WaveInstCategory::JUMP, 8, 0);
            if (with_trap)
              w.instructions.emplace_back(12, WaveInstCategory::TRAP, 0, 0);
          });
      EXPECT_EQ(ok_reg_jump_terminal.exit_code, 0) << ok_reg_jump_terminal.err;
      EXPECT_NE(ok_reg_jump_terminal.err.find("Wave incomplete"),
                std::string::npos)
          << ok_reg_jump_terminal.err;
      EXPECT_NE(ok_reg_jump_terminal.out.find(
                    "\"addr\":\"0x10\",\"inst\":\"s_cbranch_join s0\""),
                std::string::npos)
          << ok_reg_jump_terminal.out;

      auto ok_reg_jump_anchored = run_native(
          "gfx942_explicit_reg_branch", 9, [with_trap](WaveDataInternal& w) {
            w.pc_infos.clear();
            w.pc_infos.emplace_back(0, pcinfo_t{0x10, 1});
            w.pc_infos.emplace_back(with_trap ? 2 : 1, pcinfo_t{0x14, 1});
            w.instructions.emplace_back(4, WaveInstCategory::JUMP, 8, 0);
            if (with_trap)
              w.instructions.emplace_back(12, WaveInstCategory::TRAP, 0, 0);
            w.instructions.emplace_back(12, WaveInstCategory::IMMED, 8, 8);
          });
      EXPECT_EQ(ok_reg_jump_anchored.exit_code, 0) << ok_reg_jump_anchored.err;
      EXPECT_NE(ok_reg_jump_anchored.out.find(
                    "\"addr\":\"0x10\",\"inst\":\"s_cbranch_join s0\""),
                std::string::npos)
          << ok_reg_jump_anchored.out;
      EXPECT_NE(ok_reg_jump_anchored.out.find(
                    "\"addr\":\"0x14\",\"inst\":\"s_endpgm\""),
                std::string::npos)
          << ok_reg_jump_anchored.out;

      auto bad_reg_jump = run_native(
          "gfx942_explicit_reg_branch", 9,
          [with_trap](WaveDataInternal& w) {
            w.pc_infos.clear();
            w.pc_infos.emplace_back(0, pcinfo_t{0x10, 1});
            w.instructions.emplace_back(0, WaveInstCategory::JUMP, 4, 0);
            if (with_trap)
              w.instructions.emplace_back(4, WaveInstCategory::TRAP, 0, 0);
            w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 0);
          },
          ReportKind::None);
      EXPECT_EQ(bad_reg_jump.exit_code, 1) << bad_reg_jump.err;
      EXPECT_NE(bad_reg_jump.err.find("s_cbranch_join s0"), std::string::npos)
          << bad_reg_jump.err;
    }

    // Out-of-range explicit PC (0x18) still fails across all report modes even
    // when wrong recovery attributes every record.
    auto bad_oob = run_native(
        "gfx942_explicit_reg_branch", 9,
        [](WaveDataInternal& w) {
          w.pc_infos.clear();
          w.pc_infos.emplace_back(0, pcinfo_t{0x04, 1});
          w.pc_infos.emplace_back(1, pcinfo_t{0x18, 1});
          w.instructions.emplace_back(0, WaveInstCategory::JUMP, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::NEXT, 4, 0);
          w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
        },
        ReportKind::None);
    EXPECT_EQ(bad_oob.exit_code, 1) << bad_oob.err;
    EXPECT_NE(bad_oob.err.find("code object decode failed:"), std::string::npos)
        << bad_oob.err;
  }

  // 2. Explicit gfx9 s_barrier at 0x0:
  //    - IMMED + VALU with `s_barrier; v_nop` attributes both 0x0 and 0x4.
  //    - IMMED + VALU with `s_barrier` only (v_nop removed) fails with exit 1.
  //    - MSG + IMMED with `s_barrier` only pairs both at 0x0 and exits 0.
  {
    auto ok_valu =
        run_native("gfx942_barrier_valu", 9, [](WaveDataInternal& w) {
          w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::VALU, 4, 0);
        });
    EXPECT_EQ(ok_valu.exit_code, 0) << ok_valu.err;
    EXPECT_NE(ok_valu.out.find("\"v_nop\""), std::string::npos) << ok_valu.out;
    EXPECT_NE(ok_valu.out.find("\"s_barrier\""), std::string::npos)
        << ok_valu.out;

    auto bad_missing =
        run_native("gfx942_barrier_only", 9, [](WaveDataInternal& w) {
          w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::VALU, 4, 0);
        });
    EXPECT_EQ(bad_missing.exit_code, 1) << bad_missing.err;
    EXPECT_NE(bad_missing.err.find("vaddr 0x4 is outside every .text section"),
              std::string::npos)
        << bad_missing.err;

    auto ok_pair =
        run_native("gfx942_barrier_only", 9, [](WaveDataInternal& w) {
          w.instructions.emplace_back(0, WaveInstCategory::MSG, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 0);
        });
    EXPECT_EQ(ok_pair.exit_code, 0) << ok_pair.err;
    EXPECT_NE(ok_pair.out.find("\"s_barrier\""), std::string::npos)
        << ok_pair.out;
  }

  // 3. Speculative gfx9 swap check at final s_endpgm (IMMED, SALU, IMMED) must
  //    reuse already-fetched `next` without throwing and preserve the wave.
  {
    auto swap_res = run_native("gfx942_swap_end", 9, [](WaveDataInternal& w) {
      w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
      w.instructions.emplace_back(4, WaveInstCategory::SALU, 4, 0);
      w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
    });
    EXPECT_EQ(swap_res.exit_code, 0) << swap_res.err;
    EXPECT_NE(swap_res.err.find("Stitch Incomplete"), std::string::npos)
        << swap_res.err;
    EXPECT_NE(
        swap_res.err.find("[summary] 1 trace(s), 1 waves, 1 instructions"),
        std::string::npos)
        << swap_res.err;
  }

  // 4. Taken branch at end of .text jumping to valid target 0x0 followed by
  //    mismatched SALU must not fail over its discarded sequential read at 0xc.
  {
    auto branch_res =
        run_native("gfx942_branch_end", 9, [](WaveDataInternal& w) {
          w.pc_infos.clear();
          w.pc_infos.emplace_back(0, pcinfo_t{0x04, 1});
          w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::JUMP, 4, 0);
          w.instructions.emplace_back(8, WaveInstCategory::SALU, 4, 0);
        });
    EXPECT_EQ(branch_res.exit_code, 0) << branch_res.err;
    EXPECT_NE(
        branch_res.err.find("[summary] 1 trace(s), 1 waves, 2 instructions"),
        std::string::npos)
        << branch_res.err;
  }

  // 5. Missing s_endpgm after 34 s_delay_alu + export through native Stitcher
  //    fails cleanly via consumed next_failed_pc with !in_mismatch_scan, and
  //    explicit starts at 0x0, 0x4 (SKIP), and 0x8c (DONT_KNOW export) on the
  //    padded fixture all attribute the final IMMED to s_endpgm at 0x94.
  {
    for (uint64_t start : {0x0u, 0x4u, 0x8cu}) {
      SCOPED_TRACE(start);
      auto missing_res =
          run_native("gfx1200_skip_chain", 12, [start](WaveDataInternal& w) {
            w.pc_infos = {{0, {start, 1}}};
            if (start == 0)
              w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
            w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 0);
          });
      EXPECT_EQ(missing_res.exit_code, 1) << missing_res.err;
      EXPECT_NE(
          missing_res.err.find("vaddr 0x94 is outside every .text section"),
          std::string::npos)
          << missing_res.err;

      auto padded_res = run_native(
          "gfx1200_skip_chain_endpgm", 12, [start](WaveDataInternal& w) {
            w.pc_infos = {{0, {start, 1}}};
            if (start == 0)
              w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
            w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 0);
          });
      EXPECT_EQ(padded_res.exit_code, 0) << padded_res.err;
      EXPECT_NE(padded_res.out.find("\"addr\":\"0x94\",\"inst\":\"s_endpgm\""),
                std::string::npos)
          << padded_res.out;
      EXPECT_EQ(padded_res.out.find("export"), std::string::npos)
          << padded_res.out;
    }
  }

  // 7. Unfilled {0, 0} indirect-jump target placeholder at the end of .text
  //    clears the unexecuted OOB fall-through without failing (preserving the
  //    partial wave and resuming at any later valid explicit PC), while a later
  //    out-of-range explicit PC still fails even if an earlier category
  //    mismatch stopped stitching early.
  {
    // (a) Unfilled {1, {0, 0}} after final instruction 0x200c (whose sequential
    //     fall-through 0x2010 is OOB) with no later pc_info preserves the wave.
    auto missing_target =
        run_native("gfx942_two_texts", 9, [](WaveDataInternal& w) {
          w.bIsComplete = false;
          w.pc_infos = {{0, {0x200cu, 1}}, {1, {0, 0}}};
          w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::SALU, 4, 0);
        });
    EXPECT_EQ(missing_target.exit_code, 0) << missing_target.err;
    EXPECT_NE(
        missing_target.out.find("\"addr\":\"0x200c\",\"inst\":\"s_endpgm\""),
        std::string::npos)
        << missing_target.out;
    EXPECT_EQ(missing_target.err.find("0x2010"), std::string::npos)
        << missing_target.err;

    // (b) Unfilled {1, {0, 0}} followed by a later valid explicit PC at index 2
    //     resumes attribution cleanly at index 2 (0x1000) AND emits
    //     Stitch Incomplete for the skipped record 1.
    auto resume_after_gap =
        run_native("gfx942_two_texts", 9, [](WaveDataInternal& w) {
          w.bIsComplete = true;
          w.pc_infos = {{0, {0x200cu, 1}}, {1, {0, 0}}, {2, {0x1000u, 1}}};
          w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::SALU, 4, 0);
          w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
        });
    EXPECT_EQ(resume_after_gap.exit_code, 0) << resume_after_gap.err;
    EXPECT_NE(resume_after_gap.err.find("Stitch Incomplete"), std::string::npos)
        << resume_after_gap.err;
    EXPECT_NE(
        resume_after_gap.out.find("\"addr\":\"0x200c\",\"inst\":\"s_endpgm\""),
        std::string::npos)
        << resume_after_gap.out;
    EXPECT_NE(resume_after_gap.out.find("\"addr\":\"0x1000\""),
              std::string::npos)
        << resume_after_gap.out;

    // (b2) Two indirect-jump records with missing NEW_PC placeholders at
    //      indices 1 and 2 skip index 1 to wave end, emitting Stitch Incomplete
    //      while attributing 1 of 2 records; a complete 2-record wave with a
    //      trailing {2, {0, 0}} emits no Stitch Incomplete.
    auto skipped_to_end =
        run_native("gfx942_two_texts", 9, [](WaveDataInternal& w) {
          w.bIsComplete = true;
          w.pc_infos = {{0, {0x200cu, 1}}, {1, {0, 0}}, {2, {0, 0}}};
          w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::SALU, 4, 0);
        });
    EXPECT_EQ(skipped_to_end.exit_code, 0) << skipped_to_end.err;
    EXPECT_NE(skipped_to_end.err.find("Stitch Incomplete"), std::string::npos)
        << skipped_to_end.err;
    EXPECT_NE(
        skipped_to_end.err.find("[summary] 1 trace(s), 1 waves, 1 instruction"),
        std::string::npos)
        << skipped_to_end.err;

    auto trailing_unfilled =
        run_native("gfx942_two_texts", 9, [](WaveDataInternal& w) {
          w.bIsComplete = true;
          w.pc_infos = {{0, {0x200cu, 1}}, {1, {0x1000u, 1}}, {2, {0, 0}}};
          w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 0);
        });
    EXPECT_EQ(trailing_unfilled.exit_code, 0) << trailing_unfilled.err;
    EXPECT_EQ(trailing_unfilled.err.find("Stitch Incomplete"),
              std::string::npos)
        << trailing_unfilled.err;
    EXPECT_NE(trailing_unfilled.err.find(
                  "[summary] 1 trace(s), 1 waves, 2 instructions"),
              std::string::npos)
        << trailing_unfilled.err;

    // (b3) Unattributed prefix followed by a valid explicit PC at index 2
    //      resumes stitching at index 2 (s_endpgm) while warning
    //      Stitch Incomplete for the skipped prefix.
    auto unattributed_prefix =
        run_native("gfx942_classifier", 9, [](WaveDataInternal& w) {
          w.bIsComplete = true;
          w.pc_infos = {{2, {0x0cu, 1}}};
          w.instructions.emplace_back(0, WaveInstCategory::SALU, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::SALU, 4, 0);
          w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
        });
    EXPECT_EQ(unattributed_prefix.exit_code, 0) << unattributed_prefix.err;
    EXPECT_NE(unattributed_prefix.err.find("Stitch Incomplete"),
              std::string::npos)
        << unattributed_prefix.err;
    EXPECT_NE(unattributed_prefix.err.find(
                  "[summary] 1 trace(s), 1 waves, 1 instructions"),
              std::string::npos)
        << unattributed_prefix.err;
    EXPECT_NE(
        unattributed_prefix.out.find("\"addr\":\"0xc\",\"inst\":\"s_endpgm\""),
        std::string::npos)
        << unattributed_prefix.out;

    // (c) Unresolved raw PC {1, {0x1c, 0}} after final instruction 0x200c fails
    //     on raw PC 0x1c without also blaming unexecuted OOB fall-through
    //     0x2010.
    auto raw_after_end =
        run_native("gfx942_two_texts", 9, [](WaveDataInternal& w) {
          w.bIsComplete = false;
          w.pc_infos = {{0, {0x200cu, 1}}, {1, {0x1cu, 0}}};
          w.instructions.emplace_back(0, WaveInstCategory::IMMED, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::SALU, 4, 0);
        });
    EXPECT_EQ(raw_after_end.exit_code, 1) << raw_after_end.err;
    EXPECT_NE(raw_after_end.err.find("unresolved raw PC 0x1c"),
              std::string::npos)
        << raw_after_end.err;
    EXPECT_EQ(raw_after_end.err.find("0x2010"), std::string::npos)
        << raw_after_end.err;

    // (d) Category mismatch stopping stitching early at index 1 (s_branch at
    //     0x04 mismatched by SALU) must resume at a later valid explicit PC
    //     {2, {0x0c, 1}} (emitting Stitch Incomplete for the skipped index 1),
    //     and still fail with exit 1 when the later explicit PC is OOB
    //     ({2, {0x3000, 1}}).
    auto valid_late_after_mismatch =
        run_native("gfx942_classifier", 9, [](WaveDataInternal& w) {
          w.bIsComplete = true;
          w.pc_infos = {{0, {0x00u, 1}}, {2, {0x0cu, 1}}};
          w.instructions.emplace_back(0, WaveInstCategory::VALU, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::SALU, 4, 0);
          w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
        });
    EXPECT_EQ(valid_late_after_mismatch.exit_code, 0)
        << valid_late_after_mismatch.err;
    EXPECT_NE(valid_late_after_mismatch.err.find("Stitch Incomplete"),
              std::string::npos)
        << valid_late_after_mismatch.err;
    EXPECT_NE(valid_late_after_mismatch.out.find("\"addr\":\"0x0\""),
              std::string::npos)
        << valid_late_after_mismatch.out;
    EXPECT_NE(valid_late_after_mismatch.out.find(
                  "\"addr\":\"0xc\",\"inst\":\"s_endpgm\""),
              std::string::npos)
        << valid_late_after_mismatch.out;

    auto late_oob_after_mismatch =
        run_native("gfx942_classifier", 9, [](WaveDataInternal& w) {
          w.bIsComplete = true;
          w.pc_infos = {{0, {0x00u, 1}}, {2, {0x3000u, 1}}};
          w.instructions.emplace_back(0, WaveInstCategory::VALU, 4, 0);
          w.instructions.emplace_back(4, WaveInstCategory::SALU, 4, 0);
          w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
        });
    EXPECT_EQ(late_oob_after_mismatch.exit_code, 1)
        << late_oob_after_mismatch.err;
    EXPECT_NE(late_oob_after_mismatch.err.find(
                  "vaddr 0x3000 is outside every .text section"),
              std::string::npos)
        << late_oob_after_mismatch.err;
  }

  // 9. Gfx9 record swap must not swap across an explicitly anchored next record
  //    (keeping the 12-cycle VALU at 0x18 and 4-cycle SALU at 0x10).
  {
    auto swap = run_native("gfx942_swap_anchor", 9, [](WaveDataInternal& w) {
      w.bIsComplete = true;
      w.pc_infos = {{0, {0x00u, 1}}, {2, {0x08u, 1}}, {4, {0x18u, 1}}};
      w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 4);
      w.instructions.emplace_back(8, WaveInstCategory::SALU, 4, 0);
      w.instructions.emplace_back(12, WaveInstCategory::IMMED, 8, 8);
      w.instructions.emplace_back(28, WaveInstCategory::SALU, 4, 0);
      w.instructions.emplace_back(36, WaveInstCategory::VALU, 12, 0);
    });
    EXPECT_EQ(swap.exit_code, 0) << swap.err;
    EXPECT_NE(swap.out.find("\"addr\":\"0x10\",\"inst\":\"s_setpc_b64 "
                            "s[0:1]\",\"n\":1,\"exec_waves\":1,\"dur\":4"),
              std::string::npos)
        << swap.out;
    EXPECT_NE(swap.out.find("\"addr\":\"0x18\",\"inst\":\"v_nop\",\"n\":1,"
                            "\"exec_waves\":1,\"dur\":12"),
              std::string::npos)
        << swap.out;
  }

  // 10. Resuming at an explicit PC after a gap resets skipped_immed so an
  //     earlier IMMED before an indirect jump does not falsely match a post-gap
  //     VALU token as s_waitcnt.
  {
    auto reset_immed =
        run_native("gfx1030_wait_gap", 10, [](WaveDataInternal& w) {
          w.bIsComplete = true;
          w.pc_infos = {{0, {0x00u, 1}}, {3, {0x0cu, 1}}};
          w.instructions.emplace_back(1, WaveInstCategory::SALU, 1, 0);
          w.instructions.emplace_back(2, WaveInstCategory::IMMED, 3, 2);
          w.instructions.emplace_back(5, WaveInstCategory::SALU, 1, 0);
          w.instructions.emplace_back(7, WaveInstCategory::SALU, 1, 0);
          w.instructions.emplace_back(9, WaveInstCategory::VALU, 1, 0);
          w.instructions.emplace_back(10, WaveInstCategory::IMMED, 4, 0);
        });
    EXPECT_EQ(reset_immed.exit_code, 0) << reset_immed.err;
    EXPECT_EQ(reset_immed.out.find("s_waitcnt vmcnt(0)"), std::string::npos)
        << reset_immed.out;
  }

  // 11. An unfinished WAVE_NOT_FINISHED placeholder with an explicit PC must
  //     stop stitching without attributing a 0-duration decoded instruction.
  {
    auto sentinel = run_native("gfx942_two_texts", 9, [](WaveDataInternal& w) {
      w.bIsComplete = false;
      w.pc_infos = {{1, {0x1004u, 1}}};
      w.instructions.emplace_back(0, WaveInstCategory::SALU, 4, 0);
      w.instructions.emplace_back(16, WaveInstCategory::WAVE_NOT_FINISHED, 0,
                                  0);
    });
    EXPECT_EQ(sentinel.exit_code, 0) << sentinel.err;
    EXPECT_NE(
        sentinel.err.find("[summary] 1 trace(s), 1 waves, 0 instructions"),
        std::string::npos)
        << sentinel.err;
    EXPECT_EQ(sentinel.out.find("s_mov_b32"), std::string::npos)
        << sentinel.out;
  }
}

TEST_F(LoadIssueStallTest,
       Gfx9BarrierPairingRespectsExplicitPcsTimingAndAmbiguity) {
  // 6. Gfx9 s_barrier pairing respects explicit PCs on the following IMMED
  //    (valid 0x200c -> s_endpgm, OOB 0x1000 -> exit 1) and does not consume a
  //    following SALU after an unpaired MSG on either explicit or sequential
  //    entry paths.
  {
    for (bool prelude : {false, true}) {
      SCOPED_TRACE(prelude ? "sequential" : "explicit");
      // Explicit PC on following IMMED at 0x200c (s_endpgm) must not be
      // overwritten by s_barrier at 0x2008.
      auto split =
          run_native("gfx942_two_texts", 9, [prelude](WaveDataInternal& w) {
            w.pc_infos = {{0, {prelude ? 0x2000u : 0x2008u, 1}},
                          {prelude ? 2u : 1u, {0x200cu, 1}}};
            if (prelude)
              w.instructions.emplace_back(0, WaveInstCategory::VALU, 4, 0);
            w.instructions.emplace_back(4, WaveInstCategory::MSG, 4, 0);
            w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
          });
      EXPECT_EQ(split.exit_code, 0) << split.err;
      EXPECT_NE(split.out.find("\"addr\":\"0x2008\",\"inst\":\"s_barrier\""),
                std::string::npos)
          << split.out;
      EXPECT_NE(split.out.find("\"addr\":\"0x200c\",\"inst\":\"s_endpgm\""),
                std::string::npos)
          << split.out;

      // Unpaired MSG at 0xc (s_barrier) followed by SALU (0x10 s_mov_b32) must
      // attribute 0x10 instead of skipping over it.
      auto unpaired = run_native("gfx942", 9, [prelude](WaveDataInternal& w) {
        w.pc_infos = {{0, {prelude ? 0x04u : 0x0cu, 1}}};
        if (prelude)
          w.instructions.emplace_back(0, WaveInstCategory::VALU, 4, 0);
        w.instructions.emplace_back(4, WaveInstCategory::MSG, 4, 0);
        w.instructions.emplace_back(8, WaveInstCategory::SALU, 4, 0);
      });
      EXPECT_EQ(unpaired.exit_code, 0) << unpaired.err;
      EXPECT_NE(unpaired.out.find("\"addr\":\"0xc\",\"inst\":\"s_barrier\""),
                std::string::npos)
          << unpaired.out;
      EXPECT_NE(unpaired.out.find("\"addr\":\"0x10\",\"inst\":\"s_mov_b32"),
                std::string::npos)
          << unpaired.out;
      // Explicit PC on following IMMED matching s_barrier (0x2008) still pairs
      // and coalesces into a single 8-cycle s_barrier.
      auto same_pc =
          run_native("gfx942_two_texts", 9, [prelude](WaveDataInternal& w) {
            w.pc_infos = {{0, {prelude ? 0x2000u : 0x2008u, 1}},
                          {prelude ? 2u : 1u, {0x2008u, 1}}};
            if (prelude)
              w.instructions.emplace_back(0, WaveInstCategory::VALU, 4, 0);
            w.instructions.emplace_back(4, WaveInstCategory::MSG, 4, 0);
            w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
          });
      EXPECT_EQ(same_pc.exit_code, 0) << same_pc.err;
      EXPECT_NE(
          same_pc.out.find("\"addr\":\"0x2008\",\"inst\":\"s_barrier\",\"n\":1,"
                           "\"exec_waves\":1,\"dur\":8"),
          std::string::npos)
          << same_pc.out;
      EXPECT_EQ(same_pc.out.find("s_endpgm"), std::string::npos) << same_pc.out;

      // Unanchored IMMED after s_barrier with a timing gap (16 != 4 + 4) must
      // not pair with s_barrier and must instead attribute to s_endpgm at
      // 0x200c, while an adjacent unanchored IMMED (time 8) on an incomplete
      // wave ending after s_barrier coalesces into one 8-cycle s_barrier. On a
      // complete wave ending at s_endpgm, 2 tokens (MSG + IMMED) preserve
      // s_endpgm (4 + 16), while 3 tokens (MSG + IMMED + IMMED) pair s_barrier
      // and keep s_endpgm (12 + 8).
      for (int second_time : {8, 16}) {
        SCOPED_TRACE(second_time);
        auto timing = run_native(
            "gfx942_two_texts", 9, [prelude, second_time](WaveDataInternal& w) {
              w.bIsComplete = (second_time != 8);
              w.pc_infos = {{0, {prelude ? 0x2000u : 0x2008u, 1}}};
              if (prelude)
                w.instructions.emplace_back(0, WaveInstCategory::VALU, 4, 0);
              w.instructions.emplace_back(4, WaveInstCategory::MSG, 4, 0);
              w.instructions.emplace_back(second_time, WaveInstCategory::IMMED,
                                          4, 0);
            });
        EXPECT_EQ(timing.exit_code, 0) << timing.err;
        if (second_time == 8) {
          EXPECT_NE(timing.out.find(
                        "\"addr\":\"0x2008\",\"inst\":\"s_barrier\",\"n\":1,"
                        "\"exec_waves\":1,\"dur\":8"),
                    std::string::npos)
              << timing.out;
          EXPECT_EQ(timing.out.find("s_endpgm"), std::string::npos)
              << timing.out;
        } else {
          EXPECT_NE(timing.out.find(
                        "\"addr\":\"0x2008\",\"inst\":\"s_barrier\",\"n\":1,"
                        "\"exec_waves\":1,\"dur\":4"),
                    std::string::npos)
              << timing.out;
          EXPECT_NE(timing.out.find(
                        "\"addr\":\"0x200c\",\"inst\":\"s_endpgm\",\"n\":1,"
                        "\"exec_waves\":1,\"dur\":4"),
                    std::string::npos)
              << timing.out;
        }
      }
      for (bool paired_tail : {false, true}) {
        SCOPED_TRACE(paired_tail ? "complete-tail-paired"
                                 : "complete-tail-single");
        auto tail = run_native(
            "gfx942_two_texts", 9, [prelude, paired_tail](WaveDataInternal& w) {
              w.bIsComplete = true;
              w.pc_infos = {{0, {prelude ? 0x2000u : 0x2008u, 1}}};
              if (prelude)
                w.instructions.emplace_back(0, WaveInstCategory::VALU, 4, 0);
              w.instructions.emplace_back(4, WaveInstCategory::MSG, 4, 0);
              if (paired_tail) {
                w.instructions.emplace_back(8, WaveInstCategory::IMMED, 8, 8);
                w.instructions.emplace_back(16, WaveInstCategory::IMMED, 8, 8);
              } else {
                w.instructions.emplace_back(8, WaveInstCategory::IMMED, 16, 16);
              }
            });
        EXPECT_EQ(tail.exit_code, 0) << tail.err;
        EXPECT_NE(
            tail.out.find(
                paired_tail
                    ? "\"addr\":\"0x2008\",\"inst\":\"s_barrier\",\"n\":1,"
                      "\"exec_waves\":1,\"dur\":12,\"stall\":8"
                    : "\"addr\":\"0x2008\",\"inst\":\"s_barrier\",\"n\":1,"
                      "\"exec_waves\":1,\"dur\":4,\"stall\":0"),
            std::string::npos)
            << tail.out;
        EXPECT_NE(tail.out.find(
                      paired_tail
                          ? "\"addr\":\"0x200c\",\"inst\":\"s_endpgm\",\"n\":1,"
                            "\"exec_waves\":1,\"dur\":8,\"stall\":8"
                          : "\"addr\":\"0x200c\",\"inst\":\"s_endpgm\",\"n\":1,"
                            "\"exec_waves\":1,\"dur\":16,\"stall\":16"),
                  std::string::npos)
            << tail.out;
      }

      // OOB explicit PC on following IMMED after s_barrier must fail with exit
      // 1 on both explicit and sequential entry paths.
      auto bad_second =
          run_native("gfx942_two_texts", 9, [prelude](WaveDataInternal& w) {
            w.pc_infos = {{0, {prelude ? 0x2000u : 0x2008u, 1}},
                          {prelude ? 2u : 1u, {0x3000u, 1}}};
            if (prelude)
              w.instructions.emplace_back(0, WaveInstCategory::VALU, 4, 0);
            w.instructions.emplace_back(4, WaveInstCategory::MSG, 4, 0);
            w.instructions.emplace_back(8, WaveInstCategory::IMMED, 4, 0);
          });
      EXPECT_EQ(bad_second.exit_code, 1) << bad_second.err;
      EXPECT_NE(
          bad_second.err.find("vaddr 0x3000 is outside every .text section"),
          std::string::npos)
          << bad_second.err;
    }
  }

  // (p) A gfx9 single-message s_barrier (missing barrier-exit IMMED token)
  //     followed by s_waitcnt (and optionally 24 s_nop instructions) +
  //     s_mov_b32 + s_endpgm must not absorb the s_waitcnt IMMED token into
  //     s_barrier, while the paired control preserves all timings.
  for (int nops : {0, 24}) {
    const std::string fixture =
        nops == 0 ? "gfx942_barrier_waitcnt" : "gfx942_barrier_long_nop";
    for (bool paired : {false, true}) {
      SCOPED_TRACE(fixture + (paired ? "-paired" : "-single"));
      auto res = run_native(fixture, 9, [&](WaveDataInternal& w) {
        w.bIsComplete = true;
        w.begin_time = 0;
        w.pc_infos = {{0, {0x00u, 1}}};
        w.instructions.emplace_back(4, WaveInstCategory::MSG, 4, 0);
        if (paired) {
          w.instructions.emplace_back(8, WaveInstCategory::IMMED, 8, 8);
          w.instructions.emplace_back(16, WaveInstCategory::IMMED, 8, 8);
        } else {
          w.instructions.emplace_back(8, WaveInstCategory::IMMED, 16, 16);
        }
        int64_t t = 24;
        for (int k = 0; k < nops; ++k, t += 4)
          w.instructions.emplace_back(t, WaveInstCategory::IMMED, 4, 4);
        w.instructions.emplace_back(t + 4, WaveInstCategory::SALU, 4, 0);
        w.instructions.emplace_back(t + 8, WaveInstCategory::IMMED, 12, 12);
      });
      EXPECT_EQ(res.exit_code, 0) << res.err;
      EXPECT_EQ(res.err.find("Stitch Incomplete"), std::string::npos)
          << res.err;
      EXPECT_NE(res.err.find("[summary] 1 trace(s), 1 waves, " +
                             std::to_string(nops + 4) + " instructions"),
                std::string::npos)
          << res.err;
      EXPECT_NE(res.out.find(paired ? "\"addr\":\"0x0\",\"inst\":\"s_barrier\","
                                      "\"n\":1,\"exec_waves\":1,\"dur\":12,"
                                      "\"stall\":8"
                                    : "\"addr\":\"0x0\",\"inst\":\"s_barrier\","
                                      "\"n\":1,\"exec_waves\":1,\"dur\":4,"
                                      "\"stall\":0"),
                std::string::npos)
          << res.out;
      EXPECT_NE(res.out.find(
                    paired ? "\"addr\":\"0x4\",\"inst\":\"s_waitcnt "
                             "vmcnt(0)\",\"n\":1,\"exec_waves\":1,\"dur\":8,"
                             "\"stall\":8"
                           : "\"addr\":\"0x4\",\"inst\":\"s_waitcnt "
                             "vmcnt(0)\",\"n\":1,\"exec_waves\":1,\"dur\":16,"
                             "\"stall\":16"),
                std::string::npos)
          << res.out;
      EXPECT_NE(res.out.find("\"inst\":\"s_endpgm\",\"n\":1,"
                             "\"exec_waves\":1,\"dur\":12,\"stall\":12"),
                std::string::npos)
          << res.out;
    }
  }

  // (q) Even when every instruction after gfx9 s_barrier is IMMED (s_waitcnt
  //     + 8 s_nops + s_endpgm, no SALU anchor), a complete wave's terminal
  //     s_endpgm distinguishes single-message from paired s_barrier.
  {
    struct AllImmedSvc : ICodeServicer {
      std::vector<std::string> code;
      assemblyLine GetInstruction(pcinfo_t pc, int gfx) override {
        assemblyLine r;
        r.addr = pc;
        r.line = code.at(pc.address / 4);
        r.cat = Trie::inst_type(r.line, gfx);
        r.next = {pc.address + 4, pc.code_object_id};
        return r;
      }
    };
    auto svc = std::make_shared<AllImmedSvc>();
    svc->code.push_back("s_barrier");
    svc->code.push_back("s_waitcnt vmcnt(0)");
    for (int k = 0; k < 8; ++k) svc->code.push_back("s_nop 0");
    svc->code.push_back("s_endpgm");
    auto noop_cb = [](rocprofiler_thread_trace_decoder_record_type_t, void*,
                      uint64_t, void*) {
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
    for (bool paired : {false, true}) {
      SCOPED_TRACE(paired ? "all-immed-paired" : "all-immed-single");
      Stitcher stitcher(svc, noop_cb, nullptr);
      stitcher.setgfxip(9);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
      w.bIsComplete = true;
      w.instructions.emplace_back(4, WaveInstCategory::MSG, 4, 0);
      if (paired) {
        w.instructions.emplace_back(8, WaveInstCategory::IMMED, 8, 8);
        w.instructions.emplace_back(16, WaveInstCategory::IMMED, 8, 8);
      } else {
        w.instructions.emplace_back(8, WaveInstCategory::IMMED, 16, 16);
      }
      int64_t t = 24;
      for (int k = 0; k < 8; ++k, t += 4)
        w.instructions.emplace_back(t, WaveInstCategory::IMMED, 4, 4);
      w.instructions.emplace_back(t, WaveInstCategory::IMMED, 12, 12);
      w.end_time = t + 12;
      stitcher.stitch(w);
      ASSERT_EQ(w.instructions.size(), paired ? 12u : 11u);
      EXPECT_EQ(w.instructions[0].pc.address, 0x0u);
      EXPECT_EQ(w.instructions[1].pc.address, paired ? 0x0u : 0x4u);
      EXPECT_EQ(w.instructions.back().pc.address, 0x28u);
    }
  }

  // (s) Two successive gfx9 s_barrier + s_waitcnt sequences with mixed
  //     single-message and paired barriers must not let s_waitcnt consume
  //     the second barrier's MESSAGE token.
  for (bool first_paired : {false, true}) {
    SCOPED_TRACE(first_paired ? "mix-first-paired" : "mix-first-single");
    auto res = run_native("gfx942_barrier_mix", 9, [&](WaveDataInternal& w) {
      w.bIsComplete = true;
      w.begin_time = 0;
      w.pc_infos = {{0, {0x00u, 1}}};
      w.instructions.emplace_back(4, WaveInstCategory::MSG, 4, 0);
      if (first_paired) {
        w.instructions.emplace_back(8, WaveInstCategory::IMMED, 8, 8);
        w.instructions.emplace_back(16, WaveInstCategory::IMMED, 8, 8);
      } else {
        w.instructions.emplace_back(8, WaveInstCategory::IMMED, 16, 16);
      }
      w.instructions.emplace_back(28, WaveInstCategory::MSG, 4, 0);
      if (!first_paired) {
        w.instructions.emplace_back(32, WaveInstCategory::IMMED, 8, 8);
        w.instructions.emplace_back(40, WaveInstCategory::IMMED, 8, 8);
      } else {
        w.instructions.emplace_back(32, WaveInstCategory::IMMED, 16, 16);
      }
      w.instructions.emplace_back(48, WaveInstCategory::IMMED, 8, 8);
    });
    EXPECT_EQ(res.exit_code, 0) << res.err;
    EXPECT_NE(
        res.out.find(first_paired
                         ? "\"addr\":\"0x0\",\"inst\":\"s_barrier\",\"n\":1,"
                           "\"exec_waves\":1,\"dur\":12,\"stall\":8"
                         : "\"addr\":\"0x0\",\"inst\":\"s_barrier\",\"n\":1,"
                           "\"exec_waves\":1,\"dur\":4,\"stall\":0"),
        std::string::npos)
        << res.out;
    EXPECT_NE(
        res.out.find(first_paired
                         ? "\"addr\":\"0x4\",\"inst\":\"s_waitcnt "
                           "vmcnt(0)\",\"n\":1,\"exec_waves\":1,\"dur\":8,"
                           "\"stall\":8"
                         : "\"addr\":\"0x4\",\"inst\":\"s_waitcnt "
                           "vmcnt(0)\",\"n\":1,\"exec_waves\":1,\"dur\":16,"
                           "\"stall\":16"),
        std::string::npos)
        << res.out;
    EXPECT_NE(
        res.out.find(first_paired
                         ? "\"addr\":\"0x8\",\"inst\":\"s_barrier\",\"n\":1,"
                           "\"exec_waves\":1,\"dur\":4,\"stall\":0"
                         : "\"addr\":\"0x8\",\"inst\":\"s_barrier\",\"n\":1,"
                           "\"exec_waves\":1,\"dur\":12,\"stall\":8"),
        std::string::npos)
        << res.out;
    EXPECT_NE(
        res.out.find(first_paired
                         ? "\"addr\":\"0xc\",\"inst\":\"s_waitcnt "
                           "vmcnt(0)\",\"n\":1,\"exec_waves\":1,\"dur\":16,"
                           "\"stall\":16"
                         : "\"addr\":\"0xc\",\"inst\":\"s_waitcnt "
                           "vmcnt(0)\",\"n\":1,\"exec_waves\":1,\"dur\":8,"
                           "\"stall\":8"),
        std::string::npos)
        << res.out;
    EXPECT_NE(res.out.find("\"addr\":\"0x10\",\"inst\":\"s_endpgm\",\"n\":1,"
                           "\"exec_waves\":1,\"dur\":8,\"stall\":8"),
              std::string::npos)
        << res.out;
  }

  // Explicit PC on barrier exit IMMED across unique-alignment B/W matrix.
  {
    auto noop_stitch_cb = [](rocprofiler_thread_trace_decoder_record_type_t,
                             void*, uint64_t, void*) {
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
    struct Pattern {
      std::vector<std::pair<WaveInstCategory, int>> stream;
    };
    for (int n = 1; n <= 5; ++n) {
      for (int mask = 1; mask < (1 << n); ++mask) {
        auto svc = std::make_shared<InlineCodeSvc>();
        for (int i = 0; i < n; ++i) {
          svc->code.push_back((mask & (1 << i)) ? "s_barrier"
                                                : "s_waitcnt vmcnt(0)");
        }
        svc->code.push_back("s_endpgm");
        std::vector<Pattern> pats;
        std::function<void(int, Pattern)> build = [&](int i, Pattern pat) {
          auto& v = pat.stream;
          if (i == n) {
            v.emplace_back(WaveInstCategory::IMMED, i);
            pats.push_back(pat);
            return;
          }
          if (mask & (1 << i)) {
            v.emplace_back(WaveInstCategory::MSG, i);
            build(i + 1, pat);
            v.emplace_back(WaveInstCategory::IMMED, i);
            build(i + 1, pat);
            v.pop_back();
            v.pop_back();
          }
          v.emplace_back(WaveInstCategory::IMMED, i);
          build(i + 1, pat);
        };
        build(0, {});
        for (int anchoring = -1; anchoring < 2 * n; ++anchoring) {
          for (const auto& p : pats) {
            if (anchoring >= static_cast<int>(p.stream.size())) continue;
            int matches = 0;
            for (const auto& c : pats) {
              if (c.stream.size() != p.stream.size()) continue;
              bool ok = true;
              for (int j = 0; j < static_cast<int>(p.stream.size()) && ok;
                   ++j) {
                ok = c.stream[j].first == p.stream[j].first &&
                     (j != anchoring ||
                      c.stream[j].second == p.stream[j].second);
              }
              matches += ok ? 1 : 0;
              if (matches > 1) break;
            }
            if (matches != 1) continue;
            Stitcher stitcher(svc, noop_stitch_cb, nullptr);
            stitcher.setgfxip(9);
            WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
            w.bIsComplete = true;
            for (int j = 0; j < static_cast<int>(p.stream.size()); ++j) {
              w.instructions.emplace_back(4 * j, p.stream[j].first, 4, 0);
              if (anchoring == j) {
                w.pc_infos.emplace_back(
                    j, pcinfo_t{4u * static_cast<uint64_t>(p.stream[j].second),
                                1});
              }
            }
            w.end_time = 4 * static_cast<int64_t>(w.instructions.size());
            stitcher.stitch(w);
            ASSERT_EQ(w.instructions.size(), p.stream.size());
            for (size_t j = 0; j < p.stream.size(); ++j) {
              EXPECT_EQ(w.instructions[j].pc.code_object_id, 1u);
              EXPECT_EQ(w.instructions[j].pc.address,
                        4u * static_cast<uint64_t>(p.stream[j].second));
            }
          }
        }
      }
    }
  }

  // Adjacent SALU/VALU swap recovery during gfx9 barrier lookahead.
  for (bool single : {false, true}) {
    for (bool reverse : {false, true}) {
      SCOPED_TRACE((single ? std::string("single-") : std::string("paired-")) +
                   (reverse ? "reversed" : "ordered"));
      auto svc = std::make_shared<InlineCodeSvc>();
      svc->code = {"s_barrier", "s_waitcnt vmcnt(0)", "s_add_u32 s0, s1, s2",
                   "v_add_u32 v0, v1, v2", "s_endpgm"};
      int info_count = 0;
      auto info_cb = [](rocprofiler_thread_trace_decoder_record_type_t t, void*,
                        uint64_t, void* userdata) {
        if (t == ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO)
          ++(*static_cast<int*>(userdata));
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
      };
      Stitcher stitcher(svc, info_cb, &info_count);
      stitcher.setgfxip(9);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
      w.bIsComplete = true;
      int t = 0;
      auto emit = [&](WaveInstCategory cat) {
        w.instructions.emplace_back(t, cat, 4, 0);
        t += 4;
      };
      emit(WaveInstCategory::MSG);
      if (!single) emit(WaveInstCategory::IMMED);
      emit(WaveInstCategory::IMMED);
      emit(reverse ? WaveInstCategory::VALU : WaveInstCategory::SALU);
      emit(reverse ? WaveInstCategory::SALU : WaveInstCategory::VALU);
      emit(WaveInstCategory::IMMED);
      w.end_time = t;
      stitcher.stitch(w);
      EXPECT_EQ(info_count, 0);
      std::vector<uint64_t> expected =
          single ? (reverse ? std::vector<uint64_t>{0u, 4u, 12u, 8u, 16u}
                            : std::vector<uint64_t>{0u, 4u, 8u, 12u, 16u})
                 : (reverse ? std::vector<uint64_t>{0u, 0u, 4u, 12u, 8u, 16u}
                            : std::vector<uint64_t>{0u, 0u, 4u, 8u, 12u, 16u});
      ASSERT_EQ(w.instructions.size(), expected.size());
      for (size_t j = 0; j < expected.size(); ++j) {
        EXPECT_EQ(w.instructions[j].pc.code_object_id, 1u);
        EXPECT_EQ(w.instructions[j].pc.address, expected[j]);
        if (j > 0)
          EXPECT_GE(w.instructions[j].time, w.instructions[j - 1].time);
      }
    }
  }

  // (x) Reversed (VALU, s_waitcnt) right after a single-token gfx9
  //     s_barrier must run lookahead, preserve s_endpgm, keep records in
  //     chronological timestamp order, and report exact idle cycles.
  for (bool pair : {false, true}) {
    for (bool swap : {false, true}) {
      for (int gap : {0, 3, 11}) {
        SCOPED_TRACE((pair ? std::string("paired-") : std::string("single-")) +
                     (swap ? "swapped-" : "ordered-") + std::to_string(gap));
        auto svc = std::make_shared<InlineCodeSvc>();
        svc->code = {"s_barrier", "v_add_u32 v0, v1, v2", "s_waitcnt vmcnt(0)",
                     "s_endpgm"};
        int info_count = 0;
        auto info_cb = [](rocprofiler_thread_trace_decoder_record_type_t t,
                          void*, uint64_t, void* userdata) {
          if (t == ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO)
            ++(*static_cast<int*>(userdata));
          return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
        };
        Stitcher stitcher(svc, info_cb, &info_count);
        stitcher.setgfxip(9);
        WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
        w.bIsComplete = true;
        int t = 0;
        auto emit = [&](WaveInstCategory cat) {
          w.instructions.emplace_back(t, cat, 4, 0);
          t += 4;
        };
        emit(WaveInstCategory::MSG);
        if (pair) emit(WaveInstCategory::IMMED);
        t += gap;
        emit(swap ? WaveInstCategory::IMMED : WaveInstCategory::VALU);
        emit(swap ? WaveInstCategory::VALU : WaveInstCategory::IMMED);
        emit(WaveInstCategory::IMMED);
        w.end_time = t;
        stitcher.stitch(w);
        EXPECT_EQ(info_count, 0);
        std::vector<uint64_t> expected =
            pair ? (swap ? std::vector<uint64_t>{0u, 0u, 8u, 4u, 12u}
                         : std::vector<uint64_t>{0u, 0u, 4u, 8u, 12u})
                 : (swap ? std::vector<uint64_t>{0u, 8u, 4u, 12u}
                         : std::vector<uint64_t>{0u, 4u, 8u, 12u});
        ASSERT_EQ(w.instructions.size(), expected.size());
        for (size_t j = 0; j < expected.size(); ++j) {
          EXPECT_EQ(w.instructions[j].pc.code_object_id, 1u);
          EXPECT_EQ(w.instructions[j].pc.address, expected[j]);
          if (j > 0)
            EXPECT_GE(w.instructions[j].time, w.instructions[j - 1].time);
        }
        InstProfile prof(InstProfileKind::Static, AggregateScope::All, false);
        prof.add_wave(w, 0, [](const auto&) { return InstKind{}; });
        auto groups = std::move(prof).groups();
        ASSERT_EQ(groups.size(), 1u);
        EXPECT_DOUBLE_EQ(groups[0].summary.avg_idle, static_cast<double>(gap));
      }
    }
  }

  // (y-gfx9) Partial gfx9 barrier chain tails.
  for (int nbar : {1, 2, 6}) {
    for (int mode : {0, 1, 2}) {
      const bool complete = (mode == 2);
      const bool wnf = (mode == 1);
      auto svc = std::make_shared<InlineCodeSvc>();
      svc->code = {"s_barrier", "s_waitcnt vmcnt(0)"};
      for (int i = 0; i < nbar; ++i) svc->code.push_back("s_barrier");
      svc->code.push_back("s_endpgm");
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(9);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
      w.bIsComplete = complete;
      int t = 0;
      auto emit = [&](WaveInstCategory cat) {
        w.instructions.emplace_back(t, cat, 4, 0);
        t += 4;
      };
      emit(WaveInstCategory::MSG);
      emit(WaveInstCategory::IMMED);
      emit(WaveInstCategory::MSG);
      if (complete) {
        for (int i = 1; i < nbar; ++i) emit(WaveInstCategory::IMMED);
        emit(WaveInstCategory::IMMED);
      } else if (wnf) {
        emit(WaveInstCategory::WAVE_NOT_FINISHED);
      }
      w.end_time = t;
      stitcher.stitch(w);
      const size_t attributed =
          complete ? svc->code.size() : static_cast<size_t>(3);
      ASSERT_EQ(w.instructions.size(), attributed + (wnf ? 1u : 0u));
      for (size_t j = 0; j < attributed; ++j) {
        EXPECT_EQ(w.instructions[j].pc.code_object_id, 1u);
        EXPECT_EQ(w.instructions[j].pc.address, 4u * j);
      }
      if (wnf) {
        EXPECT_EQ(w.instructions.back().pc.code_object_id, 0u);
        EXPECT_EQ(w.instructions.back().pc.address, 0u);
      }
    }
  }
  // (ab) Swapped gfx9 instruction pair ending on direct s_call_b64 (both
  //      single-barrier and multi-barrier-chain boundary) must follow the
  //      call target in lookahead and admit the 1-token swap displacement.
  {
    struct Case {
      const char* isa;
      const char* toks;
      std::vector<uint64_t> expected_dwords;
    };
    const Case cases[] = {
        {"ibivcsve", "imisvvm", {0, 1, 2, 4, 3, 6, 7}},
        {"ibbbicsve", "imimsivm", {0, 1, 2, 3, 5, 4, 7, 8}},
    };
    for (const auto& c : cases) {
      for (int anchor_mode : {0, 1, 2}) {
        auto svc = std::make_shared<InlineCodeSvc>();
        for (const char* p = c.isa; *p; ++p) {
          switch (*p) {
            case 'i':
              svc->code.push_back("s_nop 0");
              break;
            case 'b':
              svc->code.push_back("s_barrier");
              break;
            case 'v':
              svc->code.push_back("v_nop");
              break;
            case 'c':
              svc->code.push_back("s_call_b64 s[0:1], 1");
              break;
            case 's':
              svc->code.push_back("s_mov_b32 s0, 0");
              break;
            case 'e':
              svc->code.push_back("s_endpgm");
              break;
          }
        }
        int infos = 0;
        auto cb = [](rocprofiler_thread_trace_decoder_record_type_t t, void*,
                     uint64_t, void* u) {
          if (t == ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO)
            ++(*static_cast<int*>(u));
          return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
        };
        Stitcher stitcher(svc, cb, &infos);
        stitcher.setgfxip(9);
        WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
        w.bIsComplete = true;
        int t = 0;
        for (const char* p = c.toks; *p; ++p) {
          WaveInstCategory cat = WaveInstCategory::IMMED;
          if (*p == 'm')
            cat = WaveInstCategory::MSG;
          else if (*p == 'v')
            cat = WaveInstCategory::VALU;
          else if (*p == 's')
            cat = WaveInstCategory::SALU;
          w.instructions.emplace_back(t, cat, 4, 0);
          t += 4;
        }
        if (anchor_mode == 1) {
          w.pc_infos.push_back({1u, {4u * c.expected_dwords[1], 1}});
        } else if (anchor_mode == 2) {
          w.pc_infos.push_back(
              {w.instructions.size() - 1, {4u * c.expected_dwords.back(), 1}});
        }
        w.end_time = t;
        stitcher.stitch(w);
        EXPECT_EQ(infos, 0);
        ASSERT_EQ(w.instructions.size(), c.expected_dwords.size());
        for (size_t k = 0; k < c.expected_dwords.size(); ++k) {
          EXPECT_EQ(w.instructions[k].pc.code_object_id, 1u);
          EXPECT_EQ(w.instructions[k].pc.address, 4u * c.expected_dwords[k]);
        }
      }
    }
  }

  // Ambiguous gfx9 barrier pairing (3 consecutive s_barrier + s_endpgm with
  // MSG, IMMED, MSG, IMMED, IMMED): unanchored run emits an ambiguity warning,
  // while anchoring token 1 at 0x0 or 0x4 resolves timing without warning.
  {
    auto run_bbbe = [&](int anchor_idx, uint64_t anchor_pc) {
      struct AmbigRec {
        size_t groups = 0;
        std::vector<uint64_t> last_pcs;
      } rec;
      auto on_ambig = [](const rocprofiler_thread_trace_decoder_pc_t* pcs,
                         size_t count, void* u) {
        auto& r = *static_cast<AmbigRec*>(u);
        ++r.groups;
        r.last_pcs.clear();
        for (size_t i = 0; i < count; ++i) r.last_pcs.push_back(pcs[i].address);
      };
      auto svc = std::make_shared<InlineCodeSvc>();
      svc->code = {"s_barrier", "s_barrier", "s_barrier", "s_endpgm"};
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(9);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
      w.bIsComplete = true;
      int t = 0;
      for (auto cat : {WaveInstCategory::MSG, WaveInstCategory::IMMED,
                       WaveInstCategory::MSG, WaveInstCategory::IMMED,
                       WaveInstCategory::IMMED}) {
        w.instructions.emplace_back(t, cat, 4, 0);
        t += 4;
      }
      if (anchor_idx >= 0)
        w.pc_infos.emplace_back(anchor_idx, pcinfo_t{anchor_pc, 1});
      w.end_time = t;
      auto prev = my_rocperf_tool_set_stitch_estimated_wait_observer(
          {nullptr, on_ambig, &rec});
      stitcher.stitch(w);
      my_rocperf_tool_set_stitch_estimated_wait_observer(prev);
      return std::make_pair(std::move(w), std::move(rec));
    };
    auto [w_unanchored, rec_unanchored] = run_bbbe(-1, 0);
    EXPECT_EQ(rec_unanchored.groups, 1u);
    EXPECT_EQ(rec_unanchored.last_pcs, (std::vector<uint64_t>{0u, 4u, 8u}));
    ASSERT_EQ(w_unanchored.instructions.size(), 5u);
    EXPECT_EQ(w_unanchored.instructions[0].pc.address, 0u);
    EXPECT_EQ(w_unanchored.instructions[1].pc.address, 0u);
    EXPECT_EQ(w_unanchored.instructions[4].pc.address, 12u);

    auto [w_anc0, rec_anc0] = run_bbbe(1, 0u);
    EXPECT_EQ(rec_anc0.groups, 0u);
    EXPECT_EQ(w_anc0.instructions[0].pc.address, 0u);
    EXPECT_EQ(w_anc0.instructions[1].pc.address, 0u);
    EXPECT_EQ(w_anc0.instructions[2].pc.address, 4u);
    EXPECT_EQ(w_anc0.instructions[3].pc.address, 8u);
    EXPECT_EQ(w_anc0.instructions[4].pc.address, 12u);

    auto [w_anc4, rec_anc4] = run_bbbe(1, 4u);
    EXPECT_EQ(rec_anc4.groups, 0u);
    EXPECT_EQ(w_anc4.instructions[0].pc.address, 0u);
    EXPECT_EQ(w_anc4.instructions[1].pc.address, 4u);
    EXPECT_EQ(w_anc4.instructions[2].pc.address, 8u);
    EXPECT_EQ(w_anc4.instructions[3].pc.address, 8u);
    EXPECT_EQ(w_anc4.instructions[4].pc.address, 12u);
  }

  // Ambiguous gfx9 barrier pairing across an intervening swapped s_nop/v_nop
  // pair (s_barrier; s_nop 0; v_nop; s_barrier; s_barrier; s_endpgm) must warn
  // when unanchored and stay silent when anchored at 0x4 or 0x0.
  {
    auto run_split = [&](int anchor_idx, uint64_t anchor_pc) {
      struct AmbigRec {
        size_t groups = 0;
        std::vector<uint64_t> last_pcs;
      } rec;
      auto on_ambig = [](const rocprofiler_thread_trace_decoder_pc_t* pcs,
                         size_t count, void* u) {
        auto& r = *static_cast<AmbigRec*>(u);
        ++r.groups;
        r.last_pcs.assign(count, 0);
        for (size_t i = 0; i < count; ++i) r.last_pcs[i] = pcs[i].address;
      };
      auto svc = std::make_shared<InlineCodeSvc>();
      svc->code = {"s_barrier", "s_nop 0",   "v_nop",
                   "s_barrier", "s_barrier", "s_endpgm"};
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(9);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
      w.bIsComplete = true;
      int t = 0;
      for (auto cat : {WaveInstCategory::MSG, WaveInstCategory::IMMED,
                       WaveInstCategory::VALU, WaveInstCategory::IMMED,
                       WaveInstCategory::MSG, WaveInstCategory::IMMED,
                       WaveInstCategory::IMMED}) {
        w.instructions.emplace_back(t, cat, 4, 0);
        t += 4;
      }
      if (anchor_idx >= 0)
        w.pc_infos.emplace_back(anchor_idx, pcinfo_t{anchor_pc, 1});
      w.end_time = t;
      auto prev = my_rocperf_tool_set_stitch_estimated_wait_observer(
          {nullptr, on_ambig, &rec});
      stitcher.stitch(w);
      my_rocperf_tool_set_stitch_estimated_wait_observer(prev);
      return std::make_pair(std::move(w), std::move(rec));
    };
    auto [w_u, r_u] = run_split(-1, 0);
    EXPECT_EQ(r_u.groups, 1u);
    EXPECT_EQ(r_u.last_pcs, (std::vector<uint64_t>{0x0u, 0xcu, 0x10u}));
    ASSERT_EQ(w_u.instructions.size(), 7u);
    EXPECT_EQ(w_u.instructions[0].pc.address, 0x0u);
    EXPECT_EQ(w_u.instructions[1].pc.address, 0x0u);

    auto [w_a4, r_a4] = run_split(1, 0x4u);
    EXPECT_EQ(r_a4.groups, 0u);
    EXPECT_EQ(w_a4.instructions[0].pc.address, 0x0u);
    EXPECT_EQ(w_a4.instructions[1].pc.address, 0x4u);
    EXPECT_EQ(w_a4.instructions[4].pc.address, 0x10u);
    EXPECT_EQ(w_a4.instructions[5].pc.address, 0x10u);
  }

  // Fully observed ambiguous barrier prefix before an anchored v_nop must warn
  // identically on complete and incomplete waves cut off after that v_nop.
  for (bool complete : {true, false}) {
    for (int anchor_mode : {0, 1, 2}) {
      // 0: anchor v_nop at idx 4 (ambiguous); 1: anchor 0x4 at idx 1;
      // 2: anchor 0x0 at idx 1.
      struct AmbigRec {
        size_t groups = 0;
        std::vector<uint64_t> last_pcs;
      } rec;
      auto on_ambig = [](const rocprofiler_thread_trace_decoder_pc_t* pcs,
                         size_t count, void* u) {
        auto& r = *static_cast<AmbigRec*>(u);
        ++r.groups;
        r.last_pcs.assign(count, 0);
        for (size_t i = 0; i < count; ++i) r.last_pcs[i] = pcs[i].address;
      };
      auto svc = std::make_shared<InlineCodeSvc>();
      svc->code = {"s_barrier", "s_barrier", "s_barrier", "v_nop", "s_endpgm"};
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(9);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
      w.bIsComplete = complete;
      int t = 0;
      for (auto cat : {WaveInstCategory::MSG, WaveInstCategory::IMMED,
                       WaveInstCategory::MSG, WaveInstCategory::IMMED,
                       WaveInstCategory::VALU}) {
        w.instructions.emplace_back(t, cat, 4, 0);
        t += 4;
      }
      w.instructions.emplace_back(t,
                                  complete
                                      ? WaveInstCategory::IMMED
                                      : WaveInstCategory::WAVE_NOT_FINISHED,
                                  4, 0);
      t += 4;
      if (anchor_mode == 0)
        w.pc_infos.emplace_back(4u, pcinfo_t{12u, 1});
      else if (anchor_mode == 1)
        w.pc_infos.emplace_back(1u, pcinfo_t{4u, 1});
      else
        w.pc_infos.emplace_back(1u, pcinfo_t{0u, 1});
      w.end_time = t;
      auto prev = my_rocperf_tool_set_stitch_estimated_wait_observer(
          {nullptr, on_ambig, &rec});
      stitcher.stitch(w);
      my_rocperf_tool_set_stitch_estimated_wait_observer(prev);
      if (anchor_mode == 0) {
        EXPECT_EQ(rec.groups, 1u);
        EXPECT_EQ(rec.last_pcs, (std::vector<uint64_t>{0u, 4u, 8u}));
      } else {
        EXPECT_EQ(rec.groups, 0u);
      }
    }
  }

  // Independent ambiguous barrier groups on both sides of a conditional branch
  // must both emit ambiguity warnings without requiring an anchor at the
  // branch, and a uniquely timed barrier after a non-swappable v_nop must be
  // excluded from the preceding group's warning.
  {
    struct AmbigRec {
      std::vector<std::vector<uint64_t>> groups;
    };
    auto on_ambig = [](const rocprofiler_thread_trace_decoder_pc_t* pcs,
                       size_t count, void* u) {
      auto& r = *static_cast<AmbigRec*>(u);
      std::vector<uint64_t> g;
      for (size_t i = 0; i < count; ++i) g.push_back(pcs[i].address);
      r.groups.push_back(std::move(g));
    };

    // Both sides of conditional branch.
    {
      auto svc = std::make_shared<InlineCodeSvc>();
      svc->code = {"s_barrier", "s_barrier", "s_barrier", "s_cbranch_scc1 1",
                   "s_barrier", "s_barrier", "s_barrier", "s_endpgm"};
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(9);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
      w.bIsComplete = true;
      int t = 0;
      for (auto cat : {WaveInstCategory::MSG, WaveInstCategory::IMMED,
                       WaveInstCategory::MSG, WaveInstCategory::IMMED,
                       WaveInstCategory::NEXT, WaveInstCategory::MSG,
                       WaveInstCategory::IMMED, WaveInstCategory::MSG,
                       WaveInstCategory::IMMED, WaveInstCategory::IMMED}) {
        w.instructions.emplace_back(t, cat, 4, 0);
        t += 4;
      }
      w.end_time = t;
      AmbigRec rec;
      auto prev = my_rocperf_tool_set_stitch_estimated_wait_observer(
          {nullptr, on_ambig, &rec});
      stitcher.stitch(w);
      my_rocperf_tool_set_stitch_estimated_wait_observer(prev);
      ASSERT_EQ(rec.groups.size(), 2u);
      EXPECT_EQ(rec.groups[0], (std::vector<uint64_t>{0x0u, 0x4u, 0x8u}));
      EXPECT_EQ(rec.groups[1], (std::vector<uint64_t>{0x10u, 0x14u, 0x18u}));
    }

    // Uniquely timed barrier after non-swappable v_nop excluded from warning.
    {
      auto svc = std::make_shared<InlineCodeSvc>();
      svc->code = {"s_barrier", "s_barrier", "s_barrier", "v_nop",
                   "s_barrier", "v_nop",     "s_endpgm"};
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(9);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
      w.bIsComplete = true;
      int t = 0;
      for (auto cat : {WaveInstCategory::MSG, WaveInstCategory::IMMED,
                       WaveInstCategory::MSG, WaveInstCategory::IMMED,
                       WaveInstCategory::VALU, WaveInstCategory::MSG,
                       WaveInstCategory::VALU, WaveInstCategory::IMMED}) {
        w.instructions.emplace_back(t, cat, 4, 0);
        t += 4;
      }
      w.end_time = t;
      AmbigRec rec;
      auto prev = my_rocperf_tool_set_stitch_estimated_wait_observer(
          {nullptr, on_ambig, &rec});
      stitcher.stitch(w);
      my_rocperf_tool_set_stitch_estimated_wait_observer(prev);
      ASSERT_EQ(rec.groups.size(), 1u);
      EXPECT_EQ(rec.groups[0], (std::vector<uint64_t>{0x0u, 0x4u, 0x8u}));
    }
  }
}

TEST_F(LoadIssueStallTest, Gfx12BarrierWaitExclusionAndLookahead) {
  for (int entry : {0, 1, 2}) {
    for (bool sent : {false, true}) {
      SCOPED_TRACE(std::to_string(entry) + "_" + (sent ? "sent" : "omitted"));
      auto bw =
          run_native("gfx1200_barwait", 12, [entry, sent](WaveDataInternal& w) {
            w.exclude_barrier_wait = true;
            w.bIsComplete = true;
            w.begin_time = 0;
            if (entry == 0) {
              w.pc_infos = {{0, {0x04u, 1}}};
              w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
              if (sent)
                w.instructions.emplace_back(5, WaveInstCategory::IMMED, 7, 6);
            } else if (entry == 1) {
              w.pc_infos = {{0, {0x00u, 1}}, {1, {0x08u, 1}}};
              w.instructions.emplace_back(4, WaveInstCategory::SALU, 1, 0);
              if (sent)
                w.instructions.emplace_back(5, WaveInstCategory::IMMED, 7, 6);
            } else {
              w.pc_infos = {{0, {0x08u, 1}}};
              if (sent)
                w.instructions.emplace_back(11, WaveInstCategory::IMMED, 1, 0);
            }
            w.instructions.emplace_back(18, WaveInstCategory::VALU, 1, 0);
            w.instructions.emplace_back(19, WaveInstCategory::MSG, 3, 0);
          });
      EXPECT_EQ(bw.exit_code, 0) << bw.err;
      EXPECT_EQ(bw.err.find("Stitch Incomplete"), std::string::npos) << bw.err;
      const std::string wait_stats =
          sent
              ? (entry == 2 ? "\"dur\":1,\"stall\":0" : "\"dur\":7,\"stall\":6")
              : (entry == 2 ? "\"dur\":18,\"stall\":0"
                            : "\"dur\":13,\"stall\":0");
      EXPECT_NE(bw.out.find("\"addr\":\"0x8\",\"inst\":\"s_barrier_wait "
                            "0xffff\",\"n\":1,\"exec_waves\":1," +
                            wait_stats),
                std::string::npos)
          << bw.out;
      EXPECT_NE(bw.out.find("\"addr\":\"0xc\",\"inst\":\"v_nop\",\"n\":1,"
                            "\"exec_waves\":1,\"dur\":1,\"stall\":0"),
                std::string::npos)
          << bw.out;
      EXPECT_NE(bw.out.find("\"addr\":\"0x10\",\"inst\":\"s_endpgm\",\"n\":1,"
                            "\"exec_waves\":1,\"dur\":3,\"stall\":0"),
                std::string::npos)
          << bw.out;
    }
  }

  // (b) Padding s_nop after s_endpgm must not trick barrier-wait lookahead
  //     into excluding a recorded IMMED wait token (4 instructions, dur 7 /
  //     stall 6 on s_barrier_wait, no unreachable 0x10 row).
  auto padded_bw =
      run_native("gfx1200_barwait_padded", 12, [](WaveDataInternal& w) {
        w.exclude_barrier_wait = true;
        w.bIsComplete = true;
        w.begin_time = 0;
        w.pc_infos = {{0, {0x00u, 1}}};
        w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
        w.instructions.emplace_back(5, WaveInstCategory::IMMED, 7, 6);
        w.instructions.emplace_back(12, WaveInstCategory::IMMED, 2, 1);
        w.instructions.emplace_back(14, WaveInstCategory::MSG, 3, 0);
      });
  EXPECT_EQ(padded_bw.exit_code, 0) << padded_bw.err;
  EXPECT_NE(padded_bw.err.find("[summary] 1 trace(s), 1 waves, 4 instructions"),
            std::string::npos)
      << padded_bw.err;
  EXPECT_NE(padded_bw.out.find("\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                               "0xffff\",\"n\":1,\"exec_waves\":1,"
                               "\"dur\":7,\"stall\":6"),
            std::string::npos)
      << padded_bw.out;
  EXPECT_EQ(padded_bw.out.find("\"addr\":\"0x10\""), std::string::npos)
      << padded_bw.out;

  // (c) Consecutive excluded s_barrier_wait 0 (0x4) and s_barrier_wait 1
  //     (0x8) before v_nop must retain both distinct PCs (5 instructions,
  //     combined 13-cycle wait and 18-cycle wave).
  auto dual_bw =
      run_native("gfx1200_barwait_dual", 12, [](WaveDataInternal& w) {
        w.exclude_barrier_wait = true;
        w.bIsComplete = true;
        w.begin_time = 0;
        w.pc_infos = {{0, {0x00u, 1}}};
        w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
        w.instructions.emplace_back(18, WaveInstCategory::VALU, 1, 0);
        w.instructions.emplace_back(19, WaveInstCategory::MSG, 3, 0);
      });
  EXPECT_EQ(dual_bw.exit_code, 0) << dual_bw.err;
  EXPECT_NE(dual_bw.err.find("[summary] 1 trace(s), 1 waves, 5 instructions"),
            std::string::npos)
      << dual_bw.err;
  EXPECT_NE(dual_bw.out.find("\"addr\":\"0x4\",\"inst\":\"s_barrier_wait 0\""),
            std::string::npos)
      << dual_bw.out;
  EXPECT_NE(dual_bw.out.find("\"addr\":\"0x8\",\"inst\":\"s_barrier_wait 1\""),
            std::string::npos)
      << dual_bw.out;
  EXPECT_NE(dual_bw.out.find("\"avg_dur\":18.00"), std::string::npos)
      << dual_bw.out;

  // (d) Two waves sharing one Stitcher with opposite barrier-wait emission
  //     (first_sent=0 vs first_sent=1) must both decode 8 instructions and
  //     20 combined wait cycles independently of wave order.
  for (bool first_sent : {false, true}) {
    SCOPED_TRACE(first_sent ? "first_sent_1" : "first_sent_0");
    auto dir = root_ / ("native_barwait_two_waves_" +
                        std::to_string(first_sent ? 1 : 0));
    fs::remove_all(dir);
    fs::create_directories(dir);
    fs::copy_file(fixture_code_object_path("gfx1200_barwait"),
                  dir / "run_gfx1200_code_object_id_1.out");
    std::ofstream(dir / "run_1_shader_engine_0_1.att", std::ios::binary)
        << "ok";
    std::string out, err;
    CliRunOptions opts;
    opts.jobs = 1;
    opts.stdout_sink = [&](std::string_view s) { out += s; };
    opts.stderr_sink = [&](std::string_view s) { err += s; };
    opts.flush_stdout = [] {};
    opts.decode_fn = [first_sent](
                         rocprof_trace_decoder_se_data_callback_t,
                         rocprof_trace_decoder_trace_callback_t trace_cb,
                         rocprof_trace_decoder_isa_callback_t isa_cb,
                         void* userdata) {
      return stitch_native_waves(
          trace_cb, isa_cb, userdata, 12, [first_sent](Stitcher& stitcher) {
            for (int idx = 0; idx < 2; ++idx) {
              const bool sent = (idx == 0) ? first_sent : !first_sent;
              WaveDataInternal w(0, 0, idx, 0, {0x04u, 1}, true);
              w.bIsComplete = true;
              w.begin_time = 0;
              w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
              if (sent)
                w.instructions.emplace_back(5, WaveInstCategory::IMMED, 7, 6);
              w.instructions.emplace_back(18, WaveInstCategory::VALU, 1, 0);
              w.instructions.emplace_back(19, WaveInstCategory::MSG, 3, 0);
              stitcher.stitch(w);
            }
          });
    };
    int rc = run_cli(dir.string(), static_json_config(), static_inst_options(),
                     opts);
    fs::remove_all(dir);
    EXPECT_EQ(rc, 0) << err;
    EXPECT_NE(err.find("[summary] 1 trace(s), 2 waves, 8 instructions"),
              std::string::npos)
        << err;
    EXPECT_NE(out.find("\"addr\":\"0x8\",\"inst\":\"s_barrier_wait "
                       "0xffff\",\"n\":2,\"exec_waves\":2,\"dur\":20,"
                       "\"stall\":6"),
              std::string::npos)
        << out;
  }

  // (e) An explicit PC anchor for the s_nop at 0x8 right after a recorded
  //     s_barrier_wait must constrain lookahead so s_barrier_wait keeps its
  //     recorded 7-cycle / 6-stall token (4 instructions, not 5).
  auto anchored_after_wait =
      run_native("gfx1200_barwait_padded", 12, [](WaveDataInternal& w) {
        w.exclude_barrier_wait = true;
        w.bIsComplete = true;
        w.begin_time = 0;
        w.pc_infos = {{0, {0x00u, 1}}, {2, {0x08u, 1}}};
        w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
        w.instructions.emplace_back(5, WaveInstCategory::IMMED, 7, 6);
        w.instructions.emplace_back(12, WaveInstCategory::IMMED, 2, 1);
        w.instructions.emplace_back(14, WaveInstCategory::MSG, 3, 0);
      });
  EXPECT_EQ(anchored_after_wait.exit_code, 0) << anchored_after_wait.err;
  EXPECT_NE(anchored_after_wait.err.find(
                "[summary] 1 trace(s), 1 waves, 4 instructions"),
            std::string::npos)
      << anchored_after_wait.err;
  EXPECT_NE(anchored_after_wait.out.find(
                "\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                "0xffff\",\"n\":1,\"exec_waves\":1,\"dur\":7,\"stall\":6"),
            std::string::npos)
      << anchored_after_wait.out;

  // (f) Overlapping LDS (5..9) and stalled scalar (6..12, stall=5) around an
  //     omitted gfx12 s_barrier_wait must synthesize a 0-duration wait rather
  //     than a negative duration that fails --verify_trace_duration=error.
  auto overlapping_wait =
      run_native("gfx1200_store_wait", 12, [](WaveDataInternal& w) {
        w.exclude_barrier_wait = true;
        w.bIsComplete = true;
        w.begin_time = 0;
        w.pc_infos = {{0, {0x00u, 1}}};
        w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
        w.instructions.emplace_back(5, WaveInstCategory::LDS, 4, 0);
        w.instructions.emplace_back(6, WaveInstCategory::SALU, 6, 5);
        w.instructions.emplace_back(12, WaveInstCategory::MSG, 3, 0);
      });
  EXPECT_EQ(overlapping_wait.exit_code, 0) << overlapping_wait.err;
  EXPECT_NE(overlapping_wait.out.find(
                "\"addr\":\"0xc\",\"inst\":\"s_barrier_wait "
                "0xffff\",\"n\":1,\"exec_waves\":1,\"dur\":0,\"stall\":0"),
            std::string::npos)
      << overlapping_wait.out;
  EXPECT_NE(overlapping_wait.out.find("\"addr\":\"0x10\",\"inst\":\"s_mov_b32 "
                                      "s0, 0\",\"n\":1,\"exec_waves\":1,"
                                      "\"dur\":6,\"stall\":5"),
            std::string::npos)
      << overlapping_wait.out;

  // (g) Consecutive omitted s_barrier_wait 0 (0x4) and s_barrier_wait 1 (0x8)
  //     preceding abutting s_nop (0xc, time=5, dur=13, stall=12) must omit
  //     both waits (0-duration each) and preserve s_nop's exact measured
  //     issue/completion timing (dur=13, stall=12, issue=1, rel_issue=13).
  auto chain_wait =
      run_native("gfx1200_barwait_chain", 12, [](WaveDataInternal& w) {
        w.exclude_barrier_wait = true;
        w.bIsComplete = true;
        w.begin_time = 0;
        w.pc_infos = {{0, {0x00u, 1}}};
        w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
        w.instructions.emplace_back(5, WaveInstCategory::IMMED, 13, 12);
        w.instructions.emplace_back(20, WaveInstCategory::VALU, 1, 0);
        w.instructions.emplace_back(21, WaveInstCategory::MSG, 3, 0);
      });
  EXPECT_EQ(chain_wait.exit_code, 0) << chain_wait.err;
  EXPECT_NE(
      chain_wait.err.find("[summary] 1 trace(s), 1 waves, 6 instructions"),
      std::string::npos)
      << chain_wait.err;
  EXPECT_NE(chain_wait.out.find("\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                                "0\",\"n\":1,\"exec_waves\":1,\"dur\":0,"
                                "\"stall\":0"),
            std::string::npos)
      << chain_wait.out;
  EXPECT_NE(chain_wait.out.find("\"addr\":\"0x8\",\"inst\":\"s_barrier_wait "
                                "1\",\"n\":1,\"exec_waves\":1,\"dur\":0,"
                                "\"stall\":0"),
            std::string::npos)
      << chain_wait.out;
  EXPECT_NE(chain_wait.out.find("\"addr\":\"0xc\",\"inst\":\"s_nop "
                                "0\",\"n\":1,\"exec_waves\":1,\"dur\":13,"
                                "\"stall\":12,\"idle\":0,\"issue\":1,"
                                "\"rel_issue\":13"),
            std::string::npos)
      << chain_wait.out;

  // (h) A long scalar suffix (24 s_nop instructions before s_endpgm) must
  //     not accept omitted-wait alignment via an arbitrary search-depth cap:
  //     both recorded (with or without a distant explicit anchor) and omitted
  //     waits must stitch all 27 instructions cleanly.
  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    const bool sent = (mode != 0);
    const bool distant_anchor = (mode == 2);
    auto long_wait =
        run_native("gfx1200_barwait_long", 12, [&](WaveDataInternal& w) {
          w.exclude_barrier_wait = true;
          w.bIsComplete = true;
          w.begin_time = 0;
          w.pc_infos = {{0, {0x00u, 1}}};
          if (distant_anchor) w.pc_infos.push_back({20, {0x50u, 1}});
          w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
          if (sent)
            w.instructions.emplace_back(5, WaveInstCategory::IMMED, 7, 6);
          int64_t t = 13;
          for (int k = 0; k < 24; ++k, t += 2)
            w.instructions.emplace_back(t, WaveInstCategory::IMMED, 1, 0);
          w.instructions.emplace_back(t, WaveInstCategory::MSG, 3, 0);
        });
    EXPECT_EQ(long_wait.exit_code, 0) << long_wait.err;
    EXPECT_EQ(long_wait.err.find("Stitch Incomplete"), std::string::npos)
        << long_wait.err;
    EXPECT_NE(
        long_wait.err.find("[summary] 1 trace(s), 1 waves, 27 instructions"),
        std::string::npos)
        << long_wait.err;
    if (sent) {
      EXPECT_NE(long_wait.out.find(
                    "\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                    "0xffff\",\"n\":1,\"exec_waves\":1,\"dur\":7,\"stall\":6"),
                std::string::npos)
          << long_wait.out;
    } else {
      EXPECT_NE(long_wait.out.find("\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                                   "0xffff\",\"n\":1,\"exec_waves\":1"),
                std::string::npos)
          << long_wait.out;
    }
  }

  // (i) Lookahead after an omitted s_barrier_wait must follow the explicit
  //     NEW_PC target of an indirect transfer (s_setpc_b64 at 0xc jumping to
  //     0x14 vs falling through to 0x10), keeping all 5 instructions and
  //     s_nop 0x8's measured 13-cycle / 12-stall timing.
  for (bool take : {false, true}) {
    SCOPED_TRACE(take ? "setpc-taken" : "setpc-fallthrough");
    auto setpc_wait =
        run_native("gfx1200_barwait_setpc", 12, [&](WaveDataInternal& w) {
          w.exclude_barrier_wait = true;
          w.bIsComplete = true;
          w.begin_time = 0;
          w.pc_infos = {{0, {0x00u, 1}}, {3, {take ? 0x14u : 0x10u, 1}}};
          w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
          w.instructions.emplace_back(5, WaveInstCategory::IMMED, 13, 12);
          w.instructions.emplace_back(20, WaveInstCategory::SALU, 1, 0);
          w.instructions.emplace_back(21, WaveInstCategory::MSG, 3, 0);
        });
    EXPECT_EQ(setpc_wait.exit_code, 0) << setpc_wait.err;
    EXPECT_EQ(setpc_wait.err.find("Stitch Incomplete"), std::string::npos)
        << setpc_wait.err;
    EXPECT_NE(
        setpc_wait.err.find("[summary] 1 trace(s), 1 waves, 5 instructions"),
        std::string::npos)
        << setpc_wait.err;
    EXPECT_NE(setpc_wait.out.find("\"addr\":\"0x8\",\"inst\":\"s_nop "
                                  "0\",\"n\":1,\"exec_waves\":1,\"dur\":13,"
                                  "\"stall\":12,\"idle\":0,\"issue\":1,"
                                  "\"rel_issue\":13"),
              std::string::npos)
        << setpc_wait.out;
    EXPECT_NE(
        setpc_wait.out.find(take ? "\"addr\":\"0x14\",\"inst\":\"s_endpgm\""
                                 : "\"addr\":\"0x10\",\"inst\":\"s_endpgm\""),
        std::string::npos)
        << setpc_wait.out;
  }

  // (j) Repeated omitted s_barrier_wait inside a loop (2000 iterations) must
  //     reuse wave-scoped lookahead memoization instead of rescanning the
  //     tail quadratically, stitching all 3*N+2 = 6002 instructions cleanly.
  {
    constexpr int kIters = 2000;
    auto loop_wait =
        run_native("gfx1200_barwait_loop", 12, [](WaveDataInternal& w) {
          w.exclude_barrier_wait = true;
          w.bIsComplete = true;
          w.begin_time = 0;
          w.pc_infos = {{0, {0x00u, 1}}};
          w.instructions.emplace_back(1, WaveInstCategory::IMMED, 1, 0);
          for (int i = 1; i <= kIters; ++i) {
            w.instructions.emplace_back(3 * i, WaveInstCategory::IMMED, 1, 0);
            w.instructions.emplace_back(
                3 * i + 1,
                i < kIters ? WaveInstCategory::JUMP : WaveInstCategory::NEXT, 1,
                0);
          }
          w.instructions.emplace_back(kIters * 3 + 2, WaveInstCategory::MSG, 1,
                                      0);
        });
    EXPECT_EQ(loop_wait.exit_code, 0) << loop_wait.err;
    EXPECT_EQ(loop_wait.err.find("Stitch Incomplete"), std::string::npos)
        << loop_wait.err;
    EXPECT_NE(
        loop_wait.err.find("[summary] 1 trace(s), 1 waves, 6002 instructions"),
        std::string::npos)
        << loop_wait.err;
    // Wave-scoped memoization bounds total lookahead steps linearly (~O(N))
    // rather than rescanning the tail quadratically (~O(N^2) = ~6M steps).
    EXPECT_LE(my_rocperf_tool_last_stitch_wait_lookahead_steps(),
              static_cast<uint64_t>(8 * kIters + 64));
  }

  // (k) A recorded s_barrier_wait followed by FLAT, FLAT, VMEM, s_endpgm
  //     must not stop lookahead early on the two-category (FLAT -> VMEM)
  //     heuristic: recorded mode keeps all 6 PCs with wait dur=7/stall=6 and
  //     zero memory stalls, while omitted mode keeps wait dur=10/stall=0.
  for (bool recorded : {false, true}) {
    SCOPED_TRACE(recorded ? "flat-vmem-recorded" : "flat-vmem-omitted");
    auto flat_vmem =
        run_native("gfx1200_barwait_flat_vmem", 12, [&](WaveDataInternal& w) {
          w.exclude_barrier_wait = true;
          w.bIsComplete = true;
          w.begin_time = 0;
          w.pc_infos = {{0, {0x00u, 1}}};
          w.instructions.emplace_back(2, WaveInstCategory::IMMED, 1, 0);
          if (recorded)
            w.instructions.emplace_back(3, WaveInstCategory::IMMED, 7, 6);
          w.instructions.emplace_back(13, WaveInstCategory::FLAT, 2, 0);
          w.instructions.emplace_back(20, WaveInstCategory::FLAT, 2, 0);
          w.instructions.emplace_back(27, WaveInstCategory::VMEM, 1, 0);
          w.instructions.emplace_back(28, WaveInstCategory::MSG, 12, 0);
        });
    EXPECT_EQ(flat_vmem.exit_code, 0) << flat_vmem.err;
    EXPECT_EQ(flat_vmem.err.find("Stitch Incomplete"), std::string::npos)
        << flat_vmem.err;
    EXPECT_NE(
        flat_vmem.err.find("[summary] 1 trace(s), 1 waves, 6 instructions"),
        std::string::npos)
        << flat_vmem.err;
    if (recorded) {
      EXPECT_NE(flat_vmem.out.find(
                    "\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                    "0\",\"n\":1,\"exec_waves\":1,\"dur\":7,\"stall\":6"),
                std::string::npos)
          << flat_vmem.out;
    } else {
      EXPECT_NE(flat_vmem.out.find(
                    "\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                    "0\",\"n\":1,\"exec_waves\":1,\"dur\":10,\"stall\":0"),
                std::string::npos)
          << flat_vmem.out;
    }
    EXPECT_NE(flat_vmem.out.find("\"addr\":\"0x8\",\"inst\":\"flat_load_b32 "
                                 "v0, v[2:3]\",\"n\":1,\"exec_waves\":1,"
                                 "\"dur\":2,\"stall\":0"),
              std::string::npos)
        << flat_vmem.out;
    EXPECT_NE(flat_vmem.out.find("\"addr\":\"0x2c\",\"inst\":\"s_endpgm\""),
              std::string::npos)
        << flat_vmem.out;
  }

  // (l) Lookahead must not match a MESSAGE record (s_barrier_signal 1) to a
  //     non-message instruction (s_nop 1) or match IMMED to s_barrier_signal:
  //     both first=1 (wait 0 recorded, wait 1 omitted) and first=0 (wait 0
  //     omitted, wait 1 recorded) keep exact wait/signal/nop stalls.
  for (bool first : {false, true}) {
    SCOPED_TRACE(first ? "signal-first-recorded" : "signal-second-recorded");
    auto sig_wait =
        run_native("gfx1200_barwait_signal", 12, [&](WaveDataInternal& w) {
          w.exclude_barrier_wait = true;
          w.bIsComplete = true;
          w.begin_time = 0;
          w.pc_infos = {{0, {0x00u, 1}}};
          w.instructions.emplace_back(2, WaveInstCategory::IMMED, 1, 0);
          if (first)
            w.instructions.emplace_back(3, WaveInstCategory::IMMED, 7, 6);
          w.instructions.emplace_back(12, WaveInstCategory::MSG, 1, 0);
          w.instructions.emplace_back(13, WaveInstCategory::IMMED, 4, 3);
          if (!first)
            w.instructions.emplace_back(17, WaveInstCategory::IMMED, 3, 2);
          w.instructions.emplace_back(21, WaveInstCategory::VALU, 1, 0);
          w.instructions.emplace_back(22, WaveInstCategory::MSG, 12, 0);
        });
    EXPECT_EQ(sig_wait.exit_code, 0) << sig_wait.err;
    EXPECT_EQ(sig_wait.err.find("Stitch Incomplete"), std::string::npos)
        << sig_wait.err;
    EXPECT_NE(
        sig_wait.err.find("[summary] 1 trace(s), 1 waves, 7 instructions"),
        std::string::npos)
        << sig_wait.err;
    EXPECT_NE(sig_wait.out.find(
                  first ? "\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                          "0\",\"n\":1,\"exec_waves\":1,\"dur\":7,\"stall\":6"
                        : "\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                          "0\",\"n\":1,\"exec_waves\":1,\"dur\":9,\"stall\":0"),
              std::string::npos)
        << sig_wait.out;
    EXPECT_NE(sig_wait.out.find("\"addr\":\"0x8\",\"inst\":\"s_barrier_signal "
                                "1\",\"n\":1,\"exec_waves\":1,\"dur\":1,"
                                "\"stall\":0"),
              std::string::npos)
        << sig_wait.out;
    EXPECT_NE(sig_wait.out.find("\"addr\":\"0xc\",\"inst\":\"s_nop "
                                "1\",\"n\":1,\"exec_waves\":1,\"dur\":4,"
                                "\"stall\":3"),
              std::string::npos)
        << sig_wait.out;
    EXPECT_NE(sig_wait.out.find(
                  first ? "\"addr\":\"0x10\",\"inst\":\"s_barrier_wait "
                          "1\",\"n\":1,\"exec_waves\":1,\"dur\":4,\"stall\":0"
                        : "\"addr\":\"0x10\",\"inst\":\"s_barrier_wait "
                          "1\",\"n\":1,\"exec_waves\":1,\"dur\":3,\"stall\":2"),
              std::string::npos)
        << sig_wait.out;
  }

  // (t) Two consecutive gfx12 s_barrier_wait PCs (0x4, 0x8) with one
  //     unanchored (or first-wait-anchored) IMMED token are ambiguous and
  //     must emit an ambiguity warning naming both PCs, while anchors at
  //     0x8 (idx 1 or idx 2) resolve the stall deterministically without a
  //     warning.
  for (int anchor : {0, 4, 8, -8}) {
    SCOPED_TRACE(anchor);
    auto res = run_native("gfx1200_barwait_dual", 12, [&](WaveDataInternal& w) {
      w.exclude_barrier_wait = true;
      w.bIsComplete = true;
      w.begin_time = 0;
      w.pc_infos = {{0, {0x00u, 1}}};
      if (anchor != 0) {
        w.pc_infos.push_back({anchor < 0 ? 2u : 1u,
                              {static_cast<uint64_t>(std::abs(anchor)), 1}});
      }
      w.instructions.emplace_back(2, WaveInstCategory::IMMED, 1, 0);
      w.instructions.emplace_back(3, WaveInstCategory::IMMED, 18, 17);
      w.instructions.emplace_back(40, WaveInstCategory::VALU, 1, 0);
      w.instructions.emplace_back(41, WaveInstCategory::MSG, 7, 0);
    });
    EXPECT_EQ(res.exit_code, 0) << res.err;
    EXPECT_NE(res.err.find("[summary] 1 trace(s), 1 waves, 5 instructions"),
              std::string::npos)
        << res.err;
    if (anchor == 0 || anchor == 4) {
      EXPECT_NE(res.err.find("ambiguous"), std::string::npos) << res.err;
      EXPECT_NE(res.err.find("0x4"), std::string::npos) << res.err;
      EXPECT_NE(res.err.find("0x8"), std::string::npos) << res.err;
    } else {
      EXPECT_EQ(res.err.find("ambiguous"), std::string::npos) << res.err;
      EXPECT_NE(res.out.find(anchor == -8
                                 ? "\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                                   "0\",\"n\":1,\"exec_waves\":1,\"dur\":18,"
                                   "\"stall\":17"
                                 : "\"addr\":\"0x8\",\"inst\":\"s_barrier_wait "
                                   "1\",\"n\":1,\"exec_waves\":1,\"dur\":18,"
                                   "\"stall\":17"),
                std::string::npos)
          << res.out;
    }
  }

  // (v) Ambiguous gfx12 wait-diagnostic reporting must group each unanchored
  //     run once in O(N) PCs and stop at mid-chain explicit PC anchors
  //     without emitting overlapping suffix groups.
  {
    struct Gfx12AmbigSvc : ICodeServicer {
      std::vector<std::string> code;
      assemblyLine GetInstruction(pcinfo_t pc, int gfx) override {
        assemblyLine r;
        r.addr = pc;
        r.line = code.at(pc.address / 4);
        r.cat = Trie::inst_type(r.line, gfx);
        r.next = {pc.address + 4, pc.code_object_id};
        return r;
      }
    };
    auto noop_cb = [](rocprofiler_thread_trace_decoder_record_type_t, void*,
                      uint64_t, void*) {
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
    struct RecordedGroups {
      std::vector<std::vector<uint64_t>> groups;
      size_t total_pcs = 0;
    };
    auto on_ambig = [](const rocprofiler_thread_trace_decoder_pc_t* pcs,
                       size_t count, void* userdata) {
      auto& rec = *static_cast<RecordedGroups*>(userdata);
      rec.total_pcs += count;
      std::vector<uint64_t> addrs;
      addrs.reserve(count);
      for (size_t i = 0; i < count; ++i) addrs.push_back(pcs[i].address);
      rec.groups.push_back(std::move(addrs));
    };

    // Long unanchored run: 512 waits sharing 256 IMMED tokens -> 1 group,
    // 512 PCs (not 256 overlapping suffix groups / ~98k PCs).
    {
      constexpr int kWaits = 512;
      auto svc = std::make_shared<Gfx12AmbigSvc>();
      svc->code.push_back("s_nop 0");
      for (int k = 0; k < kWaits; ++k) svc->code.push_back("s_barrier_wait 0");
      svc->code.push_back("v_nop");
      svc->code.push_back("s_endpgm");
      Stitcher stitcher(svc, noop_cb, nullptr);
      stitcher.setgfxip(12);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
      w.bIsComplete = true;
      w.instructions.emplace_back(0, WaveInstCategory::IMMED, 1, 0);
      for (int k = 0; k < kWaits / 2; ++k) {
        w.instructions.emplace_back(4 * k + 4, WaveInstCategory::IMMED, 4, 3);
      }
      w.instructions.emplace_back(2 * kWaits + 4, WaveInstCategory::VALU, 1, 0);
      w.instructions.emplace_back(2 * kWaits + 8, WaveInstCategory::MSG, 4, 0);
      w.end_time = 2 * kWaits + 12;
      RecordedGroups rec;
      auto prev = my_rocperf_tool_set_stitch_estimated_wait_observer(
          {nullptr, on_ambig, &rec});
      stitcher.stitch(w);
      my_rocperf_tool_set_stitch_estimated_wait_observer(prev);
      ASSERT_EQ(w.instructions.size(), svc->code.size());
      for (size_t k = 0; k < w.instructions.size(); ++k) {
        EXPECT_EQ(w.instructions[k].pc.address, 4u * k);
      }
      EXPECT_EQ(rec.groups.size(), 1u);
      EXPECT_EQ(rec.total_pcs, static_cast<size_t>(kWaits));
    }

    // Mid-chain anchor at 0xc splits [0x4, 0x8] from [0xc, 0x10].
    for (bool resolve_second_half : {false, true}) {
      SCOPED_TRACE(resolve_second_half ? "anchor-resolves-second-half"
                                       : "anchor-splits-two-groups");
      auto svc = std::make_shared<Gfx12AmbigSvc>();
      svc->code = {"s_nop 0",          "s_barrier_wait 0", "s_barrier_wait 1",
                   "s_barrier_wait 2", "s_barrier_wait 3", "v_nop",
                   "s_endpgm"};
      Stitcher stitcher(svc, noop_cb, nullptr);
      stitcher.setgfxip(12);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
      w.bIsComplete = true;
      w.instructions.emplace_back(0, WaveInstCategory::IMMED, 1, 0);
      w.instructions.emplace_back(4, WaveInstCategory::IMMED, 4, 3);
      w.instructions.emplace_back(12, WaveInstCategory::IMMED, 4, 3);
      w.instructions.emplace_back(20, WaveInstCategory::VALU, 1, 0);
      w.instructions.emplace_back(24, WaveInstCategory::MSG, 4, 0);
      w.end_time = 28;
      w.pc_infos.push_back({2u, {0xcu, 1}});
      if (resolve_second_half) w.pc_infos.push_back({3u, {0x10u, 1}});
      RecordedGroups rec;
      auto prev = my_rocperf_tool_set_stitch_estimated_wait_observer(
          {nullptr, on_ambig, &rec});
      stitcher.stitch(w);
      my_rocperf_tool_set_stitch_estimated_wait_observer(prev);
      ASSERT_EQ(w.instructions.size(), svc->code.size());
      if (resolve_second_half) {
        ASSERT_EQ(rec.groups.size(), 1u);
        EXPECT_EQ(rec.groups[0], (std::vector<uint64_t>{0x4u, 0x8u}));
      } else {
        ASSERT_EQ(rec.groups.size(), 2u);
        EXPECT_EQ(rec.groups[0], (std::vector<uint64_t>{0x4u, 0x8u}));
        EXPECT_EQ(rec.groups[1], (std::vector<uint64_t>{0xcu, 0x10u}));
      }
    }
  }

  // (y-gfx12) Partial gfx12 IMMED chain tails and unexecuted s_endpgm.
  for (int tail : {1, 2, 6}) {
    for (int mode : {0, 1, 2}) {
      const bool complete = (mode == 2);
      const bool wnf = (mode == 1);
      auto svc = std::make_shared<InlineCodeSvc>();
      svc->code = {"s_barrier_wait 0", "s_nop 0", "v_nop"};
      for (int i = 0; i < tail; ++i) svc->code.push_back("s_nop 0");
      svc->code.push_back("s_endpgm");
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(12);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
      w.bIsComplete = complete;
      int t = 16;
      auto emit = [&](WaveInstCategory cat) {
        w.instructions.emplace_back(t, cat, 4, 1);
        t += 4;
      };
      emit(WaveInstCategory::IMMED);
      emit(WaveInstCategory::VALU);
      emit(WaveInstCategory::IMMED);
      if (complete) {
        for (int i = 1; i < tail; ++i) emit(WaveInstCategory::IMMED);
        emit(WaveInstCategory::MSG);
      } else if (wnf) {
        emit(WaveInstCategory::WAVE_NOT_FINISHED);
      }
      w.end_time = t;
      stitcher.stitch(w);
      const size_t attributed =
          complete ? svc->code.size() : static_cast<size_t>(4);
      ASSERT_EQ(w.instructions.size(), attributed + (wnf ? 1u : 0u));
      EXPECT_EQ(w.instructions[0].pc.address, 0u);
      EXPECT_EQ(w.instructions[0].duration, 16);
      for (size_t j = 0; j < attributed; ++j) {
        EXPECT_EQ(w.instructions[j].pc.code_object_id, 1u);
        EXPECT_EQ(w.instructions[j].pc.address, 4u * j);
      }
      if (wnf) {
        EXPECT_EQ(w.instructions.back().pc.code_object_id, 0u);
        EXPECT_EQ(w.instructions.back().pc.address, 0u);
      }
    }
  }
  // Partial gfx12 wave with recorded s_barrier_wait before unexecuted
  // s_endpgm must keep the recorded IMMED on s_barrier_wait (not s_endpgm).
  for (bool wnf : {false, true}) {
    auto svc = std::make_shared<InlineCodeSvc>();
    svc->code = {"s_barrier_wait 0", "s_endpgm"};
    Stitcher stitcher(svc, noop_stitch_cb, nullptr);
    stitcher.setgfxip(12);
    WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
    w.bIsComplete = false;
    w.instructions.emplace_back(16, WaveInstCategory::IMMED, 4, 1);
    if (wnf)
      w.instructions.emplace_back(20, WaveInstCategory::WAVE_NOT_FINISHED, 0,
                                  0);
    w.end_time = 20;
    stitcher.stitch(w);
    ASSERT_EQ(w.instructions.size(), wnf ? 2u : 1u);
    EXPECT_EQ(w.instructions[0].pc.code_object_id, 1u);
    EXPECT_EQ(w.instructions[0].pc.address, 0u);
    EXPECT_EQ(w.instructions[0].duration, 4);
    EXPECT_EQ(w.instructions[0].stall, 1);
    if (wnf) {
      EXPECT_EQ(w.instructions[1].pc.code_object_id, 0u);
      EXPECT_EQ(w.instructions[1].pc.address, 0u);
    }
  }
}

TEST_F(LoadIssueStallTest, Gfx12BarrierWaitLookaheadChainsStayLinear) {
  // (m) Chains of recorded or omitted gfx12 s_barrier_wait instructions
  //     (alternating with s_nop or consecutive waits) must collapse plain
  //     IMMED runs linearly without O(N^2) alignment exploration or memory
  //     blowup.
  {
    struct ChainSvc : ICodeServicer {
      std::vector<std::string> code;
      assemblyLine GetInstruction(pcinfo_t pc, int gfx) override {
        assemblyLine r;
        r.addr = pc;
        r.line = code.at(pc.address / 4);
        r.cat = Trie::inst_type(r.line, gfx);
        r.next = {pc.address + 4, pc.code_object_id};
        return r;
      }
    };
    constexpr int kWaits = 512;
    for (int anchor_mode : {0, 1, 2}) {
      // 0: unanchored, 1: anchored at final v_nop, 2: anchored mid-chain
      for (char mode : {'w', 'a', 'o'}) {
        SCOPED_TRACE(std::string("anchor=") + std::to_string(anchor_mode) +
                     "-" + mode);
        auto svc = std::make_shared<ChainSvc>();
        svc->code.push_back("s_nop 0");
        for (int k = 0; k < kWaits; ++k) {
          svc->code.push_back("s_barrier_wait 0");
          if (mode != 'w') svc->code.push_back("s_nop 1");
        }
        svc->code.push_back("v_nop");
        svc->code.push_back("s_endpgm");
        bool saw_incomplete = false;
        auto noop_cb = [](rocprofiler_thread_trace_decoder_record_type_t type,
                          void* data, uint64_t, void* ud) {
          if (type == ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO && data) {
            auto info =
                *reinterpret_cast<rocprofiler_thread_trace_decoder_info_t*>(
                    data);
            if (info == ROCPROFILER_THREAD_TRACE_DECODER_INFO_STITCH_INCOMPLETE)
              *reinterpret_cast<bool*>(ud) = true;
          }
          return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
        };
        Stitcher stitcher(svc, noop_cb, &saw_incomplete);
        stitcher.setgfxip(12);
        WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
        w.bIsComplete = true;
        const size_t anchor_code_idx =
            anchor_mode == 1
                ? (svc->code.size() - 2)
                : (anchor_mode == 2
                       ? (mode == 'w'
                              ? static_cast<size_t>(kWaits / 2)
                              : static_cast<size_t>(2 * (kWaits / 2) - 1))
                       : svc->code.size());
        for (size_t i = 0; i < svc->code.size(); ++i) {
          if (i == anchor_code_idx)
            w.pc_infos.push_back(
                {w.instructions.size(), {static_cast<uint64_t>(4 * i), 1}});
          if (mode == 'o' && svc->code[i] == "s_barrier_wait 0") continue;
          const auto cat =
              (i == svc->code.size() - 1)
                  ? WaveInstCategory::MSG
                  : (i == svc->code.size() - 2 ? WaveInstCategory::VALU
                                               : WaveInstCategory::IMMED);
          w.instructions.emplace_back(static_cast<int64_t>(4 * i), cat, 1, 0);
        }
        w.end_time = static_cast<int64_t>(4 * svc->code.size());
        stitcher.stitch(w);
        EXPECT_FALSE(saw_incomplete);
        EXPECT_EQ(w.instructions.size(), svc->code.size());
        // Plain-IMMED chain collapse + RunEndCache + O(1) chain-id anchor
        // resolution bounds total lookahead steps linearly (~O(kWaits))
        // instead of O(kWaits^2) (~260k) on unanchored and anchored chains.
        EXPECT_LE(my_rocperf_tool_last_stitch_wait_lookahead_steps(),
                  static_cast<uint64_t>(8 * kWaits + 64));
      }
    }
  }
}

TEST_F(LoadIssueStallTest, Gfx12ConsecutiveOmittedWaitsDedupStaysLinear) {
  // (o) Consecutive omitted waits at a single insertion index (VALU next, so
  //     lookahead steps == 0) must deduplicate in O(K) hash-set checks
  //     rather than O(K^2) linear scans.
  {
    struct OmittedChainSvc : ICodeServicer {
      std::vector<std::string> code;
      assemblyLine GetInstruction(pcinfo_t pc, int gfx) override {
        assemblyLine r;
        r.addr = pc;
        r.line = code.at(pc.address / 4);
        r.cat = Trie::inst_type(r.line, gfx);
        r.next = {pc.address + 4, pc.code_object_id};
        return r;
      }
    };
    constexpr int kWaits = 1024;
    auto svc = std::make_shared<OmittedChainSvc>();
    svc->code.push_back("s_nop 0");
    for (int k = 0; k < kWaits; ++k) svc->code.push_back("s_barrier_wait 0");
    svc->code.push_back("v_nop");
    svc->code.push_back("s_endpgm");
    auto noop_cb = [](rocprofiler_thread_trace_decoder_record_type_t, void*,
                      uint64_t, void*) {
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
    Stitcher stitcher(svc, noop_cb, nullptr);
    stitcher.setgfxip(12);
    WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
    w.bIsComplete = true;
    w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
    w.instructions.emplace_back(40, WaveInstCategory::VALU, 1, 0);
    w.instructions.emplace_back(41, WaveInstCategory::MSG, 3, 0);
    w.end_time = 44;
    stitcher.stitch(w);
    EXPECT_EQ(w.instructions.size(), svc->code.size());
    EXPECT_LE(my_rocperf_tool_last_stitch_barrier_dedup_checks(),
              static_cast<uint64_t>(2 * kWaits));
  }
}

TEST_F(LoadIssueStallTest, Gfx12ContextSaveRestoreAndDirectCallWaitRecovery) {
  // (n) CWSR context save/restore after two omitted gfx12 s_barrier_wait
  //     instructions (0x4, 0x8) must reconstruct both waits before the TRAP
  //     record (excluding [20, 37) trap residency so waits share the 17-cycle
  //     pre-trap gap vs 37 cycles uninterrupted) and emit an estimated-split
  //     warning naming 0x4, 0x8, and the shared gap.
  for (bool cwsr : {false, true}) {
    SCOPED_TRACE(cwsr ? "cwsr-restore" : "uninterrupted");
    auto res = run_native("gfx1200_barwait_dual", 12, [&](WaveDataInternal& w) {
      w.exclude_barrier_wait = true;
      w.bIsComplete = true;
      w.begin_time = 0;
      w.pc_infos = {{0, {0x00u, 1}}};
      w.instructions.emplace_back(2, WaveInstCategory::IMMED, 1, 0);
      if (cwsr) {
        w.instructions.emplace_back(20, WaveInstCategory::TRAP, 17, 0);
        w.pc_infos.push_back({2, {0x0cu, 1}});
      }
      w.instructions.emplace_back(40, WaveInstCategory::VALU, 1, 0);
      w.instructions.emplace_back(41, WaveInstCategory::MSG, 7, 0);
    });
    EXPECT_EQ(res.exit_code, 0) << res.err;
    EXPECT_EQ(res.err.find("Stitch Incomplete"), std::string::npos) << res.err;
    EXPECT_NE(res.err.find("[summary] 1 trace(s), 1 waves, 5 instructions"),
              std::string::npos)
        << res.err;
    EXPECT_NE(res.err.find("estimated"), std::string::npos) << res.err;
    EXPECT_NE(res.err.find("0x4"), std::string::npos) << res.err;
    EXPECT_NE(res.err.find("0x8"), std::string::npos) << res.err;
    EXPECT_NE(res.err.find(cwsr ? "17" : "37"), std::string::npos) << res.err;
    EXPECT_NE(res.out.find(cwsr ? "\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                                  "0\",\"n\":1,\"exec_waves\":1,\"dur\":9,"
                                  "\"stall\":0"
                                : "\"addr\":\"0x4\",\"inst\":\"s_barrier_wait "
                                  "0\",\"n\":1,\"exec_waves\":1,\"dur\":19,"
                                  "\"stall\":0"),
              std::string::npos)
        << res.out;
    EXPECT_NE(res.out.find(cwsr ? "\"addr\":\"0x8\",\"inst\":\"s_barrier_wait "
                                  "1\",\"n\":1,\"exec_waves\":1,\"dur\":8,"
                                  "\"stall\":0"
                                : "\"addr\":\"0x8\",\"inst\":\"s_barrier_wait "
                                  "1\",\"n\":1,\"exec_waves\":1,\"dur\":18,"
                                  "\"stall\":0"),
              std::string::npos)
        << res.out;
  }

  // (r) Direct taken branch (s_branch 1 -> 0x8) targeting two omitted gfx12
  //     s_barrier_wait instructions (0x8, 0xc) followed by CWSR context
  //     save/restore at 0x10 (v_nop) must reconstruct both waits before TRAP
  //     (17-cycle pre-trap gap vs 37 uninterrupted) and emit the diagnostic.
  for (bool cwsr : {false, true}) {
    SCOPED_TRACE(cwsr ? "branch-cwsr-restore" : "branch-uninterrupted");
    auto res =
        run_native("gfx1200_branch_barwait_dual", 12, [&](WaveDataInternal& w) {
          w.exclude_barrier_wait = true;
          w.bIsComplete = true;
          w.begin_time = 0;
          w.pc_infos = {{0, {0x00u, 1}}};
          w.instructions.emplace_back(2, WaveInstCategory::JUMP, 1, 0);
          if (cwsr) {
            w.instructions.emplace_back(20, WaveInstCategory::TRAP, 17, 0);
            w.pc_infos.push_back({2, {0x10u, 1}});
          }
          w.instructions.emplace_back(40, WaveInstCategory::VALU, 1, 0);
          w.instructions.emplace_back(41, WaveInstCategory::MSG, 7, 0);
        });
    EXPECT_EQ(res.exit_code, 0) << res.err;
    EXPECT_EQ(res.err.find("Stitch Incomplete"), std::string::npos) << res.err;
    EXPECT_NE(res.err.find("[summary] 1 trace(s), 1 waves, 5 instructions"),
              std::string::npos)
        << res.err;
    EXPECT_NE(res.err.find("estimated"), std::string::npos) << res.err;
    EXPECT_NE(res.err.find("0x8"), std::string::npos) << res.err;
    EXPECT_NE(res.err.find("0xc"), std::string::npos) << res.err;
    EXPECT_NE(res.err.find(cwsr ? "17" : "37"), std::string::npos) << res.err;
    EXPECT_NE(res.out.find(cwsr ? "\"addr\":\"0x8\",\"inst\":\"s_barrier_wait "
                                  "0\",\"n\":1,\"exec_waves\":1,\"dur\":9,"
                                  "\"stall\":0"
                                : "\"addr\":\"0x8\",\"inst\":\"s_barrier_wait "
                                  "0\",\"n\":1,\"exec_waves\":1,\"dur\":19,"
                                  "\"stall\":0"),
              std::string::npos)
        << res.out;
    EXPECT_NE(res.out.find(cwsr ? "\"addr\":\"0xc\",\"inst\":\"s_barrier_wait "
                                  "1\",\"n\":1,\"exec_waves\":1,\"dur\":8,"
                                  "\"stall\":0"
                                : "\"addr\":\"0xc\",\"inst\":\"s_barrier_wait "
                                  "1\",\"n\":1,\"exec_waves\":1,\"dur\":18,"
                                  "\"stall\":0"),
              std::string::npos)
        << res.out;
  }

  // (aa) Direct immediate s_call_b64 (both forward and backward deltas,
  //      both SALU and JUMP wave categories, with or without a preceding
  //      omitted wait) must follow its immediate target and recover the
  //      16-cycle omitted gfx12 s_barrier_wait across all anchor modes.
  for (int anchor : {0, 8, 12}) {
    for (auto cat : {WaveInstCategory::SALU, WaveInstCategory::JUMP}) {
      for (bool leading_wait : {false, true}) {
        auto svc = std::make_shared<InlineCodeSvc>();
        if (leading_wait) {
          svc->code = {"s_barrier_wait 0",
                       "s_call_b64 s[0:1], 1",
                       "v_nop",
                       "s_barrier_wait 1",
                       "v_nop",
                       "s_endpgm"};
        } else {
          svc->code = {"s_call_b64 s[0:1], 1", "v_nop", "s_barrier_wait 0",
                       "v_nop", "s_endpgm"};
        }
        Stitcher stitcher(svc, noop_stitch_cb, nullptr);
        stitcher.setgfxip(12);
        WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
        w.bIsComplete = true;
        w.instructions.emplace_back(leading_wait ? 4 : 0, cat, 4, 0);
        w.instructions.emplace_back(20, WaveInstCategory::VALU, 4, 0);
        w.instructions.emplace_back(24, WaveInstCategory::MSG, 4, 0);
        if (anchor != 0) {
          w.pc_infos.emplace_back(
              1,
              pcinfo_t{static_cast<uint64_t>(anchor + (leading_wait ? 4 : 0)),
                       1});
        }
        w.end_time = 28;
        stitcher.stitch(w);
        if (leading_wait) {
          ASSERT_EQ(w.instructions.size(), 5u);
          EXPECT_EQ(w.instructions[0].pc.address, 0u);
          EXPECT_EQ(w.instructions[1].pc.address, 4u);
          EXPECT_EQ(w.instructions[2].pc.address, 12u);
          EXPECT_EQ(w.instructions[2].duration, 12);
          EXPECT_EQ(w.instructions[3].pc.address, 16u);
          EXPECT_EQ(w.instructions[4].pc.address, 20u);
        } else {
          ASSERT_EQ(w.instructions.size(), 4u);
          EXPECT_EQ(w.instructions[0].pc.address, 0u);
          EXPECT_EQ(w.instructions[1].pc.address, 8u);
          EXPECT_EQ(w.instructions[1].duration, 16);
          EXPECT_EQ(w.instructions[2].pc.address, 12u);
          EXPECT_EQ(w.instructions[3].pc.address, 16u);
        }
      }
    }
  }
  // Backward immediate s_call_b64 (delta -5: 0x10 -> 0x0).
  for (int anchor : {-1, 0, 4}) {
    auto svc = std::make_shared<InlineCodeSvc>();
    svc->code = {"s_barrier_wait 0", "v_nop", "s_endpgm", "v_nop",
                 "s_call_b64 s[0:1], -5"};
    Stitcher stitcher(svc, noop_stitch_cb, nullptr);
    stitcher.setgfxip(12);
    WaveDataInternal w(0, 0, 0, 0, {16, 1}, true);
    w.bIsComplete = true;
    w.instructions.emplace_back(0, WaveInstCategory::SALU, 4, 0);
    w.instructions.emplace_back(20, WaveInstCategory::VALU, 4, 0);
    w.instructions.emplace_back(24, WaveInstCategory::MSG, 4, 0);
    if (anchor >= 0)
      w.pc_infos.emplace_back(1, pcinfo_t{static_cast<uint64_t>(anchor), 1});
    w.end_time = 28;
    stitcher.stitch(w);
    ASSERT_EQ(w.instructions.size(), 4u);
    EXPECT_EQ(w.instructions[0].pc.address, 16u);
    EXPECT_EQ(w.instructions[1].pc.address, 0u);
    EXPECT_EQ(w.instructions[1].duration, 16);
    EXPECT_EQ(w.instructions[2].pc.address, 4u);
    EXPECT_EQ(w.instructions[3].pc.address, 8u);
  }

  // (ac) Unfilled {1, {0, 0}} NEW_PC placeholder after a gfx12 direct
  //      immediate s_call_b64 must keep the resolved call target and
  //      recover the 16-cycle wait identically to a filled NEW_PC packet.
  for (bool fill : {false, true}) {
    auto svc = std::make_shared<InlineCodeSvc>();
    svc->code = {"s_call_b64 s[0:1], 1", "s_nop 0", "s_barrier_wait 0", "v_nop",
                 "s_endpgm"};
    Stitcher stitcher(svc, noop_stitch_cb, nullptr);
    stitcher.setgfxip(12);
    WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
    w.bIsComplete = true;
    w.instructions.emplace_back(0, WaveInstCategory::SALU, 1, 0);
    w.instructions.emplace_back(17, WaveInstCategory::VALU, 1, 0);
    w.instructions.emplace_back(18, WaveInstCategory::MSG, 4, 0);
    w.pc_infos.push_back({1u, fill ? pcinfo_t{8u, 1} : pcinfo_t{0u, 0}});
    w.end_time = 22;
    stitcher.stitch(w);
    ASSERT_EQ(w.instructions.size(), 4u);
    EXPECT_EQ(w.instructions[0].pc.address, 0u);
    EXPECT_EQ(w.instructions[0].time, 0);
    EXPECT_EQ(w.instructions[0].duration, 1);
    EXPECT_EQ(w.instructions[1].pc.address, 8u);
    EXPECT_EQ(w.instructions[1].time, 1);
    EXPECT_EQ(w.instructions[1].duration, 16);
    EXPECT_EQ(w.instructions[2].pc.address, 12u);
    EXPECT_EQ(w.instructions[2].time, 17);
    EXPECT_EQ(w.instructions[2].duration, 1);
    EXPECT_EQ(w.instructions[3].pc.address, 16u);
    EXPECT_EQ(w.instructions[3].time, 18);
    EXPECT_EQ(w.instructions[3].duration, 4);
  }

  // (ad) Waves excluded by --simd must not contribute estimated-wait or
  //      ambiguous-wait diagnostics to the trace summary, while mixed-SIMD
  //      traces retain only selected-SIMD estimates/ambiguities.
  for (bool ambiguous_mode : {false, true}) {
    for (int filter_simd : {-1, 0, 1}) {
      SCOPED_TRACE(
          (ambiguous_mode ? std::string("ambig-") : std::string("est-")) +
          std::to_string(filter_simd));
      const fs::path dir = root_ / ("simd_wait_filter_" +
                                    std::to_string(ambiguous_mode ? 1 : 0) +
                                    "_" + std::to_string(filter_simd + 2));
      fs::remove_all(dir);
      fs::create_directories(dir);
      fs::copy_file(fixture_code_object_path("gfx1200_barwait_dual"),
                    dir / "run_gfx1200_code_object_id_1.out");
      {
        std::ofstream f(dir / "run_0_shader_engine_0_1.att");
        f << "x";
      }

      std::string out, err;
      CliRunOptions opts;
      opts.jobs = 1;
      opts.stdout_sink = [&](std::string_view s) { out += s; };
      opts.stderr_sink = [&](std::string_view s) { err += s; };
      opts.flush_stdout = [] {};
      opts.decode_fn = [ambiguous_mode](
                           rocprof_trace_decoder_se_data_callback_t,
                           rocprof_trace_decoder_trace_callback_t trace_cb,
                           rocprof_trace_decoder_isa_callback_t isa_cb,
                           void* userdata) {
        return stitch_native_waves(
            trace_cb, isa_cb, userdata, 12, [&](Stitcher& st) {
              // Wave on SIMD 1 only.
              WaveDataInternal w(0, 1, 0, 0, {0, 1}, true);
              w.bIsComplete = true;
              if (ambiguous_mode) {
                w.instructions.emplace_back(2, WaveInstCategory::IMMED, 1, 0);
                w.instructions.emplace_back(3, WaveInstCategory::IMMED, 18, 17);
                w.instructions.emplace_back(40, WaveInstCategory::VALU, 1, 0);
                w.instructions.emplace_back(41, WaveInstCategory::MSG, 7, 0);
                w.end_time = 48;
              } else {
                w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
                w.instructions.emplace_back(18, WaveInstCategory::VALU, 1, 0);
                w.instructions.emplace_back(19, WaveInstCategory::MSG, 3, 0);
                w.end_time = 22;
              }
              st.stitch(w);
            });
      };
      ReportConfig rcfg;
      rcfg.report = ReportKind::StaticInst;
      rcfg.aggregate = AggregateScope::All;
      rcfg.format = ReportFormat::Json;
      WaveAnalysisOptions wopts;
      wopts.simd = filter_simd;
      wopts.detect_loops = false;
      wopts.inst_profile = InstProfileKind::Static;
      wopts.aggregate = AggregateScope::All;

      const int rc = run_cli(dir.string(), rcfg, wopts, opts);
      fs::remove_all(dir);
      EXPECT_EQ(rc, 0) << err;
      const bool included = (filter_simd != 0);
      const char* needle = ambiguous_mode ? "ambiguous" : "estimated";
      if (included) {
        EXPECT_NE(err.find(needle), std::string::npos) << err;
      } else {
        EXPECT_EQ(err.find(needle), std::string::npos) << err;
        EXPECT_NE(err.find("[summary] 1 trace(s), 0 waves, 0 instructions"),
                  std::string::npos)
            << err;
      }
    }
  }
  // Mixed SIMD 0 (13-cycle estimated wait) + SIMD 1 (25-cycle estimated
  // wait) with --simd=0 must report only SIMD 0's 13 cycles.
  {
    const fs::path dir = root_ / "simd_wait_filter_mixed";
    fs::remove_all(dir);
    fs::create_directories(dir);
    fs::copy_file(fixture_code_object_path("gfx1200_barwait_dual"),
                  dir / "run_gfx1200_code_object_id_1.out");
    {
      std::ofstream f(dir / "run_0_shader_engine_0_1.att");
      f << "x";
    }
    std::string out, err;
    CliRunOptions opts;
    opts.jobs = 1;
    opts.stdout_sink = [&](std::string_view s) { out += s; };
    opts.stderr_sink = [&](std::string_view s) { err += s; };
    opts.flush_stdout = [] {};
    opts.decode_fn = [](rocprof_trace_decoder_se_data_callback_t,
                        rocprof_trace_decoder_trace_callback_t trace_cb,
                        rocprof_trace_decoder_isa_callback_t isa_cb,
                        void* userdata) {
      return stitch_native_waves(
          trace_cb, isa_cb, userdata, 12, [&](Stitcher& st) {
            WaveDataInternal w0(0, 0, 0, 0, {0, 1}, true);
            w0.bIsComplete = true;
            w0.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
            w0.instructions.emplace_back(18, WaveInstCategory::VALU, 1, 0);
            w0.instructions.emplace_back(19, WaveInstCategory::MSG, 3, 0);
            w0.end_time = 22;
            st.stitch(w0);

            WaveDataInternal w1(0, 1, 0, 0, {0, 1}, true);
            w1.bIsComplete = true;
            w1.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
            w1.instructions.emplace_back(30, WaveInstCategory::VALU, 1, 0);
            w1.instructions.emplace_back(31, WaveInstCategory::MSG, 3, 0);
            w1.end_time = 34;
            st.stitch(w1);
          });
    };
    ReportConfig rcfg;
    rcfg.report = ReportKind::StaticInst;
    rcfg.aggregate = AggregateScope::All;
    rcfg.format = ReportFormat::Json;
    WaveAnalysisOptions wopts;
    wopts.simd = 0;
    wopts.detect_loops = false;
    wopts.inst_profile = InstProfileKind::Static;
    wopts.aggregate = AggregateScope::All;

    const int rc = run_cli(dir.string(), rcfg, wopts, opts);
    fs::remove_all(dir);
    EXPECT_EQ(rc, 0) << err;
    EXPECT_NE(err.find("sharing a 13-cycle gap"), std::string::npos) << err;
    EXPECT_EQ(err.find("38 cycles"), std::string::npos) << err;
    EXPECT_EQ(err.find("25-cycle"), std::string::npos) << err;
  }
  // Entry PC landing on an initial context-save TRAP before 0/1/2/4 leading
  // omitted gfx12 s_barrier_wait instructions must keep the TRAP unattributed
  // and reconstruct all leading waits over [begin_time, trap.time).
  for (int nwaits : {0, 1, 2, 4}) {
    for (int trap_time : {8, 20, 36}) {
      SCOPED_TRACE("waits=" + std::to_string(nwaits) +
                   "_t=" + std::to_string(trap_time));
      auto svc = std::make_shared<InlineCodeSvc>();
      for (int i = 0; i < nwaits; ++i)
        svc->code.push_back("s_barrier_wait " + std::to_string(i));
      const uint64_t vnop_pc = 4u * static_cast<uint64_t>(nwaits);
      const uint64_t end_pc = vnop_pc + 4u;
      svc->code.push_back("v_nop");
      svc->code.push_back("s_endpgm");

      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(12);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
      w.bIsComplete = true;
      w.begin_time = 0;
      w.instructions.emplace_back(trap_time, WaveInstCategory::TRAP, 17, 0);
      w.instructions.emplace_back(trap_time + 20, WaveInstCategory::VALU, 1, 0);
      w.instructions.emplace_back(trap_time + 21, WaveInstCategory::MSG, 3, 0);
      w.pc_infos.push_back({1u, {vnop_pc, 1}});
      w.end_time = trap_time + 24;
      stitcher.stitch(w);

      ASSERT_EQ(w.instructions.size(), static_cast<size_t>(nwaits + 3));
      int64_t wait_sum = 0;
      for (int i = 0; i < nwaits; ++i) {
        EXPECT_EQ(w.instructions[i].pc.code_object_id, 1u);
        EXPECT_EQ(w.instructions[i].pc.address, 4u * static_cast<uint64_t>(i));
        wait_sum += w.instructions[i].duration;
      }
      EXPECT_EQ(wait_sum, nwaits == 0 ? 0 : trap_time);
      const auto& trap_rec = w.instructions[nwaits];
      EXPECT_EQ(trap_rec.category, WaveInstCategory::TRAP);
      EXPECT_EQ(trap_rec.pc.code_object_id, 0u);
      EXPECT_EQ(trap_rec.pc.address, 0u);
      EXPECT_EQ(w.instructions[nwaits + 1].pc.address, vnop_pc);
      EXPECT_EQ(w.instructions[nwaits + 2].pc.address, end_pc);
    }
  }

  // Indirect jump (s_setpc_b64) followed by an unreachable s_nop fallthrough
  // before a context-save TRAP stamped with the jump target (0x0) must still
  // recover both omitted waits (0x0: 3+9, 0x4: 12+8) identically to no-nop.
  for (bool fallthrough_nop : {false, true}) {
    SCOPED_TRACE(fallthrough_nop ? "with-fallthrough-nop" : "no-fallthrough");
    auto svc = std::make_shared<InlineCodeSvc>();
    svc->code = {"s_barrier_wait 0", "s_barrier_wait 1", "v_nop", "s_endpgm",
                 "s_setpc_b64 s[0:1]"};
    if (fallthrough_nop) svc->code.push_back("s_nop 0");
    Stitcher stitcher(svc, noop_stitch_cb, nullptr);
    stitcher.setgfxip(12);
    WaveDataInternal w(0, 0, 0, 0, {16u, 1}, true);
    w.bIsComplete = true;
    w.begin_time = 0;
    w.instructions.emplace_back(2, WaveInstCategory::SALU, 1, 0);
    w.instructions.emplace_back(20, WaveInstCategory::TRAP, 17, 0);
    w.instructions.emplace_back(40, WaveInstCategory::VALU, 1, 0);
    w.instructions.emplace_back(41, WaveInstCategory::MSG, 3, 0);
    w.pc_infos.push_back({1u, {0u, 1}});
    w.pc_infos.push_back({2u, {8u, 1}});
    w.end_time = 44;
    stitcher.stitch(w);
    ASSERT_EQ(w.instructions.size(), 6u);
    EXPECT_EQ(w.instructions[0].pc.address, 16u);
    EXPECT_EQ(w.instructions[1].pc.address, 0u);
    EXPECT_EQ(w.instructions[1].time, 3);
    EXPECT_EQ(w.instructions[1].duration, 9);
    EXPECT_EQ(w.instructions[2].pc.address, 4u);
    EXPECT_EQ(w.instructions[2].time, 12);
    EXPECT_EQ(w.instructions[2].duration, 8);
    EXPECT_EQ(w.instructions[3].category, WaveInstCategory::TRAP);
    EXPECT_EQ(w.instructions[3].pc.code_object_id, 0u);
    EXPECT_EQ(w.instructions[4].pc.address, 8u);
    EXPECT_EQ(w.instructions[5].pc.address, 12u);
  }

  // Two successive context-save TRAPs with intermediate restore PC 0x4 must
  // reconstruct wait 0x0 before the first TRAP (0..20) and wait 0x4 between
  // the two TRAPs (37..65), keeping both TRAPs unattributed.
  {
    auto svc = std::make_shared<InlineCodeSvc>();
    svc->code = {"s_barrier_wait 0", "s_barrier_wait 1", "v_nop", "s_endpgm"};
    Stitcher stitcher(svc, noop_stitch_cb, nullptr);
    stitcher.setgfxip(12);
    WaveDataInternal w(0, 0, 0, 0, {0u, 1}, true);
    w.bIsComplete = true;
    w.begin_time = 0;
    w.instructions.emplace_back(20, WaveInstCategory::TRAP, 17, 0);
    w.instructions.emplace_back(65, WaveInstCategory::TRAP, 17, 0);
    w.instructions.emplace_back(90, WaveInstCategory::VALU, 1, 0);
    w.instructions.emplace_back(91, WaveInstCategory::MSG, 3, 0);
    w.pc_infos.push_back({1u, {4u, 1}});
    w.pc_infos.push_back({2u, {8u, 1}});
    w.end_time = 94;
    stitcher.stitch(w);
    ASSERT_EQ(w.instructions.size(), 6u);
    EXPECT_EQ(w.instructions[0].pc.address, 0u);
    EXPECT_EQ(w.instructions[0].time, 0);
    EXPECT_EQ(w.instructions[0].duration, 20);
    EXPECT_EQ(w.instructions[1].category, WaveInstCategory::TRAP);
    EXPECT_EQ(w.instructions[1].pc.code_object_id, 0u);
    EXPECT_EQ(w.instructions[1].time, 20);
    EXPECT_EQ(w.instructions[1].duration, 17);
    EXPECT_EQ(w.instructions[2].pc.address, 4u);
    EXPECT_EQ(w.instructions[2].time, 37);
    EXPECT_EQ(w.instructions[2].duration, 28);
    EXPECT_EQ(w.instructions[3].category, WaveInstCategory::TRAP);
    EXPECT_EQ(w.instructions[3].pc.code_object_id, 0u);
    EXPECT_EQ(w.instructions[3].time, 65);
    EXPECT_EQ(w.instructions[3].duration, 17);
    EXPECT_EQ(w.instructions[4].pc.address, 8u);
    EXPECT_EQ(w.instructions[5].pc.address, 12u);
  }

  // Oversized omitted gfx12 wait gaps exceeding int32_t max (e.g. 2^32 across
  // two waits or 2^33 across one/two waits) must clamp per-record durations to
  // INT32_MAX without wrapping negative, preserve exact total duration+idle
  // and n=1 execution counts, pass --verify_trace_duration=error, and emit an
  // explicit clamp+idle warning.
  for (int64_t gap :
       {int64_t{200}, int64_t{4294967296LL}, int64_t{8589934592LL}}) {
    SCOPED_TRACE(gap);
    auto res =
        run_native("gfx1200_barwait_chain", 12, [gap](WaveDataInternal& w) {
          w.exclude_barrier_wait = true;
          w.bIsComplete = true;
          w.begin_time = 0;
          w.pc_infos = {{0, {0x00u, 1}}};
          w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
          w.instructions.emplace_back(5 + gap, WaveInstCategory::IMMED, 13, 12);
          w.instructions.emplace_back(20 + gap, WaveInstCategory::VALU, 1, 0);
          w.instructions.emplace_back(21 + gap, WaveInstCategory::MSG, 3, 0);
          w.end_time = 24 + gap;
        });
    EXPECT_EQ(res.exit_code, 0) << res.err;
    EXPECT_NE(res.err.find("[summary] 1 trace(s), 1 waves, 6 instructions"),
              std::string::npos)
        << res.err;
    if (gap > 200) {
      EXPECT_NE(res.err.find("clamped to int32_t max"), std::string::npos)
          << res.err;
      EXPECT_NE(res.err.find("accounted as idle"), std::string::npos)
          << res.err;
      EXPECT_NE(res.out.find("\"dur\":2147483647"), std::string::npos)
          << res.out;
    } else {
      EXPECT_EQ(res.err.find("clamped"), std::string::npos) << res.err;
    }
  }

  // Restoring at a loop's conditional branch on its second (or N-th) visit
  // must not terminate lookahead on the first visit to that branch PC and must
  // preserve every loop-body s_nop execution.
  for (int iters : {1, 2, 3, 4}) {
    for (bool with_cwsr : {false, true}) {
      SCOPED_TRACE("iters=" + std::to_string(iters) +
                   (with_cwsr ? "_cwsr" : "_plain"));
      auto svc = std::make_shared<InlineCodeSvc>();
      svc->code = {"s_nop 0", "s_barrier_wait 0", "s_nop 0",
                   "s_cbranch_scc0 -2", "s_endpgm"};
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(12);
      WaveDataInternal w(0, 0, 0, 0, {0u, 1}, true);
      w.bIsComplete = true;
      w.begin_time = 0;
      int t = 4;
      w.instructions.emplace_back(t, WaveInstCategory::IMMED, 1, 0);
      t += 16;
      for (int k = 0; k < iters; ++k) {
        w.instructions.emplace_back(t, WaveInstCategory::IMMED, 1, 0);
        t += 4;
        if (k + 1 == iters && with_cwsr) {
          w.instructions.emplace_back(t, WaveInstCategory::TRAP, 17, 0);
          t += 20;
          w.pc_infos.push_back({w.instructions.size(), {12u, 1}});
        }
        w.instructions.emplace_back(
            t, k + 1 < iters ? WaveInstCategory::JUMP : WaveInstCategory::NEXT,
            1, 0);
        t += 4;
      }
      w.instructions.emplace_back(t, WaveInstCategory::MSG, 3, 0);
      w.end_time = t + 4;
      stitcher.stitch(w);

      std::vector<uint64_t> expected = {0u, 4u};
      for (int k = 0; k < iters; ++k) {
        expected.push_back(8u);
        if (k + 1 == iters && with_cwsr) expected.push_back(0u);
        expected.push_back(12u);
      }
      expected.push_back(16u);
      ASSERT_EQ(w.instructions.size(), expected.size());
      for (size_t i = 0; i < expected.size(); ++i) {
        if (with_cwsr && w.instructions[i].category == WaveInstCategory::TRAP) {
          EXPECT_EQ(w.instructions[i].pc.code_object_id, 0u);
          EXPECT_EQ(w.instructions[i].pc.address, 0u);
        } else {
          EXPECT_EQ(w.instructions[i].pc.code_object_id, 1u);
          EXPECT_EQ(w.instructions[i].pc.address, expected[i]);
        }
      }
    }
  }
}

TEST_F(LoadIssueStallTest, Gfx9AdjacentBarrierAlignmentStatesStayLinear) {
  // (u) Alternating single-token MSG/IMMED gfx9 s_barrier runs must collapse
  //     in O(N) alignment cache states instead of exploring O(N^2) states.
  {
    struct Gfx9BarrierScaleSvc : ICodeServicer {
      std::vector<std::string> code;
      assemblyLine GetInstruction(pcinfo_t pc, int gfx) override {
        assemblyLine r;
        r.addr = pc;
        r.line = code.at(pc.address / 4);
        r.cat = Trie::inst_type(r.line, gfx);
        r.next = {pc.address + 4, pc.code_object_id};
        return r;
      }
    };
    constexpr int kPairs = 512;
    auto svc = std::make_shared<Gfx9BarrierScaleSvc>();
    for (int k = 0; k < 2 * kPairs; ++k) svc->code.push_back("s_barrier");
    svc->code.push_back("s_endpgm");
    auto noop_cb = [](rocprofiler_thread_trace_decoder_record_type_t, void*,
                      uint64_t, void*) {
      return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    };
    Stitcher stitcher(svc, noop_cb, nullptr);
    stitcher.setgfxip(9);
    WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
    w.bIsComplete = true;
    for (int k = 0; k < kPairs; ++k) {
      w.instructions.emplace_back(8 * k, WaveInstCategory::MSG, 4, 0);
      w.instructions.emplace_back(8 * k + 4, WaveInstCategory::IMMED, 4, 0);
    }
    w.instructions.emplace_back(8 * kPairs, WaveInstCategory::IMMED, 4, 0);
    w.end_time = 8 * kPairs + 4;
    stitcher.stitch(w);
    ASSERT_EQ(w.instructions.size(), static_cast<size_t>(2 * kPairs + 1));
    EXPECT_EQ(w.instructions.back().pc.address,
              static_cast<uint64_t>(8 * kPairs));
    EXPECT_LE(my_rocperf_tool_last_stitch_gfx9_align_states(),
              static_cast<uint64_t>(8 * kPairs + 64));
  }

  // (z) Repeated multi-barrier + s_waitcnt groups must bound gfx9
  //     lookahead to each chain's valid rank interval [r_lo, r_hi] instead
  //     of scanning down from r_end (O(N) states vs ~654k at n=512).
  for (int m : {0, 4, 12, 28}) {
    constexpr int kGroups = 512;
    auto svc = std::make_shared<InlineCodeSvc>();
    Stitcher stitcher(svc, noop_stitch_cb, nullptr);
    stitcher.setgfxip(9);
    WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
    w.bIsComplete = true;
    int t = 0;
    auto emit = [&](WaveInstCategory cat) {
      w.instructions.emplace_back(t, cat, 4, 0);
      t += 4;
    };
    for (int j = 0; j < kGroups; ++j) {
      svc->code.push_back("s_barrier");
      emit(WaveInstCategory::MSG);
      if (m & 4) {
        svc->code.push_back("s_barrier");
        emit(WaveInstCategory::IMMED);
      }
      if (m & 8) {
        svc->code.push_back("s_barrier");
        emit(WaveInstCategory::MSG);
      }
      if (m & 16) {
        svc->code.push_back("s_barrier");
        emit(WaveInstCategory::IMMED);
      }
      svc->code.push_back("s_waitcnt vmcnt(0)");
      emit(WaveInstCategory::IMMED);
    }
    svc->code.push_back("s_endpgm");
    emit(WaveInstCategory::IMMED);
    w.end_time = t;
    stitcher.stitch(w);
    ASSERT_EQ(w.instructions.size(), svc->code.size());
    EXPECT_EQ(w.instructions.back().pc.address,
              4u * static_cast<uint64_t>(svc->code.size() - 1));
    EXPECT_LE(my_rocperf_tool_last_stitch_gfx9_align_states(),
              static_cast<uint64_t>(24 * kGroups + 64));
  }
}

// Dedicated gfx9 barrier-lookahead work regression: adding an explicit PC on
// the terminal s_endpgm or a direct s_branch 0 right before s_endpgm must keep
// memoized alignment states linear (O(N)) rather than degrading to O(N^2).
TEST_F(LoadIssueStallTest,
       Gfx9BarrierLookaheadBoundsTerminalAnchorAndDirectBranchStates) {
  struct Gfx9PerfSvc : ICodeServicer {
    std::vector<std::string> code;
    assemblyLine GetInstruction(pcinfo_t pc, int gfx) override {
      assemblyLine r;
      r.addr = pc;
      r.line = code.at(pc.address / 4);
      r.cat = Trie::inst_type(r.line, gfx);
      r.next = {pc.address + 4, pc.code_object_id};
      return r;
    }
  };
  auto noop_cb = [](rocprofiler_thread_trace_decoder_record_type_t, void*,
                    uint64_t, void*) {
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
  };
  for (const char* pat : {"0103", "01013", "203"}) {
    for (int m : {0, 1, 32, 64, 96}) {
      constexpr int kGroups = 512;
      SCOPED_TRACE(std::string(pat) + "_m" + std::to_string(m));
      auto svc = std::make_shared<Gfx9PerfSvc>();
      Stitcher stitcher(svc, noop_cb, nullptr);
      stitcher.setgfxip(9);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
      w.bIsComplete = true;
      int t = 0;
      std::vector<uint64_t> expected_pcs;
      auto emit = [&](WaveInstCategory cat, uint64_t pc) {
        w.instructions.emplace_back(t, cat, 4, 0);
        expected_pcs.push_back(pc);
        t += 4;
      };
      for (int j = 0; j < kGroups; ++j) {
        for (const char* p = pat; *p; ++p) {
          const uint64_t pc = 4u * static_cast<uint64_t>(svc->code.size());
          const int kind = *p - '0';
          if (kind <= 2) {
            svc->code.push_back("s_barrier");
            if (kind != 1) emit(WaveInstCategory::MSG, pc);
            if (kind != 0) emit(WaveInstCategory::IMMED, pc);
          } else {
            svc->code.push_back("s_waitcnt vmcnt(0)");
            emit(WaveInstCategory::IMMED, pc);
          }
        }
      }
      if (m & 1) {
        const uint64_t pc = 4u * static_cast<uint64_t>(svc->code.size());
        svc->code.push_back("s_setpc_b64 s[0:1]");
        emit(WaveInstCategory::SALU, pc);
        svc->code.push_back("s_nop 0");
        w.pc_infos.push_back(
            {w.instructions.size(), {4u * svc->code.size(), 1}});
      }
      if (m & 32) {
        const uint64_t pc = 4u * static_cast<uint64_t>(svc->code.size());
        svc->code.push_back("s_branch 0");
        emit(WaveInstCategory::JUMP, pc);
      }
      const uint64_t end_pc = 4u * static_cast<uint64_t>(svc->code.size());
      if (m & 64) w.pc_infos.push_back({w.instructions.size(), {end_pc, 1}});
      svc->code.push_back("s_endpgm");
      emit(WaveInstCategory::IMMED, end_pc);
      w.end_time = t;
      stitcher.stitch(w);
      ASSERT_EQ(w.instructions.size(), expected_pcs.size());
      for (size_t i = 0; i < expected_pcs.size(); ++i) {
        EXPECT_EQ(w.instructions[i].pc.code_object_id, 1u);
        EXPECT_EQ(w.instructions[i].pc.address, expected_pcs[i]);
      }
      EXPECT_LE(my_rocperf_tool_last_stitch_gfx9_align_states(),
                static_cast<uint64_t>(32u * w.instructions.size()));
    }
  }
  // Mixed-token barrier groups (01203, 010203, 20103, 21003) with real paired
  // slack must stay linear via backward-interval bounds rather than exploring
  // O(N^2) shifted states (~2.1M at 2048 groups).
  for (const char* pat : {"01203", "010203", "20103", "21003"}) {
    constexpr int kGroups = 512;
    SCOPED_TRACE(std::string("mixed_") + pat);
    auto svc = std::make_shared<InlineCodeSvc>();
    Stitcher stitcher(svc, noop_stitch_cb, nullptr);
    stitcher.setgfxip(9);
    WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
    w.bIsComplete = true;
    int t = 0;
    auto emit = [&](WaveInstCategory cat) {
      w.instructions.emplace_back(t, cat, 4, 0);
      t += 4;
    };
    for (int j = 0; j < kGroups; ++j) {
      for (const char* q = pat; *q; ++q) {
        const int kind = *q - '0';
        if (kind <= 2) {
          svc->code.push_back("s_barrier");
          if (kind != 1) emit(WaveInstCategory::MSG);
          if (kind != 0) emit(WaveInstCategory::IMMED);
        } else {
          svc->code.push_back("s_waitcnt vmcnt(0)");
          emit(WaveInstCategory::IMMED);
        }
      }
    }
    svc->code.push_back("s_endpgm");
    emit(WaveInstCategory::IMMED);
    w.end_time = t;
    const size_t orig_count = w.instructions.size();
    stitcher.stitch(w);
    ASSERT_EQ(w.instructions.size(), orig_count);
    EXPECT_EQ(w.instructions.back().pc.code_object_id, 1u);
    EXPECT_EQ(w.instructions.back().pc.address,
              4u * static_cast<uint64_t>(svc->code.size() - 1));
    EXPECT_LE(my_rocperf_tool_last_stitch_gfx9_align_states(),
              static_cast<uint64_t>(32u * w.instructions.size()));
  }
}

// Single barriers separated by s_sendmsg / s_nop / s_waitcnt (bchain.count ==
// 1, e.g. patterns 24/240/241/243/245) must use backward-interval bounds so
// lookahead stays O(N) instead of exploring O(N^2) states (~1.05M at 1024).
TEST_F(LoadIssueStallTest, Gfx9SingleBarrierSendmsgLookaheadStaysLinear) {
  for (const char* pat : {"24", "240", "241", "243", "245"}) {
    for (int groups : {512, 1024}) {
      SCOPED_TRACE(std::string(pat) + "_" + std::to_string(groups));
      auto svc = std::make_shared<InlineCodeSvc>();
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(9);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, false);
      w.bIsComplete = true;
      int t = 0;
      auto emit = [&](WaveInstCategory cat) {
        w.instructions.emplace_back(t, cat, 4, 0);
        t += 4;
      };
      for (int j = 0; j < groups; ++j) {
        for (const char* q = pat; *q; ++q) {
          const char k = *q;
          if (k < '3') {
            svc->code.emplace_back("s_barrier");
            if (k != '1') emit(WaveInstCategory::MSG);
            if (k != '0') emit(WaveInstCategory::IMMED);
          } else if (k == '3') {
            svc->code.emplace_back("s_waitcnt vmcnt(0)");
            emit(WaveInstCategory::IMMED);
          } else if (k == '4') {
            svc->code.emplace_back("s_sendmsg 1");
            emit(WaveInstCategory::MSG);
          } else {
            svc->code.emplace_back("s_nop 0");
            emit(WaveInstCategory::IMMED);
          }
        }
      }
      svc->code.emplace_back("s_endpgm");
      emit(WaveInstCategory::IMMED);
      w.end_time = t;
      const size_t orig_count = w.instructions.size();
      stitcher.stitch(w);
      ASSERT_EQ(w.instructions.size(), orig_count);
      std::vector<int> counts(svc->code.size(), 0);
      for (const auto& ins : w.instructions) {
        ASSERT_EQ(ins.pc.code_object_id, 1u);
        ASSERT_LT(ins.pc.address / 4u, counts.size());
        ++counts[ins.pc.address / 4u];
      }
      for (int c : counts) EXPECT_GT(c, 0);
      EXPECT_LE(my_rocperf_tool_last_stitch_gfx9_align_states(),
                static_cast<uint64_t>(32u * w.instructions.size()));
    }
  }
}

// Alternating gfx12 s_barrier_wait 0 and v_nop instructions (all waits
// recorded or half waits omitted) must prune impossible skippable(VALU) shifts
// via token bounds so lookahead stays O(N) instead of O(N^2) (~1.31M steps
// / >130 MiB at 1024 pairs).
TEST_F(LoadIssueStallTest, Gfx12AlternatingWaitValuLookaheadStaysLinear) {
  for (bool omit_half : {false, true}) {
    for (int n : {256, 512, 1024}) {
      SCOPED_TRACE((omit_half ? std::string("half_") : std::string("all_")) +
                   std::to_string(n));
      auto svc = std::make_shared<InlineCodeSvc>();
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(12);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
      w.bIsComplete = true;
      int t = 3;
      for (int i = 0; i < n; ++i) {
        svc->code.emplace_back("s_barrier_wait 0");
        svc->code.emplace_back("v_nop");
        if (!omit_half || (i % 2 == 0))
          w.instructions.emplace_back(t, WaveInstCategory::IMMED, 1, 0);
        w.instructions.emplace_back(t + 2, WaveInstCategory::VALU, 1, 0);
        t += 5;
      }
      svc->code.emplace_back("s_endpgm");
      w.instructions.emplace_back(t, WaveInstCategory::MSG, 4, 0);
      w.end_time = t + 4;
      stitcher.stitch(w);
      ASSERT_EQ(w.instructions.size(), svc->code.size());
      for (size_t i = 0; i < w.instructions.size(); ++i) {
        EXPECT_EQ(w.instructions[i].pc.code_object_id, 1u);
        EXPECT_EQ(w.instructions[i].pc.address, 4u * i);
      }
      EXPECT_LE(my_rocperf_tool_last_stitch_wait_lookahead_steps(),
                static_cast<uint64_t>(16u * w.instructions.size()));
    }
  }
}

// Alternating gfx12 s_barrier_wait 0 and v_nop pairs followed by a conditional
// branch (s_cbranch_scc0) before s_endpgm must still bound lookahead to O(N)
// steps instead of disabling bounds and exploring O(N^2) (~1.31M steps / 135
// MiB at 1024 pairs).
TEST_F(LoadIssueStallTest,
       Gfx12AlternatingWaitValuWithBranchLookaheadStaysLinear) {
  for (int n : {256, 512, 1024}) {
    SCOPED_TRACE(n);
    auto svc = std::make_shared<InlineCodeSvc>();
    Stitcher stitcher(svc, noop_stitch_cb, nullptr);
    stitcher.setgfxip(12);
    WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
    w.bIsComplete = true;
    int t = 3;
    for (int i = 0; i < n; ++i) {
      svc->code.emplace_back("s_barrier_wait 0");
      svc->code.emplace_back("v_nop");
      w.instructions.emplace_back(t, WaveInstCategory::IMMED, 1, 0);
      w.instructions.emplace_back(t + 2, WaveInstCategory::VALU, 1, 0);
      t += 5;
    }
    svc->code.emplace_back("s_cbranch_scc0 " + std::to_string(-(2 * n + 1)));
    w.instructions.emplace_back(t, WaveInstCategory::NEXT, 1, 0);
    t += 4;
    svc->code.emplace_back("s_endpgm");
    w.instructions.emplace_back(t, WaveInstCategory::MSG, 4, 0);
    w.end_time = t + 4;
    stitcher.stitch(w);
    ASSERT_EQ(w.instructions.size(), svc->code.size());
    for (size_t i = 0; i < w.instructions.size(); ++i) {
      EXPECT_EQ(w.instructions[i].pc.code_object_id, 1u);
      EXPECT_EQ(w.instructions[i].pc.address, 4u * i);
    }
    EXPECT_LE(my_rocperf_tool_last_stitch_wait_lookahead_steps(),
              static_cast<uint64_t>(16u * w.instructions.size()));
  }
}

// Bound lookahead over alternating waits and VALUs across direct calls and
// indirect jumps. Vary the number of calls, target PC anchors, and unreachable
// instructions after a jump.
TEST_F(LoadIssueStallTest,
       Gfx12AlternatingWaitValuWithTransferLookaheadStaysLinear) {
  enum class Mode {
    kNone,
    kCallAnchored,
    kIndirectAnchored,
    kCallUnfilledAnchor,
    kCallNoAnchor,
    kIndirectDeadTrailing,
    kLongCallChain,
    kLongCallChainToReturn,
  };
  for (int n : {1, 2, 128, 512, 1024}) {
    for (Mode mode : {Mode::kNone, Mode::kCallAnchored, Mode::kIndirectAnchored,
                      Mode::kCallUnfilledAnchor, Mode::kCallNoAnchor,
                      Mode::kIndirectDeadTrailing, Mode::kLongCallChain,
                      Mode::kLongCallChainToReturn}) {
      SCOPED_TRACE("n=" + std::to_string(n) +
                   "_mode=" + std::to_string(static_cast<int>(mode)));
      auto svc = std::make_shared<InlineCodeSvc>();
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(12);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
      w.bIsComplete = true;
      int t = 3;
      std::vector<uint64_t> expected_pcs;
      for (int i = 0; i < n; ++i) {
        expected_pcs.push_back(4u * svc->code.size());
        svc->code.emplace_back("s_barrier_wait 0");
        w.instructions.emplace_back(t, WaveInstCategory::IMMED, 1, 0);
        expected_pcs.push_back(4u * svc->code.size());
        svc->code.emplace_back("v_nop");
        w.instructions.emplace_back(t + 2, WaveInstCategory::VALU, 1, 0);
        t += 5;
      }
      if (mode != Mode::kNone) {
        const bool has_long_chain = mode == Mode::kLongCallChain ||
                                    mode == Mode::kLongCallChainToReturn;
        const bool ends_with_indirect = mode == Mode::kIndirectAnchored ||
                                        mode == Mode::kIndirectDeadTrailing ||
                                        mode == Mode::kLongCallChainToReturn;
        const int calls = has_long_chain ? n + 8 : !ends_with_indirect;
        for (int i = 0; i < calls + ends_with_indirect; ++i) {
          expected_pcs.push_back(4u * svc->code.size());
          svc->code.emplace_back(i < calls ? "s_call_b64 s[0:1], 0"
                                           : "s_setpc_b64 s[0:1]");
          w.instructions.emplace_back(t, WaveInstCategory::SALU, 1, 0);
          t += 4;
        }
        if (mode == Mode::kIndirectDeadTrailing ||
            mode == Mode::kLongCallChainToReturn) {
          for (int k = 0; k < 128; ++k) svc->code.emplace_back("v_nop");
        }
        const uint64_t target_pc = 4u * svc->code.size();
        if (mode == Mode::kCallAnchored || ends_with_indirect) {
          w.pc_infos.emplace_back(w.instructions.size(),
                                  pcinfo_t{target_pc, 1});
        } else if (mode == Mode::kCallUnfilledAnchor) {
          w.pc_infos.emplace_back(w.instructions.size(), pcinfo_t{0, 0});
        }
      }
      expected_pcs.push_back(4u * svc->code.size());
      svc->code.emplace_back("s_endpgm");
      w.instructions.emplace_back(t, WaveInstCategory::MSG, 4, 0);
      w.end_time = t + 4;
      const auto raw = w.instructions;
      stitcher.stitch(w);
      ASSERT_EQ(w.instructions.size(), raw.size());
      for (size_t i = 0; i < w.instructions.size(); ++i) {
        EXPECT_EQ(w.instructions[i].pc.code_object_id, 1u);
        EXPECT_EQ(w.instructions[i].pc.address, expected_pcs[i]);
        EXPECT_EQ(w.instructions[i].time, raw[i].time);
        EXPECT_EQ(w.instructions[i].duration, raw[i].duration);
        EXPECT_EQ(w.instructions[i].category, raw[i].category);
        EXPECT_EQ(w.instructions[i].stall, raw[i].stall);
      }
      ASSERT_LE(my_rocperf_tool_last_stitch_wait_lookahead_steps(),
                static_cast<uint64_t>(16u * w.instructions.size()));
      EXPECT_LE(my_rocperf_tool_last_stitch_wait_bound_steps(),
                16u * w.instructions.size());
    }
  }

  // Soundness control: an explicit PC anchor (0x0c) that can itself reach a
  // backward direct call (0x10: s_call_b64 -2 -> 0x0c) must not prematurely
  // prune lookahead on the first visit to 0x0c before the call.
  {
    auto svc = std::make_shared<InlineCodeSvc>();
    svc->code = {"s_barrier_wait 0",      "s_barrier_wait 1", "v_nop", "v_nop",
                 "s_call_b64 s[0:1], -2", "s_endpgm"};
    Stitcher stitcher(svc, noop_stitch_cb, nullptr);
    stitcher.setgfxip(12);
    WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
    w.bIsComplete = true;
    w.instructions.emplace_back(4, WaveInstCategory::IMMED, 1, 0);
    w.instructions.emplace_back(8, WaveInstCategory::VALU, 1, 0);
    w.instructions.emplace_back(12, WaveInstCategory::VALU, 1, 0);
    w.instructions.emplace_back(16, WaveInstCategory::SALU, 1, 0);
    w.pc_infos.emplace_back(w.instructions.size(), pcinfo_t{0x0cu, 1});
    w.instructions.emplace_back(20, WaveInstCategory::VALU, 1, 0);
    w.instructions.emplace_back(24, WaveInstCategory::SALU, 1, 0);
    w.pc_infos.emplace_back(w.instructions.size(), pcinfo_t{0x14u, 1});
    w.instructions.emplace_back(28, WaveInstCategory::MSG, 4, 0);
    w.end_time = 32;
    stitcher.stitch(w);
    const std::vector<uint64_t> expected = {0x00, 0x04, 0x08, 0x0c,
                                            0x10, 0x0c, 0x10, 0x14};
    ASSERT_EQ(w.instructions.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(w.instructions[i].pc.code_object_id, 1u);
      EXPECT_EQ(w.instructions[i].pc.address, expected[i]);
    }
  }
}

TEST_F(LoadIssueStallTest,
       Gfx12WaitBoundsAvoidWalkingPastIndirectReturnAndRepeatedSegmentScans) {
  enum class Mode {
    kHelper,
    kHelperWithDeadCode,
    kFarCall,
    kNearTrap,
    kSkipAnchor
  };
  using Category = WaveInstCategory;
  for (int n : {128, 512, 1024}) {
    for (Mode mode : {Mode::kHelper, Mode::kHelperWithDeadCode, Mode::kFarCall,
                      Mode::kNearTrap, Mode::kSkipAnchor}) {
      SCOPED_TRACE(::testing::Message()
                   << "n=" << n << " mode=" << static_cast<int>(mode));
      auto svc = std::make_shared<InlineCodeSvc>();
      Stitcher stitcher(svc, noop_stitch_cb, nullptr);
      stitcher.setgfxip(12);
      WaveDataInternal w(0, 0, 0, 0, {0, 1}, true);
      w.bIsComplete = true;
      std::vector<pcinfo_t> expected;
      int64_t time = 0;
      auto emit = [&](Category category, pcinfo_t pc) {
        w.instructions.emplace_back(time, category, 2, 0);
        expected.push_back(pc);
        time += 4;
      };
      auto append = [&](const char* text, Category category) {
        emit(category, {4u * svc->code.size(), 1});
        svc->code.emplace_back(text);
      };
      auto anchor = [&](uint64_t address) {
        w.pc_infos.emplace_back(w.instructions.size(), pcinfo_t{address, 1});
      };

      if (mode == Mode::kHelper || mode == Mode::kHelperWithDeadCode ||
          mode == Mode::kSkipAnchor) {
        svc->code = {"s_barrier_wait 0", "v_nop", "s_call_b64 s[0:1], 2",
                     "s_cbranch_scc0 -4", "s_endpgm"};
        const uint64_t helper_pc = 4u * svc->code.size();
        if (mode == Mode::kSkipAnchor)
          svc->code.insert(svc->code.end(), n, "s_delay_alu 0");
        const uint64_t return_pc = 4u * svc->code.size();
        svc->code.emplace_back("s_setpc_b64 s[0:1]");
        if (mode == Mode::kHelperWithDeadCode)
          svc->code.insert(svc->code.end(), n, "v_nop");
        svc->code.emplace_back("s_endpgm");
        for (int i = 0; i < n; ++i) {
          emit(Category::IMMED, {0, 1});
          emit(Category::VALU, {4, 1});
          emit(Category::SALU, {8, 1});
          anchor(helper_pc);
          emit(Category::SALU, {return_pc, 1});
          anchor(12);
          emit(i + 1 == n ? Category::NEXT : Category::JUMP, {12, 1});
        }
        emit(Category::MSG, {16, 1});
      } else {
        for (int i = 0; i < n; ++i) {
          append("s_barrier_wait 0", Category::IMMED);
          append("v_nop", Category::VALU);
          if (mode == Mode::kFarCall) {
            append("s_call_b64 s[0:1], 1", Category::SALU);
            svc->code.emplace_back("s_nop 0");
          } else {
            emit(Category::TRAP, {0, 0});
          }
          anchor(4u * svc->code.size());
        }
        if (mode == Mode::kNearTrap) {
          append("s_setpc_b64 s[0:1]", Category::SALU);
          anchor(4u * svc->code.size());
        }
        append("s_endpgm", Category::MSG);
      }

      w.end_time = time;
      const auto raw = w.instructions;
      stitcher.stitch(w);
      ASSERT_EQ(w.instructions.size(), raw.size());
      for (size_t i = 0; i < raw.size(); ++i) {
        EXPECT_EQ(w.instructions[i].pc.code_object_id,
                  expected[i].code_object_id);
        EXPECT_EQ(w.instructions[i].pc.address, expected[i].address);
        EXPECT_EQ(w.instructions[i].time, raw[i].time);
        EXPECT_EQ(w.instructions[i].duration, raw[i].duration);
        EXPECT_EQ(w.instructions[i].category, raw[i].category);
        EXPECT_EQ(w.instructions[i].stall, raw[i].stall);
      }
      const auto bound_steps = my_rocperf_tool_last_stitch_wait_bound_steps();
      if (mode == Mode::kSkipAnchor)
        EXPECT_GE(bound_steps, static_cast<uint64_t>(n));
      EXPECT_LE(bound_steps, 16u * raw.size());
      EXPECT_LE(my_rocperf_tool_last_stitch_wait_lookahead_steps(),
                16u * raw.size());
    }
  }
}

}  // namespace
}  // namespace my_rocperf_tool
