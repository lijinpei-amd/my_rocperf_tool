#include "my_rocperf_tool/wave_analysis.h"

#include "my_rocperf_tool/inst_kind.h"
#include "my_rocperf_tool/loop_detection.h"
#include "my_rocperf_tool/loop_profile.h"

#include "synthetic_wave.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <variant>

namespace my_rocperf_tool {
namespace {

WaveAnalysisOptions options_with(DurationCheck duration_check) {
  WaveAnalysisOptions options;
  options.duration_check = duration_check;
  return options;
}

// The rows and summary of `edge` aggregated over the waves of `result` that
// have it. The rows view `body`, which must outlive them.
LoopRecordMetrics loop_metrics(const WaveAnalysisResult& result,
                               const LoopBody& body,
                               const BackEdge& edge = kLoop) {
  LoopRecord record{edge, {}, 0, std::nullopt};
  for (const auto& wave : result.wave_loops) {
    for (const auto& loop : wave.loops) {
      if (loop.back_edge == edge) {
        record.stats += loop.stats;
        record.wave_count++;
      }
    }
  }
  return result.profile.metrics(record, body);
}

TEST(WaveAnalysisTest, CoalescesBarrierTokenPairIntoOneRecord) {
  KindTable table{{{kLoopHeader, kBarrierKind}}};
  WaveBuilder builder;
  builder.at(kPrologue, kSalu, /*time=*/0, /*duration=*/4);
  for (int pass = 0; pass < 2; pass++) {
    const int64_t start = 50 * pass;
    builder.at(kLoopHeader, kMessage, start + 10, /*duration=*/5, /*stall=*/3)
        .at(kLoopHeader, kImmed, start + 15, /*duration=*/7, /*stall=*/2)
        .at(kLoopHeader + 4, kSalu, start + 30, /*duration=*/4)
        .at(kLoopHeader + 8, kSalu, start + 40, /*duration=*/4)
        .at(kLoopBranch, pass == 0 ? kJump : kNext, start + 50,
            /*duration=*/4);
  }
  WaveAnalysis analysis(WaveAnalysisOptions{}, table.classifier());

  analysis.add_wave(builder.wave());
  auto result = std::move(analysis).finish();

  EXPECT_EQ(result.counts.insts, 1 + 2 * 4u);
  auto body = list_body(kLoop);
  auto metrics = loop_metrics(result, body);
  auto barrier = row_at(metrics, kLoopHeader);
  EXPECT_EQ(barrier.n, 2u);
  EXPECT_EQ(barrier.dur, 2 * 12u);
  EXPECT_EQ(barrier.stall, 2 * 5u);
  // Each pass's barrier starts 6 cycles after the end of the record before
  // it.
  EXPECT_EQ(barrier.idle, 2 * 6u);
  // Idle after the barrier runs from the end of the merged record.
  EXPECT_EQ(row_at(metrics, kLoopHeader + 4).idle, 2 * 8u);
}

TEST(WaveAnalysisTest, CoalescedBarrierSaturates) {
  constexpr int32_t kDurationMax = std::numeric_limits<int32_t>::max();
  constexpr uint32_t kStallMax = (1u << 24) - 1;
  KindTable table{{{kLoopHeader, kBarrierKind}}};
  WaveBuilder builder;
  for (int pass = 0; pass < 2; pass++) {
    const int64_t start = 2 * pass * int64_t{kDurationMax};
    builder.at(kLoopHeader, kMessage, start, kDurationMax - 1, kStallMax - 1)
        .at(kLoopHeader, kImmed, start + kDurationMax - 1, /*duration=*/5,
            /*stall=*/5)
        .at(kLoopBranch, pass == 0 ? kJump : kNext, start + kDurationMax + 10,
            /*duration=*/1);
  }
  WaveAnalysis analysis(WaveAnalysisOptions{}, table.classifier());

  analysis.add_wave(builder.wave());
  auto result = std::move(analysis).finish();

  auto body = list_body(kLoop);
  auto barrier = row_at(loop_metrics(result, body), kLoopHeader);
  EXPECT_EQ(barrier.n, 2u);
  EXPECT_EQ(barrier.dur, 2 * uint64_t{kDurationMax});
  EXPECT_EQ(barrier.stall, 2 * uint64_t{kStallMax});
}

TEST(WaveAnalysisTest, SimdFilterDropsOtherWavesBeforeAnyAccumulator) {
  KindTable table;
  WaveBuilder kept(/*simd=*/1);
  kept.iteration(/*branch_taken=*/true)
      .iteration(/*branch_taken=*/true)
      .iteration(/*branch_taken=*/false);
  // Another SIMD runs a loop elsewhere, whose branch records would fail the
  // duration check.
  constexpr uint64_t kOtherHeader = 0x200;
  constexpr BackEdge kOtherLoop{kCodeObject, kOtherHeader + 4, kOtherHeader};
  WaveBuilder dropped(/*simd=*/2);
  for (int pass = 0; pass < 3; pass++)
    dropped.inst(kOtherHeader, kValu)
        .at(kOtherHeader + 4, pass < 2 ? kJump : kNext, 100 * pass + 50,
            /*duration=*/1, /*stall=*/9);
  WaveAnalysisOptions options;
  options.simd = 1;
  options.mfma_coexec = true;
  WaveAnalysis analysis(options, table.classifier());

  analysis.add_wave(dropped.wave());
  analysis.add_wave(kept.wave());
  auto result = std::move(analysis).finish();

  EXPECT_EQ(result.counts.waves, 1u);
  EXPECT_EQ(result.counts.waves_filtered, 1u);
  EXPECT_EQ(result.counts.insts, 12u);
  EXPECT_EQ(result.counts.loop_waves, 1u);
  EXPECT_EQ(result.counts.loops, 1u);
  ASSERT_EQ(result.wave_loops.size(), 1u);
  EXPECT_EQ(result.wave_loops[0].simd, 1);
  // The dropped wave is not numbered either.
  EXPECT_EQ(result.wave_loops[0].wave_index, 0u);
  auto body = list_body(kLoop);
  for (const auto& row : loop_metrics(result, body).rows) EXPECT_EQ(row.n, 3u);
  auto other_body = list_body(kOtherLoop);
  for (const auto& row : loop_metrics(result, other_body, kOtherLoop).rows) {
    EXPECT_FALSE(row.has_stats);
    EXPECT_EQ(row.rel_issue, 0u);
    EXPECT_EQ(row.bubble, 0u);
  }
  EXPECT_TRUE(result.diagnostics.empty());
  EXPECT_FALSE(result.duration_check_failure);
}

TEST(WaveAnalysisTest, WithoutWaveLoopRowsOnlyTheAggregateHasRows) {
  KindTable table;
  WaveBuilder builder;
  builder.iteration(/*branch_taken=*/true).iteration(/*branch_taken=*/false);
  WaveAnalysisOptions options;
  options.wave_loop_rows = false;
  WaveAnalysis analysis(options, table.classifier());

  analysis.add_wave(builder.wave());
  auto result = std::move(analysis).finish();

  ASSERT_EQ(result.wave_loops.size(), 1u);
  const auto& wave = result.wave_loops[0];
  ASSERT_EQ(wave.loops.size(), 1u);
  auto body = list_body(kLoop);
  LoopRecord wave_record{kLoop, wave.loops[0].stats, 1, wave.wave_index};
  EXPECT_TRUE(result.profile.metrics(wave_record, body).rows.empty());
  EXPECT_EQ(loop_metrics(result, body).rows.size(), body.size());
}

// MFMA tests: a loop body of two MFMAs, a VALU and the branch, run twice with
// passes 100 cycles apart so no shadow reaches into the next pass.
constexpr uint64_t kMfma1 = kLoopHeader;
constexpr uint64_t kMfma2 = kLoopHeader + 4;
constexpr uint64_t kValuInLoop = kLoopHeader + 8;
constexpr int64_t kPassCycles = 100;

KindTable mfma_table() {
  return KindTable{{{kMfma1, kMfmaKind}, {kMfma2, kMfmaKind}}};
}

WaveAnalysisResult analyze_mfma_loop(KindTable& table, WaveBuilder& builder) {
  WaveAnalysisOptions options;
  options.mfma_coexec = true;
  WaveAnalysis analysis(options, table.classifier());
  analysis.add_wave(builder.wave());
  auto result = std::move(analysis).finish();
  EXPECT_EQ(result.counts.loops, 1u);
  return result;
}

TEST(WaveAnalysisMfmaTest, OverlapWithinOneGranuleIsNotReported) {
  static_assert(kSyntheticMfmaCycles - kAttTimestampGranule == 12);
  auto table = mfma_table();
  WaveBuilder builder;
  for (int pass = 0; pass < 2; pass++) {
    const int64_t start = pass * kPassCycles;
    builder.at(kMfma1, kValu, start, /*duration=*/4)
        .at(kMfma2, kValu, start + 12, /*duration=*/4)
        .at(kValuInLoop, kValu, start + 20, /*duration=*/4)
        .at(kLoopBranch, pass == 0 ? kJump : kNext, start + 30,
            /*duration=*/2);
  }

  auto result = analyze_mfma_loop(table, builder);

  EXPECT_TRUE(result.diagnostics.empty());
}

TEST(WaveAnalysisMfmaTest, LargerOverlapIsReported) {
  auto table = mfma_table();
  WaveBuilder builder;
  for (int pass = 0; pass < 2; pass++) {
    const int64_t start = pass * kPassCycles;
    builder.at(kMfma1, kValu, start, /*duration=*/4)
        .at(kMfma2, kValu, start + 11, /*duration=*/4)
        .at(kLoopBranch, pass == 0 ? kJump : kNext, start + 30,
            /*duration=*/2);
  }

  auto result = analyze_mfma_loop(table, builder);

  ASSERT_EQ(result.diagnostics.size(), 2u);
  for (int pass = 0; pass < 2; pass++) {
    const auto* overlap =
        std::get_if<MfmaShadowOverlap>(&result.diagnostics[pass]);
    ASSERT_NE(overlap, nullptr);
    EXPECT_EQ(overlap->pc.address, kMfma2);
    EXPECT_EQ(overlap->pc.code_object_id, kCodeObject);
    EXPECT_EQ(overlap->issue_point, pass * kPassCycles + 11);
    EXPECT_EQ(overlap->shadow_end, pass * kPassCycles + kSyntheticMfmaCycles);
  }
}

TEST(WaveAnalysisMfmaTest, ShadowEndNeverRewinds) {
  auto table = mfma_table();
  WaveBuilder builder;
  for (int pass = 0; pass < 2; pass++) {
    const int64_t start = pass * kPassCycles;
    // The first MFMA stalls, so the second issues before it: the shadow end
    // stays at the first's start + 10 + 16 = 26, and does not drop to the
    // second's 2 + 16 = 18.
    builder.at(kMfma1, kValu, start, /*duration=*/12, /*stall=*/10)
        .at(kMfma2, kValu, start + 2, /*duration=*/4)
        .at(kValuInLoop, kValu, start + 20, /*duration=*/6)
        .at(kLoopBranch, pass == 0 ? kJump : kNext, start + 40,
            /*duration=*/1);
  }

  auto result = analyze_mfma_loop(table, builder);

  auto body = list_body(kLoop, table.kinds);
  auto metrics = loop_metrics(result, body);
  EXPECT_EQ(row_at(metrics, kValuInLoop).bubble, 0u);
  EXPECT_EQ(row_at(metrics, kLoopBranch).bubble, 2u);
}

TEST(WaveAnalysisMfmaTest, BubbleIsTheUncoveredPartOfANonMfma) {
  KindTable table{{{kMfma1, kMfmaKind}}};
  WaveBuilder builder;
  for (int pass = 0; pass < 2; pass++) {
    const int64_t start = pass * kPassCycles;
    // The shadow covers [start, start + 16).
    builder
        .at(kMfma1, kValu, start, /*duration=*/4)
        // Ends at 8: covered.
        .at(kLoopHeader + 4, kValu, start + 4, /*duration=*/4)
        // Ends at 20: its last 4 cycles are uncovered.
        .at(kLoopHeader + 8, kValu, start + 14, /*duration=*/6)
        // Ends at 33, 17 cycles past the shadow, so all 3 of its cycles are.
        .at(kLoopBranch, pass == 0 ? kJump : kNext, start + 30,
            /*duration=*/3);
  }

  auto result = analyze_mfma_loop(table, builder);

  auto body = list_body(kLoop, table.kinds);
  auto metrics = loop_metrics(result, body);
  EXPECT_EQ(row_at(metrics, kLoopHeader + 4).bubble, 0u);
  EXPECT_EQ(row_at(metrics, kLoopHeader + 8).bubble, 2 * 4u);
  EXPECT_EQ(row_at(metrics, kLoopBranch).bubble, 2 * 3u);
  // Once per PC, not once per record.
  EXPECT_EQ(table.calls, 4);
}

TEST(WaveAnalysisTest, RelativeIssueResetsAtLoopHeader) {
  KindTable table;
  WaveBuilder builder;
  builder.inst(kPrologue, kSalu)
      .iteration(/*branch_taken=*/true)
      .wait(1000)
      .iteration(/*branch_taken=*/true)
      .wait(77)
      .iteration(/*branch_taken=*/false)
      .inst(kEpilogue, kSalu);
  WaveAnalysis analysis(WaveAnalysisOptions{}, table.classifier());

  analysis.add_wave(builder.wave());
  auto result = std::move(analysis).finish();

  // Each pass's records issue 0, 10, 20 and 30 cycles after its header,
  // however long the waits between passes.
  auto body = list_body(kLoop);
  auto metrics = loop_metrics(result, body);
  for (uint64_t i = 0; i < 4; i++)
    EXPECT_EQ(row_at(metrics, kLoopHeader + 4 * i).rel_issue, 3 * i * kSpacing);
}

TEST(WaveAnalysisTest, ThreeIterationsOfAFourInstructionLoop) {
  KindTable table;
  WaveBuilder builder;
  builder.inst(kPrologue, kSalu)
      .iteration(/*branch_taken=*/true)
      .iteration(/*branch_taken=*/true)
      .iteration(/*branch_taken=*/false)
      .inst(kEpilogue, kSalu);
  WaveAnalysis analysis(WaveAnalysisOptions{}, table.classifier());

  analysis.add_wave(builder.wave());
  auto result = std::move(analysis).finish();

  EXPECT_EQ(result.counts.waves, 1u);
  EXPECT_EQ(result.counts.insts, 14u);
  EXPECT_EQ(result.counts.loop_waves, 1u);
  EXPECT_EQ(result.counts.loops, 1u);
  ASSERT_EQ(result.wave_loops.size(), 1u);
  ASSERT_EQ(result.wave_loops[0].loops.size(), 1u);
  const auto& loop = result.wave_loops[0].loops[0];
  EXPECT_EQ(loop.back_edge, kLoop);
  EXPECT_EQ(loop.stats.iteration_count, 3u);
  EXPECT_EQ(loop.stats.total_inst_count, 12u);
  EXPECT_EQ(loop.stats.total_duration, 12u * kDuration);
  EXPECT_EQ(loop.stats.total_stall, 12u * kStall);
  EXPECT_EQ(loop.stats.total_idle, 12u * (kSpacing - kDuration));
  auto body = list_body(kLoop);
  for (const auto& row : loop_metrics(result, body).rows) EXPECT_EQ(row.n, 3u);
  // Guards lazy classification on purpose: only the per-loop MFMA analysis,
  // off here, and an assert on s_barrier token pairs ask for kinds.
  EXPECT_EQ(table.calls, 0);
}

// A record without a PC is not an instruction of the wave: it is neither
// counted nor checked, and adds nothing to a loop's stats or rows, nor to the
// idle time of the record after it.
TEST(WaveAnalysisTest, SkipsNullPcRecords) {
  KindTable table;
  WaveBuilder builder;
  builder.inst(kPrologue, kSalu);
  for (int pass = 0; pass < 3; pass++)
    builder.inst(kLoopHeader, kValu)
        .null_pc()
        .inst(kLoopHeader + 4, kValu)
        .inst(kLoopHeader + 8, kSalu)
        .null_pc()
        .inst(kLoopBranch, pass < 2 ? kJump : kNext);
  builder.inst(kEpilogue, kSalu);
  WaveAnalysis analysis(options_with(DurationCheck::Error), table.classifier());

  analysis.add_wave(builder.wave());
  auto result = std::move(analysis).finish();

  EXPECT_EQ(result.counts.insts, 14u);
  EXPECT_TRUE(result.diagnostics.empty());
  EXPECT_FALSE(result.duration_check_failure);
  ASSERT_EQ(result.wave_loops.size(), 1u);
  ASSERT_EQ(result.wave_loops[0].loops.size(), 1u);
  const auto& stats = result.wave_loops[0].loops[0].stats;
  EXPECT_EQ(stats.iteration_count, 3u);
  EXPECT_EQ(stats.total_inst_count, 12u);
  EXPECT_EQ(stats.total_duration, 12u * kDuration);
  EXPECT_EQ(stats.total_stall, 12u * kStall);
  EXPECT_EQ(stats.total_idle, 12u * (kSpacing - kDuration));
  auto body = list_body(kLoop);
  for (const auto& row : loop_metrics(result, body).rows) {
    EXPECT_EQ(row.n, 3u);
    EXPECT_EQ(row.dur, 3u * kDuration);
    EXPECT_EQ(row.stall, 3u * kStall);
    EXPECT_EQ(row.idle, 3u * (kSpacing - kDuration));
  }
}

// Coalescing runs before loop detection and the per-loop analyses, so each
// pass's barrier reaches them as one record.
TEST(WaveAnalysisTest, LoopAnalysesSeeTheCoalescedBarrier) {
  constexpr uint64_t kBarrier = kLoopHeader + 4;
  KindTable table{{{kBarrier, kBarrierKind}}};
  WaveBuilder builder;
  for (int pass = 0; pass < 3; pass++) {
    const int64_t start = pass * kPassCycles;
    builder.at(kLoopHeader, kValu, start, /*duration=*/4)
        .at(kBarrier, kMessage, start + 10, /*duration=*/5, /*stall=*/3)
        .at(kBarrier, kImmed, start + 15, /*duration=*/7, /*stall=*/2)
        .at(kLoopHeader + 8, kSalu, start + 30, /*duration=*/4)
        .at(kLoopBranch, pass < 2 ? kJump : kNext, start + 40,
            /*duration=*/2);
  }
  WaveAnalysisOptions options;
  options.mfma_coexec = true;
  WaveAnalysis analysis(options, table.classifier());

  analysis.add_wave(builder.wave());
  auto result = std::move(analysis).finish();

  ASSERT_EQ(result.wave_loops.size(), 1u);
  ASSERT_EQ(result.wave_loops[0].loops.size(), 1u);
  const auto& loop = result.wave_loops[0].loops[0];
  EXPECT_EQ(loop.back_edge, kLoop);
  EXPECT_EQ(loop.stats.iteration_count, 3u);
  EXPECT_EQ(loop.stats.total_inst_count, 3 * 4u);
  auto body = list_body(kLoop);
  auto barrier = row_at(loop_metrics(result, body), kBarrier);
  EXPECT_EQ(barrier.n, 3u);
  // The merged record issues after both tokens' stalls: 10 + 3 + 2 cycles
  // after the header.
  EXPECT_EQ(barrier.rel_issue, 3 * 15u);
  // No MFMA shadow covers any of its 5 + 7 cycles.
  EXPECT_EQ(barrier.bubble, 3 * 12u);
}

// Two passes through the loop body, in each of which records 0x104 and 0x108
// stall longer than they last.
WaveAnalysisResult analyze_with_duration_check(DurationCheck duration_check) {
  KindTable table;
  WaveBuilder builder;
  for (int pass = 0; pass < 2; pass++) {
    const int64_t start = 40 * pass;
    builder.at(0x100, kValu, start, /*duration=*/4, /*stall=*/1)
        .at(0x104, kValu, start + 10, /*duration=*/2, /*stall=*/5)
        .at(0x108, kValu, start + 20, /*duration=*/1, /*stall=*/3)
        .at(kLoopBranch, pass == 0 ? kJump : kNext, start + 30,
            /*duration=*/2);
  }
  WaveAnalysis analysis(options_with(duration_check), table.classifier());
  analysis.add_wave(builder.wave());
  return std::move(analysis).finish();
}

// The offending records reach the loop profile, issuing in no time.
void expect_records_kept(const WaveAnalysisResult& result) {
  auto body = list_body(kLoop);
  auto metrics = loop_metrics(result, body);
  EXPECT_EQ(row_at(metrics, 0x100).issue, 2 * 3u);
  auto first = row_at(metrics, 0x104);
  EXPECT_EQ(first.n, 2u);
  EXPECT_EQ(first.dur, 2 * 2u);
  EXPECT_EQ(first.stall, 2 * 5u);
  EXPECT_EQ(first.issue, 0u);
  auto second = row_at(metrics, 0x108);
  EXPECT_EQ(second.n, 2u);
  EXPECT_EQ(second.issue, 0u);
}

TEST(WaveAnalysisDurationCheckTest, OffChecksNothing) {
  auto result = analyze_with_duration_check(DurationCheck::Off);

  EXPECT_TRUE(result.diagnostics.empty());
  EXPECT_FALSE(result.duration_check_failure);
  expect_records_kept(result);
}

TEST(WaveAnalysisDurationCheckTest, WarnReportsEachRecordAndKeepsThem) {
  auto result = analyze_with_duration_check(DurationCheck::Warn);

  ASSERT_EQ(result.diagnostics.size(), 4u);
  const auto* first = std::get_if<DurationBelowStall>(&result.diagnostics[0]);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->pc.address, 0x104u);
  EXPECT_EQ(first->pc.code_object_id, kCodeObject);
  EXPECT_EQ(first->duration, 2);
  EXPECT_EQ(first->stall, 5u);
  for (int i = 1; i < 4; i++) {
    const auto* next = std::get_if<DurationBelowStall>(&result.diagnostics[i]);
    ASSERT_NE(next, nullptr);
    EXPECT_EQ(next->pc.address, i % 2 ? 0x108u : 0x104u);
  }
  EXPECT_FALSE(result.duration_check_failure);
  expect_records_kept(result);
}

TEST(WaveAnalysisDurationCheckTest, ErrorCountsRecordsAndKeepsTheFirst) {
  auto result = analyze_with_duration_check(DurationCheck::Error);

  EXPECT_TRUE(result.diagnostics.empty());
  ASSERT_TRUE(result.duration_check_failure);
  EXPECT_EQ(result.duration_check_failure->records, 4u);
  const auto& first = result.duration_check_failure->first;
  EXPECT_EQ(first.pc.address, 0x104u);
  EXPECT_EQ(first.pc.code_object_id, kCodeObject);
  EXPECT_EQ(first.duration, 2);
  EXPECT_EQ(first.stall, 5u);
}

TEST(WaveAnalysisTest, InstProfileSeesTheCoalescedWholeWave) {
  KindTable table{{{0xf0, kBarrierKind}}};
  WaveBuilder b;
  b.at(0xf0, kMessage, 0, 5, 3)
      .at(0xf0, kImmed, 5, 7, 2)
      .iteration(true)
      .iteration(false);
  WaveAnalysisOptions options;
  options.inst_profile = InstProfileKind::Static;
  options.aggregate = AggregateScope::All;
  options.detect_loops = false;
  WaveAnalysis analysis(options, table.classifier());
  analysis.add_wave(b.wave());
  auto result = std::move(analysis).finish();
  ASSERT_TRUE(result.inst_profile.has_value());
  auto groups = std::move(*result.inst_profile).groups();
  ASSERT_EQ(groups.size(), 1u);
  ASSERT_EQ(groups[0].rows.size(), 5u);
  EXPECT_EQ(groups[0].rows[0].pc.address, 0xf0u);
  EXPECT_EQ(groups[0].rows[0].sums.n, 1u);
  EXPECT_EQ(groups[0].rows[0].sums.dur, 12u);
  EXPECT_EQ(groups[0].rows[0].sums.stall, 5u);
  EXPECT_EQ(groups[0].rows[1].pc.address, kLoopHeader);
  EXPECT_EQ(groups[0].rows[1].sums.n, 2u);
  EXPECT_EQ(result.counts.insts, 9u);
  EXPECT_TRUE(result.wave_loops.empty());
  EXPECT_EQ(table.calls, 5);
}

TEST(WaveAnalysisTest, InstProfileOverlapsBecomeDiagnostics) {
  KindTable table{{{0xf0, kMfmaKind}, {0x100, kMfmaKind}}};
  WaveBuilder b;
  b.at(0xf0, kValu, 0, 4).at(0x100, kValu, 8, 4);
  WaveAnalysisOptions options;
  options.inst_profile = InstProfileKind::Dynamic;
  options.mfma_coexec = true;
  options.detect_loops = false;
  WaveAnalysis analysis(options, table.classifier());
  analysis.add_wave(b.wave());
  auto result = std::move(analysis).finish();
  ASSERT_EQ(result.diagnostics.size(), 1u);
  const auto* overlap = std::get_if<MfmaShadowOverlap>(&result.diagnostics[0]);
  ASSERT_NE(overlap, nullptr);
  EXPECT_EQ(overlap->pc.address, 0x100u);
  EXPECT_EQ(overlap->issue_point, 8);
  EXPECT_EQ(overlap->shadow_end, 16);
}

TEST(WaveAnalysisTest, SimdFilterDropsWavesBeforeTheInstProfile) {
  KindTable table;
  WaveBuilder dropped(0, 0), kept(1, 2);
  dropped.at(0x200, kValu, 0, 1, 9);
  kept.inst(0xf0, kValu);
  WaveAnalysisOptions options;
  options.inst_profile = InstProfileKind::Static;
  options.aggregate = AggregateScope::SimdSlot;
  options.simd = 1;
  options.detect_loops = false;
  WaveAnalysis analysis(options, table.classifier());
  analysis.add_wave(dropped.wave());
  analysis.add_wave(kept.wave());
  auto result = std::move(analysis).finish();
  ASSERT_TRUE(result.inst_profile.has_value());
  auto groups = std::move(*result.inst_profile).groups();
  ASSERT_EQ(groups.size(), 1u);
  EXPECT_EQ(groups[0].slot.simd, 1);
  EXPECT_EQ(groups[0].slot.wave_id, 2);
  EXPECT_EQ(groups[0].summary.waves, 1u);
  ASSERT_EQ(groups[0].rows.size(), 1u);
  EXPECT_EQ(groups[0].rows[0].pc.address, 0xf0u);
  EXPECT_EQ(result.counts.waves_filtered, 1u);
  EXPECT_TRUE(result.diagnostics.empty());
  EXPECT_FALSE(result.duration_check_failure);
}

TEST(WaveAnalysisTest, NoInstProfileUnlessAsked) {
  KindTable table;
  WaveBuilder b;
  b.inst(0xf0, kValu);
  WaveAnalysis analysis(WaveAnalysisOptions{}, table.classifier());
  analysis.add_wave(b.wave());
  auto result = std::move(analysis).finish();
  EXPECT_FALSE(result.inst_profile.has_value());
}

TEST(WaveAnalysisTest, PreservesConsecutiveSamePcBranches) {
  constexpr uint64_t kSelfPc = 0x100;
  constexpr BackEdge kSelfEdge{kCodeObject, kSelfPc, kSelfPc};

  for (uint32_t execs : {2u, 3u}) {
    SCOPED_TRACE(execs);
    KindTable table;
    WaveBuilder b;
    for (uint32_t i = 0; i < execs; ++i) {
      b.at(kSelfPc, kJump, /*time=*/static_cast<int64_t>(i) * 4, /*duration=*/4,
           /*stall=*/0);
    }

    WaveAnalysisOptions options;
    options.detect_loops = true;
    options.inst_profile = InstProfileKind::Dynamic;
    options.aggregate = AggregateScope::All;
    WaveAnalysis analysis(options, table.classifier());
    analysis.add_wave(b.wave());
    auto result = std::move(analysis).finish();

    EXPECT_EQ(result.counts.waves, 1u);
    EXPECT_EQ(result.counts.insts, execs);

    ASSERT_TRUE(result.inst_profile.has_value());
    auto groups = std::move(*result.inst_profile).groups();
    ASSERT_EQ(groups.size(), 1u);
    EXPECT_DOUBLE_EQ(groups[0].summary.avg_records, static_cast<double>(execs));
    ASSERT_EQ(groups[0].rows.size(), execs);
    for (uint32_t i = 0; i < execs; ++i) {
      EXPECT_EQ(groups[0].rows[i].pc.address, kSelfPc);
      EXPECT_EQ(groups[0].rows[i].occurrence, i + 1);
      EXPECT_EQ(groups[0].rows[i].sums.n, 1u);
      EXPECT_EQ(groups[0].rows[i].sums.dur, 4u);
    }

    ASSERT_EQ(result.wave_loops.size(), 1u);
    ASSERT_EQ(result.wave_loops[0].loops.size(), 1u);
    EXPECT_EQ(result.wave_loops[0].loops[0].back_edge, kSelfEdge);
    EXPECT_EQ(result.wave_loops[0].loops[0].stats.iteration_count, execs);
    EXPECT_EQ(result.wave_loops[0].loops[0].stats.total_inst_count, execs);
    EXPECT_EQ(result.wave_loops[0].loops[0].stats.total_duration, execs * 4u);
  }
}

TEST(WaveAnalysisTest, CoalescesOnlyContiguousClassicBarrierMessageImmedPair) {
  constexpr uint64_t kBarrierValid = 0x100;
  constexpr uint64_t kBarrierReversed = 0x104;
  constexpr uint64_t kBarrierSameMsg = 0x108;
  constexpr uint64_t kBarrierSameImmed = 0x10c;
  constexpr uint64_t kBarrierGap = 0x110;
  constexpr uint64_t kNonBarrierPair = 0x114;
  KindTable table{{{kBarrierValid, kBarrierKind},
                   {kBarrierReversed, kBarrierKind},
                   {kBarrierSameMsg, kBarrierKind},
                   {kBarrierSameImmed, kBarrierKind},
                   {kBarrierGap, kBarrierKind}}};

  WaveBuilder b;
  // Genuine classic-barrier MESSAGE + IMMED contiguous pair -> coalesced (1).
  b.at(kBarrierValid, kMessage, /*time=*/0, /*duration=*/5, /*stall=*/2)
      .at(kBarrierValid, kImmed, /*time=*/5, /*duration=*/7, /*stall=*/3);
  // Consecutive null-PC placeholders -> uncounted, must not abort or merge.
  b.null_pc().null_pc();
  // Reversed tokens (IMMED then MESSAGE) at classic barrier -> separate (2).
  b.at(kBarrierReversed, kImmed, /*time=*/20, /*duration=*/4, /*stall=*/1)
      .at(kBarrierReversed, kMessage, /*time=*/24, /*duration=*/6, /*stall=*/1);
  // Same category (MESSAGE + MESSAGE) at classic barrier -> separate (2).
  b.at(kBarrierSameMsg, kMessage, /*time=*/40, /*duration=*/4, /*stall=*/0)
      .at(kBarrierSameMsg, kMessage, /*time=*/44, /*duration=*/4, /*stall=*/0);
  // Same category (IMMED + IMMED) at classic barrier -> separate (2).
  b.at(kBarrierSameImmed, kImmed, /*time=*/60, /*duration=*/4, /*stall=*/1)
      .at(kBarrierSameImmed, kImmed, /*time=*/64, /*duration=*/4, /*stall=*/1);
  // Timing gap between MESSAGE and IMMED at classic barrier -> separate (2).
  b.at(kBarrierGap, kMessage, /*time=*/80, /*duration=*/4, /*stall=*/1)
      .at(kBarrierGap, kImmed, /*time=*/88, /*duration=*/6, /*stall=*/2);
  // Contiguous MESSAGE + IMMED at non-barrier PC -> separate (2).
  b.at(kNonBarrierPair, kMessage, /*time=*/100, /*duration=*/4, /*stall=*/0)
      .at(kNonBarrierPair, kImmed, /*time=*/104, /*duration=*/4, /*stall=*/0);

  WaveAnalysisOptions options;
  options.detect_loops = false;
  options.inst_profile = InstProfileKind::Static;
  options.aggregate = AggregateScope::All;
  WaveAnalysis analysis(options, table.classifier());
  analysis.add_wave(b.wave());
  auto result = std::move(analysis).finish();

  EXPECT_EQ(result.counts.insts, 1u + 2u + 2u + 2u + 2u + 2u);
  ASSERT_TRUE(result.inst_profile.has_value());
  auto groups = std::move(*result.inst_profile).groups();
  ASSERT_EQ(groups.size(), 1u);
  ASSERT_EQ(groups[0].rows.size(), 6u);

  EXPECT_EQ(groups[0].rows[0].pc.address, kBarrierValid);
  EXPECT_EQ(groups[0].rows[0].sums.n, 1u);
  EXPECT_EQ(groups[0].rows[0].sums.dur, 12u);
  EXPECT_EQ(groups[0].rows[0].sums.stall, 5u);

  EXPECT_EQ(groups[0].rows[1].pc.address, kBarrierReversed);
  EXPECT_EQ(groups[0].rows[1].sums.n, 2u);
  EXPECT_EQ(groups[0].rows[1].sums.dur, 10u);

  EXPECT_EQ(groups[0].rows[2].pc.address, kBarrierSameMsg);
  EXPECT_EQ(groups[0].rows[2].sums.n, 2u);
  EXPECT_EQ(groups[0].rows[2].sums.dur, 8u);

  EXPECT_EQ(groups[0].rows[3].pc.address, kBarrierSameImmed);
  EXPECT_EQ(groups[0].rows[3].sums.n, 2u);
  EXPECT_EQ(groups[0].rows[3].sums.dur, 8u);

  EXPECT_EQ(groups[0].rows[4].pc.address, kBarrierGap);
  EXPECT_EQ(groups[0].rows[4].sums.n, 2u);
  EXPECT_EQ(groups[0].rows[4].sums.dur, 10u);

  EXPECT_EQ(groups[0].rows[5].pc.address, kNonBarrierPair);
  EXPECT_EQ(groups[0].rows[5].sums.n, 2u);
  EXPECT_EQ(groups[0].rows[5].sums.dur, 8u);
}

TEST(WaveAnalysisTest,
     BarrierImmedPairStaysSeparateAndNullPairNeverClassifies) {
  constexpr uint64_t kBarrierPc = 0x100;
  int null_pc_queries = 0;
  auto classifier = [&](const rocprofiler_thread_trace_decoder_pc_t& pc) {
    if (pc.code_object_id == 0) {
      null_pc_queries++;
      return kBarrierKind;
    }
    return pc.address == kBarrierPc ? kBarrierKind : InstKind{};
  };

  // Build records directly so {0, 0} carries a contiguous MESSAGE + IMMED pair
  // (exercises the attributed-PC guard in coalesce_barrier_tokens) followed by
  // two contiguous IMMED records at a classic-barrier PC (exercises the
  // cur.category == MESSAGE guard).
  std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
  auto push = [&](rocprofiler_thread_trace_decoder_pc_t p, Category cat,
                  int64_t time, int32_t dur) {
    rocprofiler_thread_trace_decoder_inst_t inst{};
    inst.pc = p;
    inst.category = cat;
    inst.time = time;
    inst.duration = dur;
    insts.push_back(inst);
  };
  push({0, 0}, kMessage, /*time=*/0, /*dur=*/4);
  push({0, 0}, kImmed, /*time=*/4, /*dur=*/4);
  push(pc(kBarrierPc), kImmed, /*time=*/10, /*dur=*/4);
  push(pc(kBarrierPc), kImmed, /*time=*/14, /*dur=*/4);

  rocprofiler_thread_trace_decoder_wave_t wave{};
  wave.instructions_array = insts.data();
  wave.instructions_size = insts.size();

  WaveAnalysisOptions options;
  options.detect_loops = false;
  options.inst_profile = InstProfileKind::Dynamic;
  options.aggregate = AggregateScope::All;
  WaveAnalysis analysis(options, classifier);
  analysis.add_wave(wave);
  auto result = std::move(analysis).finish();

  EXPECT_EQ(null_pc_queries, 0);
  EXPECT_EQ(result.counts.insts, 2u);
  ASSERT_TRUE(result.inst_profile.has_value());
  auto groups = std::move(*result.inst_profile).groups();
  ASSERT_EQ(groups.size(), 1u);
  ASSERT_EQ(groups[0].rows.size(), 2u);
  EXPECT_EQ(groups[0].rows[0].pc.address, kBarrierPc);
  EXPECT_EQ(groups[0].rows[0].occurrence, 1u);
  EXPECT_EQ(groups[0].rows[0].sums.n, 1u);
  EXPECT_EQ(groups[0].rows[0].sums.dur, 4u);
  EXPECT_EQ(groups[0].rows[1].pc.address, kBarrierPc);
  EXPECT_EQ(groups[0].rows[1].occurrence, 2u);
  EXPECT_EQ(groups[0].rows[1].sums.n, 1u);
  EXPECT_EQ(groups[0].rows[1].sums.dur, 4u);
}

TEST(WaveAnalysisTest,
     BarrierCoalescingRequiresMatchingAddressAndCodeObjectId) {
  constexpr uint64_t kAddrA = 0x100;
  constexpr uint64_t kAddrB = 0x104;
  constexpr uint64_t kObj1 = 1;
  constexpr uint64_t kObj2 = 2;

  auto run_pair = [](rocprofiler_thread_trace_decoder_pc_t first_pc,
                     rocprofiler_thread_trace_decoder_pc_t second_pc) {
    rocprofiler_thread_trace_decoder_inst_t insts[2]{};
    insts[0].pc = first_pc;
    insts[0].category = kMessage;
    insts[0].time = 0;
    insts[0].duration = 4;
    insts[1].pc = second_pc;
    insts[1].category = kImmed;
    insts[1].time = 4;
    insts[1].duration = 4;

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts;
    wave.instructions_size = 2;

    WaveAnalysisOptions options;
    options.detect_loops = false;
    options.inst_profile = InstProfileKind::Static;
    options.aggregate = AggregateScope::All;
    WaveAnalysis analysis(
        options, [first_pc](const rocprofiler_thread_trace_decoder_pc_t& pc) {
          return pc.address == first_pc.address &&
                         pc.code_object_id == first_pc.code_object_id
                     ? kBarrierKind
                     : InstKind{};
        });
    analysis.add_wave(wave);
    return std::move(analysis).finish();
  };

  // Same code object, different addresses -> must stay separate.
  {
    auto res = run_pair({kAddrA, kObj1}, {kAddrB, kObj1});
    EXPECT_EQ(res.counts.insts, 2u);
    ASSERT_TRUE(res.inst_profile.has_value());
    auto groups = std::move(*res.inst_profile).groups();
    ASSERT_EQ(groups.size(), 1u);
    ASSERT_EQ(groups[0].rows.size(), 2u);
    EXPECT_EQ(groups[0].rows[0].pc.code_object_id, kObj1);
    EXPECT_EQ(groups[0].rows[0].pc.address, kAddrA);
    EXPECT_EQ(groups[0].rows[0].sums.n, 1u);
    EXPECT_EQ(groups[0].rows[0].sums.dur, 4u);
    EXPECT_EQ(groups[0].rows[1].pc.code_object_id, kObj1);
    EXPECT_EQ(groups[0].rows[1].pc.address, kAddrB);
    EXPECT_EQ(groups[0].rows[1].sums.n, 1u);
    EXPECT_EQ(groups[0].rows[1].sums.dur, 4u);
  }

  // Same address, different nonzero code objects -> must stay separate.
  {
    auto res = run_pair({kAddrA, kObj1}, {kAddrA, kObj2});
    EXPECT_EQ(res.counts.insts, 2u);
    ASSERT_TRUE(res.inst_profile.has_value());
    auto groups = std::move(*res.inst_profile).groups();
    ASSERT_EQ(groups.size(), 1u);
    ASSERT_EQ(groups[0].rows.size(), 2u);
    EXPECT_EQ(groups[0].rows[0].pc.code_object_id, kObj1);
    EXPECT_EQ(groups[0].rows[0].pc.address, kAddrA);
    EXPECT_EQ(groups[0].rows[0].sums.n, 1u);
    EXPECT_EQ(groups[0].rows[0].sums.dur, 4u);
    EXPECT_EQ(groups[0].rows[1].pc.code_object_id, kObj2);
    EXPECT_EQ(groups[0].rows[1].pc.address, kAddrA);
    EXPECT_EQ(groups[0].rows[1].sums.n, 1u);
    EXPECT_EQ(groups[0].rows[1].sums.dur, 4u);
  }

  // Positive control: matching PC merges into one 8-cycle record.
  {
    auto res = run_pair({kAddrA, kObj1}, {kAddrA, kObj1});
    EXPECT_EQ(res.counts.insts, 1u);
    ASSERT_TRUE(res.inst_profile.has_value());
    auto groups = std::move(*res.inst_profile).groups();
    ASSERT_EQ(groups.size(), 1u);
    ASSERT_EQ(groups[0].rows.size(), 1u);
    EXPECT_EQ(groups[0].rows[0].pc.code_object_id, kObj1);
    EXPECT_EQ(groups[0].rows[0].pc.address, kAddrA);
    EXPECT_EQ(groups[0].rows[0].sums.n, 1u);
    EXPECT_EQ(groups[0].rows[0].sums.dur, 8u);
  }
}

TEST(WaveAnalysisTest, SamePcBranchesCoexistWithBarrierPairAndNullPc) {
  constexpr uint64_t kBarrierPc = 0xf0;
  constexpr uint64_t kSelfBranchPc = 0x100;
  constexpr BackEdge kSelfEdge{kCodeObject, kSelfBranchPc, kSelfBranchPc};
  KindTable table{{{kBarrierPc, kBarrierKind}}};

  WaveBuilder b;
  // Genuine barrier pair merges into 1 record (duration 12, stall 5).
  b.at(kBarrierPc, kMessage, /*time=*/0, /*duration=*/5, /*stall=*/2)
      .at(kBarrierPc, kImmed, /*time=*/5, /*duration=*/7, /*stall=*/3)
      .null_pc()
      // Three consecutive taken self-branch executions stay separate, with the
      // final taken JUMP landing immediately before a trailing {0, 0} record.
      .at(kSelfBranchPc, kJump, /*time=*/20, /*duration=*/4, /*stall=*/0)
      .at(kSelfBranchPc, kJump, /*time=*/24, /*duration=*/4, /*stall=*/0)
      .at(kSelfBranchPc, kJump, /*time=*/28, /*duration=*/4, /*stall=*/0)
      .null_pc();

  WaveAnalysisOptions options;
  options.detect_loops = true;
  options.inst_profile = InstProfileKind::Dynamic;
  options.aggregate = AggregateScope::All;
  WaveAnalysis analysis(options, table.classifier());
  analysis.add_wave(b.wave());
  auto result = std::move(analysis).finish();

  EXPECT_EQ(result.counts.insts, 4u);
  ASSERT_TRUE(result.inst_profile.has_value());
  auto groups = std::move(*result.inst_profile).groups();
  ASSERT_EQ(groups.size(), 1u);
  ASSERT_EQ(groups[0].rows.size(), 4u);
  EXPECT_EQ(groups[0].rows[0].pc.address, kBarrierPc);
  EXPECT_EQ(groups[0].rows[0].occurrence, 1u);
  EXPECT_EQ(groups[0].rows[0].sums.dur, 12u);
  EXPECT_EQ(groups[0].rows[0].sums.stall, 5u);
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_EQ(groups[0].rows[i + 1].pc.address, kSelfBranchPc);
    EXPECT_EQ(groups[0].rows[i + 1].occurrence, i + 1);
    EXPECT_EQ(groups[0].rows[i + 1].sums.dur, 4u);
  }
  ASSERT_EQ(result.wave_loops.size(), 1u);
  ASSERT_EQ(result.wave_loops[0].loops.size(), 1u);
  EXPECT_EQ(result.wave_loops[0].loops[0].back_edge, kSelfEdge);
  EXPECT_EQ(result.wave_loops[0].loops[0].stats.iteration_count, 3u);
  EXPECT_EQ(result.wave_loops[0].loops[0].stats.total_inst_count, 3u);
  EXPECT_EQ(result.wave_loops[0].loops[0].stats.total_duration, 12u);
}

TEST(WaveAnalysisTest,
     NegativeMergedBarrierDurationPreservesDiagnosticAndDoesNotWrapTotals) {
  constexpr uint64_t kBarrierPc = kLoopHeader;
  KindTable table{{{kBarrierPc, kBarrierKind}}};

  WaveBuilder b;
  // Pass 0: contiguous classic-barrier MESSAGE (dur=4) + IMMED (dur=-8) merges
  // to signed duration -4, followed by loop branch taken.
  b.at(kBarrierPc, kMessage, /*time=*/0, /*duration=*/4, /*stall=*/0)
      .at(kBarrierPc, kImmed, /*time=*/4, /*duration=*/-8, /*stall=*/0)
      .at(kLoopBranch, kJump, /*time=*/10, /*duration=*/4, /*stall=*/0)
      // Pass 1: healthy barrier (dur=6) + branch not taken.
      .at(kBarrierPc, kMessage, /*time=*/20, /*duration=*/2, /*stall=*/0)
      .at(kBarrierPc, kImmed, /*time=*/22, /*duration=*/4, /*stall=*/0)
      .at(kLoopBranch, kNext, /*time=*/30, /*duration=*/4, /*stall=*/0);

  WaveAnalysisOptions options;
  options.duration_check = DurationCheck::Warn;
  options.detect_loops = true;
  options.inst_profile = InstProfileKind::Static;
  options.aggregate = AggregateScope::All;

  WaveAnalysis analysis(options, table.classifier());
  analysis.add_wave(b.wave());
  auto result = std::move(analysis).finish();

  // Signed merged duration (-4) is preserved for the DurationBelowStall
  // diagnostic.
  ASSERT_EQ(result.diagnostics.size(), 1u);
  const auto* diag = std::get_if<DurationBelowStall>(&result.diagnostics[0]);
  ASSERT_NE(diag, nullptr);
  EXPECT_EQ(diag->pc.address, kBarrierPc);
  EXPECT_EQ(diag->duration, -4);
  EXPECT_EQ(diag->stall, 0u);

  // Unsigned totals clamp negative duration to 0 instead of wrapping to
  // UINT64_MAX - 3, and idle uses the clamped 0 duration when advancing
  // last_time: pass 0 barrier (time=0, clamped dur=0) -> branch at 10 gets 10
  // idle cycles (not 14); wave totals are 14 duration + 20 idle = 34 cycles.
  ASSERT_TRUE(result.inst_profile.has_value());
  auto groups = std::move(*result.inst_profile).groups();
  ASSERT_EQ(groups.size(), 1u);
  ASSERT_EQ(groups[0].rows.size(), 2u);
  EXPECT_EQ(groups[0].rows[0].pc.address, kBarrierPc);
  EXPECT_EQ(groups[0].rows[0].sums.n, 2u);
  EXPECT_EQ(groups[0].rows[0].sums.dur, 6u);
  EXPECT_EQ(groups[0].rows[0].sums.idle, 6u);
  EXPECT_EQ(groups[0].rows[1].pc.address, kLoopBranch);
  EXPECT_EQ(groups[0].rows[1].sums.dur, 8u);
  EXPECT_EQ(groups[0].rows[1].sums.idle, 14u);
  EXPECT_DOUBLE_EQ(groups[0].summary.avg_dur, 14.0);
  EXPECT_DOUBLE_EQ(groups[0].summary.avg_idle, 20.0);

  // Loop detection and LoopProfile also clamp negative duration to 0 for both
  // duration and idle (14 duration + 20 idle = 34 cycles).
  ASSERT_EQ(result.wave_loops.size(), 1u);
  ASSERT_EQ(result.wave_loops[0].loops.size(), 1u);
  EXPECT_EQ(result.wave_loops[0].loops[0].stats.total_duration, 14u);
  EXPECT_EQ(result.wave_loops[0].loops[0].stats.total_idle, 20u);
  auto body = list_body(kLoop, table.kinds);
  auto metrics = loop_metrics(result, body);
  EXPECT_EQ(row_at(metrics, kBarrierPc).dur, 6u);
  EXPECT_EQ(row_at(metrics, kBarrierPc).idle, 6u);
  EXPECT_EQ(row_at(metrics, kLoopBranch).idle, 14u);
}

}  // namespace
}  // namespace my_rocperf_tool
