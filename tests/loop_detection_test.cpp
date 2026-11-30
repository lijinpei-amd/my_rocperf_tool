#include "my_rocperf_tool/loop_detection.h"

#include "gtest/gtest.h"

#include "trace_decoder_types.h"

#include <cstdint>
#include <vector>

namespace my_rocperf_tool {
namespace {

constexpr auto kSalu = ROCPROFILER_THREAD_TRACE_DECODER_INST_SALU;
constexpr auto kValu = ROCPROFILER_THREAD_TRACE_DECODER_INST_VALU;
constexpr auto kJump = ROCPROFILER_THREAD_TRACE_DECODER_INST_JUMP;
constexpr auto kNext = ROCPROFILER_THREAD_TRACE_DECODER_INST_NEXT;

constexpr uint64_t kCodeObject = 1;

// Each attributed record starts kSpacing cycles after the previous one and
// lasts kDuration cycles, kStall of them stalled, so every record but the first
// is preceded by kIdle idle cycles.
constexpr int64_t kSpacing = 10;
constexpr int32_t kDuration = 4;
constexpr uint32_t kStall = 1;
constexpr uint64_t kIdle = kSpacing - kDuration;

// A straight-line prologue, a 4-instruction loop body closed by a conditional
// branch back to its header, and the instruction after the loop.
constexpr uint64_t kPrologue = 0xf0;
constexpr uint64_t kLoopHeader = 0x100;
constexpr uint64_t kLoopBranch = 0x10c;
constexpr uint64_t kEpilogue = 0x110;
constexpr uint64_t kBodySize = 4;

class WaveBuilder {
 public:
  WaveBuilder& inst(uint64_t addr,
                    rocprofiler_thread_trace_decoder_inst_category_t category) {
    rocprofiler_thread_trace_decoder_inst_t inst{};
    inst.category = category;
    inst.stall = kStall;
    inst.duration = kDuration;
    inst.time = next_time_;
    inst.pc = {addr, kCodeObject};
    insts_.push_back(inst);
    next_time_ += kSpacing;
    return *this;
  }

  // One pass through the loop body. A taken branch is the back-edge.
  WaveBuilder& iteration(bool branch_taken) {
    return inst(kLoopHeader, kValu)
        .inst(kLoopHeader + 4, kValu)
        .inst(kLoopHeader + 8, kSalu)
        .inst(kLoopBranch, branch_taken ? kJump : kNext);
  }

  // A record the decoder could not attribute to a code object. It overlaps
  // the next record's start, so timing it would zero that record's idle.
  WaveBuilder& null_pc() {
    rocprofiler_thread_trace_decoder_inst_t inst{};
    inst.category = kValu;
    inst.duration = 1000;
    inst.time = next_time_ - kSpacing / 2;
    insts_.push_back(inst);
    return *this;
  }

  // The wave points into this builder, which must outlive it.
  rocprofiler_thread_trace_decoder_wave_t wave() {
    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.cu = 1;
    wave.simd = 2;
    wave.wave_id = 3;
    wave.begin_time = 0;
    wave.instructions_size = insts_.size();
    wave.instructions_array = insts_.data();
    return wave;
  }

 private:
  std::vector<rocprofiler_thread_trace_decoder_inst_t> insts_;
  int64_t next_time_ = 0;
};

// Checks that `loop` is the body's back-edge, run `iterations` times.
void expect_body_loop(const DetectedLoop& loop, uint32_t iterations) {
  EXPECT_EQ(loop.back_edge.code_object_id, kCodeObject);
  EXPECT_EQ(loop.back_edge.source_addr, kLoopBranch);
  EXPECT_EQ(loop.back_edge.target_addr, kLoopHeader);
  EXPECT_EQ(loop.stats.iteration_count, iterations);
  const uint64_t insts = kBodySize * iterations;
  EXPECT_EQ(loop.stats.total_inst_count, insts);
  EXPECT_EQ(loop.stats.total_duration, insts * kDuration);
  EXPECT_EQ(loop.stats.total_stall, insts * kStall);
  EXPECT_EQ(loop.stats.total_idle, insts * kIdle);
}

TEST(DetectLoopsTest, CountsEachPassThroughTheBody) {
  WaveBuilder builder;
  builder.inst(kPrologue, kSalu)
      .iteration(/*branch_taken=*/true)
      .iteration(/*branch_taken=*/true)
      .iteration(/*branch_taken=*/false)
      .inst(kEpilogue, kSalu);

  auto info = detect_loops(builder.wave());

  EXPECT_EQ(info.cu, 1);
  EXPECT_EQ(info.simd, 2);
  EXPECT_EQ(info.wave_id, 3);
  ASSERT_EQ(info.loops.size(), 1u);
  expect_body_loop(info.loops[0], 3);
}

// No back-edge: a taken one yields at least 2 iterations, so `>= 2` cannot
// drop one.
TEST(DetectLoopsTest, IgnoresBodyRunOnce) {
  WaveBuilder builder;
  builder.inst(kPrologue, kSalu)
      .iteration(/*branch_taken=*/false)
      .inst(kEpilogue, kSalu);

  EXPECT_TRUE(detect_loops(builder.wave()).loops.empty());
}

// The smallest loop reported: the pass after the one back-edge counts too.
TEST(DetectLoopsTest, BackEdgeTakenOnceIsTwoIterations) {
  WaveBuilder builder;
  builder.inst(kPrologue, kSalu)
      .iteration(/*branch_taken=*/true)
      .iteration(/*branch_taken=*/false)
      .inst(kEpilogue, kSalu);

  auto info = detect_loops(builder.wave());

  ASSERT_EQ(info.loops.size(), 1u);
  expect_body_loop(info.loops[0], 2);
}

TEST(DetectLoopsTest, SkipsNullPcRecords) {
  WaveBuilder builder;
  builder.inst(kPrologue, kSalu);
  for (int i = 0; i < 3; i++) {
    builder.inst(kLoopHeader, kValu)
        .null_pc()
        .inst(kLoopHeader + 4, kValu)
        .inst(kLoopHeader + 8, kSalu)
        .null_pc()
        .inst(kLoopBranch, i < 2 ? kJump : kNext);
  }
  builder.inst(kEpilogue, kSalu);

  auto info = detect_loops(builder.wave());

  ASSERT_EQ(info.loops.size(), 1u);
  expect_body_loop(info.loops[0], 3);
}

// Re-entered inner loop (2 outer iterations x 3 inner iterations each) must
// flush the final pass of each inner invocation instead of merging it with the
// next invocation's first pass.
TEST(DetectLoopsTest, ReenteredInnerLoopCountsEveryPass) {
  constexpr uint64_t kOuterHeader = 0x200;
  constexpr uint64_t kInnerHeader = 0x204;
  constexpr uint64_t kInnerBranch = 0x20c;
  constexpr uint64_t kOuterBranch = 0x210;
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kOuterHeader};
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kInnerHeader};

  WaveBuilder builder;
  for (int outer = 0; outer < 2; ++outer) {
    builder.inst(kOuterHeader, kSalu);
    for (int inner = 0; inner < 3; ++inner) {
      builder.inst(kInnerHeader, kSalu)
          .inst(kInnerHeader + 4, kSalu)
          .inst(kInnerBranch, inner < 2 ? kJump : kNext);
    }
    builder.inst(kOuterBranch, outer < 1 ? kJump : kNext);
  }

  auto info = detect_loops(builder.wave());
  ASSERT_EQ(info.loops.size(), 2u);
  // Sorted by iteration count descending: inner (6) then outer (2).
  EXPECT_EQ(info.loops[0].back_edge, kInner);
  EXPECT_EQ(info.loops[0].stats.iteration_count, 6u);
  EXPECT_EQ(info.loops[0].stats.total_inst_count, 18u);
  EXPECT_EQ(info.loops[0].stats.total_duration, 18u * kDuration);

  EXPECT_EQ(info.loops[1].back_edge, kOuter);
  EXPECT_EQ(info.loops[1].stats.iteration_count, 2u);
  EXPECT_EQ(info.loops[1].stats.total_inst_count, 22u);
  EXPECT_EQ(info.loops[1].stats.total_duration, 22u * kDuration);
}

// A temporary call or out-of-line cold-block excursion leaving from mid-body
// and returning to the middle of the body must stay in the same iteration,
// whether the helper lies below or above the loop's address range.
TEST(DetectLoopsTest, TemporaryOutsideRangeExcursionDoesNotOvercount) {
  constexpr BackEdge kBody{kCodeObject, kLoopBranch, kLoopHeader};
  // Lower-address helper: forward return jump to mid-body (no extra back-edge).
  {
    constexpr uint64_t kLowHelperEntry = 0x50;
    constexpr uint64_t kLowHelperReturn = 0x54;
    WaveBuilder builder;
    builder.inst(kPrologue, kSalu);
    for (int pass = 0; pass < 2; ++pass) {
      builder.inst(kLoopHeader, kValu)
          .inst(kLoopHeader + 4, kSalu)  // call to out-of-line helper
          .inst(kLowHelperEntry, kSalu)
          .inst(kLowHelperReturn, kJump)  // forward return to mid-body
          .inst(kLoopHeader + 8, kSalu)
          .inst(kLoopBranch, pass == 0 ? kJump : kNext);
    }
    builder.inst(kEpilogue, kSalu);

    auto info = detect_loops(builder.wave());
    ASSERT_EQ(info.loops.size(), 1u);
    EXPECT_EQ(info.loops[0].back_edge, kBody);
    EXPECT_EQ(info.loops[0].stats.iteration_count, 2u);
    EXPECT_EQ(info.loops[0].stats.total_inst_count, 8u);
    EXPECT_EQ(info.loops[0].stats.total_duration, 8u * kDuration);
  }
  // Higher-address helper: backward return jump to mid-body.
  {
    constexpr uint64_t kHighHelperEntry = 0x300;
    constexpr uint64_t kHighHelperReturn = 0x304;
    WaveBuilder builder;
    builder.inst(kPrologue, kSalu);
    for (int pass = 0; pass < 2; ++pass) {
      builder.inst(kLoopHeader, kValu)
          .inst(kLoopHeader + 4, kJump)  // jump to out-of-line helper
          .inst(kHighHelperEntry, kSalu)
          .inst(kHighHelperReturn, kJump)  // return to middle of loop body
          .inst(kLoopHeader + 8, kSalu)
          .inst(kLoopBranch, pass == 0 ? kJump : kNext);
    }
    builder.inst(kEpilogue, kSalu);

    auto info = detect_loops(builder.wave());
    const DetectedLoop* body_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kBody) body_loop = &loop;
    }
    ASSERT_NE(body_loop, nullptr);
    EXPECT_EQ(body_loop->stats.iteration_count, 2u);
    EXPECT_EQ(body_loop->stats.total_inst_count, 8u);
    EXPECT_EQ(body_loop->stats.total_duration, 8u * kDuration);
  }
}

// When an inner loop exits early (bypassing its closing branch) and is later
// re-entered at its header from outside, the pending pass closes before the
// new header starts a fresh pass.
TEST(DetectLoopsTest, EarlyExitFollowedByHeaderReentryCountsEachInvocation) {
  constexpr uint64_t kOuterHeader = 0x200;
  constexpr uint64_t kInnerHeader = 0x204;
  constexpr uint64_t kInnerMid = 0x208;
  constexpr uint64_t kInnerBranch = 0x20c;
  constexpr uint64_t kOuterBranch = 0x210;
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kOuterHeader};
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kInnerHeader};

  WaveBuilder builder;
  // Outer iteration 0: inner runs 1 full pass, then exits early at kInnerMid.
  builder.inst(kOuterHeader, kSalu)
      .inst(kInnerHeader, kSalu)
      .inst(kInnerMid, kSalu)
      .inst(kInnerBranch, kJump)
      .inst(kInnerHeader, kSalu)
      .inst(kInnerMid, kJump)  // early exit to kOuterBranch
      .inst(kOuterBranch, kJump);
  // Outer iteration 1: inner re-enters at kInnerHeader and runs 2 full passes.
  builder.inst(kOuterHeader, kSalu)
      .inst(kInnerHeader, kSalu)
      .inst(kInnerMid, kSalu)
      .inst(kInnerBranch, kJump)
      .inst(kInnerHeader, kSalu)
      .inst(kInnerMid, kSalu)
      .inst(kInnerBranch, kNext)
      .inst(kOuterBranch, kNext);

  auto info = detect_loops(builder.wave());
  ASSERT_EQ(info.loops.size(), 2u);
  EXPECT_EQ(info.loops[0].back_edge, kInner);
  // 1 full + 1 early-exit (2 insts) + 2 full = 4 iterations, 11 insts.
  EXPECT_EQ(info.loops[0].stats.iteration_count, 4u);
  EXPECT_EQ(info.loops[0].stats.total_inst_count, 11u);

  EXPECT_EQ(info.loops[1].back_edge, kOuter);
  EXPECT_EQ(info.loops[1].stats.iteration_count, 2u);
  EXPECT_EQ(info.loops[1].stats.total_inst_count, 15u);
}

TEST(DetectLoopsTest, PartialStartAndPartialEndCountPartialPasses) {
  // Partial start: wave begins mid-body before first taken back-edge.
  {
    WaveBuilder builder;
    builder.inst(kLoopHeader + 4, kValu)
        .inst(kLoopHeader + 8, kSalu)
        .inst(kLoopBranch, kJump)
        .iteration(/*branch_taken=*/false)
        .inst(kEpilogue, kSalu);
    auto info = detect_loops(builder.wave());
    ASSERT_EQ(info.loops.size(), 1u);
    EXPECT_EQ(info.loops[0].stats.iteration_count, 2u);
    EXPECT_EQ(info.loops[0].stats.total_inst_count, 7u);
  }
  // Partial end: wave cuts off mid-body after taken back-edge.
  {
    WaveBuilder builder;
    builder.inst(kPrologue, kSalu)
        .iteration(/*branch_taken=*/true)
        .inst(kLoopHeader, kValu)
        .inst(kLoopHeader + 4, kValu);
    auto info = detect_loops(builder.wave());
    ASSERT_EQ(info.loops.size(), 1u);
    EXPECT_EQ(info.loops[0].stats.iteration_count, 2u);
    EXPECT_EQ(info.loops[0].stats.total_inst_count, 6u);
  }
}

TEST(DetectLoopsTest, SelfEdgeLoopCountsEveryExecution) {
  constexpr BackEdge kSelf{kCodeObject, kLoopHeader, kLoopHeader};
  for (uint32_t execs : {2u, 3u}) {
    WaveBuilder builder;
    for (uint32_t i = 0; i < execs; ++i)
      builder.inst(kLoopHeader, i + 1 < execs ? kJump : kNext);
    builder.inst(kEpilogue, kSalu);

    auto info = detect_loops(builder.wave());
    ASSERT_EQ(info.loops.size(), 1u);
    EXPECT_EQ(info.loops[0].back_edge, kSelf);
    EXPECT_EQ(info.loops[0].stats.iteration_count, execs);
    EXPECT_EQ(info.loops[0].stats.total_inst_count, execs);
  }
}

TEST(DetectLoopsTest, TakenBranchBeforeNullPcPlaceholderIsUnknownTarget) {
  constexpr BackEdge kSelf{kCodeObject, kLoopHeader, kLoopHeader};
  constexpr BackEdge kBody{kCodeObject, kLoopBranch, kLoopHeader};

  // Partial wave ending in two taken self-branches followed by {0, 0}.
  {
    WaveBuilder builder;
    builder.inst(kLoopHeader, kJump).inst(kLoopHeader, kJump).null_pc();
    auto info = detect_loops(builder.wave());
    ASSERT_EQ(info.loops.size(), 1u);
    EXPECT_EQ(info.loops[0].back_edge, kSelf);
    EXPECT_EQ(info.loops[0].stats.iteration_count, 2u);
    EXPECT_EQ(info.loops[0].stats.total_inst_count, 2u);
    EXPECT_EQ(info.loops[0].stats.total_duration, 2u * kDuration);
  }

  // Multi-instruction loop whose second closing JUMP lands on {0, 0}.
  {
    WaveBuilder builder;
    builder.inst(kPrologue, kSalu)
        .iteration(/*branch_taken=*/true)
        .iteration(/*branch_taken=*/true)
        .null_pc();
    auto info = detect_loops(builder.wave());
    ASSERT_EQ(info.loops.size(), 1u);
    expect_body_loop(info.loops[0], 2);
  }

  // Only adjacent attributed records establish a back-edge: a JUMP followed
  // immediately by {0, 0} then the header must not synthesize a loop.
  {
    WaveBuilder builder;
    builder.inst(kPrologue, kSalu)
        .iteration(/*branch_taken=*/true)
        .null_pc()
        .iteration(/*branch_taken=*/false)
        .inst(kEpilogue, kSalu);
    EXPECT_TRUE(detect_loops(builder.wave()).loops.empty());
  }

  // An already-established loop followed by a {0, 0} gap between JUMP and the
  // next header still closes the preceding pass instead of merging them.
  {
    WaveBuilder builder;
    builder.inst(kPrologue, kSalu)
        .iteration(/*branch_taken=*/true)
        .iteration(/*branch_taken=*/true)
        .null_pc()
        .iteration(/*branch_taken=*/false)
        .inst(kEpilogue, kSalu);
    auto info = detect_loops(builder.wave());
    ASSERT_EQ(info.loops.size(), 1u);
    expect_body_loop(info.loops[0], 3);
  }
}

}  // namespace
}  // namespace my_rocperf_tool
