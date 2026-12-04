#include "my_rocperf_tool/loop_detection.h"

#include "gtest/gtest.h"

#include "trace_decoder_types.h"

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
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
  WaveBuilder& null_pc(
      rocprofiler_thread_trace_decoder_inst_category_t category = kValu) {
    rocprofiler_thread_trace_decoder_inst_t inst{};
    inst.category = category;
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

// Nested loops sharing the same header (0x100): a {0, 0} gap right after the
// inner closing branch (0x104) must close only the inner pass without falsely
// adding an extra pass to the enclosing outer loop (0x108).
TEST(DetectLoopsTest, NullGapAfterInnerBranchPreservesSharedHeaderOuterPasses) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kInnerBranch = 0x104;
  constexpr uint64_t kOuterBranch = 0x108;
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};

  for (bool with_gap : {false, true}) {
    SCOPED_TRACE(with_gap ? "with_gap" : "without_gap");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto push = [&](uint64_t addr,
                    rocprofiler_thread_trace_decoder_inst_category_t cat,
                    uint64_t code_obj = kCodeObject) {
      rocprofiler_thread_trace_decoder_inst_t inst{};
      inst.pc = {addr, code_obj};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
      inst.duration = kDuration;
      insts.push_back(inst);
    };

    for (int outer = 0; outer < 2; ++outer) {
      for (int inner = 0; inner < 3; ++inner) {
        push(kSharedHeader, kSalu);
        push(kInnerBranch, inner == 2 ? kNext : kJump);
        if (outer == 1 && inner == 0 && with_gap) push(0, kSalu, 0);
      }
      push(kOuterBranch, outer == 1 ? kNext : kJump);
    }

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);

    EXPECT_EQ(inner_loop->stats.iteration_count, 6u);
    EXPECT_EQ(inner_loop->stats.total_inst_count, 12u);
    EXPECT_EQ(inner_loop->stats.total_duration, 48u);

    EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
    EXPECT_EQ(outer_loop->stats.total_inst_count, 14u);
    EXPECT_EQ(outer_loop->stats.total_duration, 56u);
  }
}

// Shared-header nested loop whose inner closing branch (0x10c) is laid out
// after the outer closing branch (0x108): the inner back-edge jumping back to
// 0x100 must not flush the enclosing outer loop (which still runs 2 passes of
// 14 records / 56 cycles = 28 cycles/pass).
TEST(DetectLoopsTest, InnerBackEdgeAfterOuterBranchDoesNotFlushOuterLoop) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kBodyInst = 0x104;
  constexpr uint64_t kOuterBranch = 0x108;
  constexpr uint64_t kInnerBranch = 0x10c;
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};

  WaveBuilder builder;
  for (int outer = 0; outer < 2; ++outer) {
    for (int inner = 0; inner < 3; ++inner) {
      builder.inst(kSharedHeader, kSalu)
          .inst(kBodyInst, kSalu)
          .inst(kInnerBranch, inner < 2 ? kJump : kNext);
    }
    builder.inst(kOuterBranch, outer < 1 ? kJump : kNext);
  }

  auto info = detect_loops(builder.wave());
  const DetectedLoop* outer_loop = nullptr;
  const DetectedLoop* inner_loop = nullptr;
  for (const auto& loop : info.loops) {
    if (loop.back_edge == kOuter) outer_loop = &loop;
    if (loop.back_edge == kInner) inner_loop = &loop;
  }
  ASSERT_NE(outer_loop, nullptr);
  ASSERT_NE(inner_loop, nullptr);

  EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
  EXPECT_EQ(outer_loop->stats.total_inst_count, 14u);
  EXPECT_EQ(outer_loop->stats.total_duration, 14u * kDuration);

  EXPECT_EQ(inner_loop->stats.iteration_count, 6u);
  EXPECT_EQ(inner_loop->stats.total_inst_count, 20u);
  EXPECT_EQ(inner_loop->stats.total_duration, 20u * kDuration);
}

// Shared-header nested loop where the inner loop (0x108) exits early to the
// outer closing branch (0x10c), and the outer branch jumps directly back to
// the shared header (0x100): the outer back-edge must flush the inner loop's
// pending early-exit pass (4 inner passes / 40 cycles = 10 cycles/pass).
TEST(DetectLoopsTest, SharedHeaderOuterBackEdgeClosesInnerEarlyExitPass) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kInnerMid = 0x104;
  constexpr uint64_t kInnerBranch = 0x108;
  constexpr uint64_t kOuterBranch = 0x10c;
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};

  WaveBuilder builder;
  for (int outer = 0; outer < 2; ++outer) {
    // Pass 1 of inner: full 3-instruction pass (12 cycles).
    builder.inst(kSharedHeader, kSalu)
        .inst(kInnerMid, kSalu)
        .inst(kInnerBranch, kJump);
    // Pass 2 of inner: early exit from kInnerMid directly to kOuterBranch
    // (2 instructions, 8 cycles).
    builder.inst(kSharedHeader, kSalu)
        .inst(kInnerMid, kJump)
        .inst(kOuterBranch, outer < 1 ? kJump : kNext);
  }

  auto info = detect_loops(builder.wave());
  ASSERT_EQ(info.loops.size(), 2u);
  const DetectedLoop* inner_loop = nullptr;
  const DetectedLoop* outer_loop = nullptr;
  for (const auto& loop : info.loops) {
    if (loop.back_edge == kInner) inner_loop = &loop;
    if (loop.back_edge == kOuter) outer_loop = &loop;
  }
  ASSERT_NE(inner_loop, nullptr);
  ASSERT_NE(outer_loop, nullptr);

  // 2 full (3 insts) + 2 early-exit (2 insts) = 4 inner passes, 10 insts, 40
  // cycles (10 cycles/pass).
  EXPECT_EQ(inner_loop->stats.iteration_count, 4u);
  EXPECT_EQ(inner_loop->stats.total_inst_count, 10u);
  EXPECT_EQ(inner_loop->stats.total_duration, 10u * kDuration);

  EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
  EXPECT_EQ(outer_loop->stats.total_inst_count, 12u);
  EXPECT_EQ(outer_loop->stats.total_duration, 12u * kDuration);
}

// Shared-header nested loop whose out-of-line inner closing branch (0x110)
// falls through to a transfer instruction (0x114) jumping to the outer closing
// branch (0x108), with and without a {0, 0} CONTEXT record between the taken
// inner back-edge (0x110) and the shared header (0x100) or between the
// transfer block and outer closing branch:
// - Executing 0x108 after 0x110 -> 0x114 already closed the inner pass must
//   not count as an extra inner iteration (still 6 inner passes, 20 insts).
// - A {0, 0} CONTEXT record between 0x110 (JUMP) and 0x100 must not split the
//   enclosing outer loop (still 2 outer passes, 14 insts).
TEST(DetectLoopsTest,
     OutOfLineInnerLatchTransferAndContextGapPreserveBothLoopCounts) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kToInnerLatch = 0x104;
  constexpr uint64_t kOuterBranch = 0x108;
  constexpr uint64_t kInnerBranch = 0x110;
  constexpr uint64_t kTransferToOuter = 0x114;
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};

  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, addr == 0 ? 0u : kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
      inst.duration = kDuration;
    };

    for (int outer = 0; outer < 2; ++outer) {
      for (int inner = 0; inner < 3; ++inner) {
        add(kSharedHeader, kSalu);
        add(kToInnerLatch, kJump);
        add(kInnerBranch, inner == 2 ? kNext : kJump);
        if (mode == 1 && outer == 1 && inner == 0)
          add(0, ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT);
        if (inner == 2) {
          add(kTransferToOuter, kJump);
          if (mode == 2) add(0, ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT);
        }
      }
      add(kOuterBranch, outer == 1 ? kNext : kJump);
    }

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);

    EXPECT_EQ(inner_loop->stats.iteration_count, 6u);
    EXPECT_EQ(inner_loop->stats.total_inst_count, 20u);
    EXPECT_EQ(inner_loop->stats.total_duration, 20u * kDuration);

    EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
    EXPECT_EQ(outer_loop->stats.total_inst_count, 14u);
    EXPECT_EQ(outer_loop->stats.total_duration, 14u * kDuration);
  }
}

// A capture starting mid-body (0x104) that exits early to 0x200 before ever
// reaching the header (0x100) or closing branch (0x108), then re-enters at
// 0x100 for two passes, still counts that initial partial pass (3 passes, 7
// records, 28 cycles).
TEST(DetectLoopsTest, InitialPartialMidBodyEarlyExitCountsBeforeReentry) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kMid = 0x104;
  constexpr uint64_t kBranch = 0x108;
  constexpr uint64_t kOutside = 0x200;
  constexpr BackEdge kLoop{kCodeObject, kBranch, kHeader};

  WaveBuilder builder;
  builder.inst(kMid, kSalu)
      .inst(kOutside, kSalu)
      .inst(kHeader, kSalu)
      .inst(kMid, kSalu)
      .inst(kBranch, kJump)
      .inst(kHeader, kSalu)
      .inst(kMid, kSalu)
      .inst(kBranch, kSalu);

  auto info = detect_loops(builder.wave());
  ASSERT_EQ(info.loops.size(), 1u);
  EXPECT_EQ(info.loops[0].back_edge, kLoop);
  EXPECT_EQ(info.loops[0].stats.iteration_count, 3u);
  EXPECT_EQ(info.loops[0].stats.total_inst_count, 7u);
  EXPECT_EQ(info.loops[0].stats.total_duration, 7u * kDuration);
}

// Shared-header nested loop whose out-of-line inner back-edge (0x110 -> 0x100)
// is unconditional and exits early from 0x104 to the outer closing branch
// (0x108 -> 0x100), so 0x110 never executes non-taken:
// - Complete wave: outer has 2 passes / 14 insts (56 cycles, 28 cycles/pass)
//   and inner has 6 passes / 18 insts (72 cycles, 12 cycles/pass).
// - Truncated wave cut off before the final outer non-taken branch: outer still
//   has 2 passes / 13 insts and inner has 6 passes / 17 insts.
// - Complete wave with a {0, 0} CONTEXT gap after a taken inner back-edge:
//   counts remain identical (outer 2 / 14, inner 6 / 18).
TEST(DetectLoopsTest,
     OutOfLineUnconditionalInnerEarlyExitPreservesOuterAndInnerCounts) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kEarlyExitBranch = 0x104;
  constexpr uint64_t kOuterBranch = 0x108;
  constexpr uint64_t kInnerBranch = 0x110;
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};

  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, addr == 0 ? 0u : kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
      inst.duration = kDuration;
    };

    for (int outer = 0; outer < 2; ++outer) {
      for (int inner = 0; inner < 3; ++inner) {
        add(kSharedHeader, kSalu);
        if (inner == 2) {
          add(kEarlyExitBranch, kNext);
          break;
        }
        add(kEarlyExitBranch, kJump);
        add(kInnerBranch, kJump);
        if (mode == 2 && outer == 1 && inner == 0)
          add(0, ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT);
      }
      if (mode == 1 && outer == 1) break;  // cut off before final outer exit
      add(kOuterBranch, outer == 1 ? kNext : kJump);
    }

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);

    const uint64_t expected_outer_insts = (mode == 1) ? 13u : 14u;
    const uint64_t expected_inner_insts = (mode == 1) ? 17u : 18u;
    EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
    EXPECT_EQ(outer_loop->stats.total_inst_count, expected_outer_insts);
    EXPECT_EQ(outer_loop->stats.total_duration,
              expected_outer_insts * kDuration);

    EXPECT_EQ(inner_loop->stats.iteration_count, 6u);
    EXPECT_EQ(inner_loop->stats.total_inst_count, expected_inner_insts);
    EXPECT_EQ(inner_loop->stats.total_duration,
              expected_inner_insts * kDuration);
  }
}

// Shared-header nested loops with varying inner trip counts (2, 1, 1, 1) where
// the outer closing branch is taken more often (3x) than the unconditional
// inner back-edge (1x): removing only the final non-taken outer branch must
// keep both loops' denominators at 4 outer passes and 5 inner passes.
TEST(DetectLoopsTest,
     VaryingInnerTripCountsPreserveOuterAndInnerPassesWhenPartial) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kEarlyExitBranch = 0x104;
  constexpr uint64_t kOuterBranch = 0x108;
  constexpr uint64_t kInnerBranch = 0x110;
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};

  for (bool complete : {true, false}) {
    SCOPED_TRACE(complete ? "complete" : "partial");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };

    for (int outer = 0; outer < 4; ++outer) {
      const int trips = (outer == 0) ? 2 : 1;
      for (int inner = 0; inner < trips; ++inner) {
        add(kSharedHeader, kSalu);
        if (inner == trips - 1) {
          add(kEarlyExitBranch, kNext);
          break;
        }
        add(kEarlyExitBranch, kJump);
        add(kInnerBranch, kJump);
      }
      if (outer == 3 && !complete) break;
      add(kOuterBranch, outer == 3 ? kNext : kJump);
    }

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);

    const uint64_t expected_outer_insts = complete ? 14u : 13u;
    const uint64_t expected_inner_insts = complete ? 15u : 14u;
    EXPECT_EQ(outer_loop->stats.iteration_count, 4u);
    EXPECT_EQ(outer_loop->stats.total_inst_count, expected_outer_insts);
    EXPECT_EQ(outer_loop->stats.total_duration,
              expected_outer_insts * kDuration);

    EXPECT_EQ(inner_loop->stats.iteration_count, 5u);
    EXPECT_EQ(inner_loop->stats.total_inst_count, expected_inner_insts);
    EXPECT_EQ(inner_loop->stats.total_duration,
              expected_inner_insts * kDuration);
  }
}

// Complete waves where both shared-header back-edges are unconditional and the
// outer loop exits via an exclusive guard branch (0x108 -> 0x120) must report
// identical counts regardless of whether inner trip counts are (2,1,1,1) or
// (1,2,1,1), and regardless of whether the inner back-edge lies above or below
// the outer back-edge.
TEST(DetectLoopsTest, SharedHeaderExitGuardNestingIsIndependentOfTripOrder) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kInnerExitBranch = 0x104;
  constexpr uint64_t kAfterLoops = 0x120;

  for (bool inverted_layout : {true, false}) {
    const uint64_t kOuterGuard = inverted_layout ? 0x108 : 0x10c;
    const uint64_t kOuterBranch = inverted_layout ? 0x10c : 0x110;
    const uint64_t kInnerBranch = inverted_layout ? 0x110 : 0x108;
    const BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};
    const BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};

    for (bool longer_first : {true, false}) {
      SCOPED_TRACE(std::string(inverted_layout ? "inverted-" : "standard-") +
                   (longer_first ? "2,1,1,1" : "1,2,1,1"));
      std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
      auto add = [&](uint64_t addr,
                     rocprofiler_thread_trace_decoder_inst_category_t cat) {
        auto& inst = insts.emplace_back();
        inst.pc = {addr, kCodeObject};
        inst.category = cat;
        inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
        inst.duration = kDuration;
      };

      for (int outer = 0; outer < 4; ++outer) {
        const int trips = (outer == (longer_first ? 0 : 1)) ? 2 : 1;
        for (int inner = 0; inner < trips; ++inner) {
          add(kSharedHeader, kSalu);
          if (inner == trips - 1) {
            add(kInnerExitBranch, kNext);
            break;
          }
          add(kInnerExitBranch, kJump);
          add(kInnerBranch, kJump);
        }
        if (outer == 3) {
          add(kOuterGuard, kJump);
          break;
        }
        add(kOuterGuard, kNext);
        add(kOuterBranch, kJump);
      }
      add(kAfterLoops, kSalu);

      rocprofiler_thread_trace_decoder_wave_t wave{};
      wave.instructions_array = insts.data();
      wave.instructions_size = insts.size();

      auto info = detect_loops(wave);
      ASSERT_EQ(info.loops.size(), 2u);
      const DetectedLoop* inner_loop = nullptr;
      const DetectedLoop* outer_loop = nullptr;
      for (const auto& loop : info.loops) {
        if (loop.back_edge == kInner) inner_loop = &loop;
        if (loop.back_edge == kOuter) outer_loop = &loop;
      }
      ASSERT_NE(inner_loop, nullptr);
      ASSERT_NE(outer_loop, nullptr);

      EXPECT_EQ(outer_loop->stats.iteration_count, 4u);
      EXPECT_EQ(inner_loop->stats.iteration_count, 5u);
      if (inverted_layout) {
        EXPECT_EQ(outer_loop->stats.total_duration, 17u * kDuration);
        EXPECT_EQ(inner_loop->stats.total_duration, 18u * kDuration);
      } else {
        EXPECT_EQ(outer_loop->stats.total_duration, 18u * kDuration);
        EXPECT_EQ(inner_loop->stats.total_duration, 11u * kDuration);
      }
    }
  }
}

// A partial wave ending on a terminal JUMP has an unknown target (neither
// taken nor non-taken) and must not invert shared-header nesting.
TEST(DetectLoopsTest, TerminalJumpAtWaveEndDoesNotInvertSharedHeaderNesting) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kEarlyExitBranch = 0x104;
  constexpr uint64_t kOuterBranch = 0x108;
  constexpr uint64_t kInnerBranch = 0x110;
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};

  for (bool with_terminal_jump : {false, true}) {
    SCOPED_TRACE(with_terminal_jump ? "with_terminal_jump"
                                    : "before_terminal_jump");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };

    for (int outer = 0; outer < 3; ++outer) {
      const int trips = (outer == 2) ? 1 : 3;
      for (int inner = 0; inner < trips; ++inner) {
        add(kSharedHeader, kSalu);
        if (outer == 2) {
          add(kEarlyExitBranch, kJump);
          if (with_terminal_jump) add(kInnerBranch, kJump);
          break;
        }
        if (inner == trips - 1) {
          add(kEarlyExitBranch, kNext);
          break;
        }
        add(kEarlyExitBranch, kJump);
        add(kInnerBranch, kJump);
      }
      if (outer < 2) add(kOuterBranch, kJump);
    }

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);

    EXPECT_EQ(outer_loop->stats.iteration_count, 3u);
    EXPECT_EQ(outer_loop->stats.total_duration, 16u * kDuration);
    EXPECT_EQ(inner_loop->stats.iteration_count, 7u);
    EXPECT_EQ(inner_loop->stats.total_duration,
              (with_terminal_jump ? 21u : 20u) * kDuration);
  }
}

// Shared-header nested loops where the outer back-edge (0x110) is
// unconditional with an exit guard at 0x10c -> 0x118, and the inner closing
// branch (0x108) breaks early on outer=0 and either breaks early or falls
// through to 0x10c on outer=1: both waves must report 6 inner passes and 2
// outer passes.
TEST(DetectLoopsTest,
     InnerFallthroughIntoOuterExitGuardPreservesSharedHeaderNesting) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kInnerEarlyExit = 0x104;
  constexpr uint64_t kInnerBranch = 0x108;
  constexpr uint64_t kOuterGuard = 0x10c;
  constexpr uint64_t kOuterBranch = 0x110;
  constexpr uint64_t kAfterLoops = 0x118;
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};

  for (bool final_fallthrough : {false, true}) {
    SCOPED_TRACE(final_fallthrough ? "final_fallthrough" : "final_break");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };

    for (int outer = 0; outer < 2; ++outer) {
      for (int inner = 0; inner < 3; ++inner) {
        add(kSharedHeader, kSalu);
        if (inner < 2) {
          add(kInnerEarlyExit, kNext);
          add(kInnerBranch, kJump);
        } else if (final_fallthrough && outer == 1) {
          add(kInnerEarlyExit, kNext);
          add(kInnerBranch, kNext);
        } else {
          add(kInnerEarlyExit, kJump);
        }
      }
      if (outer == 0) {
        add(kOuterGuard, kNext);
        add(kOuterBranch, kJump);
      } else {
        add(kOuterGuard, kJump);
      }
    }
    add(kAfterLoops, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);

    const uint64_t expected_inner_insts = final_fallthrough ? 17u : 16u;
    const uint64_t expected_outer_insts = final_fallthrough ? 20u : 19u;
    EXPECT_EQ(inner_loop->stats.iteration_count, 6u);
    EXPECT_EQ(inner_loop->stats.total_inst_count, expected_inner_insts);
    EXPECT_EQ(inner_loop->stats.total_duration,
              expected_inner_insts * kDuration);

    EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
    EXPECT_EQ(outer_loop->stats.total_inst_count, expected_outer_insts);
    EXPECT_EQ(outer_loop->stats.total_duration,
              expected_outer_insts * kDuration);
  }
}

// One or more null-PC CONTEXT (CWSR trap) records between a wave's only taken
// back-edge and its header must not hide the two-pass loop, while a non-CONTEXT
// unattributed {0, 0} record still leaves the branch target unknown.
TEST(DetectLoopsTest,
     ContextSwitchBetweenBackEdgeAndHeaderPreservesTwoPassLoop) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kBranch = 0x104;
  constexpr uint64_t kAfter = 0x108;
  constexpr BackEdge kLoop{kCodeObject, kBranch, kHeader};

  for (int num_ctx : {0, 1, 2}) {
    SCOPED_TRACE(num_ctx);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, addr == 0 ? 0u : kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    add(kHeader, kSalu);
    add(kBranch, kJump);
    for (int c = 0; c < num_ctx; ++c)
      add(0, ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT);
    add(kHeader, kSalu);
    add(kBranch, kNext);
    add(kAfter, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 1u);
    EXPECT_EQ(info.loops[0].back_edge, kLoop);
    EXPECT_EQ(info.loops[0].stats.iteration_count, 2u);
    EXPECT_EQ(info.loops[0].stats.total_inst_count, 4u);
    EXPECT_EQ(info.loops[0].stats.total_duration, 4u * kDuration);
  }
}

// Large straight-line body inside a shared-header nested loop must detect both
// loops accurately without quadratic pass-PC membership scans.
TEST(DetectLoopsTest, SharedHeaderLargeStraightLineBodyCountsAccurately) {
  constexpr unsigned kBodyInsts = 2048;
  constexpr uint64_t kHeader = 0x0;
  constexpr uint64_t kInnerBranch = 4u * kBodyInsts;
  constexpr uint64_t kOuterBranch = 4u * kBodyInsts + 4u;
  constexpr uint64_t kAfter = 4u * kBodyInsts + 8u;
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kHeader};

  std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
  insts.reserve(6u * (kBodyInsts + 1u) + 3u);
  auto emit = [&](uint64_t addr,
                  rocprofiler_thread_trace_decoder_inst_category_t cat) {
    auto& inst = insts.emplace_back();
    inst.pc = {addr, kCodeObject};
    inst.category = cat;
    inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    inst.duration = kDuration;
  };
  for (unsigned outer = 0; outer < 2; ++outer) {
    for (unsigned inner = 0; inner < 3; ++inner) {
      for (unsigned addr = 0; addr < kBodyInsts; ++addr) emit(4u * addr, kSalu);
      emit(kInnerBranch, inner < 2 ? kJump : kNext);
    }
    emit(kOuterBranch, outer == 0 ? kJump : kNext);
  }
  emit(kAfter, kSalu);

  rocprofiler_thread_trace_decoder_wave_t wave{};
  wave.instructions_array = insts.data();
  wave.instructions_size = insts.size();

  auto info = detect_loops(wave);
  ASSERT_EQ(info.loops.size(), 2u);
  EXPECT_EQ(info.loops[0].back_edge, kInner);
  EXPECT_EQ(info.loops[0].stats.iteration_count, 6u);
  EXPECT_EQ(info.loops[0].stats.total_inst_count, 6u * (kBodyInsts + 1u));
  EXPECT_EQ(info.loops[1].back_edge, kOuter);
  EXPECT_EQ(info.loops[1].stats.iteration_count, 2u);
  EXPECT_EQ(info.loops[1].stats.total_inst_count, 6u * (kBodyInsts + 1u) + 2u);
}

// Moving an outer-loop exit guard outside both shared-header back-edges'
// numeric ranges (0x120 vs 0x10c) must preserve 6 inner passes and 2 outer
// passes identically.
TEST(DetectLoopsTest, ColdOutOfRangeOuterGuardPreservesSharedHeaderNesting) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x104;
  constexpr uint64_t kOuterLatch = 0x110;
  constexpr uint64_t kAfterLoops = 0x124;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kSharedHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kSharedHeader};

  for (bool cold : {false, true}) {
    SCOPED_TRACE(cold ? "cold_0x120" : "inline_0x10c");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };

    for (int outer = 0; outer < 2; ++outer) {
      for (int inner = 0; inner < 3; ++inner) {
        if (inner < 2) {
          add(kSharedHeader, kNext);
          add(kInnerLatch, kJump);
        } else {
          add(kSharedHeader, kJump);
        }
      }
      if (cold) {
        add(0x120, outer == 0 ? kJump : kNext);
      } else {
        add(0x10c, outer == 0 ? kNext : kJump);
      }
      if (outer == 0)
        add(kOuterLatch, kJump);
      else
        add(kAfterLoops, kSalu);
    }

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);
    EXPECT_EQ(inner_loop->stats.iteration_count, 6u);
    EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
  }
}

// Many distinct latches returning to a single shared header (256 and 512
// back-edges) must keep the indexed closing-branch lookup and nesting-inference
// phase strictly linear (one indexed lookup per closing branch, zero pair
// scans, zero reachability/transitive walks).
TEST(DetectLoopsTest, ManySharedHeaderLatchesKeepNestingInferenceLinear) {
  constexpr uint64_t kHeader = 0x100;
  for (unsigned latches : {256u, 512u}) {
    SCOPED_TRACE(latches);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    insts.reserve(2u * latches + 2u);
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    for (unsigned b = 0; b < latches; ++b) {
      add(kHeader, kJump);
      add(0x108u + 4u * b, kJump);
    }
    add(kHeader, kJump);
    add(0x108u + 4u * latches, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    EXPECT_EQ(info.loops.size(), latches);
    EXPECT_EQ(detail::last_detect_loops_shared_header_pair_checks(), latches);
    EXPECT_EQ(detail::last_detect_loops_reachability_visits(), 0u);
    EXPECT_EQ(detail::last_detect_loops_transitive_visits(), 0u);
  }
}

// A loop falling through its closing branch (0x108 -> 0x10c) and jumping back
// mid-body (0x104) before taking its back-edge (0x108 -> 0x100) must stay in
// the same iteration (2 iterations / 8 records / 32 cycles for 0x108->0x100).
TEST(DetectLoopsTest,
     ClosingBranchFallthroughReturningMidBodyStaysOneIteration) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kMid = 0x104;
  constexpr uint64_t kBranch = 0x108;
  constexpr uint64_t kSide = 0x10c;
  constexpr uint64_t kAfter = 0x110;
  constexpr BackEdge kOuter{kCodeObject, kBranch, kHeader};

  WaveBuilder builder;
  builder.inst(kHeader, kSalu)
      .inst(kMid, kSalu)
      .inst(kBranch, kNext)
      .inst(kSide, kJump)
      .inst(kMid, kSalu)
      .inst(kBranch, kJump)
      .inst(kHeader, kSalu)
      .inst(kMid, kSalu)
      .inst(kBranch, kNext)
      .inst(kSide, kNext)
      .inst(kAfter, kSalu);

  auto info = detect_loops(builder.wave());
  const DetectedLoop* outer_loop = nullptr;
  for (const auto& loop : info.loops) {
    if (loop.back_edge == kOuter) outer_loop = &loop;
  }
  ASSERT_NE(outer_loop, nullptr);
  EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
  EXPECT_EQ(outer_loop->stats.total_inst_count, 8u);
  EXPECT_EQ(outer_loop->stats.total_duration, 8u * kDuration);
}

// Appending an epilogue call to a helper PC (0x180) previously executed inside
// an inner loop must not reverse shared-header nesting (must still report 6
// inner passes and 2 outer passes with identical record totals).
TEST(DetectLoopsTest,
     EpilogueReusingInnerHelperDoesNotReverseSharedHeaderNesting) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kInnerBody = 0x104;
  constexpr uint64_t kInnerBranch = 0x108;
  constexpr uint64_t kOuterGuard = 0x10c;
  constexpr uint64_t kOuterBranch = 0x110;
  constexpr uint64_t kHelper = 0x180;
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};

  for (int mode = 0; mode < 6; ++mode) {
    // mode 0: single invocation without epilogue
    // mode 1: single invocation with epilogue prelude (0x114, 0x118) + helper
    // mode 2: two invocations separated by epilogue prelude + helper
    // mode 3: single invocation jumping directly from outer guard 0x10c to
    //         reused helper 0x180 without any unseen epilogue prelude PC
    // mode 4: two invocations jumping directly from 0x10c to reused helper
    //         0x180 between invocations
    // mode 5: cold out-of-range outer guard 0x120 jumping directly to reused
    //         helper 0x180 without any unseen epilogue prelude PC
    SCOPED_TRACE(mode);
    const int invocations = (mode == 2 || mode == 4) ? 2 : 1;
    const bool direct_helper = (mode >= 3);
    const uint64_t guard_pc = (mode == 5) ? 0x120u : kOuterGuard;
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };

    for (int inv = 0; inv < invocations; ++inv) {
      for (int outer = 0; outer < 2; ++outer) {
        for (int inner = 0; inner < 2; ++inner) {
          add(kSharedHeader, kNext);
          add(kInnerBody, kSalu);
          add(kHelper, kSalu);
          add(kInnerBranch, kJump);
        }
        add(kSharedHeader, kJump);
        if (outer == 0) {
          add(guard_pc, mode == 5 ? kJump : kNext);
          add(kOuterBranch, kJump);
        } else {
          add(guard_pc, kJump);
          if (!direct_helper) add(0x114, kSalu);
        }
      }
      if (mode == 1 || mode == 2) {
        add(0x118, kSalu);
        add(kHelper, kSalu);
        add(0x11c, kSalu);
      } else if (direct_helper) {
        add(kHelper, kSalu);
        add(0x11c, kSalu);
      }
    }

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    if (mode != 5) ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);

    const uint64_t expected_outer_insts = (mode == 5) ? 15u : 17u;
    EXPECT_EQ(inner_loop->stats.iteration_count,
              static_cast<uint64_t>(6 * invocations));
    EXPECT_EQ(inner_loop->stats.total_inst_count,
              static_cast<uint64_t>(14 * invocations));
    EXPECT_EQ(outer_loop->stats.iteration_count,
              static_cast<uint64_t>(2 * invocations));
    EXPECT_EQ(outer_loop->stats.total_inst_count,
              expected_outer_insts * invocations);
  }
}

// A partial wave cut off on a previously unseen in-body PC (0x106) after a
// shared header's final taken back-edge must not fabricate an exit pass that
// reverses nesting.
TEST(DetectLoopsTest, PartialInBodyCutoffDoesNotFabricateSharedHeaderExit) {
  constexpr uint64_t kSharedHeader = 0x100;
  constexpr uint64_t kInnerBody = 0x104;
  constexpr uint64_t kUnseenInBody = 0x106;
  constexpr uint64_t kOuterBranch = 0x108;
  constexpr uint64_t kOuterGuard = 0x10c;
  constexpr uint64_t kInnerBranch = 0x110;
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kSharedHeader};
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kSharedHeader};

  WaveBuilder builder;
  // Pass 1 (inner): 0x100 -> 0x104 -> 0x110 (JUMP -> 0x100)
  // Pass 2 (outer): 0x100 -> 0x10c -> 0x108 (JUMP -> 0x100)
  // Pass 3 (partial cutoff in inner body on previously unseen PC 0x106):
  builder.inst(kSharedHeader, kSalu)
      .inst(kInnerBody, kSalu)
      .inst(kInnerBranch, kJump)
      .inst(kSharedHeader, kSalu)
      .inst(kOuterGuard, kSalu)
      .inst(kOuterBranch, kJump)
      .inst(kSharedHeader, kSalu)
      .inst(kInnerBody, kSalu)
      .inst(kUnseenInBody, kSalu);

  auto info = detect_loops(builder.wave());
  ASSERT_EQ(info.loops.size(), 2u);
  const DetectedLoop* inner_loop = nullptr;
  const DetectedLoop* outer_loop = nullptr;
  for (const auto& loop : info.loops) {
    if (loop.back_edge == kInner) inner_loop = &loop;
    if (loop.back_edge == kOuter) outer_loop = &loop;
  }
  ASSERT_NE(inner_loop, nullptr);
  ASSERT_NE(outer_loop, nullptr);
  // Tier 3 (higher source_addr 0x110 is inner): inner runs 3 passes (taken
  // 0x110, outer-flushed 0x100..0x108, partial tail), outer runs 2 passes.
  EXPECT_EQ(inner_loop->stats.iteration_count, 3u);
  EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
}

// Many sequential completed shared-header nests followed by a long epilogue
// must deactivate each completed header instead of retaining trailing PCs.
TEST(DetectLoopsTest,
     ManySequentialSharedHeaderNestsWithLongEpilogueStayBounded) {
  constexpr unsigned kNests = 64;
  constexpr unsigned kTrailing = 4000;
  std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
  insts.reserve(kNests * 10u + kTrailing);
  auto emit = [&](uint64_t addr,
                  rocprofiler_thread_trace_decoder_inst_category_t cat) {
    auto& inst = insts.emplace_back();
    inst.pc = {addr, kCodeObject};
    inst.category = cat;
    inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
    inst.duration = kDuration;
  };
  uint64_t start = 0x100;
  for (unsigned h = 0; h < kNests; ++h) {
    for (int outer = 0; outer < 2; ++outer) {
      for (int inner = 0; inner < 2; ++inner) {
        emit(start, kSalu);
        emit(start + 4, inner ? kNext : kJump);
      }
      emit(start + 8, outer ? kNext : kJump);
    }
    start += 12;
  }
  for (unsigned t = 0; t < kTrailing; ++t) {
    emit(start, kSalu);
    start += 4;
  }

  rocprofiler_thread_trace_decoder_wave_t wave{};
  wave.instructions_array = insts.data();
  wave.instructions_size = insts.size();

  auto info = detect_loops(wave);
  EXPECT_EQ(info.loops.size(), 2u * kNests);
}

// Calling a helper in a second code object from a shared-header loop must keep
// the same nesting as calling a same-object helper (5 inner / 4 outer).
TEST(DetectLoopsTest, CrossCodeObjectHelperPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerBranch = 0x108;
  constexpr uint64_t kOuterBranch = 0x110;
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kHeader};

  for (uint64_t helper_co : {kCodeObject, kCodeObject + 1}) {
    SCOPED_TRACE(helper_co);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t co, uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };

    // Inner taken pass (1), three outer taken passes (3), and final exit pass.
    add(kCodeObject, kHeader, kJump);
    add(helper_co, 0x180, kJump);
    add(kCodeObject, 0x104, kNext);
    add(kCodeObject, kInnerBranch, kJump);
    for (int outer = 0; outer < 3; ++outer) {
      add(kCodeObject, kHeader, kJump);
      add(helper_co, 0x180, kJump);
      add(kCodeObject, 0x104, kJump);
      add(kCodeObject, 0x10c, kNext);
      add(kCodeObject, kOuterBranch, kJump);
    }
    add(kCodeObject, kHeader, kJump);
    add(helper_co, 0x180, kJump);
    add(kCodeObject, 0x104, kJump);
    add(kCodeObject, 0x10c, kJump);
    add(kCodeObject, 0x118, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);
    EXPECT_EQ(inner_loop->stats.iteration_count, 5u);
    EXPECT_EQ(inner_loop->stats.total_inst_count, 11u);
    EXPECT_EQ(outer_loop->stats.iteration_count, 4u);
    EXPECT_EQ(outer_loop->stats.total_inst_count, 18u);
  }
}

// Ending a partial wave on the first instruction of a previously observed
// out-of-range cold block (0x180) must not promote that unfinished excursion
// to a confirmed exit or reverse shared-header nesting.
TEST(DetectLoopsTest,
     PartialWaveEndingInsideKnownColdBlockPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerBranch = 0x108;
  constexpr uint64_t kOuterBranch = 0x110;
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kHeader};

  for (bool include_cold_inst : {false, true}) {
    SCOPED_TRACE(include_cold_inst ? "inside_cold_block" : "before_cold_block");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t co, uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };

    // Invocation 1: inner pass via cold block (0x180, 0x184), outer pass, then
    // confirmed exit through 0x10c -> 0x118 -> CO 2 0x240.
    add(kCodeObject, kHeader, kNext);
    add(kCodeObject, 0x104, kJump);
    add(kCodeObject, 0x180, kSalu);
    add(kCodeObject, 0x184, kJump);
    add(kCodeObject, kInnerBranch, kJump);
    add(kCodeObject, kHeader, kJump);
    add(kCodeObject, 0x10c, kNext);
    add(kCodeObject, kOuterBranch, kJump);
    add(kCodeObject, kHeader, kJump);
    add(kCodeObject, 0x10c, kJump);
    add(kCodeObject, 0x118, kJump);
    add(kCodeObject + 1, 0x240, kJump);
    // Invocation 2: inner pass, outer pass, then partial tail cut off right
    // before or on the first instruction of the known cold block (0x180).
    add(kCodeObject, kHeader, kNext);
    add(kCodeObject, 0x104, kJump);
    add(kCodeObject, 0x180, kSalu);
    add(kCodeObject, 0x184, kJump);
    add(kCodeObject, kInnerBranch, kJump);
    add(kCodeObject, kHeader, kJump);
    add(kCodeObject, 0x10c, kNext);
    add(kCodeObject, kOuterBranch, kJump);
    add(kCodeObject, kHeader, kNext);
    add(kCodeObject, 0x104, kJump);
    if (include_cold_inst) add(kCodeObject, 0x180, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);
    EXPECT_EQ(inner_loop->stats.iteration_count, 6u);
    EXPECT_EQ(inner_loop->stats.total_inst_count, 11u);
    EXPECT_EQ(outer_loop->stats.iteration_count, 4u);
    EXPECT_EQ(outer_loop->stats.total_inst_count, 16u);
  }
}

// A first-time out-of-range detour (same-object or cross-object) on the final
// pass that returns to the loop body before the outer exit guard must stay
// active instead of prematurely retiring the shared header.
TEST(DetectLoopsTest,
     FirstTimeDetourReturningMidBodyPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerBranch = 0x108;
  constexpr uint64_t kOuterBranch = 0x110;
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kHeader};

  for (int mode = 0; mode < 3; ++mode) {
    // mode 0: no detour (control)
    // mode 1: same-code-object first-time detour (0x180) returning to 0x104
    // mode 2: cross-code-object first-time detour (CO 1 0x180 -> CO 2 0x20)
    //         returning to 0x104
    SCOPED_TRACE(mode);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t co, uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };

    for (int outer = 0; outer < 2; ++outer) {
      for (int inner = 0; inner < 3; ++inner) {
        const bool detour = (mode > 0 && outer == 1 && inner == 2);
        add(kCodeObject, kHeader, detour ? kJump : kNext);
        if (detour) {
          add(kCodeObject, 0x180, kJump);
          if (mode == 2) add(kCodeObject + 1, 0x20, kJump);
        }
        add(kCodeObject, 0x104, inner == 2 ? kJump : kNext);
        if (inner < 2) add(kCodeObject, kInnerBranch, kJump);
      }
      add(kCodeObject, 0x10c, outer ? kJump : kNext);
      if (outer == 0) add(kCodeObject, kOuterBranch, kJump);
    }
    add(kCodeObject, 0x114, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    if (mode != 1) ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);
    EXPECT_EQ(inner_loop->stats.iteration_count, 6u);
    EXPECT_EQ(inner_loop->stats.total_inst_count, 16u);
    EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
    EXPECT_EQ(outer_loop->stats.total_inst_count, 19u);
  }
}

// A first-time detour on the final pass (0x104 -> 0x118 -> 0x120) that rejoins
// a previously observed out-of-line exit guard (0x120, outside [0x100, 0x110])
// must wake the dormant shared header and preserve 6 inner / 2 outer passes.
TEST(DetectLoopsTest,
     DetourRejoiningOutOfLineExitGuardPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerBranch = 0x108;
  constexpr uint64_t kOuterBranch = 0x110;
  constexpr BackEdge kInner{kCodeObject, kInnerBranch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterBranch, kHeader};

  for (bool detour : {false, true}) {
    SCOPED_TRACE(detour ? "detour" : "direct");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };

    for (int outer = 0; outer < 2; ++outer) {
      for (int inner = 0; inner < 3; ++inner) {
        add(kHeader, kSalu);
        add(0x104, kSalu);
        if (inner < 2)
          add(kInnerBranch, kJump);
        else if (detour && outer == 1)
          add(0x118, kJump);
      }
      add(0x120, kSalu);
      if (outer == 0) add(kOuterBranch, kJump);
    }
    add(0x124, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);
    EXPECT_EQ(inner_loop->stats.iteration_count, 6u);
    EXPECT_EQ(inner_loop->stats.total_inst_count, 16u);
    EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
    EXPECT_EQ(outer_loop->stats.total_inst_count, 17u);
  }
}

// Executing an optional inner-body instruction (0x11c) on any subset of the
// four header passes (all 16 combinations) must not tie out the outer exit
// guard (0x128) on the final pass or reverse shared-header nesting (4/2).
TEST(DetectLoopsTest,
     OptionalFinalPassInstructionPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x124;
  constexpr uint64_t kOuterLatch = 0x12c;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (unsigned mask = 0; mask < 16u; ++mask) {
    SCOPED_TRACE(mask);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    auto prefix = [&](unsigned pass_idx) {
      for (uint64_t pc = 0x100; pc <= 0x114; pc += 4) add(pc, kSalu);
      const bool take_opt = ((mask >> pass_idx) & 1u) != 0;
      add(0x118, take_opt ? kNext : kJump);
      if (take_opt) add(0x11c, kSalu);
    };
    // Pass 0: inner taken
    prefix(0);
    add(0x120, kNext);
    add(kInnerLatch, kJump);
    // Pass 1: outer taken
    prefix(1);
    add(0x120, kJump);
    add(0x128, kNext);
    add(kOuterLatch, kJump);
    // Pass 2: inner taken
    prefix(2);
    add(0x120, kNext);
    add(kInnerLatch, kJump);
    // Pass 3: final exit through outer guard 0x128 -> 0x130
    prefix(3);
    add(0x120, kJump);
    add(0x128, kJump);
    add(0x130, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);
    EXPECT_EQ(inner_loop->stats.iteration_count, 4u);
    EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
  }
}

// An epilogue calling a helper (0x114, 0x118) laid out inside an enclosing
// outer loop's address range [0x100, 0x120] must not reopen the completed pass
// or reverse nesting (must remain 6 inner / 2 outer).
TEST(DetectLoopsTest,
     EpilogueCallingInRangeHelperDoesNotReopenCompletedSharedHeaderPass) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x108;
  constexpr uint64_t kOuterLatch = 0x120;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool epilogue_calls_helper : {false, true}) {
    SCOPED_TRACE(epilogue_calls_helper);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    auto helper = [&]() {
      add(0x114, kSalu);
      add(0x118, kSalu);
    };
    for (int outer = 0; outer < 2; ++outer) {
      for (int inner = 0; inner < 3; ++inner) {
        if (inner == 2) {
          add(kHeader, kJump);
          break;
        }
        add(kHeader, kNext);
        add(0x104, kSalu);
        helper();
        add(kInnerLatch, kJump);
      }
      add(kOuterLatch, outer == 0 ? kJump : kNext);
    }
    add(0x124, kSalu);
    if (epilogue_calls_helper) helper();
    add(0x128, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner_loop = nullptr;
    const DetectedLoop* outer_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner_loop = &loop;
      if (loop.back_edge == kOuter) outer_loop = &loop;
    }
    ASSERT_NE(inner_loop, nullptr);
    ASSERT_NE(outer_loop, nullptr);
    EXPECT_EQ(inner_loop->stats.iteration_count, 6u);
    EXPECT_EQ(outer_loop->stats.iteration_count, 2u);
  }
}

// Three loops sharing a header where direct exit order observes inner -> middle
// and middle -> outer must derive transitive inner -> outer before Tier 2b's
// non-taken fallback runs, preserving 4/3/2 (mode 0) instead of 3/3/3.
TEST(DetectLoopsTest, ThreeSharedHeaderLoopsPreserveTransitiveNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr BackEdge kInner{kCodeObject, 0x108, kHeader};
  constexpr BackEdge kMiddle{kCodeObject, 0x10c, kHeader};
  constexpr BackEdge kOuter{kCodeObject, 0x110, kHeader};

  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    auto pass = [&](int which, int outcome) {
      add(kHeader, which == 2 ? kJump : kNext);
      if (which != 2) add(0x104, which == 1 ? kJump : kNext);
      if (which == 0) {
        add(0x108, outcome == 0 ? kJump : kNext);
        if (outcome == 0) return;
      }
      if (which <= 1) {
        add(0x10c, outcome == 1 ? kJump : kNext);
        if (outcome == 1) return;
      }
      add(0x110, outcome == 2 ? kJump : kNext);
    };
    pass(0, 0);
    pass(0, 1);
    pass(2, 2);
    pass(1, 2);
    if (mode >= 1) add(kHeader, kSalu);
    if (mode >= 2) {
      add(0x104, kSalu);
      add(0x114, kSalu);
    }

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 3u);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* middle = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kMiddle) middle = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(middle, nullptr);
    ASSERT_NE(outer, nullptr);
    const uint64_t expected_inner = (mode == 0) ? 4u : 5u;
    const uint64_t expected_middle = (mode == 0) ? 3u : 4u;
    const uint64_t expected_outer = (mode == 0) ? 2u : 3u;
    EXPECT_EQ(inner->stats.iteration_count, expected_inner);
    EXPECT_EQ(middle->stats.iteration_count, expected_middle);
    EXPECT_EQ(outer->stats.iteration_count, expected_outer);
  }
}

// A final-pass cold detour (0x118 -> 0x134 -> 0x120) skipping an instruction
// (0x11c) that executed on all earlier passes must still wake the dormant
// shared header via taken-pass reachability (0x118 -> 0x11c -> 0x120) and keep
// 4 inner / 2 outer passes.
TEST(DetectLoopsTest,
     FinalPassDetourSkippingOptionalInstructionPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x124;
  constexpr uint64_t kOuterLatch = 0x12c;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool detour : {false, true}) {
    SCOPED_TRACE(detour ? "detour" : "direct");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    add(0x0, kSalu);
    add(0x4, kSalu);
    add(0x8, kJump);
    auto prefix = [&](bool take_cold) {
      for (uint64_t pc = 0x100; pc <= 0x114; pc += 4) add(pc, kSalu);
      if (take_cold) {
        add(0x118, kJump);
        add(0x134, kJump);
      } else {
        add(0x118, kNext);
        add(0x11c, kSalu);
      }
    };
    prefix(false);
    add(0x120, kNext);
    add(kInnerLatch, kJump);
    prefix(false);
    add(0x120, kJump);
    add(0x128, kNext);
    add(kOuterLatch, kJump);
    prefix(false);
    add(0x120, kNext);
    add(kInnerLatch, kJump);
    prefix(detour);
    add(0x120, kJump);
    add(0x128, kJump);
    add(0x130, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 4u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
  }
}

// Placing the loop's s_endpgm exit block (0x12c) before the outer closing
// branch (0x130) inside [0x100, 0x130] must still confirm the final exit pass
// and preserve 4 inner / 2 outer passes.
TEST(DetectLoopsTest,
     EndpgmBeforeOuterClosingBranchPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x124;

  for (bool before_latch : {false, true}) {
    SCOPED_TRACE(before_latch ? "before" : "after");
    const uint64_t outer_latch = before_latch ? 0x130u : 0x12cu;
    const uint64_t endpgm_pc = before_latch ? 0x12cu : 0x130u;
    const BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
    const BackEdge kOuter{kCodeObject, outer_latch, kHeader};

    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    add(0x0, kSalu);
    add(0x4, kSalu);
    add(0x8, kJump);
    auto prefix = [&]() {
      for (uint64_t pc = 0x100; pc <= 0x114; pc += 4) add(pc, kSalu);
      add(0x118, kNext);
      add(0x11c, kSalu);
    };
    prefix();
    add(0x120, kNext);
    add(kInnerLatch, kJump);
    prefix();
    add(0x120, kJump);
    add(0x128, before_latch ? kJump : kNext);
    add(outer_latch, kJump);
    prefix();
    add(0x120, kNext);
    add(kInnerLatch, kJump);
    prefix();
    add(0x120, kJump);
    add(0x128, before_latch ? kNext : kJump);
    add(endpgm_pc, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 4u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
  }
}

// Routing the final pass's transfer to the outer exit guard (0x120) through an
// unseen forward trampoline (0x110 -> 0x118 -> 0x120) inside [0x100, 0x128]
// must keep the shared header active and preserve 4 inner (80 cycles) / 2
// outer.
TEST(DetectLoopsTest,
     FinalPassForwardTrampolineToExitGuardPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x114;
  constexpr uint64_t kOuterLatch = 0x128;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool trampoline : {false, true}) {
    SCOPED_TRACE(trampoline ? "trampoline" : "direct");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    add(0x0, kSalu);
    add(0x4, kJump);
    auto inner_pass = [&]() {
      add(0x100, kSalu);
      add(0x104, kSalu);
      add(0x108, kNext);
      add(0x10c, kSalu);
      add(0x110, kNext);
      add(kInnerLatch, kJump);
    };
    // Pass 1: inner taken
    inner_pass();
    // Pass 2: outer taken via direct 0x108 -> 0x120
    add(0x100, kSalu);
    add(0x104, kSalu);
    add(0x108, kJump);
    add(0x120, kSalu);
    add(0x124, kNext);
    add(kOuterLatch, kJump);
    // Pass 3: inner taken
    inner_pass();
    // Pass 4: final exit via direct 0x108 -> 0x120 OR trampoline 0x110 -> 0x118
    // -> 0x120
    add(0x100, kSalu);
    add(0x104, kSalu);
    if (trampoline) {
      add(0x108, kNext);
      add(0x10c, kSalu);
      add(0x110, kJump);
      add(0x118, kJump);
    } else {
      add(0x108, kJump);
    }
    add(0x120, kSalu);
    add(0x124, kJump);
    add(0x12c, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), 2u);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 4u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
  }
}

// A partial wave cut off on a previously unseen out-of-range instruction
// (0x128) during a second invocation must not reverse shared-header nesting
// already established by the first invocation's re-entry-confirmed exit pass
// (6/4).
TEST(DetectLoopsTest,
     IncompleteCutoffOnUnseenPathDoesNotReverseReentryEstablishedNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x114;
  constexpr uint64_t kOuterLatch = 0x120;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (int mode : {0, 1, 2}) {
    // mode 0: before cold block (ends at j110) -> 6 inner / 4 outer
    // mode 1: inside cold block (ends at s128) -> 6 inner / 4 outer
    // mode 2: rejoined (s128 -> j12c -> j114 -> s100) -> 7 inner / 4 outer
    SCOPED_TRACE(mode);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    add(0x0, kSalu);
    add(0x4, kSalu);
    add(0x8, kJump);
    auto emit_inv_body = [&]() {
      add(0x100, kSalu);
      add(0x104, kSalu);
      add(0x108, kNext);
      add(0x10c, kSalu);
      add(0x110, kNext);
      add(kInnerLatch, kJump);
      add(0x100, kSalu);
      add(0x104, kSalu);
      add(0x108, kJump);
      add(0x118, kSalu);
      add(0x11c, kNext);
      add(kOuterLatch, kJump);
    };
    // Invocation 1: inner, outer, confirmed exit via 0x118, 0x11c -> 0x124 ->
    // 0x8 -> re-enters 0x100.
    emit_inv_body();
    add(0x100, kSalu);
    add(0x104, kSalu);
    add(0x108, kJump);
    add(0x118, kSalu);
    add(0x11c, kJump);
    add(0x124, kJump);
    add(0x8, kJump);
    // Invocation 2: inner, outer, then cutoff before/inside/after unseen 0x128.
    emit_inv_body();
    add(0x100, kSalu);
    add(0x104, kSalu);
    add(0x108, kNext);
    add(0x10c, kSalu);
    add(0x110, kJump);
    if (mode >= 1) add(0x128, kSalu);
    if (mode >= 2) {
      add(0x12c, kJump);
      add(kInnerLatch, kJump);
      add(0x100, kSalu);
    }

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, mode == 2 ? 7u : 6u);
    EXPECT_EQ(outer->stats.iteration_count, 4u);
  }
}

// A final-pass cold detour (0x124 -> 0x130 -> 0x108) returning to a lower-
// address outer exit guard (0x108 < 0x124) inside [0x100, 0x12c] must wake the
// dormant shared header and preserve 4 inner (116 cycles) / 2 outer passes.
TEST(DetectLoopsTest,
     FinalPassDetourReturningToEarlierExitGuardPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x128;
  constexpr uint64_t kOuterLatch = 0x12c;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool trampoline : {false, true}) {
    SCOPED_TRACE(trampoline ? "trampoline" : "direct");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    add(0x0, kSalu);
    add(0x4, kJump);
    auto inner_pass = [&]() {
      add(0x100, kSalu);
      add(0x104, kJump);
      add(0x118, kSalu);
      add(0x11c, kNext);
      add(0x120, kSalu);
      add(0x124, kNext);
      add(kInnerLatch, kJump);
    };
    inner_pass();
    add(0x100, kSalu);
    add(0x104, kJump);
    add(0x118, kSalu);
    add(0x11c, kJump);
    add(0x108, kSalu);
    add(0x10c, kNext);
    add(0x110, kJump);
    add(kOuterLatch, kJump);
    inner_pass();
    add(0x100, kSalu);
    add(0x104, kJump);
    add(0x118, kSalu);
    if (trampoline) {
      add(0x11c, kNext);
      add(0x120, kSalu);
      add(0x124, kJump);
      add(0x130, kJump);
    } else {
      add(0x11c, kJump);
    }
    add(0x108, kSalu);
    add(0x10c, kJump);
    add(0x134, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 4u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
  }
}

// A single-invocation incomplete wave (wave_complete == false, no
// WAVE_NOT_FINISHED record) cut off on an unseen out-of-range instruction
// (0x128) must not treat its wave-end pending detour as a confirmed loop exit.
TEST(DetectLoopsTest,
     IncompleteSingleInvocationCutoffDoesNotFlushPendingDetourAtWaveEnd) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kOuterLatch = 0x120;
  constexpr uint64_t kInnerLatch = 0x124;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (int mode : {0, 1, 2, 3, 4}) {
    // 0: before (incomplete), 1: inside 0x128 (incomplete),
    // 2: rejoined (incomplete), 3: finished (complete),
    // 4: inside 0x128 + unstitched null-PC SALU (incomplete).
    SCOPED_TRACE(mode);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    add(0x0, kSalu);
    add(0x4, kJump);
    add(0x100, kSalu);
    add(0x104, kSalu);
    add(0x108, kNext);
    add(0x10c, kSalu);
    add(0x110, kNext);
    add(0x114, kJump);
    add(kInnerLatch, kJump);
    add(0x100, kSalu);
    add(0x104, kSalu);
    add(0x108, kJump);
    add(0x118, kSalu);
    add(0x11c, kNext);
    add(kOuterLatch, kJump);
    add(0x100, kSalu);
    add(0x104, kSalu);
    add(0x108, kNext);
    add(0x10c, kSalu);
    add(0x110, kJump);
    if (mode >= 1) add(0x128, kSalu);
    if (mode == 4) {
      auto& null_inst = insts.emplace_back();
      null_inst.pc = {0, 0};
      null_inst.category = kSalu;
      null_inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      null_inst.duration = kDuration;
    }
    if (mode == 2 || mode == 3) {
      add(0x12c, kJump);
      add(kInnerLatch, kJump);
      add(0x100, kSalu);
    }
    if (mode == 3) {
      add(0x104, kSalu);
      add(0x108, kJump);
      add(0x118, kSalu);
      add(0x11c, kJump);
      add(0x130, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);
    }

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/mode == 3);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, (mode == 2 || mode == 3) ? 4u : 3u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
  }
}

// When the outer loop exits early through its guard (leaving seen_exit empty)
// into an out-of-range epilogue that branches to a previously executed in-range
// helper block (whether placed after or before inner's latch), the epilogue
// must not reopen the completed shared-header pass (preserving 6 inner / 2
// outer).
TEST(DetectLoopsTest,
     EarlyExitGuardEpilogueCallingInRangeHelperDoesNotReopenSharedHeaderPass) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kOuterLatch = 0x130;

  for (int layout : {0, 1, 2, 3, 4, 5}) {
    // layout 0: helper at 0x114 after inner latch 0x110 (inside [0x100, 0x130])
    // layout 1: helper at 0x10c before inner latch 0x118 (inside [0x100,
    // 0x118])
    // layout 2: inverted outer latch 0x118 < inner latch 0x130, helper at 0x10c
    // layout 3: in-range JUMP epilogue at 0x134 before outer latch 0x138
    // layout 4: in-range fall-through SALU epilogue at 0x134 before outer 0x138
    // layout 5: direct jump from outer_guard (0x11c) to in-range helper (0x124)
    //           with inner latch 0x130 and outer latch 0x134 (no intermediate
    //           unseen epilogue PC)
    const uint64_t kInnerLatch =
        layout == 0 ? 0x110 : ((layout == 2 || layout == 5) ? 0x130 : 0x118);
    const uint64_t kOuter =
        layout == 2
            ? 0x118
            : (layout == 5 ? 0x134 : (layout >= 3 ? 0x138 : kOuterLatch));
    const uint64_t kHelper =
        layout == 0 ? 0x114 : (layout == 5 ? 0x124 : 0x10c);
    const BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
    const BackEdge kOuterEdge{kCodeObject, kOuter, kHeader};

    for (bool epilogue_calls_helper : {false, true}) {
      SCOPED_TRACE(std::string("layout=") + std::to_string(layout) + "-" +
                   (epilogue_calls_helper ? "helper" : "direct"));
      std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
      auto add = [&](uint64_t addr,
                     rocprofiler_thread_trace_decoder_inst_category_t cat) {
        auto& inst = insts.emplace_back();
        inst.pc = {addr, kCodeObject};
        inst.category = cat;
        inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
        inst.duration = kDuration;
      };
      add(0x0, kSalu);
      add(0x4, kSalu);
      add(0x8, kJump);
      auto inner_pass = [&]() {
        add(0x100, kSalu);
        add(0x104, kSalu);
        add(0x108, kNext);
        if (layout == 0 || layout == 5) add(0x10c, kJump);
        add(kHelper, kSalu);
        add(kHelper + 4, kJump);
        add(kInnerLatch, kJump);
      };
      const uint64_t kGuardBase = layout == 5 ? 0x110 : 0x120;
      // Outer pass 1: two taken inner passes + outer taken.
      inner_pass();
      inner_pass();
      add(0x100, kSalu);
      add(0x104, kSalu);
      add(0x108, kJump);
      add(kGuardBase, kSalu);
      add(kGuardBase + 4, kSalu);
      add(kGuardBase + 8, kSalu);
      add(kGuardBase + 12, kNext);
      if (layout == 3 || layout == 4) add(0x130, kJump);
      if (layout == 5) add(0x120, kJump);
      add(kOuter, kJump);
      // Outer pass 2: two taken inner passes + early exit.
      inner_pass();
      inner_pass();
      add(0x100, kSalu);
      add(0x104, kSalu);
      add(0x108, kJump);
      add(kGuardBase, kSalu);
      add(kGuardBase + 4, kSalu);
      add(kGuardBase + 8, kSalu);
      add(kGuardBase + 12, kJump);
      if (layout != 5) add(0x134, layout == 4 ? kSalu : kJump);
      if (epilogue_calls_helper) {
        add(kHelper, kSalu);
        add(kHelper + 4, kNext);
        add(kHelper + 8, kJump);
      }
      add(0x13c, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

      rocprofiler_thread_trace_decoder_wave_t wave{};
      wave.instructions_array = insts.data();
      wave.instructions_size = insts.size();

      auto info = detect_loops(wave, /*wave_complete=*/true);
      const DetectedLoop* inner = nullptr;
      const DetectedLoop* outer = nullptr;
      for (const auto& loop : info.loops) {
        if (loop.back_edge == kInner) inner = &loop;
        if (loop.back_edge == kOuterEdge) outer = &loop;
      }
      ASSERT_NE(inner, nullptr);
      ASSERT_NE(outer, nullptr);
      EXPECT_EQ(inner->stats.iteration_count, 6u);
      EXPECT_EQ(outer->stats.iteration_count, 2u);
    }
  }
}

// A long previously unseen in-range cold path executed on the final pass must
// not trigger per-instruction graph reachability searches.
TEST(DetectLoopsTest, UnseenInRangeColdPathAvoidsQuadraticReachability) {
  constexpr uint64_t kPathLen = 2048;
  constexpr uint64_t kHot = 4u * (kPathLen + 2u);
  std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
  insts.reserve(3u * kPathLen + 8u);
  auto emit = [&](uint64_t pc,
                  rocprofiler_thread_trace_decoder_inst_category_t cat) {
    auto& inst = insts.emplace_back();
    inst.pc = {pc, kCodeObject};
    inst.category = cat;
    inst.duration = kDuration;
    inst.time = static_cast<int64_t>(insts.size()) * kDuration;
  };
  for (int p = 0; p < 2; ++p) {
    emit(0, kJump);
    for (uint64_t b = 0; b < kPathLen; ++b) emit(kHot + 4u * b, kSalu);
    emit(kHot + 4u * kPathLen, p ? kNext : kJump);
    if (p) emit(kHot + 4u * kPathLen + 4u, kJump);
  }
  emit(0, kNext);
  for (uint64_t b = 0; b < kPathLen; ++b) emit(4u + 4u * b, kSalu);
  emit(4u + 4u * kPathLen, kJump);
  emit(kHot + 4u * kPathLen + 8u, kSalu);

  rocprofiler_thread_trace_decoder_wave_t wave{};
  wave.instructions_array = insts.data();
  wave.instructions_size = insts.size();

  auto info = detect_loops(wave, /*wave_complete=*/true);
  ASSERT_EQ(info.loops.size(), 2u);
  for (const auto& loop : info.loops) {
    if (loop.back_edge.source_addr == kHot + 4u * kPathLen)
      EXPECT_EQ(loop.stats.iteration_count, 3u);
    else if (loop.back_edge.source_addr == kHot + 4u * kPathLen + 4u)
      EXPECT_EQ(loop.stats.iteration_count, 2u);
  }
  // Without guarding taken_reachable on (!in_any_edge && in_taken_pc), each
  // unseen cold-path PC runs a full BFS over the taken graph (~4M visits).
  EXPECT_LE(detail::last_detect_loops_reachability_visits(), 64u);
}

// A dormant shared-header loop whose epilogue reuses a long previously taken
// helper must cache the reachable set once per origin instead of repeating a
// full BFS for every helper PC.
TEST(DetectLoopsTest, DormantHeaderReusedHelperCachesReachabilityPerOrigin) {
  constexpr uint64_t kPathLen = 2048;
  constexpr uint64_t kPrefix = 4u;
  constexpr uint64_t kLeave = 4u + 4u * kPathLen;
  constexpr uint64_t kGuard = kLeave + 4u;
  constexpr uint64_t kSuffix = kGuard + 4u;
  constexpr uint64_t kInner = kSuffix + 4u * kPathLen;
  constexpr uint64_t kOuter = kInner + 4u;

  for (bool known : {false, true}) {
    SCOPED_TRACE(known ? "known-helper" : "other-co-helper");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    insts.reserve(6u * kPathLen + 15u);
    auto emit = [&](uint64_t pc,
                    rocprofiler_thread_trace_decoder_inst_category_t cat,
                    uint64_t co = kCodeObject) {
      auto& inst = insts.emplace_back();
      inst.pc = {pc, co};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (int pass = 0; pass < 3; ++pass) {
      emit(0, kSalu);
      for (uint64_t b = 0; b < kPathLen; ++b) emit(kPrefix + 4u * b, kSalu);
      emit(kLeave, kNext);
      emit(kGuard, pass == 2 ? kJump : kNext);
      if (pass != 2) {
        for (uint64_t b = 0; b < kPathLen; ++b) emit(kSuffix + 4u * b, kSalu);
        emit(kInner, pass == 0 ? kJump : kNext);
        if (pass == 1) emit(kOuter, kJump);
      }
    }
    emit(kOuter + 64u, kJump);
    const uint64_t epilogue_co = known ? kCodeObject : (kCodeObject + 1u);
    for (uint64_t b = 0; b < kPathLen; ++b)
      emit(kPrefix + 4u * b, kSalu, epilogue_co);
    emit(kLeave, kJump, epilogue_co);
    emit(kOuter + 104u, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    EXPECT_EQ(info.loops.size(), known ? 3u : 2u);
    // Caching the reachable set per origin performs at most one traversal of
    // the taken graph (~kPathLen visits) instead of O(kPathLen^2) (~4M visits).
    EXPECT_LE(detail::last_detect_loops_reachability_visits(),
              4u * kPathLen + 64u);
  }
}

// An epilogue loop that revisits both closing branches (0x14, 0x20) without
// re-entering their shared header (0x0c) must not pollute exits_into or double
// the outer loop's iteration count (must remain 4 inner / 2 outer).
TEST(DetectLoopsTest,
     EpilogueRevisitingSharedHeaderClosingBranchesDoesNotDoubleOuterCount) {
  constexpr uint64_t kHeader = 0x0c;
  constexpr uint64_t kInnerLatch = 0x14;
  constexpr uint64_t kOuterLatch = 0x20;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (int epilogue_trips : {0, 1, 2}) {
    SCOPED_TRACE(epilogue_trips);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    add(0x00, kSalu);
    add(0x04, kSalu);
    add(0x08, kSalu);
    for (int o = 0; o < 2; ++o) {
      for (int i = 0; i < 2; ++i) {
        add(0x0c, kSalu);
        add(0x10, kSalu);
        add(kInnerLatch, i == 0 ? kJump : kNext);
      }
      add(0x18, kSalu);
      add(0x1c, kSalu);
      add(kOuterLatch, o == 0 ? kJump : kNext);
    }
    for (int l = 0; l <= epilogue_trips; ++l) {
      add(0x24, kSalu);
      add(0x28, kSalu);
      add(0x2c, l < epilogue_trips ? kJump : kNext);
      if (l < epilogue_trips) {
        add(kInnerLatch, kNext);
        add(0x18, kSalu);
        add(0x1c, kSalu);
        add(kOuterLatch, kNext);
      }
    }
    add(0x30, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 4u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
    EXPECT_EQ(outer->stats.total_duration,
              static_cast<uint64_t>(72 + 16 * epilogue_trips));
  }
}

// Successive exit-pass branches skipping one instruction each from distinct
// origins must use incremental resumable BFS (O(N) visits) rather than eager
// full-suffix caching (O(N^2) visits and memory).
TEST(DetectLoopsTest, DistinctOriginReachabilityQueriesStayLinear) {
  for (uint64_t n : {256u, 512u, 1024u}) {
    SCOPED_TRACE(n);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    insts.reserve(5u * n + 9u);
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (unsigned p = 0; p < 3; ++p) {
      rec(0, kSalu);
      for (uint64_t i = 0; i < n; ++i) {
        rec(4u + i * 8u, p == 2 ? kJump : kNext);
        if (p != 2) rec(8u + i * 8u, kSalu);
      }
      rec(4u + 8u * n, p == 0 ? kJump : kNext);
      if (p > 0) rec(8u + 8u * n, p == 1 ? kJump : kNext);
    }
    rec(12u + 8u * n, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    EXPECT_EQ(info.loops.size(), 2u);
    // Incremental FIFO BFS finds each 2-hop skipped target in 2 visits (~2*n
    // total) instead of O(n^2) (~1,050,624 visits at n=1024).
    EXPECT_LE(detail::last_detect_loops_reachability_visits(), 8u * n + 64u);
  }
}

// A trace starting mid-loop before the first execution of a shared header
// (104 N -> 108 J -> 100 S -> 104 J -> 100 S) must still capture closing-
// branch exit order and match the full-prefix counts (3 inner / 2 outer).
TEST(DetectLoopsTest, MidLoopPartialStartPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x104;
  constexpr uint64_t kOuterLatch = 0x108;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool has_header_prefix : {false, true}) {
    SCOPED_TRACE(has_header_prefix ? "full-prefix" : "partial-mid-loop");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    if (has_header_prefix) add(kHeader, kSalu);
    add(kInnerLatch, kNext);
    add(kOuterLatch, kJump);
    add(kHeader, kSalu);
    add(kInnerLatch, kJump);
    add(kHeader, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/false);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 3u);
    EXPECT_EQ(inner->stats.total_inst_count, has_header_prefix ? 5u : 4u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
    EXPECT_EQ(outer->stats.total_inst_count, has_header_prefix ? 6u : 5u);
  }
}

// Many distinct exit-pass branch origins querying the same unreachable helper
// must stay linear via lockstep bidirectional resumable BFS rather than
// repeating O(N) forward graph traversals per origin (~525k visits at N=1024).
TEST(DetectLoopsTest, DistinctOriginUnreachableHelperStaysLinear) {
  for (uint64_t n : {256u, 512u, 1024u}) {
    SCOPED_TRACE(n);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    insts.reserve(5u * n + 15u);
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat,
                   uint64_t co = kCodeObject) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (unsigned p = 0; p < 3; ++p) {
      rec(0, kSalu);
      rec(4, kJump);
      rec(0, kJump, kCodeObject + 1u);
      for (uint64_t i = 0; i < n; ++i) {
        rec(8u + i * 8u, p == 2 ? kNext : kJump);
        if (p == 2) {
          rec(12u + i * 8u, kJump);
          rec(0, kJump, kCodeObject + 1u);
        }
      }
      rec(8u + 8u * n, p == 0 ? kJump : kNext);
      if (p > 0) rec(12u + 8u * n, p == 1 ? kJump : kNext);
    }
    rec(16u + 8u * n, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    EXPECT_EQ(info.loops.size(), 2u);
    EXPECT_LE(detail::last_detect_loops_reachability_visits(), 8u * n + 64u);
  }
}

// A partial wave starting at the inner closing branch before an ordinary
// in-body IMMED wait (e.g. s_waitcnt) on the fall-through path to the outer
// closing branch must keep pass tracking active and match the full-prefix
// counts (3 inner / 2 outer).
TEST(DetectLoopsTest,
     MidLoopPartialStartWithWaitBetweenLatchesPreservesNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x104;
  constexpr uint64_t kOuterLatch = 0x10c;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool has_header_prefix : {false, true}) {
    for (auto middle_cat :
         {kSalu, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED}) {
      SCOPED_TRACE(
          (has_header_prefix ? std::string("full-") : std::string("partial-")) +
          (middle_cat == kSalu ? "salu" : "immed"));
      std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
      auto rec = [&](uint64_t addr,
                     rocprofiler_thread_trace_decoder_inst_category_t cat) {
        auto& inst = insts.emplace_back();
        inst.pc = {addr, kCodeObject};
        inst.category = cat;
        inst.duration = kDuration;
        inst.time = static_cast<int64_t>(insts.size()) * kDuration;
      };
      if (has_header_prefix) rec(kHeader, kSalu);
      rec(kInnerLatch, kNext);
      rec(0x108, middle_cat);
      rec(kOuterLatch, kJump);
      rec(kHeader, kSalu);
      rec(kInnerLatch, kJump);
      rec(kHeader, kSalu);

      rocprofiler_thread_trace_decoder_wave_t wave{};
      wave.instructions_array = insts.data();
      wave.instructions_size = insts.size();

      auto info = detect_loops(wave, /*wave_complete=*/false);
      const DetectedLoop* inner = nullptr;
      const DetectedLoop* outer = nullptr;
      for (const auto& loop : info.loops) {
        if (loop.back_edge == kInner) inner = &loop;
        if (loop.back_edge == kOuter) outer = &loop;
      }
      ASSERT_NE(inner, nullptr);
      ASSERT_NE(outer, nullptr);
      EXPECT_EQ(inner->stats.iteration_count, 3u);
      EXPECT_EQ(outer->stats.iteration_count, 2u);
    }
  }
}

// Clearing an ordinary body record's PC to {0, 0} must reset mid-loop pass
// tracking so the immediately following inner/outer closing branches still
// establish nesting (3 inner / 2 outer) across both SALU and IMMED fallthrough.
TEST(DetectLoopsTest, UnattributedBodyRecordResumesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x0fc;
  constexpr uint64_t kInnerLatch = 0x104;
  constexpr uint64_t kOuterLatch = 0x10c;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool clear_body_pc : {false, true}) {
    for (auto middle_cat :
         {kSalu, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED}) {
      SCOPED_TRACE(
          (clear_body_pc ? std::string("gap-") : std::string("full-")) +
          (middle_cat == kSalu ? "salu" : "immed"));
      std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
      auto rec = [&](uint64_t addr,
                     rocprofiler_thread_trace_decoder_inst_category_t cat) {
        auto& inst = insts.emplace_back();
        inst.pc = {addr, kCodeObject};
        inst.category = cat;
        inst.duration = kDuration;
        inst.time = static_cast<int64_t>(insts.size()) * kDuration;
      };
      rec(kHeader, kSalu);
      rec(0x100, kSalu);
      if (clear_body_pc) insts.back().pc = {0, 0};
      rec(kInnerLatch, kNext);
      rec(0x108, middle_cat);
      rec(kOuterLatch, kJump);
      rec(kHeader, kSalu);
      rec(0x100, kSalu);
      rec(kInnerLatch, kJump);
      rec(kHeader, kSalu);

      rocprofiler_thread_trace_decoder_wave_t wave{};
      wave.instructions_array = insts.data();
      wave.instructions_size = insts.size();

      auto info = detect_loops(wave, /*wave_complete=*/false);
      const DetectedLoop* inner = nullptr;
      const DetectedLoop* outer = nullptr;
      for (const auto& loop : info.loops) {
        if (loop.back_edge == kInner) inner = &loop;
        if (loop.back_edge == kOuter) outer = &loop;
      }
      ASSERT_NE(inner, nullptr);
      ASSERT_NE(outer, nullptr);
      EXPECT_EQ(inner->stats.iteration_count, 3u);
      EXPECT_EQ(outer->stats.iteration_count, 2u);
    }
  }
}

// Varying both branch origin and helper entry target on the exit pass must
// stay linear in edge visits and memory via SCC/block condensation + chain
// reachability rather than running O(N^2) bidirectional graph searches.
TEST(DetectLoopsTest, VaryingEndpointReachabilityStaysLinear) {
  for (uint64_t n : {256u, 512u, 1024u, 2048u}) {
    SCOPED_TRACE(n);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    insts.reserve(9u * n + 15u);
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat,
                   uint64_t co = kCodeObject) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (unsigned p = 0; p < 3; ++p) {
      rec(0, kSalu);
      rec(4, kJump);
      for (uint64_t i = 0; i < n; ++i) rec(8u * i, kJump, kCodeObject + 1u);
      rec(8u * n, kJump, kCodeObject + 1u);
      for (uint64_t i = 0; i < n; ++i) {
        rec(8u + i * 8u, p == 2 ? kNext : kJump);
        if (p == 2) {
          rec(12u + i * 8u, kJump);
          rec(i * 8u, kNext, kCodeObject + 1u);
          rec(i * 8u + 4u, kJump, kCodeObject + 1u);
        }
      }
      rec(8u + 8u * n, p == 0 ? kJump : kNext);
      if (p > 0) rec(12u + 8u * n, p == 1 ? kJump : kNext);
    }
    rec(16u + 8u * n, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    ASSERT_EQ(info.loops.size(), 2u);
    EXPECT_LE(detail::last_detect_loops_reachability_visits(), 8u * n + 64u);
  }
}

// A partial wave starting at the inner closing branch and taking a visible
// in-range forward jump to the outer closing branch must keep pass tracking
// active and report 3 inner / 2 outer passes (matching the full-prefix trace).
TEST(DetectLoopsTest,
     MidLoopPartialStartWithForwardJumpBetweenLatchesPreservesNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x104;
  constexpr uint64_t kOuterLatch = 0x110;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool has_header_prefix : {false, true}) {
    SCOPED_TRACE(has_header_prefix ? "full-prefix" : "partial-mid-loop");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    if (has_header_prefix) rec(kHeader, kSalu);
    rec(kInnerLatch, kNext);
    rec(0x108, kJump);
    rec(kOuterLatch, kJump);
    rec(kHeader, kSalu);
    rec(kInnerLatch, kJump);
    rec(kHeader, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/false);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 3u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
  }
}

// A shared-header loop with many closing branches whose pass falls through all
// branches already establishes every pair's order directly; transitive closure
// must skip redundant O(n^3) walks while preserving exact loop metrics.
TEST(DetectLoopsTest, DenseSharedHeaderTransitiveClosureAvoidsCubicWalks) {
  for (uint64_t n : {128u, 256u, 512u, 1024u}) {
    SCOPED_TRACE(n);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    insts.reserve(4u * n + 4u);
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (uint64_t i = 1; i < n; ++i) {
      rec(0x100, kJump);
      rec(0x100 + i * 4u, kJump);
    }
    for (bool taken : {true, false}) {
      rec(0x100, kJump);
      for (uint64_t i = 1; i <= n; ++i) {
        rec(0x100 + i * 4u, (i == n && taken) ? kJump : kNext);
      }
    }
    rec(0x104 + n * 4u, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    ASSERT_EQ(info.loops.size(), static_cast<size_t>(n));
    EXPECT_EQ(detail::last_detect_loops_transitive_visits(), 0u);
    for (const auto& loop : info.loops) {
      const uint64_t i = (loop.back_edge.source_addr - 0x100u) / 4u;
      ASSERT_GE(i, 1u);
      ASSERT_LE(i, n);
      EXPECT_EQ(loop.stats.iteration_count, n + 2u - i);
      EXPECT_EQ(loop.stats.total_inst_count,
                (i == n) ? (4u * n) : (n + 1u + 3u * i));
    }
  }
}

// A partial wave starting at the inner closing branch (0x104), calling a
// helper in another code object (0:2) on its fall-through path, and taking the
// outer closing branch (0x10c -> 0x100) must preserve nesting (3 inner / 2
// outer), matching the full header-prefixed control.
TEST(DetectLoopsTest, PartialWaveInnerExitAcrossHelperCallPreservesNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x104;
  constexpr uint64_t kOuterLatch = 0x10c;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool has_header_prefix : {false, true}) {
    SCOPED_TRACE(has_header_prefix ? "full-prefix" : "partial-mid-loop");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat,
                   uint64_t co = kCodeObject) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    if (has_header_prefix) rec(kHeader, kSalu);
    rec(kInnerLatch, kNext);
    rec(0x108, kSalu);
    rec(0x0, kSalu, kCodeObject + 1u);
    rec(kOuterLatch, kJump);
    rec(kHeader, kSalu);
    rec(kInnerLatch, kJump);
    rec(kHeader, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/false);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 3u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
  }
}

// An interior unattributed non-CONTEXT record in the middle of a completed
// wave must not prematurely promote a pending detour to wave_end_exit_passes;
// clearing one detour SALU's PC must still preserve 4 inner / 2 outer passes.
TEST(DetectLoopsTest, InteriorUnattributedRecordDoesNotFlushWaveEndExit) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x108;
  constexpr uint64_t kOuterLatch = 0x110;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool clear_detour_pc : {false, true}) {
    SCOPED_TRACE(clear_detour_pc ? "interior-gap" : "control");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat,
                   uint64_t co = kCodeObject) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    rec(0x100, kNext);
    rec(0x104, kNext);
    rec(0x108, kJump);
    rec(0x100, kJump);
    rec(0x10c, kNext);
    rec(0x110, kJump);
    rec(0x100, kNext);
    rec(0x104, kJump);
    rec(0x118, kSalu);
    if (clear_detour_pc)
      rec(0x0, kSalu, 0u);
    else
      rec(0x11c, kSalu);
    rec(0x120, kJump);
    rec(0x108, kJump);
    rec(0x100, kJump);
    rec(0x10c, kJump);
    rec(0x124, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 4u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
  }
}

// Falling through an inner closing branch (0x104) across 0/1/2/4 in-range
// scalar instructions to a non-taken outer closing branch must keep pass
// tracking active and preserve 3 inner / 2 outer passes.
TEST(DetectLoopsTest,
     OuterClosingBranchFallthroughAfterInnerExitAndScalarWorkPreservesNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x104;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};

  for (uint64_t scalars : {0u, 1u, 2u, 4u}) {
    SCOPED_TRACE(scalars);
    const uint64_t kOuterLatch = 0x108u + 4u * scalars;
    const BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    rec(kHeader, kNext);
    rec(kInnerLatch, kJump);
    rec(kHeader, kJump);
    rec(kOuterLatch, kJump);
    rec(kHeader, kNext);
    rec(kInnerLatch, kNext);
    for (uint64_t s = 0; s < scalars; ++s) rec(0x108u + 4u * s, kSalu);
    rec(kOuterLatch, kNext);
    rec(kOuterLatch + 4u, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 3u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
  }
}

// Calling an out-of-range helper between the inner closing branch (0x10c) and
// the outer closing branch (0x118) when the outer closing branch falls through
// must still preserve inner-exit nesting (3 inner / 2 outer) matching the
// helper-free control.
TEST(DetectLoopsTest,
     OuterClosingBranchFallthroughAfterHelperCallPreservesNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kInnerLatch = 0x10c;
  constexpr uint64_t kOuterLatch = 0x118;
  constexpr BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
  constexpr BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

  for (bool with_helper : {false, true}) {
    SCOPED_TRACE(with_helper ? "with-helper" : "control");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat,
                   uint64_t co = kCodeObject) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    rec(0x100, kSalu);
    rec(0x104, kNext);
    rec(0x108, kSalu);
    rec(0x10c, kJump);
    rec(0x100, kSalu);
    rec(0x104, kJump);
    rec(0x114, kSalu);
    rec(0x118, kJump);
    rec(0x100, kSalu);
    rec(0x104, kNext);
    rec(0x108, kSalu);
    rec(0x10c, kNext);
    rec(0x110, kSalu);
    if (with_helper) {
      rec(0x0, kSalu, kCodeObject + 1u);
      rec(0x4, kSalu, kCodeObject + 1u);
    }
    rec(0x114, kSalu);
    rec(0x118, kNext);
    rec(0x11c, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, 3u);
    EXPECT_EQ(inner->stats.total_inst_count, 10u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
    EXPECT_EQ(outer->stats.total_inst_count, 15u);
  }
}

// An inverted shared-header loop where the outer back-edge (0x10c -> 0x100)
// runs first and the higher-address inner back-edge (0x11c -> 0x100) falls
// through via a transfer block (0x120, 0x124 -> 0x108) into the outer closing
// branch's non-taken fall-through must preserve 3 inner / 2 outer iterations
// (identical to the inner-first control). The incidental 0x124 -> 0x108 edge
// has 2 passes / 11 records when outer runs first (0x108 entered twice with no
// prior [0x108, 0x124] records) and 3 passes / 11 records when inner runs
// first (one initial partial mid-body pass at 0x118..0x11c before first 0x108).
TEST(DetectLoopsTest,
     InvertedSharedHeaderOuterFirstPreservesObservedInnerExit) {
  constexpr BackEdge kOuter{kCodeObject, 0x10c, 0x100};
  constexpr BackEdge kInner{kCodeObject, 0x11c, 0x100};
  constexpr BackEdge kTransfer{kCodeObject, 0x124, 0x108};

  for (bool outer_first : {true, false}) {
    SCOPED_TRACE(outer_first ? "outer-first" : "inner-first-control");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    auto outer_taken = [&]() {
      rec(0x100, kSalu);
      rec(0x104, kNext);
      rec(0x108, kSalu);
      rec(0x10c, kJump);
    };
    auto inner_taken = [&]() {
      rec(0x100, kSalu);
      rec(0x104, kJump);
      rec(0x118, kSalu);
      rec(0x11c, kJump);
    };
    if (outer_first) {
      outer_taken();
      inner_taken();
    } else {
      inner_taken();
      outer_taken();
    }
    rec(0x100, kSalu);
    rec(0x104, kJump);
    rec(0x118, kSalu);
    rec(0x11c, kNext);
    rec(0x120, kSalu);
    rec(0x124, kJump);
    rec(0x108, kSalu);
    rec(0x10c, kNext);
    rec(0x110, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    const DetectedLoop* outer = nullptr;
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* transfer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kOuter) outer = &loop;
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kTransfer) transfer = &loop;
    }
    ASSERT_NE(outer, nullptr);
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(transfer, nullptr);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
    EXPECT_EQ(outer->stats.total_inst_count, 10u);
    EXPECT_EQ(inner->stats.iteration_count, 3u);
    EXPECT_EQ(inner->stats.total_inst_count, 15u);
    EXPECT_EQ(transfer->stats.iteration_count, outer_first ? 2u : 3u);
    EXPECT_EQ(transfer->stats.total_inst_count, 11u);
  }
}

// Prepending unrelated shared-header loop nests that populate exits_into must
// not make close_transitively allocate a quadratic matrix or scan pairs on an
// independent many-latch shared header with zero exit relationships of its own.
TEST(DetectLoopsTest, UnrelatedHeaderExitsDoNotTriggerQuadraticPairScan) {
  for (unsigned latches : {256u, 512u}) {
    SCOPED_TRACE(latches);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    insts.reserve(2u * latches + 32u);
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
      inst.duration = kDuration;
    };
    // Two independent 2-latch shared-header nests establishing exits_into pairs
    // on headers 0x10 and 0x40 (completely unrelated to header 0x100).
    for (uint64_t hdr : {0x10u, 0x40u}) {
      add(hdr, kSalu);
      add(hdr + 4u, kJump);
      add(hdr, kSalu);
      add(hdr + 4u, kNext);
      add(hdr + 8u, kJump);
      add(hdr, kSalu);
      add(hdr + 4u, kNext);
      add(hdr + 8u, kNext);
    }
    constexpr uint64_t kHeader = 0x100;
    for (unsigned b = 0; b < latches; ++b) {
      add(kHeader, kJump);
      add(0x108u + 4u * b, kJump);
    }
    add(kHeader, kJump);
    add(0x108u + 4u * latches, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    EXPECT_EQ(info.loops.size(), latches + 4u);
    // Only the latches plus the small nests' closing branches/pairs may be
    // checked — never O(latches^2) (~32k / ~131k).
    EXPECT_LE(detail::last_detect_loops_shared_header_pair_checks(),
              latches + 32u);
    EXPECT_EQ(detail::last_detect_loops_transitive_visits(), 0u);
  }
}

// A multi-target register branch (s_cbranch_join at 0x10c) jumping to 0x100
// once and later jumping to 0x104 must not treat the second taken JUMP as a
// fallthrough of 0x10c -> 0x100 (must report 2 passes / 68 cycles for
// 0x10c -> 0x100, 4 passes / 56 cycles for 0x108 -> 0x100, and 5 passes /
// 52 cycles for 0x10c -> 0x104).
TEST(DetectLoopsTest, MultiTargetRegisterBranchJumpDoesNotCountAsFallthrough) {
  constexpr BackEdge kInner{kCodeObject, 0x108, 0x100};
  constexpr BackEdge kOuter{kCodeObject, 0x10c, 0x100};
  constexpr BackEdge kJoinInner{kCodeObject, 0x10c, 0x104};

  std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
  auto rec = [&](uint64_t addr,
                 rocprofiler_thread_trace_decoder_inst_category_t cat) {
    auto& inst = insts.emplace_back();
    inst.pc = {addr, kCodeObject};
    inst.category = cat;
    inst.duration = kDuration;
    inst.time = static_cast<int64_t>(insts.size()) * kDuration;
  };
  // Pass 1: 100, 104, 108 J -> 100
  rec(0x100, kSalu);
  rec(0x104, kSalu);
  rec(0x108, kJump);
  // Pass 2: 100, 104, 108 N, 10c J -> 100
  rec(0x100, kSalu);
  rec(0x104, kSalu);
  rec(0x108, kNext);
  rec(0x10c, kJump);
  // Pass 3: 100, 104, 108 J -> 100
  rec(0x100, kSalu);
  rec(0x104, kSalu);
  rec(0x108, kJump);
  // Pass 4: 100, 104, 108 N, 10c J -> 104, 104, 108 N, 10c N, 110 I
  rec(0x100, kSalu);
  rec(0x104, kSalu);
  rec(0x108, kNext);
  rec(0x10c, kJump);
  rec(0x104, kSalu);
  rec(0x108, kNext);
  rec(0x10c, kNext);
  rec(0x110, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

  rocprofiler_thread_trace_decoder_wave_t wave{};
  wave.instructions_array = insts.data();
  wave.instructions_size = insts.size();

  auto info = detect_loops(wave, /*wave_complete=*/true);
  const DetectedLoop* inner = nullptr;
  const DetectedLoop* outer = nullptr;
  const DetectedLoop* join_inner = nullptr;
  for (const auto& loop : info.loops) {
    if (loop.back_edge == kInner) inner = &loop;
    if (loop.back_edge == kOuter) outer = &loop;
    if (loop.back_edge == kJoinInner) join_inner = &loop;
  }
  ASSERT_NE(inner, nullptr);
  ASSERT_NE(outer, nullptr);
  ASSERT_NE(join_inner, nullptr);
  EXPECT_EQ(inner->stats.iteration_count, 4u);
  EXPECT_EQ(inner->stats.total_duration, 56u);
  EXPECT_EQ(outer->stats.iteration_count, 2u);
  EXPECT_EQ(outer->stats.total_duration, 68u);
  EXPECT_EQ(join_inner->stats.iteration_count, 5u);
  EXPECT_EQ(join_inner->stats.total_duration, 52u);
}

// Repeated calls to a callee that branches directly into a loop's test
// instruction (0x104, one instruction past header 0x100) must flush the
// previous call's completed pass and report 2 * N iterations / 20 * N cycles.
TEST(DetectLoopsTest,
     RepeatedCallsEnteringCalleeAtLoopTestCountSeparateInvocations) {
  constexpr uint64_t kCalleeCo = kCodeObject + 1u;
  constexpr BackEdge kCalleeLoop{kCalleeCo, 0x108, 0x100};

  for (unsigned calls : {1u, 2u, 3u, 4u}) {
    SCOPED_TRACE(calls);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat,
                   uint64_t co = kCodeObject) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (unsigned c = 0; c < calls; ++c) {
      rec(0x10 + c * 4u, kSalu, kCodeObject);
      rec(0x80, kJump, kCalleeCo);
      rec(0x104, kSalu, kCalleeCo);
      rec(0x108, kJump, kCalleeCo);
      rec(0x100, kSalu, kCalleeCo);
      rec(0x104, kSalu, kCalleeCo);
      rec(0x108, kNext, kCalleeCo);
      rec(0x10c, kSalu, kCalleeCo);
    }
    rec(0x40, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED, kCodeObject);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    ASSERT_EQ(info.loops.size(), 1u);
    EXPECT_EQ(info.loops[0].back_edge, kCalleeLoop);
    EXPECT_EQ(info.loops[0].stats.iteration_count, 2u * calls);
    EXPECT_EQ(info.loops[0].stats.total_duration, 20u * calls);
  }

  // Positive control: a closing-branch fall-through into a cross-object helper
  // that returns mid-body (0x104, while loop entered at header 0x100) must
  // remain in the same iteration (2 passes / 8 records / 32 cycles).
  {
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat,
                   uint64_t co = kCodeObject) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    rec(0x100, kSalu);
    rec(0x104, kSalu);
    rec(0x108, kNext);
    rec(0x10c, kSalu);
    rec(0x0, kSalu, kCalleeCo);
    rec(0x4, kSalu, kCalleeCo);
    rec(0x104, kSalu);
    rec(0x108, kJump);
    rec(0x100, kSalu);
    rec(0x104, kSalu);
    rec(0x108, kNext);
    rec(0x110, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    ASSERT_EQ(info.loops.size(), 1u);
    EXPECT_EQ(info.loops[0].stats.iteration_count, 2u);
    EXPECT_EQ(info.loops[0].stats.total_inst_count, 8u);
    EXPECT_EQ(info.loops[0].stats.total_duration, 32u);
  }

  // Compile-time ABI/API compatibility control: legacy compute_idle preserves
  // its uint32_t signature while compute_idle_cycles returns full uint64_t.
  {
    using LegacyIdleFn =
        uint32_t (*)(const rocprofiler_thread_trace_decoder_inst_t&, int64_t&);
    using WideIdleFn =
        uint64_t (*)(const rocprofiler_thread_trace_decoder_inst_t&, int64_t&);
    LegacyIdleFn legacy_fn = &compute_idle;
    WideIdleFn wide_fn = &compute_idle_cycles;
    rocprofiler_thread_trace_decoder_inst_t inst{};
    inst.time = 8589934592LL;
    inst.duration = 4;
    int64_t last_wide = 0;
    EXPECT_EQ(wide_fn(inst, last_wide), 8589934592ULL);
    int64_t last_legacy = 8589934580LL;
    EXPECT_EQ(legacy_fn(inst, last_legacy), 12u);
  }
}

// A callee entering at its loop test (0x104) and exiting early from the test
// (before the latch 0x108 -> 0x100) must still count separate invocations
// (2*N passes / 16*N cycles for 1..3 calls), while relocating a cold block
// below the header (0x50 vs 0x150) must keep 0x108 -> 0x100 at 2 passes / 28
// cycles.
TEST(DetectLoopsTest,
     EarlyExitCalleeInvocationsAndColdBlockLayoutStayAccurate) {
  constexpr uint64_t kCalleeCo = kCodeObject + 1u;
  constexpr BackEdge kCalleeLoop{kCalleeCo, 0x108, 0x100};

  for (unsigned calls : {1u, 2u, 3u}) {
    SCOPED_TRACE(calls);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat,
                   uint64_t co = kCodeObject) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, co};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (unsigned c = 0; c < calls; ++c) {
      rec(0x10 + c * 8u, kSalu, kCodeObject);
      rec(0x14 + c * 8u, kJump, kCodeObject);
      rec(0x80, kSalu, kCalleeCo);
      rec(0x84, kJump, kCalleeCo);
      rec(0x104, kNext, kCalleeCo);
      rec(0x108, kJump, kCalleeCo);
      rec(0x100, kSalu, kCalleeCo);
      rec(0x104, kJump, kCalleeCo);
      rec(0x10c, kJump, kCalleeCo);
    }
    rec(0x40, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED, kCodeObject);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    ASSERT_EQ(info.loops.size(), 1u);
    EXPECT_EQ(info.loops[0].back_edge, kCalleeLoop);
    EXPECT_EQ(info.loops[0].stats.iteration_count, 2u * calls);
    EXPECT_EQ(info.loops[0].stats.total_duration, 16u * calls);
  }

  // Cold block at 0x50 (< header 0x100) vs 0x150 (> latch 0x108): both must
  // report identical 2 passes / 28 cycles for 0x108 -> 0x100.
  for (uint64_t cold_base : {0x50u, 0x150u}) {
    SCOPED_TRACE(cold_base);
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    rec(0x20, kSalu);
    rec(0x24, kSalu);
    rec(0x28, kJump);
    rec(0x104, kSalu);
    rec(0x108, kNext);
    rec(0x10c, kSalu);
    rec(0x110, kJump);
    rec(cold_base, kSalu);
    rec(cold_base + 4u, kSalu);
    rec(cold_base + 8u, kJump);
    rec(0x104, kSalu);
    rec(0x108, kJump);
    rec(0x100, kSalu);
    rec(0x104, kSalu);
    rec(0x108, kNext);
    rec(0x10c, kSalu);
    rec(0x110, kNext);
    rec(0x114, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    const DetectedLoop* main_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == BackEdge{kCodeObject, 0x108, 0x100})
        main_loop = &loop;
    }
    ASSERT_NE(main_loop, nullptr);
    EXPECT_EQ(main_loop->stats.iteration_count, 2u);
    EXPECT_EQ(main_loop->stats.total_duration, 28u);
  }
}

// Repeated callee loop invocations must count 2*N passes (or 2*N-1 when
// capture starts after the first back-edge) regardless of whether the callee
// and its return block live in another code object, below the loop header
// (0x88 < 0x100), or above the latch (0x10c > 0x108), and regardless of
// whether the first invocation was captured from its prelude, test, latch, or
// header. Mid-body helper returns and cold detours must remain unsplit.
TEST(DetectLoopsTest,
     CalleeLoopInvocationsAcrossReturnLayoutsAndPartialStarts) {
  constexpr uint64_t kCalleeCo = kCodeObject + 1u;

  for (unsigned calls : {1u, 2u, 3u, 4u}) {
    for (unsigned layout : {0u, 1u, 2u}) {
      // layout 0: cross-object callee with return at 0x10c
      // layout 1: same-object callee with return below header at 0x88
      // layout 2: same-object callee with return above latch at 0x10c
      for (unsigned cut : {0u, 1u, 2u, 3u}) {
        if (calls == 1u && cut == 3u) continue;
        SCOPED_TRACE("calls=" + std::to_string(calls) + "_layout=" +
                     std::to_string(layout) + "_cut=" + std::to_string(cut));
        const uint64_t co = (layout == 0u) ? kCalleeCo : kCodeObject;
        const uint64_t ret_pc = (layout == 1u) ? 0x88u : 0x10cu;
        std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
        auto rec = [&](uint64_t addr,
                       rocprofiler_thread_trace_decoder_inst_category_t cat,
                       uint64_t obj = kCodeObject) {
          auto& inst = insts.emplace_back();
          inst.pc = {addr, obj};
          inst.category = cat;
          inst.duration = kDuration;
          inst.time = static_cast<int64_t>(insts.size()) * kDuration;
        };
        for (unsigned k = 0; k < calls; ++k) {
          const bool partial = (k == 0u && cut > 0u);
          if (!partial) {
            rec(8u * k, kSalu, kCodeObject);
            rec(8u * k + 4u, kSalu, kCodeObject);
            rec(0x80u, kSalu, co);
            rec(0x84u, kJump, co);
          }
          if (!partial || cut < 2u) rec(0x104u, kNext, co);
          if (!partial || cut < 3u) rec(0x108u, kJump, co);
          rec(0x100u, kSalu, co);
          rec(0x104u, kJump, co);
          rec(ret_pc, kSalu, co);
        }
        rec(8u * calls, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED,
            kCodeObject);

        rocprofiler_thread_trace_decoder_wave_t wave{};
        wave.instructions_array = insts.data();
        wave.instructions_size = insts.size();

        auto info = detect_loops(wave, /*wave_complete=*/cut == 0u);
        const DetectedLoop* main_loop = nullptr;
        for (const auto& loop : info.loops) {
          if (loop.back_edge == BackEdge{co, 0x108u, 0x100u}) main_loop = &loop;
        }
        ASSERT_NE(main_loop, nullptr);
        const uint64_t expected_passes = 2u * calls - (cut == 3u ? 1u : 0u);
        const uint64_t skipped_in_loop = (cut > 1u) ? (cut - 1u) : 0u;
        const uint64_t expected_dur = 16u * calls - 4u * skipped_in_loop;
        EXPECT_EQ(main_loop->stats.iteration_count, expected_passes);
        EXPECT_EQ(main_loop->stats.total_duration, expected_dur);
      }
    }
  }

  // Dual-end cutoff: partial start (cut 1..3) AND wave cut off mid-loop during
  // the 3rd invocation (no terminal exit edge) must still recover (0x84 ->
  // 0x104) and preserve all invocations, while a partial-start loop calling a
  // mid-body helper (0x204 -> 0x50..0x54 -> 0x208) must NOT split its passes.
  for (unsigned cut : {1u, 2u, 3u}) {
    SCOPED_TRACE("dual_cut=" + std::to_string(cut));
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (unsigned k = 0; k < 3u; ++k) {
      const bool partial = (k == 0u);
      if (!partial) {
        rec(8u * k, kSalu);
        rec(8u * k + 4u, kSalu);
        rec(0x80u, kSalu);
        rec(0x84u, kJump);
      }
      if (!partial || cut < 2u) rec(0x104u, kNext);
      if (!partial || cut < 3u) rec(0x108u, kJump);
      rec(0x100u, kSalu);
      if (k < 2u) {
        rec(0x104u, kJump);
        rec(0x88u, kSalu);
      }
    }
    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();
    auto info = detect_loops(wave, /*wave_complete=*/false);
    const DetectedLoop* main_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == BackEdge{kCodeObject, 0x108u, 0x100u})
        main_loop = &loop;
    }
    ASSERT_NE(main_loop, nullptr);
    EXPECT_EQ(main_loop->stats.iteration_count, cut == 3u ? 5u : 6u);
  }

  for (bool cut_end : {false, true}) {
    SCOPED_TRACE(cut_end ? "helper_dual_cut" : "helper_start_cut");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (int pass = 0; pass < 2; ++pass) {
      rec(0x200u, kValu);
      rec(0x204u, kSalu);
      rec(0x50u, kSalu);
      rec(0x54u, kJump);
      rec(0x208u, kSalu);
      if (!(cut_end && pass == 1)) rec(0x20cu, pass == 0 ? kJump : kNext);
    }
    if (!cut_end) rec(0x300u, kSalu);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();
    auto info = detect_loops(wave, /*wave_complete=*/false);
    ASSERT_EQ(info.loops.size(), 1u);
    EXPECT_EQ(info.loops[0].back_edge, (BackEdge{kCodeObject, 0x20cu, 0x200u}));
    EXPECT_EQ(info.loops[0].stats.iteration_count, 2u);
  }

  // Rotated same-object low-return callee that also calls a helper from 0x100
  // returning to 0x104 must NOT split on the helper return (0x54 -> 0x104)
  // while still splitting on repeated callee invocations (0x84 -> 0x104),
  // both with full capture and with partial-start capture.
  for (bool partial_start : {false, true}) {
    SCOPED_TRACE(partial_start ? "rotated_helper_partial"
                               : "rotated_helper_full");
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto rec = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (unsigned k = 0; k < 2u; ++k) {
      if (!(partial_start && k == 0u)) {
        rec(8u * k, kSalu);
        rec(8u * k + 4u, kSalu);
        rec(0x80u, kSalu);
        rec(0x84u, kJump);
      }
      rec(0x104u, kNext);
      rec(0x108u, kJump);
      rec(0x100u, kSalu);
      rec(0x50u, kSalu);
      rec(0x54u, kJump);
      rec(0x104u, kJump);
      rec(0x88u, kSalu);
    }
    rec(0x10u, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();
    auto info = detect_loops(wave, /*wave_complete=*/!partial_start);
    const DetectedLoop* main_loop = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == BackEdge{kCodeObject, 0x108u, 0x100u})
        main_loop = &loop;
    }
    ASSERT_NE(main_loop, nullptr);
    EXPECT_EQ(main_loop->stats.iteration_count, 4u);
    EXPECT_EQ(main_loop->stats.total_duration, 32u);
  }

  // Partial-start capture with >64 distinct temporary cross-object helper
  // excursions before the first complete invocation boundary must NOT drop
  // the matching terminal-exit entry observation (6 passes across 3 calls for
  // 0, 1, 64, and 128 distinct helpers, matching the full-start control).
  for (bool partial_start : {false, true}) {
    for (unsigned helpers : {0u, 1u, 64u, 128u}) {
      SCOPED_TRACE((partial_start ? std::string("cap_partial_")
                                  : std::string("cap_full_")) +
                   std::to_string(helpers));
      std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
      auto rec = [&](uint64_t addr,
                     rocprofiler_thread_trace_decoder_inst_category_t cat,
                     uint64_t co = kCodeObject) {
        auto& inst = insts.emplace_back();
        inst.pc = {addr, co};
        inst.category = cat;
        inst.duration = kDuration;
        inst.time = static_cast<int64_t>(insts.size()) * kDuration;
      };
      constexpr uint64_t kHelperCo = kCodeObject + 2u;
      for (unsigned k = 0; k < 3u; ++k) {
        if (!(partial_start && k == 0u)) {
          rec(8u * k, kSalu);
          rec(8u * k + 4u, kSalu);
          rec(0x80u, kSalu);
          rec(0x84u, kJump);
        }
        rec(0x104u, kNext);
        rec(0x108u, kJump);
        rec(0x100u, kSalu);
        if (k == 0u) {
          for (unsigned h = 0; h < helpers; ++h) {
            rec(0x100u, kSalu);
            rec(8u * h, kSalu, kHelperCo);
            rec(8u * h + 4u, kJump, kHelperCo);
            rec(0x102u, kSalu);
          }
        }
        rec(0x104u, kJump);
        rec(0x88u, kSalu);
      }
      rec(0x18u, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

      rocprofiler_thread_trace_decoder_wave_t wave{};
      wave.instructions_array = insts.data();
      wave.instructions_size = insts.size();
      auto info = detect_loops(wave, /*wave_complete=*/!partial_start);
      const DetectedLoop* main_loop = nullptr;
      for (const auto& loop : info.loops) {
        if (loop.back_edge == BackEdge{kCodeObject, 0x108u, 0x100u})
          main_loop = &loop;
      }
      ASSERT_NE(main_loop, nullptr);
      EXPECT_EQ(main_loop->stats.iteration_count, 6u);
      EXPECT_EQ(main_loop->stats.total_inst_count, 12u + 2u * helpers);
      EXPECT_EQ(main_loop->stats.total_duration, (12u + 2u * helpers) * 4u);
    }
  }
}

TEST(DetectLoopsTest, CaptureStartingAtHelperReturnKeepsPassesTogether) {
  WaveBuilder builder;
  builder.inst(0x180, kSalu)
      .inst(0x108, kSalu)
      .inst(0x10c, kJump)
      .inst(0x100, kSalu)
      .inst(0x104, kSalu)
      .inst(0x180, kSalu)
      .inst(0x108, kSalu)
      .inst(0x10c, kNext)
      .inst(0x110, kSalu);

  const auto info = detect_loops(builder.wave(), /*wave_complete=*/false);
  ASSERT_EQ(info.loops.size(), 1u);
  EXPECT_EQ(info.loops[0].back_edge, (BackEdge{kCodeObject, 0x10c, 0x100}));
  EXPECT_EQ(info.loops[0].stats.iteration_count, 2u);
  EXPECT_EQ(info.loops[0].stats.total_duration, 6u * kDuration);
}

TEST(DetectLoopsTest, RotatedLoopReentersAcrossCallSitesAndContextSaves) {
  constexpr auto kContext = ROCPROFILER_THREAD_TRACE_DECODER_INST_CONTEXT;
  for (bool common_entry : {false, true}) {
    for (bool context_save : {false, true}) {
      for (unsigned calls : {2u, 3u, 4u}) {
        SCOPED_TRACE(::testing::Message()
                     << "common_entry=" << common_entry
                     << " context_save=" << context_save << " calls=" << calls);
        WaveBuilder builder;
        for (unsigned call = 0; call < calls; ++call) {
          builder.inst(8u * call, kSalu).inst(8u * call + 4u, kSalu);
          if (common_entry) builder.inst(0x80, kJump);
          if (call != 0 && context_save) builder.null_pc(kContext);
          builder.inst(0x104, kNext)
              .inst(0x108, kJump)
              .inst(0x100, kSalu)
              .inst(0x104, kJump)
              .inst(0x10c, kSalu);
        }
        builder.inst(8u * calls, kSalu);

        const auto info = detect_loops(builder.wave());
        ASSERT_EQ(info.loops.size(), 1u);
        EXPECT_EQ(info.loops[0].back_edge,
                  (BackEdge{kCodeObject, 0x108, 0x100}));
        EXPECT_EQ(info.loops[0].stats.iteration_count, 2u * calls);
        EXPECT_EQ(info.loops[0].stats.total_duration, 4u * calls * kDuration);
        EXPECT_EQ(info.loops[0].stats.total_idle, 4u * calls * kIdle);
      }
    }
  }
}

TEST(DetectLoopsTest, RotatedLoopKeepsEarlierReentryWhenCaptureEndsInHelper) {
  WaveBuilder builder;
  for (unsigned call = 0; call < 2u; ++call) {
    builder.inst(8u * call, kSalu)
        .inst(8u * call + 4u, kSalu)
        .inst(0x80, kJump)
        .inst(0x104, kNext)
        .inst(0x108, kJump)
        .inst(0x100, kSalu)
        .inst(0x180, kSalu);
    if (call == 0) builder.inst(0x104, kJump).inst(0x10c, kSalu);
  }

  const auto info = detect_loops(builder.wave(), /*wave_complete=*/false);
  ASSERT_EQ(info.loops.size(), 1u);
  EXPECT_EQ(info.loops[0].back_edge, (BackEdge{kCodeObject, 0x108, 0x100}));
  EXPECT_EQ(info.loops[0].stats.iteration_count, 4u);
  EXPECT_EQ(info.loops[0].stats.total_duration, 7u * kDuration);
}

TEST(DetectLoopsTest, HeaderEnteredLoopsSkipRotatedEntryDiscoveryScan) {
  for (uint64_t loops : {1u, 256u}) {
    SCOPED_TRACE(loops);
    const uint64_t body_size = loops == 1 ? 1024 : 2;
    WaveBuilder builder;
    for (uint64_t i = 0; i < loops; ++i) {
      const uint64_t header = 0x100 + (body_size + 2) * 4 * i;
      builder.inst(header - 4, kSalu);
      for (bool taken : {true, false}) {
        for (uint64_t offset = 0; offset + 1 < body_size; ++offset) {
          builder.inst(header + 4 * offset, kValu);
        }
        builder.inst(header + 4 * (body_size - 1), taken ? kJump : kNext);
      }
      builder.inst(header + 4 * body_size, kSalu);
    }
    const auto wave = builder.wave();
    const auto info = detect_loops(wave);
    ASSERT_EQ(info.loops.size(), loops);
    for (const auto& loop : info.loops) {
      EXPECT_EQ(loop.stats.iteration_count, 2u);
      EXPECT_EQ(loop.stats.total_duration, 2u * body_size * kDuration);
    }
    EXPECT_LE(detail::last_detect_loops_entry_discovery_visits(),
              body_size * loops);
  }
}

// Many independent shared-header loop nests calling one shared 32-instruction
// helper must not scan every finished nest on every helper visit (~6.27M
// checks at 256 nests).
TEST(DetectLoopsTest,
     SharedHelperAcrossManyLoopNestsAvoidsQuadraticPendingExitScans) {
  for (uint64_t loops : {64u, 128u, 256u}) {
    SCOPED_TRACE(loops);
    constexpr uint64_t kBody = 32;
    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    insts.reserve(loops * (3u * (kBody + 2u) + 2u) + 1u);
    auto add = [&](uint64_t co, uint64_t pc,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {pc, co};
      inst.category = cat;
      inst.duration = kDuration;
      inst.time = static_cast<int64_t>(insts.size()) * kDuration;
    };
    for (uint64_t q = 0; q < loops; ++q) {
      const uint64_t h = 0x100u + q * 12u;
      for (int iter = 0; iter < 3; ++iter) {
        add(kCodeObject, h, kSalu);
        for (uint64_t p = 0; p < kBody; ++p)
          add(kCodeObject + 1u, 4u * p, kSalu);
        add(kCodeObject, h + 4u, iter == 0 ? kJump : kNext);
        if (iter > 0) add(kCodeObject, h + 8u, iter == 1 ? kJump : kNext);
      }
    }
    add(kCodeObject, 0x100u + 12u * loops,
        ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    EXPECT_EQ(info.loops.size(), static_cast<size_t>(2u * loops));
    EXPECT_LE(detail::last_detect_loops_pending_exit_checks(),
              4u * insts.size());
  }
}

// Placing an outer exit guard past both closing branches (0x138 > 0x12c) and
// reaching it on the final pass from a different conditional branch (0x124 ->
// 0x138, or via cold trampoline 0x124 -> 0x130 -> 0x138) must retain the exit
// guard and preserve 4 inner / 2 outer passes.
TEST(
    DetectLoopsTest,
    OutOfRangeOuterExitGuardReachedByDifferentBranchPreservesSharedHeaderNesting) {
  constexpr uint64_t kHeader = 0x100;
  constexpr uint64_t kOuterGuard = 0x138;

  for (int mode : {0, 1, 2, 3, 4, 5, 6}) {
    // 0: direct 0x11c -> 0x138 (standard latches 0x128/0x12c)
    // 1: different branch 0x124 -> 0x138 (standard latches 0x128/0x12c)
    // 2: cold trampoline 0x124 -> 0x130 -> 0x138 (standard latches 0x128/0x12c)
    // 3: different branch 0x124 -> 0x138 (inverted outer 0x110 < inner 0x128)
    // 4: direct 0x11c -> 0x138 (inverted outer 0x110 < inner 0x128)
    // 5: cold trampoline 0x124 -> 0x130 -> 0x138 (inverted outer 0x110 < inner
    //    0x128, inner trips 2 then 2)
    // 6: cold trampoline 0x124 -> 0x130 -> 0x138 (inverted outer 0x110 < inner
    //    0x128, variable inner trips 2 then 1 -> single taken inner edge)
    SCOPED_TRACE(mode);
    const uint64_t kInnerLatch = 0x128;
    const uint64_t kOuterLatch = (mode >= 3) ? 0x110 : 0x12c;
    const BackEdge kInner{kCodeObject, kInnerLatch, kHeader};
    const BackEdge kOuter{kCodeObject, kOuterLatch, kHeader};

    std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
    auto add = [&](uint64_t addr,
                   rocprofiler_thread_trace_decoder_inst_category_t cat) {
      auto& inst = insts.emplace_back();
      inst.pc = {addr, kCodeObject};
      inst.category = cat;
      inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
      inst.duration = kDuration;
    };
    add(0x0, kSalu);
    add(0x4, kJump);
    auto inner_pass = [&]() {
      add(0x100, kSalu);
      add(0x104, kJump);
      add(0x118, kSalu);
      add(0x11c, kNext);
      add(0x120, kSalu);
      add(0x124, kNext);
      add(kInnerLatch, kJump);
    };
    inner_pass();
    // Pass 2: outer taken via 0x11c -> 0x138 -> 0x140 -> kOuterLatch.
    add(0x100, kSalu);
    add(0x104, kJump);
    add(0x118, kSalu);
    add(0x11c, kJump);
    add(kOuterGuard, kSalu);
    add(kOuterGuard + 4, kNext);
    add(kOuterGuard + 8, kJump);
    add(kOuterLatch, kJump);
    if (mode != 6) inner_pass();
    // Final pass reaching kOuterGuard then exiting to 0x134.
    add(0x100, kSalu);
    add(0x104, kJump);
    add(0x118, kSalu);
    if (mode == 0 || mode == 4) {
      add(0x11c, kJump);
    } else {
      add(0x11c, kNext);
      add(0x120, kSalu);
      add(0x124, kJump);
      if (mode == 2 || mode == 5 || mode == 6) add(0x130, kJump);
    }
    add(kOuterGuard, kSalu);
    add(kOuterGuard + 4, kJump);
    add(0x134, ROCPROFILER_THREAD_TRACE_DECODER_INST_IMMED);

    rocprofiler_thread_trace_decoder_wave_t wave{};
    wave.instructions_array = insts.data();
    wave.instructions_size = insts.size();

    auto info = detect_loops(wave, /*wave_complete=*/true);
    const DetectedLoop* inner = nullptr;
    const DetectedLoop* outer = nullptr;
    for (const auto& loop : info.loops) {
      if (loop.back_edge == kInner) inner = &loop;
      if (loop.back_edge == kOuter) outer = &loop;
    }
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(outer, nullptr);
    EXPECT_EQ(inner->stats.iteration_count, mode == 6 ? 3u : 4u);
    EXPECT_EQ(outer->stats.iteration_count, 2u);
  }
}

// Invoking many shared-header nests twice with a long straight-line section
// between the calls must keep dormant headers bounded instead of retaining
// intervening instructions per header.
TEST(DetectLoopsTest, RepeatedSharedHeaderNestsWithInterveningCodeStayBounded) {
  constexpr unsigned kNests = 64;
  constexpr unsigned kStraightLine = 20000;
  struct MeasureResult {
    size_t loops = 0;
    long peak_rss_kib = 0;
  };
  auto measure = [&](bool between) -> MeasureResult {
    int fds[2];
    EXPECT_EQ(pipe(fds), 0);
    std::fflush(nullptr);
    pid_t pid = fork();
    if (pid == 0) {
      close(fds[0]);
      std::vector<rocprofiler_thread_trace_decoder_inst_t> insts;
      insts.reserve(2u * kNests * 10u + kStraightLine + 16u);
      auto emit = [&](uint64_t co, uint64_t addr,
                      rocprofiler_thread_trace_decoder_inst_category_t cat) {
        auto& inst = insts.emplace_back();
        inst.pc = {addr, co};
        inst.category = cat;
        inst.time = static_cast<int64_t>(insts.size() - 1) * kDuration;
        inst.duration = kDuration;
      };
      auto emit_nests = [&]() {
        uint64_t pc = 0x100;
        for (unsigned h = 0; h < kNests; ++h, pc += 12) {
          for (int outer = 0; outer < 2; ++outer) {
            for (int inner = 0; inner < 2; ++inner) {
              emit(kCodeObject, pc, kSalu);
              emit(kCodeObject, pc + 4, inner ? kNext : kJump);
            }
            emit(kCodeObject, pc + 8, outer ? kNext : kJump);
          }
        }
        emit(kCodeObject, pc, kJump);
      };
      auto emit_straight = [&]() {
        uint64_t pc = 0x10000;
        for (unsigned i = 0; i < kStraightLine; ++i, pc += 4)
          emit(kCodeObject, pc, kSalu);
        emit(kCodeObject, pc, kJump);
      };

      emit(kCodeObject + 1, 0, kJump);
      emit_nests();
      emit(kCodeObject + 1, 4, kJump);
      if (between)
        emit_straight();
      else
        emit_nests();
      emit(kCodeObject + 1, 8, kJump);
      if (between)
        emit_nests();
      else
        emit_straight();
      emit(kCodeObject + 1, 12, kSalu);

      rocprofiler_thread_trace_decoder_wave_t wave{};
      wave.instructions_array = insts.data();
      wave.instructions_size = insts.size();

      auto info = detect_loops(wave);
      struct rusage usage{};
      getrusage(RUSAGE_SELF, &usage);
      MeasureResult res{info.loops.size(), usage.ru_maxrss};
      const auto* ptr = reinterpret_cast<const char*>(&res);
      size_t rem = sizeof(res);
      while (rem > 0) {
        ssize_t n = write(fds[1], ptr, rem);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        ptr += n;
        rem -= static_cast<size_t>(n);
      }
      close(fds[1]);
      _exit(rem == 0 ? 0 : 1);
    }
    close(fds[1]);
    MeasureResult res{};
    EXPECT_GT(pid, 0);
    if (pid > 0) {
      auto* ptr = reinterpret_cast<char*>(&res);
      size_t rem = sizeof(res);
      while (rem > 0) {
        ssize_t n = read(fds[0], ptr, rem);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        ptr += n;
        rem -= static_cast<size_t>(n);
      }
      EXPECT_EQ(rem, 0u);
      int status = 0;
      pid_t w = -1;
      do {
        w = waitpid(pid, &status, 0);
      } while (w < 0 && errno == EINTR);
      EXPECT_EQ(w, pid);
      EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    close(fds[0]);
    return res;
  };

  const auto after = measure(false);
  const auto between = measure(true);
  EXPECT_EQ(after.loops, 2u * kNests);
  EXPECT_EQ(between.loops, 2u * kNests);
  // Pre-fix retention grows peak RSS by ~46 MiB when straight-line code sits
  // between invocations; bounded dormant state stays well within 16 MiB.
  EXPECT_LE(between.peak_rss_kib, after.peak_rss_kib + 16384)
      << "after=" << after.peak_rss_kib
      << " KiB, between=" << between.peak_rss_kib << " KiB";
}

}  // namespace
}  // namespace my_rocperf_tool
