#include "my_rocperf_tool/disassembler.h"

#include "gtest/gtest.h"

#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Error.h"

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace my_rocperf_tool {
namespace {

namespace fs = std::filesystem;

// MC objects keep the address of their owner's MC options, so a relocated
// Disassembler would leave them dangling.
static_assert(!std::is_copy_constructible_v<Disassembler>);
static_assert(!std::is_copy_assignable_v<Disassembler>);
static_assert(!std::is_move_constructible_v<Disassembler>);
static_assert(!std::is_move_assignable_v<Disassembler>);

// Assembled from tests/code_objects/<gfx>.s at build time; the vaddrs below
// are the ones listed there.
std::string code_object_path(const std::string& gfx) {
  return std::string(TEST_CODE_OBJECT_DIR) + "/" + gfx + ".o";
}

// The bytes of a code object built from tests/code_objects.
std::vector<char> code_object_bytes(const std::string& gfx) {
  std::ifstream in(code_object_path(gfx), std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Unwraps an Expected<T> in tests, failing the test with its error text if
// unexpected.
template <typename T>
T must(llvm::Expected<T> val) {
  if (!val) {
    ADD_FAILURE() << llvm::toString(val.takeError());
    return T{};
  }
  return std::move(*val);
}

// Loads the gfx942 object and prints its s_endpgm. Building the MC stack for
// that touches every registered piece of the target: target info, the MC
// layer (printer, code emitter, asm backend, streamer) and the disassembler.
std::string load_and_print_s_endpgm(Disassembler& disas) {
  if (auto err = disas.add_code_object(1, code_object_path("gfx942")))
    return llvm::toString(std::move(err));
  return disas.find_code_object(1)->text_at(0x18);
}

// gtest's main sets up no llvm::InitLLVM, so this is a Disassembler on its
// own.
TEST(DisassemblerTest, WorksWithoutProcessSetup) {
  Disassembler disas;
  EXPECT_EQ(load_and_print_s_endpgm(disas), "s_endpgm");
}

// Under CTest each case runs in its own process, so these two constructions,
// started together, are the process's first. This checks only that both
// succeed: whether they overlap in the target registration is up to the
// scheduler, and an unsynchronized registration could still pass.
TEST(DisassemblerTest, ConstructsConcurrently) {
  std::atomic<bool> go{false};
  auto construct_and_print = [&](std::string& printed) {
    while (!go.load()) std::this_thread::yield();
    Disassembler disas;
    printed = load_and_print_s_endpgm(disas);
  };
  std::string printed[2];
  std::thread first(construct_and_print, std::ref(printed[0]));
  std::thread second(construct_and_print, std::ref(printed[1]));
  go = true;
  first.join();
  second.join();
  EXPECT_EQ(printed[0], "s_endpgm");
  EXPECT_EQ(printed[1], "s_endpgm");
}

// Nothing outside tells a section decoded up front from one decoded on its
// first query, so this checks that decode_all gets through every section of
// every object, and that the answers are still those of the on-demand
// decode.
TEST(DisassemblerTest, DecodeAllDecodesEveryTextSection) {
  Disassembler disas;
  for (auto [id, gfx] :
       {std::pair{1, "gfx942_two_texts"}, std::pair{2, "gfx1200"}}) {
    auto err = disas.add_code_object(id, code_object_path(gfx));
    ASSERT_FALSE(static_cast<bool>(err)) << llvm::toString(std::move(err));
  }

  disas.decode_all();
  auto decode_err = disas.try_decode_all();
  ASSERT_FALSE(static_cast<bool>(decode_err))
      << llvm::toString(std::move(decode_err));

  const auto* two_texts = disas.find_code_object(1);
  EXPECT_EQ(two_texts->text_at(0x1000), "s_nop 0");
  EXPECT_EQ(two_texts->kind_at(0x2000), InstKind::mfma(32));
  EXPECT_EQ(two_texts->inst_vaddrs(0x2000, 0x200c),
            (std::vector<uint64_t>{0x2000, 0x2008, 0x200c}));
  EXPECT_EQ(disas.find_code_object(2)->text_at(0x0), "s_barrier_signal -1");
}

// A live load record, as rocprofiler-sdk reports a code object the loader
// holds in memory.
rocprofiler_callback_tracing_code_object_load_data_t memory_load_record(
    uint64_t id, const std::vector<char>& bytes) {
  rocprofiler_callback_tracing_code_object_load_data_t load_data{};
  load_data.size = sizeof(load_data);
  load_data.code_object_id = id;
  load_data.uri = "memory://1234#offset=0x1000";
  load_data.storage_type = ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_MEMORY;
  load_data.memory_base = reinterpret_cast<uint64_t>(bytes.data());
  load_data.memory_size = bytes.size();
  return load_data;
}

TEST(DisassemblerTest, LoadsALiveRecordOfACodeObjectInMemory) {
  const auto bytes = code_object_bytes("gfx942");
  ASSERT_FALSE(bytes.empty());
  Disassembler disas;

  auto err = disas.add_code_object(memory_load_record(7, bytes));

  ASSERT_FALSE(static_cast<bool>(err)) << llvm::toString(std::move(err));
  const auto* obj = disas.find_code_object(7);
  ASSERT_NE(obj, nullptr);
  EXPECT_EQ(obj->text_at(0x18), "s_endpgm");
  EXPECT_EQ(obj->kind_at(0x04), InstKind::mfma(32));
}

// Neither a file nor memory: there is nothing to read the code object from.
TEST(DisassemblerTest, LiveRecordOfAnotherStorageTypeFails) {
  const auto bytes = code_object_bytes("gfx942");
  for (auto storage_type : {ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_NONE,
                            ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_LAST}) {
    SCOPED_TRACE(storage_type);
    auto load_data = memory_load_record(7, bytes);
    load_data.storage_type = storage_type;
    Disassembler disas;

    auto err = disas.add_code_object(load_data);

    ASSERT_TRUE(static_cast<bool>(err));
    EXPECT_EQ(llvm::toString(std::move(err)),
              std::string(load_data.uri) +
                  ": unsupported code object storage type " +
                  std::to_string(storage_type));
    EXPECT_EQ(disas.find_code_object(7), nullptr);
  }
}

// Both objects in one Disassembler, as a run with two ISAs would load them.
class ObjectFileInfoTest : public ::testing::Test {
 protected:
  static constexpr uint64_t kGfx942Id = 1;
  static constexpr uint64_t kGfx1200Id = 2;

  void SetUp() override {
    for (auto [id, gfx] :
         {std::pair{kGfx942Id, "gfx942"}, std::pair{kGfx1200Id, "gfx1200"}}) {
      auto err = disas_.add_code_object(id, code_object_path(gfx));
      ASSERT_FALSE(static_cast<bool>(err)) << llvm::toString(std::move(err));
    }
    gfx942_ = disas_.find_code_object(kGfx942Id);
    gfx1200_ = disas_.find_code_object(kGfx1200Id);
    ASSERT_NE(gfx942_, nullptr);
    ASSERT_NE(gfx1200_, nullptr);
  }

  Disassembler disas_;
  const ObjectFileInfo* gfx942_ = nullptr;
  const ObjectFileInfo* gfx1200_ = nullptr;
};

TEST_F(ObjectFileInfoTest, AnswersSizeKindAndTextAtEachVaddr) {
  struct Inst {
    uint64_t vaddr;
    uint32_t size;
    InstKind kind;
    std::string text;
  };
  const Inst expected[] = {
      {0x00, 4, InstKind{}, "s_nop 0"},
      {0x04, 8, InstKind::mfma(32),
       "v_mfma_f32_32x32x8_f16 a[0:15], v[0:1], v[2:3], a[0:15]"},
      {0x0c, 4, InstKind::classic_barrier(), "s_barrier"},
      {0x10, 8, InstKind{}, "s_mov_b32 s0, 0x12345678"},
      {0x18, 4, InstKind{}, "s_endpgm"},
      // InstClass::Mfma leaves out the sparse v_smfmac_* family.
      {0x1c, 8, InstKind{},
       "v_smfmac_f32_16x16x32_f16 a[0:3], v[0:1], v[2:5], v6"},
  };
  for (const auto& e : expected) {
    SCOPED_TRACE(e.text);
    EXPECT_TRUE(gfx942_->contains(e.vaddr));
    EXPECT_EQ(gfx942_->size_at(e.vaddr), e.size);
    EXPECT_EQ(gfx942_->kind_at(e.vaddr), e.kind);
    EXPECT_EQ(gfx942_->text_at(e.vaddr), e.text);
    EXPECT_EQ(must(gfx942_->try_size_at(e.vaddr)), e.size);
    EXPECT_EQ(must(gfx942_->try_kind_at(e.vaddr)), e.kind);
    EXPECT_EQ(must(gfx942_->try_text_at(e.vaddr)), e.text);
  }
  EXPECT_FALSE(gfx942_->contains(0x24));
}

// gfx12 split the barrier into a signal and a wait; neither is the classic
// s_barrier whose two trace tokens the CLI merges.
TEST_F(ObjectFileInfoTest, Gfx12SplitBarrierIsNotClassic) {
  EXPECT_EQ(gfx1200_->text_at(0x0), "s_barrier_signal -1");
  EXPECT_EQ(gfx1200_->kind_at(0x0), InstKind{});
  EXPECT_EQ(gfx1200_->kind_at(0x4), InstKind{});
  EXPECT_EQ(gfx1200_->kind_at(0x8), InstKind{});
}

// An MFMA's cycles are its passes in LLVM's gfx950 scheduling model, times 4:
// 32x32 shapes and the f64 MFMA take more than the 16x16 shapes, and the
// f8f6f4 MFMA's variant scheduling class resolves by its operands.
// v_mfma_ld_scale_b32 is no MFMA.
TEST(DisassemblerTest, Gfx950MfmaCyclesComeFromTheSchedulingModel) {
  Disassembler disas;
  auto err = disas.add_code_object(1, code_object_path("gfx950"));
  ASSERT_FALSE(static_cast<bool>(err)) << llvm::toString(std::move(err));
  const auto* obj = disas.find_code_object(1);
  ASSERT_NE(obj, nullptr);
  struct Inst {
    uint64_t vaddr;
    InstKind kind;
    std::string text;
  };
  const Inst expected[] = {
      {0x00, InstKind::mfma(32),
       "v_mfma_f32_32x32x16_bf16 a[0:15], v[0:3], v[4:7], a[0:15]"},
      {0x08, InstKind::mfma(32),
       "v_mfma_f32_32x32x16_f16 a[0:15], v[0:3], v[4:7], a[0:15]"},
      {0x10, InstKind::mfma(32),
       "v_mfma_f32_32x32x8_f16 a[0:15], v[0:1], v[2:3], a[0:15]"},
      {0x18, InstKind::mfma(16),
       "v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]"},
      {0x20, InstKind::mfma(64),
       "v_mfma_f64_16x16x4_f64 v[0:7], v[8:9], v[10:11], v[0:7]"},
      {0x28, InstKind::mfma(16),
       "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3]"},
      // It only loads the scales of the MFMA after it.
      {0x30, InstKind{}, "v_mfma_ld_scale_b32 v0, v1"},
      {0x38, InstKind{}, "s_endpgm"},
  };
  for (const auto& e : expected) {
    SCOPED_TRACE(e.text);
    EXPECT_EQ(obj->text_at(e.vaddr), e.text);
    EXPECT_EQ(obj->kind_at(e.vaddr), e.kind);
  }
}

TEST_F(ObjectFileInfoTest, CopiesTextOnlyIntoABufferItFits) {
  const std::string text = "s_mov_b32 s0, 0x12345678";
  std::vector<char> buf(text.size() - 1, '#');
  EXPECT_EQ(gfx942_->copy_text_at(0x10, buf), text.size());
  EXPECT_EQ(std::string(buf.begin(), buf.end()),
            std::string(text.size() - 1, '#'));

  buf.assign(text.size(), '#');
  EXPECT_EQ(gfx942_->copy_text_at(0x10, buf), text.size());
  EXPECT_EQ(std::string(buf.begin(), buf.end()), text);
  buf.assign(text.size(), '#');
  EXPECT_EQ(must(gfx942_->try_copy_text_at(0x10, buf)), text.size());
  EXPECT_EQ(std::string(buf.begin(), buf.end()), text);
}

TEST_F(ObjectFileInfoTest, WalksARangeByInstructionNotByDword) {
  EXPECT_EQ(gfx942_->inst_vaddrs(0x00, 0x18),
            (std::vector<uint64_t>{0x00, 0x04, 0x0c, 0x10, 0x18}));
  // An instruction counts if it starts in the range, even when `last` falls
  // inside it.
  EXPECT_EQ(gfx942_->inst_vaddrs(0x04, 0x14),
            (std::vector<uint64_t>{0x04, 0x0c, 0x10}));
  EXPECT_EQ(gfx942_->inst_vaddrs(0x0c, 0x0c), (std::vector<uint64_t>{0x0c}));
  EXPECT_EQ(gfx942_->inst_vaddrs(0x10, 0x04), (std::vector<uint64_t>{}));
  EXPECT_EQ(must(gfx942_->try_inst_vaddrs(0x00, 0x18)),
            (std::vector<uint64_t>{0x00, 0x04, 0x0c, 0x10, 0x18}));
}

TEST_F(ObjectFileInfoTest, WalksNothingOutsideTheTextSection) {
  // .text is 0x24 bytes long.
  EXPECT_EQ(gfx942_->inst_vaddrs(0x28, 0x40), (std::vector<uint64_t>{}));
  EXPECT_EQ(gfx942_->inst_vaddrs(0x10, 0x24), (std::vector<uint64_t>{}));
}

TEST_F(ObjectFileInfoTest, InvalidVaddrQueriesReturnCheckedErrors) {
  // Outside every .text section.
  {
    EXPECT_FALSE(gfx942_->contains(0x100));
    auto res = gfx942_->try_text_at(0x100);
    ASSERT_FALSE(static_cast<bool>(res));
    EXPECT_NE(llvm::toString(res.takeError()).find("outside every .text"),
              std::string::npos);
  }
  // Not dword-aligned.
  {
    auto res = gfx942_->try_size_at(0x02);
    ASSERT_FALSE(static_cast<bool>(res));
    EXPECT_NE(llvm::toString(res.takeError()).find("not dword-aligned"),
              std::string::npos);
  }
  // Continuation dword inside 8-byte MFMA at 0x04.
  {
    auto res = gfx942_->try_kind_at(0x08);
    ASSERT_FALSE(static_cast<bool>(res));
    EXPECT_NE(llvm::toString(res.takeError())
                  .find("inside a multi-dword instruction"),
              std::string::npos);
  }
}

TEST_F(ObjectFileInfoTest, UnknownIdFindsNothing) {
  EXPECT_EQ(disas_.find_code_object(0), nullptr);
  EXPECT_EQ(disas_.find_code_object(3), nullptr);
  // The ids come from trace data, so even values a hash map might reserve as
  // sentinels must be ordinary misses.
  EXPECT_EQ(disas_.find_code_object(std::numeric_limits<uint64_t>::max()),
            nullptr);
  EXPECT_EQ(disas_.find_code_object(std::numeric_limits<uint64_t>::max() - 1),
            nullptr);
}

// A linked code object places .text away from vaddr 0, and nothing stops it
// from having more than one. This one has two, at 0x1000 and 0x2000, with the
// higher one first in the file.
class TwoTextSectionsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto err = disas_.add_code_object(1, code_object_path("gfx942_two_texts"));
    ASSERT_FALSE(static_cast<bool>(err)) << llvm::toString(std::move(err));
    obj_ = disas_.find_code_object(1);
    ASSERT_NE(obj_, nullptr);
  }

  Disassembler disas_;
  const ObjectFileInfo* obj_ = nullptr;
};

TEST_F(TwoTextSectionsTest, AnswersAtVaddrsInEitherSection) {
  struct Inst {
    uint64_t vaddr;
    uint32_t size;
    InstKind kind;
    std::string text;
  };
  // Alternating sections, so each query moves to the other one.
  const Inst expected[] = {
      {0x1000, 4, InstKind{}, "s_nop 0"},
      {0x2000, 8, InstKind::mfma(32),
       "v_mfma_f32_32x32x8_f16 a[0:15], v[0:1], v[2:3], a[0:15]"},
      {0x1004, 8, InstKind{}, "s_mov_b32 s0, 0x12345678"},
      {0x2008, 4, InstKind::classic_barrier(), "s_barrier"},
      {0x100c, 4, InstKind{}, "s_endpgm"},
      {0x200c, 4, InstKind{}, "s_endpgm"},
  };
  for (const auto& e : expected) {
    SCOPED_TRACE(e.vaddr);
    EXPECT_EQ(obj_->size_at(e.vaddr), e.size);
    EXPECT_EQ(obj_->kind_at(e.vaddr), e.kind);
    EXPECT_EQ(obj_->text_at(e.vaddr), e.text);
  }
}

TEST_F(TwoTextSectionsTest, WalksWithinTheSectionHoldingTheRange) {
  EXPECT_EQ(obj_->inst_vaddrs(0x1000, 0x100c),
            (std::vector<uint64_t>{0x1000, 0x1004, 0x100c}));
  EXPECT_EQ(obj_->inst_vaddrs(0x2000, 0x200c),
            (std::vector<uint64_t>{0x2000, 0x2008, 0x200c}));
}

TEST_F(TwoTextSectionsTest, WalksNothingOutsideOrAcrossSections) {
  // Below the low section, partly or wholly.
  EXPECT_EQ(obj_->inst_vaddrs(0x0, 0xc), (std::vector<uint64_t>{}));
  EXPECT_EQ(obj_->inst_vaddrs(0xffc, 0x1004), (std::vector<uint64_t>{}));
  // In the gap between them, and from one into the other.
  EXPECT_EQ(obj_->inst_vaddrs(0x1010, 0x1ffc), (std::vector<uint64_t>{}));
  EXPECT_EQ(obj_->inst_vaddrs(0x1004, 0x2000), (std::vector<uint64_t>{}));
  // Past the high section.
  EXPECT_EQ(obj_->inst_vaddrs(0x2010, 0x2020), (std::vector<uint64_t>{}));
}

// Each test writes its inputs into a fresh temp directory.
class CodeObjectLoadTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::string dir = ::testing::TempDir() + "disassembler_test.XXXXXX";
    ASSERT_NE(mkdtemp(dir.data()), nullptr) << std::strerror(errno);
    root_ = dir;
  }

  void TearDown() override {
    if (!root_.empty()) fs::remove_all(root_);
  }

  std::string path(const std::string& rel) const {
    return (root_ / rel).string();
  }

  fs::path root_;
};

TEST_F(CodeObjectLoadTest, UnknownIsaFailsAtLoad) {
  auto bytes = code_object_bytes("gfx942");
  ASSERT_GT(bytes.size(), sizeof(llvm::ELF::Elf64_Ehdr));
  // Little-endian, so the low byte of e_flags holds EF_AMDGPU_MACH; NONE (0)
  // names no ISA.
  bytes[offsetof(llvm::ELF::Elf64_Ehdr, e_flags)] = 0;
  const std::string patched = path("no_isa.o");
  std::ofstream(patched, std::ios::binary).write(bytes.data(), bytes.size());

  Disassembler disas;
  auto err = disas.add_code_object(1, patched);
  ASSERT_TRUE(static_cast<bool>(err));
  EXPECT_EQ(llvm::toString(std::move(err)),
            patched + ": unknown AMDGPU ISA (EF_AMDGPU_MACH 0x0)");
  EXPECT_EQ(disas.find_code_object(1), nullptr);
}

TEST_F(CodeObjectLoadTest, UnreadableFileFailsAtLoad) {
  Disassembler disas;
  const std::string missing = path("missing.o");
  auto err = disas.add_code_object(1, missing);
  ASSERT_TRUE(static_cast<bool>(err));
  EXPECT_EQ(
      llvm::toString(std::move(err)),
      missing + ": " +
          std::make_error_code(std::errc::no_such_file_or_directory).message());
  EXPECT_EQ(disas.find_code_object(1), nullptr);
}

TEST_F(CodeObjectLoadTest, NonElfFileFailsAtLoad) {
  const std::string text = path("not_elf.o");
  std::ofstream(text) << "not an ELF file\n";

  Disassembler disas;
  auto err = disas.add_code_object(1, text);
  ASSERT_TRUE(static_cast<bool>(err));
  EXPECT_EQ(llvm::toString(std::move(err)).rfind(text + ": ", 0), 0u);
  EXPECT_EQ(disas.find_code_object(1), nullptr);
}

TEST_F(CodeObjectLoadTest, PartialTextSectionFailsAtLoadAndLeavesIdReusable) {
  const std::string partial = code_object_path("gfx942_partial_text");
  Disassembler disas;

  // File load fails before registering the ID.
  auto err = disas.add_code_object(1, partial);
  ASSERT_TRUE(static_cast<bool>(err));
  EXPECT_EQ(llvm::toString(std::move(err)),
            partial +
                ": section .text[0] at vaddr 0x0 has size 5 bytes, which is "
                "not a multiple of 4");
  EXPECT_EQ(disas.find_code_object(1), nullptr);

  // The rejected ID can be reused for a valid code object.
  auto ok = disas.add_code_object(1, code_object_path("gfx942"));
  ASSERT_FALSE(static_cast<bool>(ok)) << llvm::toString(std::move(ok));
  const auto* obj = disas.find_code_object(1);
  ASSERT_NE(obj, nullptr);
  EXPECT_EQ(must(obj->try_text_at(0x18)), "s_endpgm");

  // Live memory load preserves the URI in its load error and leaves its ID
  // reusable as well.
  const auto partial_bytes = code_object_bytes("gfx942_partial_text");
  auto live_record = memory_load_record(7, partial_bytes);
  auto live_err = disas.add_code_object(live_record);
  ASSERT_TRUE(static_cast<bool>(live_err));
  EXPECT_EQ(llvm::toString(std::move(live_err)),
            std::string(live_record.uri) +
                ": section .text[0] at vaddr 0x0 has size 5 bytes, which is "
                "not a multiple of 4");
  EXPECT_EQ(disas.find_code_object(7), nullptr);

  const auto valid_bytes = code_object_bytes("gfx942");
  auto live_ok = disas.add_code_object(memory_load_record(7, valid_bytes));
  ASSERT_FALSE(static_cast<bool>(live_ok))
      << llvm::toString(std::move(live_ok));
  ASSERT_NE(disas.find_code_object(7), nullptr);
  EXPECT_EQ(must(disas.find_code_object(7)->try_text_at(0x18)), "s_endpgm");
}

TEST_F(CodeObjectLoadTest, InvalidLaterTextSectionFailsAtLoad) {
  const std::string bad_second = code_object_path("gfx942_invalid_second_text");
  Disassembler disas;

  auto err = disas.add_code_object(1, bad_second);
  ASSERT_TRUE(static_cast<bool>(err));
  EXPECT_EQ(llvm::toString(std::move(err)),
            bad_second +
                ": section .text[1] at vaddr 0x2000 has size 5 bytes, which is "
                "not a multiple of 4");
  EXPECT_EQ(disas.find_code_object(1), nullptr);

  // Reusing the rejected ID with a valid two-section object succeeds.
  auto ok = disas.add_code_object(1, code_object_path("gfx942_two_texts"));
  ASSERT_FALSE(static_cast<bool>(ok)) << llvm::toString(std::move(ok));
  const auto* obj = disas.find_code_object(1);
  ASSERT_NE(obj, nullptr);
  EXPECT_EQ(must(obj->try_text_at(0x1000)), "s_nop 0");
  EXPECT_EQ(must(obj->try_text_at(0x2008)), "s_barrier");
}

TEST(DisassemblerTest, EmptyTextSectionLoadsAndStaysOutOfAddressLookup) {
  Disassembler disas;
  auto err = disas.add_code_object(1, code_object_path("gfx942_empty_text"));
  ASSERT_FALSE(static_cast<bool>(err)) << llvm::toString(std::move(err));

  auto decode_err = disas.try_decode_all();
  ASSERT_FALSE(static_cast<bool>(decode_err))
      << llvm::toString(std::move(decode_err));

  const auto* obj = disas.find_code_object(1);
  ASSERT_NE(obj, nullptr);
  EXPECT_FALSE(obj->contains(0x0));
  EXPECT_EQ(must(obj->try_inst_vaddrs(0x0, 0x0)), (std::vector<uint64_t>{}));
  auto query = obj->try_text_at(0x0);
  ASSERT_FALSE(static_cast<bool>(query));
  EXPECT_NE(llvm::toString(query.takeError()).find("outside every .text"),
            std::string::npos);

  // Genuine 0-byte .text sections sharing vaddr 0x1000 with a valid .text
  // section must not shadow lookups at 0x1000.
  auto shared_err =
      disas.add_code_object(2, code_object_path("gfx942_empty_and_valid"));
  ASSERT_FALSE(static_cast<bool>(shared_err))
      << llvm::toString(std::move(shared_err));
  auto shared_decode = disas.try_decode_all();
  ASSERT_FALSE(static_cast<bool>(shared_decode))
      << llvm::toString(std::move(shared_decode));
  const auto* shared_obj = disas.find_code_object(2);
  ASSERT_NE(shared_obj, nullptr);
  EXPECT_TRUE(shared_obj->contains(0x1000));
  EXPECT_EQ(must(shared_obj->try_text_at(0x1000)), "s_endpgm");
  EXPECT_EQ(must(shared_obj->try_size_at(0x1000)), 4u);
  EXPECT_EQ(must(shared_obj->try_inst_vaddrs(0x1000, 0x1000)),
            (std::vector<uint64_t>{0x1000}));
}

TEST_F(CodeObjectLoadTest,
       FiveByteNobitsTextSectionFailsAtLoadAndLeavesIdReusable) {
  const std::string nobits = code_object_path("gfx942_nobits_partial_text");
  Disassembler disas;

  // Declared size is 5 bytes even though SHT_NOBITS has empty file contents.
  auto err = disas.add_code_object(1, nobits);
  ASSERT_TRUE(static_cast<bool>(err));
  EXPECT_EQ(llvm::toString(std::move(err)),
            nobits +
                ": section .text[1] at vaddr 0x2000 has size 5 bytes, which is "
                "not a multiple of 4");
  EXPECT_EQ(disas.find_code_object(1), nullptr);

  // Rejected ID can immediately load a valid code object.
  auto ok = disas.add_code_object(1, code_object_path("gfx942"));
  ASSERT_FALSE(static_cast<bool>(ok)) << llvm::toString(std::move(ok));
  const auto* obj = disas.find_code_object(1);
  ASSERT_NE(obj, nullptr);
  EXPECT_EQ(must(obj->try_text_at(0x18)), "s_endpgm");

  // Live memory load also rejects the 5-byte SHT_NOBITS section with its URI.
  const auto nobits_bytes = code_object_bytes("gfx942_nobits_partial_text");
  auto live_rec = memory_load_record(9, nobits_bytes);
  auto live_err = disas.add_code_object(live_rec);
  ASSERT_TRUE(static_cast<bool>(live_err));
  EXPECT_EQ(llvm::toString(std::move(live_err)),
            std::string(live_rec.uri) +
                ": section .text[1] at vaddr 0x2000 has size 5 bytes, which is "
                "not a multiple of 4");
  EXPECT_EQ(disas.find_code_object(9), nullptr);
}

TEST(DisassemblerTest, AlignedTruncatedInstructionFailsLazilyAndRepeatably) {
  const std::string trunc = code_object_path("gfx942_truncated_inst");
  Disassembler disas;

  // Dword-aligned sections load lazily without decoding either section yet.
  auto err = disas.add_code_object(1, trunc);
  ASSERT_FALSE(static_cast<bool>(err)) << llvm::toString(std::move(err));
  const auto* obj = disas.find_code_object(1);
  ASSERT_NE(obj, nullptr);

  // Querying valid .text[0] succeeds independently of broken .text[1].
  EXPECT_EQ(must(obj->try_text_at(0x1000)), "s_endpgm");
  EXPECT_EQ(must(obj->try_size_at(0x1000)), 4u);
  EXPECT_EQ(must(obj->try_kind_at(0x1000)), InstKind{});
  EXPECT_EQ(must(obj->try_inst_vaddrs(0x1000, 0x1000)),
            (std::vector<uint64_t>{0x1000}));

  // An empty inverted range (first > last) inside un-decoded broken .text[1]
  // returns empty without decoding .text[1] (preserving legacy inst_vaddrs).
  EXPECT_EQ(must(obj->try_inst_vaddrs(0x2004, 0x2000)),
            (std::vector<uint64_t>{}));
  EXPECT_EQ(obj->inst_vaddrs(0x2004, 0x2000), (std::vector<uint64_t>{}));

  const std::string expected_err =
      trunc +
      ": section .text[1] at vaddr 0x2000 offset 0x4: truncated instruction "
      "(decoded 8 bytes, remaining 4)";

  // First query into .text[1] fails without publishing partial slots.
  auto text_res = obj->try_text_at(0x2000);
  ASSERT_FALSE(static_cast<bool>(text_res));
  EXPECT_EQ(llvm::toString(text_res.takeError()), expected_err);

  // Repeated queries through every accessor and try_decode_all() return the
  // exact same error.
  auto size_res = obj->try_size_at(0x2004);
  ASSERT_FALSE(static_cast<bool>(size_res));
  EXPECT_EQ(llvm::toString(size_res.takeError()), expected_err);

  auto kind_res = obj->try_kind_at(0x2000);
  ASSERT_FALSE(static_cast<bool>(kind_res));
  EXPECT_EQ(llvm::toString(kind_res.takeError()), expected_err);

  std::vector<char> buf(64);
  auto copy_res = obj->try_copy_text_at(0x2000, buf);
  ASSERT_FALSE(static_cast<bool>(copy_res));
  EXPECT_EQ(llvm::toString(copy_res.takeError()), expected_err);

  auto range_res = obj->try_inst_vaddrs(0x2000, 0x2004);
  ASSERT_FALSE(static_cast<bool>(range_res));
  EXPECT_EQ(llvm::toString(range_res.takeError()), expected_err);

  auto all_err = disas.try_decode_all();
  ASSERT_TRUE(static_cast<bool>(all_err));
  EXPECT_EQ(llvm::toString(std::move(all_err)), expected_err);

  // Valid .text[0] and empty inverted ranges remain queryable after .text[1]
  // failed.
  EXPECT_EQ(must(obj->try_text_at(0x1000)), "s_endpgm");
  EXPECT_EQ(must(obj->try_inst_vaddrs(0x2004, 0x2000)),
            (std::vector<uint64_t>{}));
  EXPECT_EQ(obj->inst_vaddrs(0x2004, 0x2000), (std::vector<uint64_t>{}));
}

TEST(DisassemblerTest,
     AlignedTruncatedLiteralFailsCleanlyAndCompleteTailLiteralSucceeds) {
  const std::string trunc_lit = code_object_path("gfx942_truncated_literal");
  Disassembler disas;

  auto err = disas.add_code_object(1, trunc_lit);
  ASSERT_FALSE(static_cast<bool>(err)) << llvm::toString(std::move(err));
  const auto* obj = disas.find_code_object(1);
  ASSERT_NE(obj, nullptr);

  // Positive control: complete 8-byte literal instruction right at the end of
  // a short .text[0] decodes identically through the zero-padded tail path.
  EXPECT_EQ(must(obj->try_text_at(0x1000)), "s_mov_b32 s0, 0x12345678");
  EXPECT_EQ(must(obj->try_size_at(0x1000)), 8u);
  EXPECT_EQ(must(obj->try_kind_at(0x1000)), InstKind{});
  EXPECT_EQ(must(obj->try_inst_vaddrs(0x1000, 0x1000)),
            (std::vector<uint64_t>{0x1000}));

  // Truncated literal (s_nop 0; .long 0xBE8000FF) in .text[1] must not crash
  // inside LLVM 22.1.8's AMDGPUDisassembler::errOperand() and must return a
  // repeatable checked error naming offset 0x4.
  const std::string expected_err =
      trunc_lit +
      ": section .text[1] at vaddr 0x2000 offset 0x4: truncated instruction "
      "(decoded 8 bytes, remaining 4)";
  auto first = obj->try_text_at(0x2000);
  ASSERT_FALSE(static_cast<bool>(first));
  EXPECT_EQ(llvm::toString(first.takeError()), expected_err);

  auto second = obj->try_size_at(0x2004);
  ASSERT_FALSE(static_cast<bool>(second));
  EXPECT_EQ(llvm::toString(second.takeError()), expected_err);

  auto all_err = disas.try_decode_all();
  ASSERT_TRUE(static_cast<bool>(all_err));
  EXPECT_EQ(llvm::toString(std::move(all_err)), expected_err);

  // Healthy .text[0] remains queryable after .text[1] failed.
  EXPECT_EQ(must(obj->try_text_at(0x1000)), "s_mov_b32 s0, 0x12345678");
}

}  // namespace
}  // namespace my_rocperf_tool
