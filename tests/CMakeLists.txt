include(GoogleTest)

# Code objects for disassembler_test.cpp, assembled by the llvm-mc of the LLVM
# the library links, so the encodings are the ones its disassembler expects.
# Relocatable objects suffice: ObjectFileInfo reads only e_flags and .text,
# and there is no linker to turn them into executables. llvm-objcopy stands in
# for one where a test needs .text placed as a linked code object has it.
find_program(LLVM_MC llvm-mc PATHS "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH
             REQUIRED)
find_program(LLVM_OBJCOPY llvm-objcopy PATHS "${LLVM_TOOLS_BINARY_DIR}"
             NO_DEFAULT_PATH REQUIRED)
set(test_code_object_dir "${CMAKE_CURRENT_BINARY_DIR}/code_objects")
set(test_code_objects)
# Assembles code_objects/<name>.s for `mcpu` into <name>.o, then applies any
# further arguments to it as llvm-objcopy options.
function(add_test_code_object name mcpu)
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/code_objects/${name}.s")
  set(obj "${test_code_object_dir}/${name}.o")
  set(objcopy)
  if(ARGN)
    set(objcopy COMMAND "${LLVM_OBJCOPY}" ${ARGN} "${obj}")
  endif()
  add_custom_command(
      OUTPUT "${obj}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${test_code_object_dir}"
      COMMAND "${LLVM_MC}" -triple=amdgcn-amd-amdhsa -mcpu=${mcpu}
              -filetype=obj "${src}" -o "${obj}"
      ${objcopy}
      DEPENDS "${src}"
      COMMENT "Assembling test code object ${name}.o"
      VERBATIM)
  set(test_code_objects ${test_code_objects} "${obj}" PARENT_SCOPE)
endfunction()
add_test_code_object(gfx942 gfx942)
add_test_code_object(gfx942_classifier gfx942)
add_test_code_object(gfx942_partial_text gfx942)
add_test_code_object(gfx942_empty_text gfx942)
add_test_code_object(gfx950 gfx950)
add_test_code_object(gfx1200 gfx1200)
add_test_code_object(gfx1200_skip_chain gfx1200)
add_test_code_object(gfx1200_skip_chain_endpgm gfx1200)
add_test_code_object(gfx1200_barwait gfx1200)
add_test_code_object(gfx1200_barwait_dual gfx1200)
add_test_code_object(gfx1200_barwait_padded gfx1200)
add_test_code_object(gfx1200_barwait_chain gfx1200)
add_test_code_object(gfx1200_barwait_flat_vmem gfx1200)
add_test_code_object(gfx1200_barwait_long gfx1200)
add_test_code_object(gfx1200_barwait_loop gfx1200)
add_test_code_object(gfx1200_barwait_setpc gfx1200)
add_test_code_object(gfx1200_barwait_signal gfx1200)
add_test_code_object(gfx1200_branch_barwait_dual gfx1200)
add_test_code_object(gfx1200_store_wait gfx1200)
add_test_code_object(gfx1030_wait_gap gfx1030)
add_test_code_object(gfx942_explicit_reg_branch gfx942)
add_test_code_object(gfx942_barrier_only gfx942)
add_test_code_object(gfx942_barrier_long_nop gfx942)
add_test_code_object(gfx942_barrier_mix gfx942)
add_test_code_object(gfx942_barrier_valu gfx942)
add_test_code_object(gfx942_barrier_waitcnt gfx942)
add_test_code_object(gfx942_swap_end gfx942)
add_test_code_object(gfx942_swap_anchor gfx942)
add_test_code_object(gfx942_branch_end gfx942)
# The address changes match section names as assembled, before the rename.
add_test_code_object(gfx942_two_texts gfx942
    --change-section-address .text=0x2000
    --change-section-address .text.low=0x1000
    --rename-section .text.low=.text)
add_test_code_object(gfx942_invalid_second_text gfx942
    --change-section-address .text=0x1000
    --change-section-address .text.bad=0x2000
    --rename-section .text.bad=.text)
add_test_code_object(gfx942_truncated_inst gfx942
    --change-section-address .text=0x1000
    --change-section-address .text.trunc=0x2000
    --rename-section .text.trunc=.text)
add_test_code_object(gfx942_adjacent_truncated_inst gfx942
    --change-section-address .text=0x1000
    --change-section-address .text.trunc=0x1004
    --rename-section .text.trunc=.text)
add_test_code_object(gfx942_truncated_literal gfx942
    --change-section-address .text=0x1000
    --change-section-address .text.trunc_lit=0x2000
    --rename-section .text.trunc_lit=.text)
add_test_code_object(gfx942_nobits_partial_text gfx942
    --change-section-address .text=0x1000
    --change-section-address .text.nobits=0x2000
    --rename-section .text.nobits=.text)
add_test_code_object(gfx942_empty_and_valid gfx942
    --change-section-address .text=0x1000
    --change-section-address .text.empty_before=0x1000
    --change-section-address .text.empty_after=0x1000
    --rename-section .text.empty_before=.text
    --rename-section .text.empty_after=.text)
add_custom_target(test_code_objects DEPENDS ${test_code_objects})

# Unit tests against the core library's module interfaces. Built by default so
# `cmake --build build` keeps them compiling alongside the CLI.
add_executable(my_rocperf_tool_tests
    att_output_dir_test.cpp
    disassembler_test.cpp
    load_issue_stall_test.cpp
    loop_detection_test.cpp
    inst_profile_test.cpp
    inst_report_test.cpp
    loop_profile_test.cpp
    loop_report_test.cpp
    wave_analysis_test.cpp
    )
add_dependencies(my_rocperf_tool_tests test_code_objects)
target_include_directories(my_rocperf_tool_tests PRIVATE
    "${TTD_PROJECT_SOURCE_DIR}/source")
target_compile_definitions(my_rocperf_tool_tests PRIVATE
    TEST_CODE_OBJECT_DIR="${test_code_object_dir}")
target_link_libraries(my_rocperf_tool_tests GTest::gtest_main my_rocperf_tool load_issue_stall_runner)
gtest_discover_tests(my_rocperf_tool_tests)
