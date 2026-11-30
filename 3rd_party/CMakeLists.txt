add_subdirectory(abseil-cpp EXCLUDE_FROM_ALL)

set(FMT_TEST OFF CACHE BOOL "Build fmt test suite (off: bundled fmt)")
set(FMT_INSTALL OFF CACHE BOOL "Generate fmt install rules (off: bundled fmt)")
set(FMT_DOC OFF CACHE BOOL "Build fmt docs (off: bundled fmt)")
# Force static fmt regardless of project-wide BUILD_SHARED_LIBS so the tool
# has no libfmt.so runtime dependency. Directory-scope set (no CACHE) is
# inherited by add_subdirectory but doesn't pollute the parent.
set(BUILD_SHARED_LIBS OFF)
# Per fmt docs (https://fmt.dev/latest/get-started/#cmake): build static fmt
# with PIC so it can be linked into shared libraries (libmy_rocperf_tool.so).
# Independent of the project's global -fPIC flag.
set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)
add_subdirectory(fmt EXCLUDE_FROM_ALL)

# googletest for tests/. Static and PIC like fmt (the settings above apply to
# the whole directory), so the test binary has no libgtest.so runtime
# dependency. The tests use gtest only, so gmock is not built.
set(BUILD_GMOCK OFF CACHE BOOL "Build googlemock (off: tests use gtest only)")
set(INSTALL_GTEST OFF CACHE BOOL "Generate googletest install rules (off: bundled googletest)")
add_subdirectory(googletest EXCLUDE_FROM_ALL)

# rocprof-trace-decoder lives in the ROCm/rocm-systems monorepo. Build the
# library subdirectory directly so we depend on neither the upstream top-level
# CMakeLists (docs/coverage/packaging) nor a system install.
set(TTD_PROJECT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/rocm-systems/projects/rocprof-trace-decoder"
    CACHE INTERNAL "rocprof-trace-decoder source root")
# Suppress the upstream CPack packaging include — we only need the lib target.
set(TTD_ALL_VERSIONS ON)
list(APPEND CMAKE_MODULE_PATH "${TTD_PROJECT_SOURCE_DIR}/cmake")
add_subdirectory(rocm-systems/projects/rocprof-trace-decoder/source rocprof-trace-decoder EXCLUDE_FROM_ALL)

# Apply our tracked, SHA-256-verified provenance patches to build-tree copies of
# stitch/stitch.cpp and stitch/pctranslator.cpp so the pinned rocm-systems
# submodule stays unmodified. Placing generated files under
# <binary-dir>/rocprof-trace-decoder/stitch/ preserves their object paths inside
# rocprof-trace-decoder-objects.
set(_ttd_orig_stitch "${TTD_PROJECT_SOURCE_DIR}/source/stitch/stitch.cpp")
set(_ttd_patched_stitch "${CMAKE_CURRENT_BINARY_DIR}/rocprof-trace-decoder/stitch/stitch.cpp")
set(_ttd_orig_pctranslator "${TTD_PROJECT_SOURCE_DIR}/source/stitch/pctranslator.cpp")
set(_ttd_patched_pctranslator "${CMAKE_CURRENT_BINARY_DIR}/rocprof-trace-decoder/stitch/pctranslator.cpp")
include("${CMAKE_CURRENT_SOURCE_DIR}/patches/apply_stitch_provenance.cmake")
apply_rocprof_stitch_provenance("${_ttd_orig_stitch}" "${_ttd_patched_stitch}")
apply_rocprof_pctranslator_patch("${_ttd_orig_pctranslator}" "${_ttd_patched_pctranslator}")
set(_ttd_patch_targets rocprof-trace-decoder-objects)
if(TARGET rocprof-trace-decoder-sanitized)
  list(APPEND _ttd_patch_targets rocprof-trace-decoder-sanitized)
endif()
foreach(_ttd_tgt IN LISTS _ttd_patch_targets)
  get_target_property(_ttd_sources ${_ttd_tgt} SOURCES)
  list(FIND _ttd_sources "${_ttd_orig_stitch}" _ttd_stitch_idx)
  if(_ttd_stitch_idx EQUAL -1)
    message(FATAL_ERROR "Expected ${_ttd_orig_stitch} in ${_ttd_tgt} SOURCES")
  endif()
  list(REMOVE_AT _ttd_sources ${_ttd_stitch_idx})
  list(INSERT _ttd_sources ${_ttd_stitch_idx} "${_ttd_patched_stitch}")
  list(FIND _ttd_sources "${_ttd_orig_pctranslator}" _ttd_pctrans_idx)
  if(_ttd_pctrans_idx EQUAL -1)
    message(FATAL_ERROR "Expected ${_ttd_orig_pctranslator} in ${_ttd_tgt} SOURCES")
  endif()
  list(REMOVE_AT _ttd_sources ${_ttd_pctrans_idx})
  list(INSERT _ttd_sources ${_ttd_pctrans_idx} "${_ttd_patched_pctranslator}")
  set_target_properties(${_ttd_tgt} PROPERTIES SOURCES "${_ttd_sources}")
  target_include_directories(${_ttd_tgt} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/patches")
endforeach()
target_include_directories(rocprof-trace-decoder-static INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/patches")
target_link_libraries(rocprof-trace-decoder-static INTERFACE pthread)
set_target_properties(rocprof-trace-decoder PROPERTIES EXCLUDE_FROM_ALL FALSE)
# Header-only interface for libmy_rocperf_tool.so, which uses trace_decoder_types.h
# without calling any decoder runtime symbol. Keeping librocprof-trace-decoder.so
# out of libmy_rocperf_tool.so and load_issue_stall's DT_NEEDED ensures the CLI
# links our provenance-patched rocprof-trace-decoder-static privately and cannot
# abort if a stock librocprof-trace-decoder.so appears earlier on LD_LIBRARY_PATH.
add_library(rocprof-trace-decoder-headers INTERFACE)
target_include_directories(rocprof-trace-decoder-headers INTERFACE
    "${TTD_PROJECT_SOURCE_DIR}/include")
