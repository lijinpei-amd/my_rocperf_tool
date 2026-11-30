# Fail-closed configure-time patch for pinned rocprof-trace-decoder's
# stitch/stitch.cpp and stitch/pctranslator.cpp. Verifies upstream SHA-256
# digests and splices the tracked C++17 implementation from
# stitch_provenance_impl.hpp (with #line directives for diagnostics) without
# modifying the 3rd_party/rocm-systems git submodule or public decoder API.

set(_ROCPROF_STITCH_EXPECTED_SHA256
    "275ae4264facbb1060dabd78f5e216dd7abd680676963fb38c08b20ae29a5dcb")
set(_ROCPROF_PCTRANSLATOR_EXPECTED_SHA256
    "3c55214f9e487006086ef430634dd510f4e4c20291de2def182eba35e91261fe")
set(_ROCPROF_PATCHES_DIR "${CMAKE_CURRENT_LIST_DIR}")

function(_apply_unique_replace content_var old_text new_text label)
  set(_content "${${content_var}}")
  string(FIND "${_content}" "${old_text}" _first_pos)
  if(_first_pos EQUAL -1)
    message(FATAL_ERROR
      "apply_stitch_provenance: anchor '${label}' not found in pinned source")
  endif()
  string(FIND "${_content}" "${old_text}" _last_pos REVERSE)
  if(NOT _first_pos EQUAL _last_pos)
    message(FATAL_ERROR
      "apply_stitch_provenance: anchor '${label}' matched multiple times in pinned source")
  endif()
  string(REPLACE "${old_text}" "${new_text}" _updated "${_content}")
  set(${content_var} "${_updated}" PARENT_SCOPE)
endfunction()

function(apply_rocprof_stitch_provenance orig_path out_path)
  set(_impl_path "${_ROCPROF_PATCHES_DIR}/stitch_provenance_impl.hpp")
  if(NOT EXISTS "${orig_path}")
    message(FATAL_ERROR "Pinned stitch.cpp not found: ${orig_path}")
  endif()
  if(NOT EXISTS "${_impl_path}")
    message(FATAL_ERROR "Tracked stitch_provenance_impl.hpp not found: ${_impl_path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               "${orig_path}" "${_impl_path}")

  file(SHA256 "${orig_path}" _actual_sha256)
  if(NOT _actual_sha256 STREQUAL "${_ROCPROF_STITCH_EXPECTED_SHA256}")
    message(FATAL_ERROR
      "Pinned ${orig_path} SHA-256 mismatch:\n"
      "  expected: ${_ROCPROF_STITCH_EXPECTED_SHA256}\n"
      "  actual:   ${_actual_sha256}\n"
      "Review and update 3rd_party/patches/apply_stitch_provenance.cmake before building.")
  endif()

  file(READ "${orig_path}" _src)
  file(READ "${_impl_path}" _impl)

  # Splice the tracked, clang-format-checked C++17 implementation with #line
  # directives pointing back to stitch_provenance_impl.hpp, then wire the
  # three minimal hooks in Stitcher::stitchWave, insert_gfx12_barrier_wait,
  # and Stitcher::stitch.
  set(_old_1 "std::pair<size_t, barrier_list_t> Stitcher::stitchWave(class WaveDataInternal& wave)")
  set(_new_1 "#line 1 \"${_impl_path}\"
${_impl}
#line 61 \"${orig_path}\"
std::pair<size_t, barrier_list_t> Stitcher::stitchWave(class WaveDataInternal& wave)")
  _apply_unique_replace(_src "${_old_1}" "${_new_1}" "splice-impl")

  string(FIND "${_src}" "std::pair<size_t, barrier_list_t> Stitcher::stitchWave(class WaveDataInternal& wave)" _sw_start)
  string(FIND "${_src}" "void insert_gfx12_barrier_wait(" _ins_start)
  string(FIND "${_src}" "#define RADT(x)" _radt_start)
  if(_sw_start EQUAL -1 OR _ins_start EQUAL -1 OR _radt_start EQUAL -1)
    message(FATAL_ERROR "apply_stitch_provenance: expected function anchors missing")
  endif()
  string(SUBSTRING "${_src}" 0 ${_sw_start} _prefix)
  string(SUBSTRING "${_src}" ${_radt_start} -1 _suffix)
  set(_src "${_prefix}std::pair<size_t, barrier_list_t> Stitcher::stitchWave(class WaveDataInternal& wave)
{
    return StitchWavePatched::run(wave, pctranslator, gfxip);
}

void insert_gfx12_barrier_wait(WaveDataInternal& wave, const barrier_list_t& barriers)
{
    insert_gfx12_barrier_wait_patched(wave, barriers);
}

${_suffix}")

  set(_old_6 "    auto stitch_rate = stitchWave(wave);")
  set(_new_6 "    notify_stitch_wave_begin(wave.bIsComplete ? 1 : 0);
    auto stitch_rate = stitchWave(wave);")
  _apply_unique_replace(_src "${_old_6}" "${_new_6}" "stitch-wave-begin")

  get_filename_component(_out_dir "${out_path}" DIRECTORY)
  file(MAKE_DIRECTORY "${_out_dir}")
  set(_need_write TRUE)
  if(EXISTS "${out_path}")
    file(READ "${out_path}" _existing)
    if(_existing STREQUAL "${_src}")
      set(_need_write FALSE)
    endif()
  endif()
  if(_need_write)
    file(WRITE "${out_path}" "${_src}")
  endif()
endfunction()

function(apply_rocprof_pctranslator_patch orig_path out_path)
  if(NOT EXISTS "${orig_path}")
    message(FATAL_ERROR "Pinned pctranslator.cpp not found: ${orig_path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${orig_path}")

  file(SHA256 "${orig_path}" _actual_sha256)
  if(NOT _actual_sha256 STREQUAL "${_ROCPROF_PCTRANSLATOR_EXPECTED_SHA256}")
    message(FATAL_ERROR
      "Pinned ${orig_path} SHA-256 mismatch:\n"
      "  expected: ${_ROCPROF_PCTRANSLATOR_EXPECTED_SHA256}\n"
      "  actual:   ${_actual_sha256}\n"
      "Review and update 3rd_party/patches/apply_stitch_provenance.cmake before building.")
  endif()

  file(READ "${orig_path}" _src)

  set(_old_pc_inc "#include \"stitch.hpp\"")
  set(_new_pc_inc "#include \"stitch/stitch.hpp\"")
  _apply_unique_replace(_src "${_old_pc_inc}" "${_new_pc_inc}" "pctranslator-stitch-include")

  set(_old_pc "    if (newline.cat == InstCategory::BRANCH) newline.to_line = getjump_loc(newline);")
  set(_new_pc "    if (newline.cat == InstCategory::BRANCH || newline.line.find(\"s_call\") == 0)
    {
        try
        {
            newline.to_line = getjump_loc(newline);
        }
        catch (...)
        {}
    }")
  _apply_unique_replace(_src "${_old_pc}" "${_new_pc}" "pctranslator-defer-branch-target")

  get_filename_component(_out_dir "${out_path}" DIRECTORY)
  file(MAKE_DIRECTORY "${_out_dir}")
  set(_need_write TRUE)
  if(EXISTS "${out_path}")
    file(READ "${out_path}" _existing)
    if(_existing STREQUAL "${_src}")
      set(_need_write FALSE)
    endif()
  endif()
  if(_need_write)
    file(WRITE "${out_path}" "${_src}")
  endif()
endfunction()
