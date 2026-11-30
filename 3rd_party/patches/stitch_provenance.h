#pragma once

#include "trace_decoder_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*my_rocperf_tool_stitch_wave_begin_fn)(int is_complete,
                                                     void* userdata);
typedef void (*my_rocperf_tool_stitch_required_isa_failure_fn)(
    rocprofiler_thread_trace_decoder_pc_t pc, void* userdata);

typedef struct my_rocperf_tool_stitch_provenance_observer_t {
  my_rocperf_tool_stitch_wave_begin_fn on_wave_begin;
  my_rocperf_tool_stitch_required_isa_failure_fn on_required_failure;
  void* userdata;
} my_rocperf_tool_stitch_provenance_observer_t;

__attribute__((
    visibility("default"))) my_rocperf_tool_stitch_provenance_observer_t
my_rocperf_tool_set_stitch_provenance_observer(
    my_rocperf_tool_stitch_provenance_observer_t observer);

#ifdef __cplusplus
}  // extern "C"
#endif
