#pragma once

#include "trace_decoder_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*my_rocperf_tool_stitch_wave_begin_fn)(int is_complete,
                                                     void* userdata);
typedef void (*my_rocperf_tool_stitch_required_isa_failure_fn)(
    rocprofiler_thread_trace_decoder_pc_t pc, void* userdata);
typedef void (*my_rocperf_tool_stitch_estimated_wait_split_fn)(
    const rocprofiler_thread_trace_decoder_pc_t* pcs, size_t pc_count,
    int64_t total_cycles, void* userdata);
typedef void (*my_rocperf_tool_stitch_ambiguous_wait_fn)(
    const rocprofiler_thread_trace_decoder_pc_t* pcs, size_t pc_count,
    void* userdata);

typedef struct my_rocperf_tool_stitch_provenance_observer_t {
  my_rocperf_tool_stitch_wave_begin_fn on_wave_begin;
  my_rocperf_tool_stitch_required_isa_failure_fn on_required_failure;
  void* userdata;
} my_rocperf_tool_stitch_provenance_observer_t;

typedef struct my_rocperf_tool_stitch_estimated_wait_observer_t {
  my_rocperf_tool_stitch_estimated_wait_split_fn on_estimated_split;
  my_rocperf_tool_stitch_ambiguous_wait_fn on_ambiguous_wait;
  void* userdata;
} my_rocperf_tool_stitch_estimated_wait_observer_t;

__attribute__((
    visibility("default"))) my_rocperf_tool_stitch_provenance_observer_t
my_rocperf_tool_set_stitch_provenance_observer(
    my_rocperf_tool_stitch_provenance_observer_t observer);

__attribute__((
    visibility("default"))) my_rocperf_tool_stitch_estimated_wait_observer_t
my_rocperf_tool_set_stitch_estimated_wait_observer(
    my_rocperf_tool_stitch_estimated_wait_observer_t observer);

__attribute__((visibility("default"))) uint64_t
my_rocperf_tool_last_stitch_wait_lookahead_steps(void);

__attribute__((visibility("default"))) uint64_t
my_rocperf_tool_last_stitch_wait_bound_steps(void);

__attribute__((visibility("default"))) uint64_t
my_rocperf_tool_last_stitch_barrier_dedup_checks(void);

__attribute__((visibility("default"))) uint64_t
my_rocperf_tool_last_stitch_gfx9_align_states(void);

#ifdef __cplusplus
}  // extern "C"
#endif
