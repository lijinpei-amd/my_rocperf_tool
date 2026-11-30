add_library(load_issue_stall_runner STATIC load_issue_stall_runner.cpp)
target_include_directories(load_issue_stall_runner PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(load_issue_stall_runner PUBLIC fmt::fmt my_rocperf_tool rocprof-trace-decoder-static)

add_executable(load_issue_stall load_issue_stall.cpp)
target_link_libraries(load_issue_stall PRIVATE load_issue_stall_runner absl::flags absl::flags_commandlineflag absl::flags_parse absl::flags_reflection absl::flags_usage)
