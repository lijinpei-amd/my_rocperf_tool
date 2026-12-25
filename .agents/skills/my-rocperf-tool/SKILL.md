---
name: my-rocperf-tool
description: Use when building or running my_rocperf_tool (load_issue_stall), or analyzing existing rocprofv3 AMD GPU ATT captures for loop timing, instruction stalls, idle cycles, or MFMA bubbles.
---

# Analyze ATT with my_rocperf_tool

Use `build/tools/load_issue_stall` offline. No GPU or results database is needed. Set `repo` to the checkout containing this skill (resolve symlinks), typically `$HOME/development/my_rocperf_tool`. See `CONTEXT.md` there for metric definitions.

## Select the input

Set `att` to a capture directory. The recursive scan pairs files by **subdirectory and prefix**. Keep these together with original names.

- `<prefix>_<agent>_shader_engine_<se>_<dispatch>.att`
- `<prefix>_<arch>_code_object_id_<id>.out`

Each trace covers one shader engine (SE). Loop JSON omits `se_id`. To isolate a dispatch or label loops by SE, symlink one trace and all its run’s code objects into a fresh directory. Avoid `_dispatch_<n>` in that directory name because it overrides the single trace’s dispatch ID.

## Choose a report

| `--report` | Use |
| --- | --- |
| `loop_summary` | Find loops by header, back-edge, iterations and total duration |
| `loop_detail` | Inspect instructions inside each loop |
| `static_inst` (default) | Rank executed PCs across whole waves, including loop-free kernels |
| `dynamic_inst` | Distinguish successive executions of each PC by 1-based occurrence |
| `none` | Check decoding via stderr only |

`--aggregate=all` combines waves within each trace. Use `wave` for individual waves or `simd_slot` for reused slots. Limit large dynamic reports with `--simd=0` through `3` and `--jobs=1`. Partial waves can skew occurrence alignment.

## Rank stalls within each loop

```bash
out=$(mktemp -d)
"$repo/build/tools/load_issue_stall" --att_output_dir="$att" \
  --report=loop_detail --aggregate=all --mfma_coexec \
  --inst_avg=false --output_format=json >"$out/report.json" &&
jq --arg dir "$att" '.[] as $g | $g.loops[] |
    {run:($g.prefix // $dir), dispatch:$g.dispatch_id, code_object, target_addr, source_addr,
     iterations, top:([.instructions[] | select(.n)] | sort_by(-.stall)[:5])}' "$out/report.json"
```

Check stderr and exit status even with valid JSON. Exit 1 can leave partial results. Exit 2 indicates invalid options or input layout. Check wave counts and warnings about lost data, estimated waits or MFMA overlap. Keep duration validation strict unless diagnosing rejected records with `--verify_trace_duration=warn`. Bare `--help` exits 1.

## Interpret cycles

- Identify PCs by run, code object and ELF virtual address. Nested loop bodies overlap.
- Instruction averages default to per execution (`n`). Use `--inst_avg=false` for exact totals. Divide by loop `iterations` for per-iteration contributions. Whole-wave summaries average across waves.
- Duration includes stall. Issue is `max(duration - stall, 0)`. Idle measures gaps between records. Summed durations can differ from elapsed time. `avg_cycle` is relative to loop-header issue or the wave’s first attributed issue.
- `--mfma_coexec` counts non-MFMA record cycles outside the modeled MFMA busy window as bubbles. The window starts at MFMA issue and lasts its LLVM throughput cycles. Bubbles exclude idle gaps and can include stalls.

## Build if needed

Reuse a configured build when available. Fresh builds need CMake 3.28+, Ninja, LLVM 22.x (including llvm-mc and llvm-objcopy) and rocprofiler-sdk. Set `ROCM_PREFIX` to its installation prefix and run from the checkout.

```bash
git submodule update --init --recursive
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH="${ROCM_PREFIX:-/opt/rocm}" \
  -DLLVM_DIR="$(llvm-config-22 --cmakedir)"
cmake --build build --target load_issue_stall
```

For tests, build target `my_rocperf_tool_tests` and run `ctest --test-dir build --output-on-failure`.
