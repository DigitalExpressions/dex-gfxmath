# Benchmarking and performance tuning

Branch `gfxmath-tuning`

## File locations

- Keep all files needed or created for this branch's benchmarking and tuning work under `work/`. This includes benchmark inputs and code, prototypes, build outputs, raw measurements, and reports.
- `Source/GfxMath.h` may be edited for performance tuning. Treat other project files outside `work/` as read-only.

## Benchmarking

### Scope and comparison

Benchmark the existing dex implementations in [GfxMath.h](../Source/GfxMath.h) against [MagnumMath.hpp](Magnum/MagnumMath.hpp). Start from the public dex API and inventory the functions and operators in five groups. These are `vec2`, `vec3`, `vec4`, matrices, and quaternions. For every operation with a MagnumMath equivalent, benchmark both implementations on SSE2 and AVX2. Match by behavior, even when the names or signatures differ.

Use the same precision, input values, mathematical conventions, preconditions, and required output for each pair. For example, match unit-quaternion rotation with unit-quaternion rotation. Record the exact calls and any convention conversion. Track dex operations without an equivalent in the inventory so the result tables have an auditable scope.

Distinguish float from double and label the dex layout tested. In the `vec3` table, benchmark these types in separate rows for each matching operation and instruction set.

- Legacy `vec3f` and `vec3d`
- Packed `vec3fpc` and `vec3dpc`
- Padded `vec3fpd` and `vec3dpd`

Where a dex SIMD type processes multiple independent points, compare equivalent work for the same number of points and state each library's layout and call shape.

### Results

Record the results in [`work/benchmark-results.md`](benchmark-results.md) with one table for each of the five groups. Use a separate row for each instruction set and measured variant, such as a different precision, layout, or workload. Use exactly these columns.

| Instr set | Function | GfxMath vs Magnum | Perf lead | Winner |
| --- | --- | --- | --- | --- |
| SSE2 or AVX2 | Paired operation, with precision and layout or workload when relevant | Median GfxMath time / median MagnumMath time, in ns per result | Slower time divided by faster time, expressed as a speed multiplier | GfxMath, MagnumMath, tie, or inconclusive |

Use the same order for both timings throughout. Keep the case inventory and raw measurements under `work/` so every result can be reproduced and tied to the exact API calls.

### Benchmark methodology

- **Measure latency and throughput separately.** For operations that form a useful dependency chain, measure how long one result takes to feed the next call. Also time independent inputs to see how well each implementation performs in a loop. Label each workload in the function column so their rankings can differ.
- **Control layout and memory effects.** Record input and output strides and working-set size. Use a cached case and a larger array case where memory traffic is relevant. Keep harness-only setup and conversions outside the timer. Measure necessary application conversions separately and label cases that include them.
- **Check correctness before timing.** Use representative inputs and edge cases that fit the agreed contract. Check against an independent reference where practical and record tolerances. An apparent speed lead is useful for tuning only if both calls deliver the required result.
- **Fix the build and timing conditions.** Use SSE2 and AVX2 with FMA disabled for the baseline. The current CMake AVX2 preset adds FMA for Clang and GCC, so configure the baseline flags explicitly. Run additional AVX2 + FMA cases where useful and label them separately. Use the same compiler, build flags, and data for both libraries within each profile. Verify the generated code targets the intended ISA and still performs the timed work.
- **Keep enough evidence to diagnose each lead.** Warm up, alternate library order, and keep repeated paired samples. Record the compiler and flags, hardware, source revisions, input seed, and case settings. Inspect generated code for material leads and record likely causes, such as layout, SIMD width, or instruction mix, alongside the tables.

### Win, tie, and inconclusive thresholds

Use the same 3% practical tie band for both instruction sets and for latency and throughput. For each timing pair, divide MagnumMath time by GfxMath time. Ratios above 1 favor GfxMath. Compute a 95% confidence interval for the median paired ratio. The exact thresholds are `1 / 1.03` and `1.03`, displayed as `0.971` and `1.030`.

| Winner | Rule |
| --- | --- |
| GfxMath | The entire interval is strictly above `1.03`. |
| MagnumMath | The entire interval is strictly below `1 / 1.03`. |
| Tie | The entire interval lies within the tie band, including its boundaries. |
| Inconclusive | The interval overlaps a boundary and extends outside the tie band. |

A ratio of `1.01 [0.99, 1.02]` is a tie. A ratio of `1.05 [1.01, 1.09]` is inconclusive. Repeat noisy cases in fresh runs. If a case remains unstable, report it as inconclusive.

## Performance tuning

### Goal and API preservation

Improve the existing GfxMath implementations so they beat the equivalent MagnumMath operations while keeping the GfxMath public API intact. A statistically confirmed tie with MagnumMath is an acceptable outcome when further optimization would require an API change or reduced numerical accuracy. Apply the established tie classification and document the reason for accepting the tie.

- Retain the functions, names, and signatures identified in the benchmark wherever possible. Optimize the implementation behind the existing public entry points.
- Keep public function implementations in `Source/GfxMath.h` and place internal tuning helpers in `Source/GfxMathDetail.h`, which is included by GfxMath.h. Include both headers in tuning snapshots and source hashes.
- Preserve the documented mathematical behavior, precision, supported input domain, layout contracts, and return values. Preserve existing type sizes, alignment, memory layouts, and ABI, with particular attention to the packed and padded vec3 types.
- Ask for approval before changing any existing function signature. Explain the proposed change, why it is necessary for performance, and its impact on existing callers.
- Use the existing benchmark cases to compare the original GfxMath implementation, the proposed implementation, and MagnumMath.

### Tuning slices and priorities

Organize the tuning work by type in this order.

1. `vec2`
2. `vec3`, including legacy, packed, and padded layouts
3. `vec4`
4. Matrices
5. Quaternions

Use the [completed benchmark baseline](baseline-review.md) and [tuning candidates](baseline-review/tuning-candidates.csv) to identify the work in each type. Begin with confirmed MagnumMath wins where MagnumMath's performance lead is greater than 10% on SSE2 or AVX2. In the baseline's Perf lead column, this corresponds to a GfxMath median time divided by the MagnumMath median time greater than 1.10. The existing winner and tie classification rules continue to apply. Within each type, consider both the relative performance lead and the absolute time that can be saved per result. Group benchmarks that share an underlying implementation so the effect of a common optimization is evaluated together.

Follow the investigation and verification workflow in [tuning-slices.md] for each selected target. Diagnose the cause of the gap using the source, exact benchmark call, and generated code before proposing a change.

### VCL and architecture portability

- Keep the GfxMath implementations portable across x86 and Arm. The `vcl2-xa64` dependency provides the architecture abstraction.
- Prefer smarter use of existing VCL operations and data representations. Use portable C++ and compiler vectorization where they produce better code.
- Avoid direct instruction-set-specific SIMD intrinsic calls and architecture-specific implementations in GfxMath.
- Treat the `vcl2-xa64` dependency as read-only. Changes to that dependency are prohibited.
- Keep SSE2 and AVX2 as the performance comparison profiles. Inspect generated code for both profiles and verify Arm compatibility through VCL where possible. Record the scope of any Arm verification performed.

### Packed and padded vec3 implementations

Give special consideration to the newer scalar-component vec3 layouts.

```cpp
using vec3fpc = vec3_packed<float>;
using vec3dpc = vec3_packed<double>;
using vec3fpd = vec3_padded<float>;
using vec3dpd = vec3_padded<double>;
```

Study how MagnumMath expresses its operations and data access so Clang can generate efficient vectorized code at compile time. Evaluate whether VCL is beneficial for each operation and layout. The packed and padded scalar types may benefit from different implementations.

- Explore layout-specific code paths within the existing functions when they improve compiler optimization and preserve the public API.
- Compare portable scalar expressions, compiler-generated vectorization, and VCL-based implementations using the actual benchmark workloads.
- Preserve the distinct storage and alignment contracts of legacy, packed, and padded types. Measure each of the four packed and padded types separately.
- If layout-specific paths introduce excessive overhead, propose a second function or overload strictly typed for the relevant packed or padded types. Document the proposed signature, the performance rationale, and the implications for callers for review before introducing a public API change.

### Verification and recording results

Keep the original baseline as the reference for tuning. Use the same benchmark methodology, SSE2 and AVX2 profiles, and correctness contracts for each comparison. Measure single-point latency and independent batches wherever applicable, including larger-array workloads where layout and memory traffic matter.

Check numerical robustness on valid inputs near float and double limits, including extreme magnitudes and applicable edge cases. Preserve the function's accuracy guarantees across its supported domain.

After each optimization, check affected precisions, layouts, SIMD widths, workload shapes, and related functions for correctness and performance regressions. Use repeated paired measurements and report any performance regression exceeding the established 3% tie band.

Record the proposed changes, measurements, generated-code findings, and any regressions under `work/`. Keep the benchmark comparison updated as tuning progresses so each change can be evaluated against the original GfxMath and MagnumMath results.

These instructions are for review before tuning begins.
