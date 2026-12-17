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

The tuning instructions will be provided separately.
