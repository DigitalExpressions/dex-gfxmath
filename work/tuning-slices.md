# Tuning slices

Use the [approved tuning instructions](bench-tuning-instructions.md) and [completed benchmark baseline](baseline-review.md) to guide tuning. The plan groups the confirmed MagnumMath leads in the baseline by type and operation family. Start with leads greater than 1.10x, considering both relative lead and the absolute time that can be saved.

## Type order and initial workload

| Type slice | Type | Confirmed MagnumMath leads | Initial priority leads (>1.10x) |
| --- | --- | ---: | ---: |
| 1 | vec2 | 264 | 210 |
| 2 | vec3 | 1,763 | 1,597 |
| 3 | vec4 | 3,945 | 3,437 |
| 4 | Matrices | 102 | 76 |
| 5 | Quaternions | 282 | 261 |
| **Total** | | **6,356** | **5,581** |

These counts describe the archived baseline and count individual typed workload/profile rows. The [candidate list](baseline-review/tuning-candidates.csv) contains the exact cases, calls, signatures, layouts, timings, and assembly references. Recheck the remaining leads as each implementation is changed. A shared implementation may improve several operations or types at once.

## Concrete tuning slices

Each numbered sub-slice follows the investigation and verification workflow below. The example column shows the largest absolute gap within that initial priority group in the archived baseline. Investigate the actual call shape and correctness contract before selecting an implementation change.

| Slice | Scope | Initial priority rows | Representative baseline case |
| --- | --- | ---: | --- |
| 1.1 | vec2 power and transcendental functions | 17 | SSE2 `pow_scalar_vec2d2_cached`, 5.58x |
| 1.2 | vec2 rounding and remainder | 11 | SSE2 `floor_vec2d8_cached`, 8.24x |
| 1.3 | vec2 construction, assignment, and lane transfers | 26 | SSE2 `ctor_xy_vec2d8_cached`, 3.02x |
| 1.4 | vec2 named swizzles and indexed get/set | 111 | SSE2 `swizzle_uv_vec2d8_cached`, 3.03x |
| 1.5 | vec2 division, normalization, and geometry | 16 | AVX2 `normalized_vec2d2_cached`, 1.97x |
| 1.6 | vec2 comparisons, selection, and interpolation | 24 | SSE2 `sign_vec2d_dependent`, 1.68x |
| 1.7 | vec2 remaining arithmetic and reductions | 5 | AVX2 `abs_vec2d2_cached`, 1.88x |
| 2.1 | vec3 power and transcendental functions | 17 | SSE2 `pow_scalar_vec3d2_cached`, 5.35x |
| 2.2 | vec3 rounding and remainder | 19 | SSE2 `mod_vec3d4_cached`, 4.90x |
| 2.3 | vec3 construction, layout conversion, assignment, and transfers | 182 | SSE2 `ctor_value_vec3d8_cached`, 4.04x |
| 2.4 | vec3 named swizzles and indexed get/set | 1,034 | SSE2 `get100_vec3d4_cached`, 5.81x |
| 2.5 | vec3 division, normalization, and geometry | 110 | SSE2 `normalizedx_vec3d2_cached`, 1.71x |
| 2.6 | vec3 comparisons, selection, and interpolation | 111 | SSE2 `sign_vec3dpd_dependent`, 1.68x |
| 2.7 | vec3 remaining arithmetic and reductions | 124 | SSE2 `add_vec3dpd_large`, 1.31x |
| 3.1 | vec4 power and transcendental functions | 17 | SSE2 `pow_scalar_vec4d2_cached`, 6.06x |
| 3.2 | vec4 rounding and remainder | 9 | SSE2 `ceil_vec4d4_cached`, 8.94x |
| 3.3 | vec4 construction, coordinate factories, assignment, and transfers | 270 | AVX2 `vec4PosW_w_vec4d2_cached`, 7.45x |
| 3.4 | vec4 named swizzles and indexed get/set | 2,972 | SSE2 `swizzle_zxy_vec4d8_cached`, 2.97x |
| 3.5 | vec4 division, normalization, and geometry | 60 | AVX2 `cross_vec4d_dependent`, 64.31x, dependency-path check required |
| 3.6 | vec4 comparisons, masked predicates, selection, and interpolation | 57 | AVX2 `nlerp_vec4d_dependent`, 1.13x |
| 3.7 | vec4 remaining arithmetic and reductions | 52 | AVX2 `negate_vec4d_dependent`, 1.48x |
| 4.1 | Matrix-vector multiplication and point/direction transformations | 36 | SSE2 `cartesian4_affine_Matrix4d_vec4d_dependent`, 2.31x |
| 4.2 | Matrix construction, column access, absolute setters, and transpose | 24 | SSE2 `column_write_Matrix4f_cached`, 2.29x |
| 4.3 | Matrix axis rotations and related conversions | 16 | AVX2 `rotate_absolute_vec3_Matrix4d_cached`, 1.31x |
| 5.1 | Quaternion SLERP | 162 | SSE2 `slerp_static_negative_Quatd8_cached`, 2.06x |
| 5.2 | Quaternion unit and nonunit vector rotation | 35 | AVX2 `general_rotate_Quatf_cached`, 2.96x |
| 5.3 | Quaternion normalization and inverse | 35 | AVX2 `normalized_Quatd_dependent`, 1.19x |
| 5.4 | Quaternion construction, assignment, and axis-angle factory | 24 | AVX2 `ctor_vec4_Quatd2_cached`, 6.11x |
| 5.5 | Quaternion Hamilton product | 5 | SSE2 `hamilton_Quatd_dependent`, 1.20x |

### Scope definitions

For vector slices, use the operation families in the candidate CSV.

- Power and transcendentals include scalar and coordinate `pow` overloads, `exp`, `sin`, and `cos`.
- Rounding and remainder include `floor`, `ceil`, and `mod`.
- Construction and transfers include constructors, precision/layout conversion, axis factories, assignment, load/store, lane insert/extract/subscript, and `withW` where applicable.
- Swizzles and indexed coordinates include the named swizzles and compile-time `get` and `set` combinations.
- Division and geometry include all division operand forms, length, squared length, dot, cross, distance, squared distance, normalization, and square root.
- Comparisons and interpolation include relational predicates, coordinate masks, min/max, clamp, saturate, select, sign, step, lerp, mix, and nlerp.
- The remaining arithmetic and reductions sub-slice covers the remaining candidate operation families, including addition, subtraction, multiplication, unary operations, sum, and product.

The vec3 slices cover both legacy precisions, all four packed and padded scalar types, mixed-layout cases, and supported independent-lane types. In the scalar-layout investigations, compare Clang's auto-vectorized code and VCL-based paths while preserving the distinct layout contracts. Recheck existing vec3 transfer variants and related vec4 construction cases whenever a shared layout path changes.

For matrix work, keep affine XYZ, homogeneous XYZW, Cartesian division, direction transforms, and mixed-precision batches separate. Include related matrix products and inverse cases in regression checks. For quaternion work, preserve unit and nonunit contracts and shortest-path orientation-sign handling. The double SLERP cutoff discrepancy is a separate correctness finding documented in the baseline review.

### Benchmark checks during each slice

Inspect the feedback path in dependent cases before interpreting their latency. The archived cross-product dependent harness feeds the previous result X into the next input X, while the cross-product result X depends on input Y and Z. Verify a meaningful dependency path before using those cross-product ratios as latency tuning targets, particularly the large apparent lead in slice 3.5. Retain the original case records and document any corrected measurement separately.

Where a shared function improves other types, measure the related cases immediately and carry the verified results into their later slices. Preserve all original correctness contracts, API signatures, storage layout, and architecture portability requirements.

### Completing each type

After the priority sub-slices for a type, reconcile the remaining candidate rows against the latest measurements. Continue with the remaining confirmed losses according to the agreed tuning goal. Record wins, acceptable statistically confirmed ties, unresolved gaps and their causes, and any changes requiring a public API decision. Recheck the affected cases and related benchmarks before proceeding to the next type.

## Workflow for each tuning target

Use the completed [benchmark baseline](bench-slices.md) and the separate tuning instructions to select actual tuning work. Apply the following steps to each selected target.

| Step | Work | Complete when |
| --- | --- | --- |
| 1. Select a target | Use the baseline to identify a repeatable GfxMath loss. Record the exact case, ISA, precision, layout, and whether it is a latency or throughput loss. | The target has a measured gap, a known baseline, and a stated numeric contract. |
| 2. Diagnose the gap | Compare the matched calls and generated code. Check costs such as instruction count, dependency chains, scalar work, SIMD width, and memory traffic. | There is a specific change to test and evidence connecting it to the gap. |
| 3. Prototype and verify | Keep the trial under `work/`. Compare it with the original dex call on reference inputs and relevant edge cases. | The trial satisfies the operation's contract and can be timed through the intended call shape. |
| 4. Measure the trial | Compare original dex, trial dex, and MagnumMath using the baseline cases and profiles. Check dependent points and independent batches where both apply, plus related cases that use the same implementation. | The report gives the timings and classifications under the [benchmark methodology](bench-tuning-instructions.md), including any regressions. |
| 5. Apply and verify an accepted change | Put the approved implementation in `Source/GfxMath.h` as directed by the tuning instructions. Rerun correctness checks and timings through the changed public code. | The comparison links to the new samples and preserves the original measurements for reference. |

Repeat these steps for each selected target. Keep the trial code, measurements, and rationale under `work/` so later slices can distinguish measured gains from ideas still under evaluation.
