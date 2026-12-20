# Tuning slices

Use the [approved tuning instructions](bench-tuning-instructions.md) and [completed benchmark baseline](baseline-review.md) to guide tuning. The plan groups the confirmed MagnumMath leads in the baseline by type and operation family. Start with leads greater than 1.10x, considering both relative lead and the absolute time that can be saved.

## Completed tuning work

| Slice | Status | Priority outcome | Evidence |
| --- | --- | --- | --- |
| 1.1 | Applied and verified | 2 GfxMath wins, 14 confirmed ties, 1 remaining 6% loss in the archived harness. A direct-call diagnostic confirms a tie for that last case. All 17 improved. | [Detailed results](tuning-1.1/results.md) |
| 1.2 | Applied and verified | 9 GfxMath wins and 2 inconclusive results in the original harness. All 11 improved. The aligned AVX2 diagnostic confirms a floor tie and leaves ceil inconclusive with a favorable GfxMath median. | [Detailed results](tuning-1.2/results.md) |
| 1.3 | Applied and verified | 10 GfxMath wins, 9 ties, 6 MagnumMath wins and 1 inconclusive. Of the 26 priority cases, 22 improved by more than 3%. The large-array extraction checks also improved. | [Detailed results](tuning-1.3/results.md) |
| 1.4 | Applied and verified | 34 GfxMath wins, 52 confirmed ties, 14 MagnumMath wins and 11 inconclusive across the 111 archived priority rows. 43 improved during slice 1.4, and 103 improved against the archived baseline. The direct-call diagnostic gives 60 wins, 45 ties and 6 losses. | [Detailed results](tuning-1.4/results.md) |
| 1.5 | Applied and verified | 2 GfxMath wins, 3 confirmed ties, 9 MagnumMath wins and 2 inconclusive across the 16 archived priority rows. 6 improved during the slice. Across all 236 rows, confirmed MagnumMath wins fell from 32 to 24. | [Detailed results](tuning-1.5/results.md) |
| 1.6 | Applied and verified | 3 GfxMath wins, 3 confirmed ties, 14 MagnumMath wins and 4 inconclusive across the 24 archived priority rows. 8 improved during the slice. Across all 484 rows, confirmed MagnumMath wins fell from 25 to 16. The direct-call diagnostic gives 6 wins, 5 ties, 9 losses and 4 inconclusive. | [Detailed results](tuning-1.6/results.md) |
| 1.7 | Applied and verified | 1 GfxMath win, 2 MagnumMath wins and 2 inconclusive across the 5 archived priority rows. 3 improved during the slice. Related AVX2 vec2f4 vector-weight lerp and mix improved by approximately 2.1x. Across the 456 scope rows, confirmed MagnumMath wins fell from 28 to 26. | [Detailed results](tuning-1.7/results.md) |
| 1.8 | Final vec2 reconciliation | All 1,844 matched rows freshly measured: 968 GfxMath wins, 637 ties, 94 MagnumMath wins (48 above 10%) and 145 inconclusive. | [Detailed results](tuning-1.8/results.md) |
| 2.1 | Applied and verified | 0 GfxMath wins, 14 ties, 1 MagnumMath wins and 2 inconclusive across the 17 archived priority rows. 17 improved by more than 3%. The const-reference fixture confirms 2 AVX2 pow wins. | [Detailed results](tuning-2.1/results.md) |
| 2.2 | Applied and verified | 9 GfxMath wins, 0 ties, 8 MagnumMath wins and 2 inconclusive across the 19 archived priority rows. 11 improved by more than 3%. The aligned AVX2 diagnostic confirms both vec3f4 rounding wins. | [Detailed results](tuning-2.2/results.md) |
| 2.3 | Applied and verified | 45 GfxMath wins, 24 ties, 97 MagnumMath wins and 16 inconclusive across the 182 archived priority rows. 109 improved by more than 3%. | [Detailed results](tuning-2.3/results.md) |
| 2.4 | Applied and verified | 442 GfxMath wins, 33 ties, 524 MagnumMath wins and 35 inconclusive across the 1,034 archived priority rows. 197 improved by more than 3%. | [Detailed results](tuning-2.4/results.md) |
| 2.5 | Applied and verified | 4 GfxMath wins, 2 ties, 103 MagnumMath wins and 1 inconclusive across the 110 archived priority rows. 21 improved by more than 3%. | [Detailed results](tuning-2.5/results.md) |
| 2.6 | Applied and verified | 20 GfxMath wins, 16 ties, 61 MagnumMath wins and 14 inconclusive across the 111 archived priority rows. 56 improved by more than 3%. | [Detailed results](tuning-2.6/results.md) |
| 2.7 | Applied and verified | 5 GfxMath wins, 3 ties, 116 MagnumMath wins and 0 inconclusive across the 124 archived priority rows. 20 improved by more than 3%. | [Detailed results](tuning-2.7/results.md) |
| 2.8 | Final vec3 reconciliation | All 6,102 matched rows freshly measured: 2,724 GfxMath wins, 1,968 ties, 1,036 MagnumMath wins (894 above 10%) and 374 inconclusive. | [Detailed results](tuning-2.8/results.md) |
| 3.1 | Applied and verified | 2 GfxMath wins, 11 ties, 2 MagnumMath wins and 2 inconclusive across the 17 archived priority rows. 17 improved by more than 3%. | [Detailed results](tuning-3.1/results.md) |
| 3.2 | Applied and verified | 9 GfxMath wins, 0 ties, 0 MagnumMath wins and 0 inconclusive across the 9 archived priority rows. 9 improved by more than 3%. | [Detailed results](tuning-3.2/results.md) |
| 3.3 | Applied and verified | 120 GfxMath wins, 96 ties, 44 MagnumMath wins and 10 inconclusive across the 270 archived priority rows. 245 improved by more than 3%. | [Detailed results](tuning-3.3/results.md) |
| 3.4 | Applied and verified | 1909 GfxMath wins, 377 ties, 294 MagnumMath wins and 392 inconclusive across the 2,972 archived priority rows. 133 improved by more than 3%. | [Detailed results](tuning-3.4/results.md) |
| 3.5 | Applied and verified | 2 GfxMath wins, 11 ties, 34 MagnumMath wins and 9 inconclusive across 56 valid archived priority rows. 38 improved by more than 3%. Four invalid cross latency rows were measured separately with corrected feedback. | [Detailed results](tuning-3.5/results.md) |
| 3.6 | Applied and verified | 18 GfxMath wins, 7 ties, 32 MagnumMath wins and 0 inconclusive across 57 archived priority rows. 38 improved by more than 3%. | [Detailed results](tuning-3.6/results.md) |
| 3.7 | Applied and verified | 0 GfxMath wins, 17 ties, 35 MagnumMath wins and 0 inconclusive across 52 archived priority rows. 25 improved by more than 3%. | [Detailed results](tuning-3.7/results.md) |
| 3.8 | Final vec4 reconciliation | All 18,650 matched rows reconciled: 11,964 GfxMath wins, 4,998 ties, 591 MagnumMath wins (398 above 10%) and 1,097 inconclusive. | [Detailed results](tuning-3.8/results.md) |
| 4.1 | Applied and verified | 21 GfxMath wins, 0 ties, 15 MagnumMath wins and 0 inconclusive across 36 archived priority rows. 21 improved by more than 3%. | [Detailed results](tuning-4.1/results.md) |
| 4.2 | Applied and verified | 4 GfxMath wins, 9 ties, 3 MagnumMath wins and 8 inconclusive across 24 archived priority rows. 21 improved by more than 3%. | [Detailed results](tuning-4.2/results.md) |
| 4.3 | Applied and verified | 0 GfxMath wins, 2 ties, 12 MagnumMath wins and 2 inconclusive across 16 archived priority rows. 12 improved by more than 3%. | [Detailed results](tuning-4.3/results.md) |
| 4.4 | Final matrix reconciliation | All 708 matched rows reconciled: 542 GfxMath wins, 58 ties, 41 MagnumMath wins (23 above 10%) and 67 inconclusive. | [Detailed results](tuning-4.4/results.md) |
| 5.1 | Applied and verified | 20 GfxMath wins, 12 ties, 128 MagnumMath wins and 2 inconclusive across 162 archived priority rows. 127 improved by more than 3%. | [Detailed results](tuning-5.1/results.md) |
| 5.2 | Applied and verified | 0 GfxMath wins, 3 ties, 29 MagnumMath wins and 3 inconclusive across 35 archived priority rows. 22 improved by more than 3%. | [Detailed results](tuning-5.2/results.md) |
| 5.3 | Applied and verified | 5 GfxMath wins, 10 ties, 16 MagnumMath wins and 4 inconclusive across 35 archived priority rows. 32 improved by more than 3%. | [Detailed results](tuning-5.3/results.md) |
| 5.4 | Applied and verified | 8 GfxMath wins, 7 ties, 2 MagnumMath wins and 7 inconclusive across 24 archived priority rows. 21 improved by more than 3%. | [Detailed results](tuning-5.4/results.md) |
| 5.5 | Trialed and verified, original retained | 0 GfxMath wins, 0 ties, 5 MagnumMath wins and 0 inconclusive across 5 archived priority rows. 0 improved by more than 3%. | [Detailed results](tuning-5.5/results.md) |
| 5.6 | Applied and verified | 215 GfxMath wins, 67 ties, 180 MagnumMath wins and 78 inconclusive across 540 archived quaternion rows. 144 confirmed leads above 10%. | [Detailed results](tuning-5.6/results.md) |

The vec2 priority sub-slices and final reconciliation are complete. The [full reconciliation inventory](tuning-1.8/reconciliation.csv) records the current result for every original vec2 row, including the remaining leads and inconclusive cases. Slice 2.1 is complete. Slice 2.2 is complete. Slice 2.3 is complete. Slice 2.4 is complete. Slice 2.5 is complete. Slice 2.6 is complete. Slice 2.7 is complete. Final vec3 reconciliation is complete. The [full reconciliation inventory](tuning-2.8/reconciliation.csv) records the current result for every original vec3 row. Slice 3.1 is complete. Slice 3.2 is complete. Slice 3.3 is complete. Slice 3.4 is complete. Slice 3.5 is complete. Slice 3.6 is complete. Slice 3.7 is complete. Final vec4 reconciliation is complete. The [full reconciliation inventory](tuning-3.8/reconciliation.csv) records the current result for every original vec4 row. Slice 4.1 is complete. Slice 4.2 is complete. Slice 4.3 is complete. Final matrix reconciliation is complete. The [full reconciliation inventory](tuning-4.4/reconciliation.csv) records the current result for every original matrix row. Slice 5.1 is complete. Slice 5.2 is complete. Slice 5.3 is complete. Slice 5.4 is complete. Slice 5.5 is complete. Final quaternion reconciliation is complete. The [full reconciliation inventory](tuning-5.6/reconciliation.csv) records the current result for every original quaternion row. All planned tuning slices are complete.

The internal tuning helpers from slices 1.1 and 1.2 are now in `Source/GfxMathDetail.h`. [Header extraction verification](detail-header-check/verification.md) confirms identical generated instructions and successful correctness checks on both benchmark profiles.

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



<!-- final-cross-type-regression-start -->
## Final cross-type regression

Completed all 27,844 matched benchmark cases on the committed source. See [final cross-type results](final-regression/results.md) and [second-round targets](final-regression/second-round-targets.csv).
<!-- final-cross-type-regression-end -->

<!-- round2-vec3-swizzles-start -->
## Second tuning round

Completed the vec3 swizzles and indexed get/set slice. 58 of 383 original AVX2 priority cases improved by more than 3%. [Detailed results](tuning-round2-vec3-swizzles/results.md).
<!-- round2-vec3-swizzles-end -->


<!-- round2-vec3-arithmetic-start -->
Completed the second-round vec3 arithmetic, reductions, construction and transfers slice. 4 priority cases improved by more than 3% with changed DEX kernels. [Detailed results](tuning-round2-vec3-arithmetic/results.md).
<!-- round2-vec3-arithmetic-end -->

<!-- round2-vec3-geometry-start -->
Completed the second-round vec3 division and geometry slice. 3 priority cases improved by more than 3% with changed DEX kernels. [Detailed results](tuning-round2-vec3-geometry/results.md).
<!-- round2-vec3-geometry-end -->


<!-- round2-vec3-comparison-start -->
Completed the second-round vec3 comparison and interpolation slice. 4 priority cases improved by more than 3% with changed DEX kernels. [Detailed results](tuning-round2-vec3-comparison/results.md).
<!-- round2-vec3-comparison-end -->

<!-- round2-vec3-rounding-start -->
Completed the second-round vec3 rounding, remainder and transcendental functions slice. 2 priority cases improved by more than 3% with changed DEX kernels. [Detailed results](tuning-round2-vec3-rounding/results.md).
<!-- round2-vec3-rounding-end -->


<!-- round2-vec3-reconciliation-start -->
Second-round vec3 reconciliation completed for all 6,102 cases. 895 priority losses remain. 0 changed-kernel regressions confirmed in focused raw and relative measurements. [Detailed reconciliation](tuning-round2-vec3-reconciliation/results.md).
<!-- round2-vec3-reconciliation-end -->

<!-- round2-vec4-swizzles-start -->
Completed the second-round vec4 swizzles and indexed get/set slice. 11 archived priority cases improved by more than 3% with changed DEX kernels. [Detailed results](tuning-round2-vec4-swizzles/results.md).
<!-- round2-vec4-swizzles-end -->

<!-- round2-vec4-construction-arithmetic-start -->
Completed the second-round vec4 construction, transfers, arithmetic and reductions slice. 21 archived priority cases improved by more than 3% with changed DEX kernels. [Detailed results](tuning-round2-vec4-construction-arithmetic/results.md).
<!-- round2-vec4-construction-arithmetic-end -->

<!-- round2-vec4-geometry-start -->
Completed the second-round vec4 division and geometry slice. 4 archived priority cases improved by more than 3% with changed DEX kernels. [Detailed results](tuning-round2-vec4-geometry/results.md).
<!-- round2-vec4-geometry-end -->

<!-- round2-vec4-comparison-start -->
Completed the second-round vec4 comparison and interpolation slice. 1 archived priority cases improved by more than 3% with changed DEX kernels. [Detailed results](tuning-round2-vec4-comparison/results.md).
<!-- round2-vec4-comparison-end -->

<!-- round2-vec4-reconciliation-start -->
Second-round vec4 reconciliation completed for all 18,650 cases. 365 priority losses remain. 1 linked-binary changed-kernel slowdowns confirmed, including 1 explained by code placement. 0 source-attributable regressions remain. [Detailed reconciliation](tuning-round2-vec4-reconciliation/results.md).
<!-- round2-vec4-reconciliation-end -->
