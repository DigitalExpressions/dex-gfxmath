# Completed benchmark baseline

Branch `gfxmath-tuning`. Slice 8 reconciles the five full timing slices at the recorded GfxMath and VCL revisions. The baseline contains **27,844** case/profile results with **1,494,720** archived timing pairs. The five performance tables are in [benchmark-results.md](benchmark-results.md), and the combined machine-readable results are in [baseline-summary.csv](baseline-review/baseline-summary.csv).

## Final results

| Group | Instruction set | GfxMath wins | MagnumMath wins | Ties | Inconclusive | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| vec2 | SSE2 | 402 | 150 | 327 | 43 | 922 |
| vec2 | AVX2 | 502 | 114 | 240 | 66 | 922 |
| vec3 | SSE2 | 893 | 834 | 1,120 | 204 | 3,051 |
| vec3 | AVX2 | 1,104 | 929 | 862 | 156 | 3,051 |
| vec4 | SSE2 | 3,378 | 2,705 | 2,521 | 721 | 9,325 |
| vec4 | AVX2 | 4,945 | 1,240 | 1,983 | 1,157 | 9,325 |
| Matrix | SSE2 | 251 | 59 | 18 | 26 | 354 |
| Matrix | AVX2 | 269 | 43 | 14 | 28 | 354 |
| Quaternion | SSE2 | 76 | 144 | 37 | 13 | 270 |
| Quaternion | AVX2 | 97 | 138 | 18 | 17 | 270 |
| **All groups** | **SSE2** | **5,000** | **3,892** | **4,023** | **1,007** | **13,922** |
| **All groups** | **AVX2** | **6,917** | **2,464** | **3,117** | **1,424** | **13,922** |
| **All groups** | **Both** | **11,917** | **6,356** | **7,140** | **2,431** | **27,844** |

All counts represent timed variants, including separate precisions, layouts, lane widths, index permutations, and workload shapes. The large swizzle/index inventory contributes many rows. The [full case data](baseline-review/baseline-summary.csv) gives time and uncertainty for each comparison.

### Workload breakdown

| Instruction set | Workload | GfxMath wins | MagnumMath wins | Ties | Inconclusive |
| --- | --- | ---: | ---: | ---: | ---: |
| SSE2 | Cached scalar or single result | 536 | 508 | 2,708 | 300 |
| SSE2 | Cached independent-lane batch | 4,275 | 3,176 | 797 | 616 |
| SSE2 | Dependent single result | 145 | 143 | 503 | 11 |
| SSE2 | Large scalar or single result | 29 | 60 | 13 | 76 |
| SSE2 | Large independent-lane batch | 15 | 5 | 2 | 4 |
| AVX2 | Cached scalar or single result | 655 | 1,101 | 1,737 | 559 |
| AVX2 | Cached independent-lane batch | 6,049 | 1,165 | 865 | 785 |
| AVX2 | Dependent single result | 152 | 139 | 508 | 3 |
| AVX2 | Large scalar or single result | 39 | 59 | 7 | 73 |
| AVX2 | Large independent-lane batch | 22 | 0 | 0 | 4 |

## Inventory reconciliation

| Group | Matched declarations | Unmatched declarations | Metadata | Typed cases | Workloads per profile |
| --- | ---: | ---: | ---: | ---: | ---: |
| vec2 | 89 | 24 | 2 | 784 | 922 |
| vec3 | 206 | 32 | 2 | 2,583 | 3,051 |
| vec4 | 783 | 46 | 2 | 9,167 | 9,325 |
| Matrix | 57 | 2 | 1 | 182 | 354 |
| Quaternion | 18 | 0 | 0 | 200 | 270 |

All 1,153 matched declarations have typed cases validated and timed on both instruction sets. The 104 unmatched declarations retain their reasons in the inventory, as do the 7 metadata entries. Shared aliases and template instantiations map to the corresponding source line and case expansion. The baseline review recomputed the original statistics from their archived paired samples, checked the exact case sets and both profile correctness logs, and verified the recorded source hashes and revisions. [Inventory coverage](baseline-review/inventory-coverage.csv) / [Original inventory](benchmark-inventory.csv)

### Numeric contracts

The timing tables use the equivalent-output domains tested in the earlier slices. Vec3 rows distinguish packed, padded, and legacy storage. Vec4 cross products compare XYZ, and dot products and ordinary norms include W. Matrix rows preserve multiplication order, output W conventions, and the supported orthogonal-affine inverse domain. Quaternion rows distinguish unit from general rotation and compare shortest-path SLERP up to orientation sign.

The quaternion contract probes recorded 12 double SLERP disagreements per profile around GfxMath's 0.9995 linear-interpolation cutoff. The largest sign-aligned component difference was about 4.29e-7 under a 3e-13 double tolerance. The corresponding float cutoff cases passed their tolerance. The double cutoff discrepancy remains a numeric-contract finding with raw probe evidence, while the timed double SLERP rows cover equivalent domains. [SSE2 probes](quat-data/sse2-contracts.csv) / [AVX2 probes](quat-data/avx2-contracts.csv)

## Fresh retest of inconclusive cases

All 2,442 rows remaining inconclusive after their original retries were repeated in two additional fresh processes of 16 paired samples each. The 1,416,576 prior timing pairs were preserved, and 78,144 new pairs were added. The final classifications apply the same 3% band, 95% paired-median sign interval, and process-median agreement rule as the earlier slices to the combined samples. Cases with conflicting process classifications remain inconclusive.

| Group | Repeated rows | Resolved to a win or tie | Final inconclusive | Fresh-only decisive |
| --- | ---: | ---: | ---: | ---: |
| vec2 | 109 | 0 | 109 | 31 |
| vec3 | 369 | 9 | 360 | 189 |
| vec4 | 1,880 | 2 | 1,878 | 920 |
| Matrix | 54 | 0 | 54 | 13 |
| Quaternion | 30 | 0 | 30 | 8 |
| **All groups** | **2,442** | **11** | **2,431** | **1,161** |

Fresh-only decisive counts describe the two new process rounds using the same rules. They provide a diagnostic for repeatability. The combined classification is authoritative for the result table. [Retest case IDs](baseline-review/retest-cases.json) / [Review build and timing environment](baseline-review/retest-environment.json)

The per-group calibration targets remain 0.70 ms for vec2, matrices, and quaternions, 0.35 ms for vec3, and 0.22 ms for vec4. Each timed pair retains its matching fixture, input precision, layout, and instruction profile. Logical CPU 4 and the original FMA-disabled compiler flags are retained. The vec2 executable was rebuilt from the recorded sources and byte-identical expansion.

## Generated-code review and tuning evidence

The review inspected 54,872 named timed kernels. 0 static assembly audit summaries differ from the original records. The review rechecked the prescribed ISA restrictions and recorded selected-loop packed width, arithmetic, stack operands, rearrangements, static call counts, and detected math/memory call symbols. The compiled kernels use the requested ISA, and external scalar math calls use the installed runtime. Static loop instruction counts can represent different unroll factors and should be interpreted with the full loop and measured times. In 41 material rows the selected normalized loop instructions match, and in 14 material rows the complete normalized kernel instruction sequences match. These comparisons retain their measured classifications and flag the need to examine alignment, code placement, and adapter effects when attributing a lead.

The material-lead evidence includes 16,095 conclusive rows with a median lead of at least 1.15x. This reporting cutoff focuses assembly inspection and leaves the 3% winner threshold unchanged. Each row links to the exact case and the benchmark assembly shard, using the named symbol for each library. It records plausible contributors, including where a direct-call control is needed to isolate a code-generation effect.

- [Complete material-lead evidence](baseline-review/material-leads.csv)
- [Kernel evidence](baseline-review/kernel-evidence.csv)
- [All 6,356 confirmed MagnumMath wins](baseline-review/tuning-candidates.csv), ordered by relative lead with the absolute gap in ns per result.
- [Grouped tuning candidates](baseline-review/candidate-groups.csv), ordered by the maximum absolute gap within each operation, layout class, profile, and workload group.

### Representative MagnumMath leads

| Group | ISA | Case | GfxMath / Magnum (ns/result) | Lead | Evidence and likely cause |
| --- | --- | --- | ---: | ---: | --- |
| vec2 | SSE2 | floor (vec2d8, cached) | 19.751 / 2.397 | 8.24x | The VCL double-lane round-and-correct sequence on SSE2 is more expensive than the scalar floor calls. [Assembly](vec2-data/sse2-example-kernels.asm) |
| vec2 | AVX2 | yx() (vec2d8, cached) | 0.284 / 0.097 | 2.91x | The direct GfxMath swizzle control reproduces wide stack temporaries, while Magnum's interleaved points permit adjacent-pair moves. [Assembly](vec2-data/avx2-example-kernels.asm) |
| vec3 | SSE2 | sin (vec3d2, cached) | 63.411 / 7.404 | 8.56x | GfxMath enters VCL's packed sine with range reduction and rounding helpers. Magnum calls scalar sine. [Assembly](vec3-data/sse2-call-control.asm) |
| vec3 | AVX2 | operator+(vector) (vec3f, large) | 1.135 / 0.828 | 1.37x | The legacy result uses 48 MiB across two input and one output record arrays, compared with Magnum's 36 MiB. The packed variant reduces that footprint. [Assembly](vec3-data/avx2-example-kernels.asm) |
| vec4 | AVX2 | greaterThan (coordinate mask) (vec4f, cached) | 1.760 / 0.826 | 2.13x | The scalar GfxMath loop branches on coordinate bits. Magnum combines comparison and selection masks. The SIMD GfxMath counterpart leads. [Assembly](vec4-data/avx2-example-kernels.asm) |
| vec4 | SSE2 | sin (vec4d2, cached) | 83.040 / 10.393 | 7.99x | The VCL packed sine path incurs range reduction and rounding work. Magnum calls scalar sine for the four coordinates. [Assembly](vec4-data/sse2-example-kernels.asm) |
| Matrix | SSE2 | multiply (vec4 XYZW) (Matrix4d, dependent) | 12.058 / 3.797 | 3.18x | Part of the feedback is written to and reloaded from GfxMath's stack slots before the packed multiply. Magnum keeps its X chain in scalar registers. [Assembly](matrix-data/sse2-kernels.asm) |
| Matrix | AVX2 | rotation (vec3) (Matrix4f, cached) | 7.928 / 6.257 | 1.27x | GfxMath normalizes the supplied axis internally, including square root and division. The Magnum call uses the prepared unit axis. [Assembly](matrix-data/avx2-kernels.asm) |
| Quaternion | AVX2 | rotate (unit quaternion, XYZ) (Quatf, cached) | 2.709 / 0.939 | 2.88x | The dot/cross formula and 128-bit GfxMath coordinate path incur different arithmetic and layout costs from Magnum's double-cross loop with cross-point vectorization. [Assembly](quat-data/avx2-kernels.asm) |
| Quaternion | AVX2 | slerp (static, positive dot) (Quatf8, cached) | 22.675 / 12.169 | 1.86x | The GfxMath packed implementation extracts each lane, performs scalar SLERP with final normalization, and reinserts each output. [Assembly](quat-data/avx2-kernels.asm) |

### Representative GfxMath leads

| Group | ISA | Case | GfxMath / Magnum (ns/result) | Lead | Evidence and likely cause |
| --- | --- | --- | ---: | ---: | --- |
| vec2 | AVX2 | dot (vec2f8, cached) | 0.049 / 0.258 | 5.25x | GfxMath consumes independent X and Y coordinates using packed 256-bit multiply/add. Magnum rearranges interleaved input points. [Assembly](vec2-data/avx2-example-kernels.asm) |
| vec3 | AVX2 | mod (vec3f8, cached) | 0.208 / 13.850 | 66.47x | The bounded-input GfxMath remainder formula uses packed arithmetic and truncation. Magnum calls scalar fmod per coordinate. [Assembly](vec3-data/avx2-example-kernels.asm) |
| vec4 | AVX2 | dot (vec4f8, cached) | 0.159 / 0.737 | 4.63x | The GfxMath loop uses four packed multiplies and three packed adds for eight XYZW dots. Magnum emits scalar arithmetic for eight points. [Assembly](vec4-data/avx2-example-kernels.asm) |
| Matrix | SSE2 | inversed (orthogonal scaled affine) (Matrix4f, cached) | 2.016 / 22.839 | 11.33x | The orthogonal-affine GfxMath specialization transposes the basis and uses reciprocal squared column lengths. Magnum computes a general adjugate/determinant inverse in the matched domain. [Assembly](matrix-data/sse2-kernels.asm) |
| Quaternion | AVX2 | operator* (nonunit rotation, XYZ) (Quatf8, cached) | 0.569 / 4.442 | 7.80x | GfxMath works directly on separate packed coordinate vectors for the quaternion-vector product and inverse. Magnum processes interleaved scalar records. [Assembly](quat-data/avx2-kernels.asm) |

### Largest absolute gaps by operation

| Group | ISA | Operation and type | Workload | GfxMath / Magnum (ns/result) | Gap (ns/result) |
| --- | --- | --- | --- | ---: | ---: |
| vec4 | SSE2 | pow(scalar exponent) (vec4d2) | cached | 196.606 / 32.436 | 164.171 |
| vec4 | SSE2 | pow(coordinate exponents) (vec4d2) | cached | 177.319 / 32.578 | 144.741 |
| vec3 | SSE2 | pow(scalar exponent) (vec3d2) | cached | 133.105 / 24.864 | 108.241 |
| vec3 | SSE2 | pow(coordinate exponents) (vec3d2) | cached | 133.154 / 25.017 | 108.137 |
| vec2 | SSE2 | pow(scalar exponent) (vec2d2) | cached | 92.118 / 16.521 | 75.597 |
| vec4 | SSE2 | cos (vec4d2) | cached | 84.310 / 10.010 | 74.300 |
| vec2 | SSE2 | pow(coordinate exponents) (vec2d2) | cached | 90.179 / 16.518 | 73.661 |
| vec4 | SSE2 | sin (vec4d2) | cached | 83.040 / 10.393 | 72.647 |
| vec3 | SSE2 | cos (vec3d2) | cached | 63.729 / 7.665 | 56.063 |
| vec3 | SSE2 | sin (vec3d2) | cached | 63.411 / 7.404 | 56.008 |

SSE2 double-lane powers have the largest absolute gaps in this review. The dependency's `pow_template_d` uses a rational logarithm approximation, compensated exponent reduction and rounding, followed by a high-order exponential approximation. MagnumMath calls scalar `pow` for each coordinate. The extra math and SSE2 rounding path are important factors for the measured bounded-input power cases. The candidate CSV links each measured kernel to its assembly shard for investigation.

## Tuning inputs

The candidate files retain each definitive GfxMath loss and the corresponding function, source line, ISA, precision, layout, workload, exact calls, timing interval, and generated-code observations. Rows with large relative gains on very small absolute times can be inspected alongside higher-cost operations. Inconclusive rows and the double SLERP contract discrepancy retain their separate evidence for later verification.

The [tuning slices](tuning-slices.md) use this baseline for candidate selection, correctness checks, and measurement of changes.

## Reproduction and files

The original slice summaries, raw rounds, prior retries, source fingerprints, and correctness/assembly records remain in their corresponding data directories. The review summaries include both the original and final values. Every reviewed row records its fresh-only interval and the files containing its new raw pairs. Representative assembly excerpts are in the review's assembly directory.

Run from the repository root after building the five harnesses with their recorded scripts.

```powershell
python -B work/benchmark/review-baseline.py retest
python -B work/benchmark/review-baseline.py finalize
python -B work/benchmark/publish-baseline-review.py
```
