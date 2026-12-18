### Slice 6 full comparison

The case expansion covers 57 matched `Matrix4` inventory entries, 66 callable variants, and 182 typed cases. The matrix scalar types are `Matrix4f` and `Matrix4d`. Point rows identify the applicable legacy, packed, padded, XYZW, and four-lane input types. Mixed-precision transforms have distinct type labels and include conversion to matrix precision and back to point precision in both measured calls. Matrix operations observe all 16 entries in column order. [API inventory](../benchmark-inventory.md) / [Exact calls, feedback paths, and contracts](expansion.csv)

- Matrix multiplication uses column vectors and applies the right operand first. Constructors, absolute setters, and relative transformations have their own rows. `getScale` measures extraction of the XYZ diagonal.
- Affine `transformPoint` compares equivalent XYZ results even though Magnum's implementation performs a homogeneous divide. Cartesian point transformation is measured on affine and projective matrices with finite nonzero output W. The vec4 point overload forces input W to one and observes the documented output component count. Direction transforms force input W to zero. A separate non-inlined probe verifies four independent directions with zero and nonzero translation in all four matrix/point precision combinations. All 32 probe results per profile are equivalent. [SSE2 direction checks](sse2-contracts.csv) / [AVX2 direction checks](avx2-contracts.csv)
- Axis rotations receive normalized axes, with negated MagnumMath angles for the historical GfxMath sign convention. Euler extraction uses proper rotations away from gimbal lock and converts the angle convention. Direction alignment uses bounded unit axes with source and target in the required order.
- Rigid inverse comparisons use proper orthonormal affine bases. Scaled inverse comparisons use nonsingular affine matrices with orthogonal nonzero scaled columns, including a negative scale in the edge checks. The independent inverse oracle uses double-precision Gauss-Jordan elimination with pivoting. MagnumMath's general inverse supplies equivalent results within this domain.

Each profile has 182 cached cases, 112 dependent scalar cases, and 60 large-array cases. Cached loops use 1,024 results, with four results per batch record and one matrix per record. Large loops use 262,144 records, yielding 1,048,576 points for the four-lane cases. These matrix records have larger strides than individual vectors. The captured byte counts describe the actual allocated input and output records. Dependent rows add 1/64 of the previous result to the next input's selected component or angle, with one final store. The exact feedback path is in the expansion and summary. Inverse chains perturb translation X so the basis remains within the supported domain.

The comparison uses clang-cl 20.1.8 on logical CPU 4 of a Ryzen 9 7950X, with FMA disabled on both profiles. All 708 case/profile combinations passed the independent reference checks and 588 timed kernels per profile passed the ISA audit. The primary runs collected 48 paired samples per case across three fresh processes, with a calibration target of 0.70 ms per timed side. The 57 initially inconclusive rows received another 32 pairs across two fresh processes, for 35,808 timing pairs in total. Winner uses the 95% paired median interval and the 3% band, with persistent disagreement across process rounds marked inconclusive. The displayed lead is the larger median divided by the smaller. [Environment and flags](environment.json) / [Assembly audit](assembly-summary.csv) / [SSE2 checks](sse2-check.csv.gz) / [AVX2 checks](avx2-check.csv.gz)

The summary includes case IDs, exact calls, per-process ratios, working-set bytes, component contracts, and raw sample filenames. [Detailed measurements](summary.csv) / [SSE2 first timing round](sse2-round-1.csv.gz) / [AVX2 first timing round](avx2-round-1.csv.gz) / [Retest case IDs](retry-cases.json)

SSE2 recorded 251 GfxMath wins, 59 MagnumMath wins, 18 ties, and 26 inconclusive results. AVX2 recorded 269 GfxMath wins, 43 MagnumMath wins, 14 ties, and 28 inconclusive results. [Detailed measurements](summary.csv)

- **Orthogonal scaled affine inverse.** GfxMath leads cached float `inversed()` by 11.33x on SSE2 and 6.80x on AVX2. GfxMath transposes the basis, multiplies by reciprocal squared column lengths, and computes the inverse translation. MagnumMath computes the general matrix adjugate divided by the determinant. This lead applies to the shared nonsingular orthogonal affine domain. [SSE2 kernels](sse2-kernels.asm) / [AVX2 kernels](avx2-kernels.asm)
- **Matrix multiplication and scale.** AVX2 cached float matrix multiplication favors GfxMath by 4.27x. On the 48 MiB large-array workload the lead is 2.00x. AVX2 cached float `thenScale(vec3)` favors GfxMath by 11.23x. The GfxMath loop inlines column operations, while the MagnumMath loop constructs a scaling matrix and calls the generic matrix multiplication implementation. [AVX2 kernels](avx2-kernels.asm) / [Detailed measurements](summary.csv)
- **Dependent double matrix-vector multiply.** MagnumMath leads the SSE2 dependent `Matrix4d::multiply(vec4d)` by 3.18x, while GfxMath leads its cached throughput by 1.57x. The GfxMath SSE2 dependent loop writes part of the feedback value to the stack and reloads a packed pair. The MagnumMath loop keeps the X dependency in scalar registers. With native 256-bit double columns, the AVX2 dependent row favors GfxMath by 1.10x. [SSE2 kernels](sse2-kernels.asm) / [AVX2 kernels](avx2-kernels.asm)
- **Axis rotation.** MagnumMath leads cached float `rotation(angle,vec3)` by 1.34x on SSE2 and 1.27x on AVX2. The unit-axis precondition permits MagnumMath to use the supplied axis directly. The GfxMath kernel performs its internal normalization and emits extra square-root and divide instructions. Both kernels call the scalar sine and cosine functions. [SSE2 kernels](sse2-kernels.asm) / [AVX2 kernels](avx2-kernels.asm)
- **Four-point transforms.** GfxMath leads the AVX2 float projective Cartesian batch by 2.90x and the affine direction batch by 3.33x. GfxMath uses packed arithmetic and gathers four XYZ outputs from the batch. The MagnumMath adapters apply the corresponding scalar point or direction function four times. Each of these rows uses a 40 KiB input/output working set on both sides. [AVX2 kernels](avx2-kernels.asm)

Reproduce from the repository root with these commands.

```powershell
python -B work/benchmark/matrix-cases.py
powershell -NoProfile -ExecutionPolicy Bypass -File work/benchmark/build-matrix.ps1 sse2
powershell -NoProfile -ExecutionPolicy Bypass -File work/benchmark/build-matrix.ps1 avx2
work/matrix-build/sse2/matrix.exe --contracts
work/matrix-build/avx2/matrix.exe --contracts
python -B work/benchmark/run-matrix.py
python -B work/benchmark/report-matrix.py
python -B work/benchmark/run-matrix.py --retry
python -B work/benchmark/report-matrix.py --publish
```
