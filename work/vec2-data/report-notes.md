### Slice 3 full comparison

All 89 matched `vec2` inventory entries are accounted for. The [case expansion](vec2-data/expansion.csv) records the source lines and exact expressions for 101 callable variants, including index permutations and scalar operand forms. Template and specialized `sign` and `step` declarations that resolve to the same call share a case. The tests cover scalar `vec2f` and `vec2d`, float blocks of 4, 8, and 16 lanes, and double blocks of 2, 4, and 8 lanes. MagnumMath processes the equivalent number of scalar points for each dex block. [API inventory](benchmark-inventory.md)

There are 922 workloads per profile. Each of the 784 typed variants has a cached throughput result. There are also 112 dependent scalar cases and 26 large scalar cases per profile. Cached and dependent tests use 1,024 points, and large tests use 1,048,576. Dot feeds the previous result into X with a weight of 1/8, as in the pilot. Other dependent cases use a weight of 1/64 to keep input values bounded. Packed input preparation is outside timing. Block-based comparisons include input reads and completed output writes in both libraries' native layouts. Lane extraction and insertion are reported per selected lane or update.

SSE2 and AVX2 both ran with FMA disabled on logical CPU 4 of a Ryzen 9 7950X using clang-cl 20.1.8. Both profiles passed correctness checks on all 922 cases. The primary run used 48 paired samples per case across three fresh processes. The 116 inconclusive rows received another 32 samples over two fresh processes. Winner uses the 95% paired median interval and the 3% band, with persistent disagreement across process rounds marked inconclusive. The displayed lead is the larger median divided by the smaller. [Summary, variability, and footprints](vec2-data/summary.csv) / [SSE2 raw round 1](vec2-data/sse2-round-1.csv.gz) / [AVX2 raw round 1](vec2-data/avx2-round-1.csv.gz) / [Build flags and source fingerprints](vec2-data/environment.json)

GfxMath won **904**, MagnumMath won **264**, **567** tied, and **109** remained inconclusive. The scalar subset was closer, with **164** GfxMath wins, **54** MagnumMath wins, **393** ties, and **57** inconclusive results. SIMD results compare different native layouts and should be read alongside the scalar results.

- **AVX2 `vec2f8` dot** ran at 0.049 / 0.258 ns per point. GfxMath consumed packed X and Y coordinates with 256-bit multiply and add. MagnumMath's loop had to rearrange interleaved points. [AVX2 kernels](vec2-data/avx2-example-kernels.asm)
- **SSE2 `vec2d8` floor** ran at 19.751 / 2.397 ns per point. The dex path reaches VCL's emulated double-lane round-and-correct sequence. MagnumMath calls scalar `floor` directly for each coordinate. On AVX2 both paths emit hardware rounding and the measured result is inconclusive. [SSE2 kernels](vec2-data/sse2-example-kernels.asm) / [Assembly audit](vec2-data/assembly-summary.csv)
- **AVX2 `vec2d8::yx()`** ran at 0.284 / 0.097 ns per point. The dex loop stages the two wide coordinate objects through stack slots. A direct `b[i] = a[i].yx()` control reproduced the stack traffic. MagnumMath's interleaved records allow an adjacent-pair permutation followed by stores. [AVX2 kernels and direct control](vec2-data/avx2-example-kernels.asm)
- **Scalar `vec2f` dot** changes outcome with workload. On SSE2, MagnumMath leads the cached loop at 0.369 / 0.309 ns per point, while GfxMath leads the dependent chain at 2.560 / 2.726 ns per point. The cached loops are separately vectorized and their instructions differ from the feedback loops. [SSE2 kernels](vec2-data/sse2-example-kernels.asm)

The first raw file for each row is listed in the summary CSV. Subsequent rounds and retries use the same case ID. The assembly audit checked 1,792 timed kernels per profile. [SSE2 correctness](vec2-data/sse2-check.csv.gz) / [AVX2 correctness](vec2-data/avx2-check.csv.gz) / [Retry case IDs](vec2-data/retry-cases.json)

To reproduce this slice, run the following from the repository root.

```powershell
python -B work/benchmark/vec2-cases.py
powershell -NoProfile -ExecutionPolicy Bypass -File work/benchmark/build-vec2.ps1 -Isa sse2
powershell -NoProfile -ExecutionPolicy Bypass -File work/benchmark/build-vec2.ps1 -Isa avx2
python -B work/benchmark/run-vec2.py
python -B work/benchmark/report-vec2.py
python -B work/benchmark/run-vec2.py --retry
python -B work/benchmark/report-vec2.py --publish
```
