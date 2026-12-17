# Tuning slices

Use the completed [benchmark baseline](bench-slices.md) and the separate tuning instructions to select actual tuning work. The slices below describe how to investigate and measure each candidate. The baseline will determine which functions enter the queue.

| Slice | Work | Complete when |
| --- | --- | --- |
| 1. Select a target | Use the baseline to identify a repeatable GfxMath loss. Record the exact case, ISA, precision, layout, and whether it is a latency or throughput loss. | The target has a measured gap, a known baseline, and a stated numeric contract. |
| 2. Diagnose the gap | Compare the matched calls and generated code. Check costs such as instruction count, dependency chains, scalar work, SIMD width, and memory traffic. | There is a specific change to test and evidence connecting it to the gap. |
| 3. Prototype and verify | Keep the trial under `work/`. Compare it with the original dex call on reference inputs and relevant edge cases. | The trial satisfies the operation's contract and can be timed through the intended call shape. |
| 4. Measure the trial | Compare original dex, trial dex, and MagnumMath using the baseline cases and profiles. Check dependent points and independent batches where both apply, plus related cases that use the same implementation. | The report gives the timings and classifications under the [benchmark methodology](bench-tuning-instructions.md), including any regressions. |
| 5. Apply and verify an accepted change | Put the approved implementation in `Source/GfxMath.h` as directed by the tuning instructions. Rerun correctness checks and timings through the changed public code. | The comparison links to the new samples and preserves the original measurements for reference. |

Repeat these slices for each selected target. Keep the trial code, measurements, and rationale under `work/` so later slices can distinguish measured gains from ideas still under evaluation.
