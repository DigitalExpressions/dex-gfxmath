# Benchmark slices

The [benchmark instructions](bench-tuning-instructions.md) define the scope, profiles, and result format. Use the existing GfxMath and MagnumMath implementations for this baseline. Record the five tables in [`work/benchmark-results.md`](benchmark-results.md). Keep the case inventory, harness, builds, and raw samples under `work/`.

| Slice | Work | Complete when |
| --- | --- | --- |
| 1. Map the APIs | Inventory public operations in all five groups. Record the exact dex and MagnumMath calls, precision, layout, preconditions, and expected output. Record why a dex operation has no usable match. | Each dex operation has a matched case or a documented reason for exclusion. |
| 2. Verify the harness | Build SSE2 and AVX2 with FMA disabled. Pilot a representative case from each group, including legacy, packed, and padded `vec3`. Exercise dependent latency and independent throughput where applicable. | Correctness checks pass, the generated code matches the intended profiles, and raw paired samples produce the requested table format and winner classifications. |
| 3. Benchmark `vec2` | Measure the matched `vec2` operations on both profiles and in each matched precision. | The `vec2` table links each timing to its case and raw samples. |
| 4. Benchmark `vec3` | Measure the matched operations for legacy `vec3f` and `vec3d`, packed `vec3fpc` and `vec3dpc`, and padded `vec3fpd` and `vec3dpd`. Keep layouts in separate rows. | The `vec3` table identifies each layout, precision, and workload. Cached and larger array cases show the impact of working-set size where relevant. |
| 5. Benchmark `vec4` | Measure the matched `vec4` operations in each matched precision. Verify which components participate in each operation. | The `vec4` table identifies the tested component contract and links to the samples. |
| 6. Benchmark matrices | Measure the matched matrix operations. Verify transform conventions, multiplication order, and any restrictions on the input matrices. | The matrix table includes only cases with equivalent results and documents any conversion used. |
| 7. Benchmark quaternions | Measure the matched quaternion operations. Record orientation conventions and distinguish operations that require unit quaternions. | The quaternion table identifies the numeric contract and reports both latency and throughput where applicable. |
| 8. Review the baseline | Reconcile the five tables with the inventory. Repeat unstable cases and inspect generated code for material leads. | The five tables use the agreed columns and thresholds. The report links to raw data and records plausible causes of material leads for [tuning](tuning-slices.md). |

For each timing slice, verify correctness first and use the same test data for the two libraries. Label latency, throughput, precision, and layout in the function column as applicable. Report conversion costs separately where a caller would incur them.
