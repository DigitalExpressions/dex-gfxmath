# Benchmark slice 1 · API inventory

The [case inventory](benchmark-inventory.csv) maps the public dex operations in all five benchmark groups to the supplied MagnumMath API. Each row identifies the dex declaration and source line, candidate types, precision, ISA, exact Magnum call or adapter, and the contract to use when benchmarking. The source inputs are [GfxMath.h](../Source/GfxMath.h) at `f63a5f2` and the [MagnumMath header](Magnum/MagnumMath.hpp) committed in `3a693a4`.

## Coverage

| Group | Direct | With adapter | Restricted domain | No match | Compile-time or uninitialized storage | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vec2` | 54 | 26 | 9 | 24 | 2 | 115 |
| `vec3` | 166 | 33 | 7 | 32 | 2 | 240 |
| `vec4` | 724 | 47 | 12 | 46 | 2 | 831 |
| Matrix | 33 | 7 | 17 | 2 | 1 | 60 |
| Quaternion | 7 | 2 | 9 | 0 | 0 | 18 |
| **Total** | **984** | **115** | **54** | **104** | **7** | **1,264** |

These are inventory rows, including overloads and 772 named swizzles, before expansion into executable cases. The SSE2 and AVX2 declaration lists match. Each matched scalar float and double case expands across both ISA profiles where its overload is supported. Preserve the distinctions in the CSV.

- **Match** uses the named Magnum operation for the same result.
- **Adapter** spells out the representation conversion or composition of public Magnum operations. Include work required to produce the common output.
- **Restricted** has a common benchmark domain with explicit preconditions or tolerance. Record the domain and any adapter in the case description.
- **No match** records the missing or different contract. **Metadata** identifies queries folded at compile time or construction that leaves no defined numerical result.

`mm` denotes `Magnum::Math`. `M` means the matching Magnum vector or matrix type, `Q` is the Magnum quaternion, and `V3` and `V4` are Magnum vectors of the specified precision. `D` is the dex type. Calls written as coordinate maps apply the named Magnum scalar operation to every coordinate.

## Case expansion and contracts

| Group | Candidate expansion and comparison details |
| --- | --- |
| `vec2` | Compare `vec2f` and `vec2d` with Magnum `Vector2<float>` and `Vector2<double>`. Include applicable vector and scalar operands, mutating operators, and named swizzles. |
| `vec3` | Record separate float results for `vec3f`, `vec3fpc`, and `vec3fpd` against Magnum `Vector3<float>`. Record separate double results for `vec3d`, `vec3dpc`, and `vec3dpd` against `Vector3<double>`. Label mixed-layout cases and preserve the dex result layout. Each packed point stores three scalars, while a padded point stores four slots with only XYZ participating in the math. |
| `vec4` | Compare `vec4f` and `vec4d` against the matching Magnum `Vector4`. Dot, norms, and distance include W. Cross product uses XYZ, so compare only those three outputs. Derive swizzle order from the dex function body, including color aliases. |
| Matrix | Compare `Matrix4f` and `Matrix4d` against matching Magnum `Matrix4`. Use the same column order and multiplication direction. Reverse the angle for dex's matrix-rotation convention. Match rigid inversion with rigid inversion. Compare scaled orthogonal affine inverses only within the supported dex domain. Keep affine point transforms separate from perspective-divided transforms. |
| Quaternion | Compare `Quatf` and `Quatd` against matching Magnum `Quaternion`. W is the scalar part. Keep unit rotation separate from non-unit transformation. Use shortest-path slerp for unit orientations and validate up to a common quaternion sign. |

For supported native SIMD overloads, preserve the number of independent points and identify the lane width. The Magnum counterpart uses that many independent scalar points. Record layout and any packing, conversion, or output restoration with the case. Verify overload instantiation for each chosen width during harness construction.

Exact dex equality has no like-for-like Magnum function because Magnum floating equality uses an epsilon. Normalization with dex's added epsilon, `sign`, and scalar-left division require the shared domain described in the CSV. Magnum's scalar trigonometric functions can be applied per coordinate as labeled adapters. The CSV also records unmatched numeric hashes, random generators, approximate square root, and partial transfers.

## Validation and timing status

Clang extracted the same public declarations for SSE2 and AVX2 with FMA disabled. The checks exercised every named swizzle across the applicable scalar types and layouts, plus representative arithmetic, comparison, reduction, interpolation, transform, and rotation pairs. Each profile passed **7,082 component checks with zero failures**. These checks spot-check the map before the benchmark pilot. [Declaration extraction](inventory-build/dump.ps1) · [Inventory generation](inventory-build/map_api.py) · [Pair checks](inventory-build/validate.cpp)

To reproduce the inventory and checks from the repository root, run the extraction for both profiles and then generate the inventory and swizzle checks.

```powershell
foreach ($isa in 'sse2', 'avx2') {
    powershell -NoProfile -ExecutionPolicy Bypass -File work/inventory-build/dump.ps1 dex $isa
    python -B work/inventory-build/extract.py dex $isa
}
python -B work/inventory-build/map_api.py
python -B work/inventory-build/swizzle_checks.py
powershell -NoProfile -ExecutionPolicy Bypass -File work/inventory-build/validate.ps1
```

The next benchmark slice uses this CSV to choose its correctness and timing pilots. The five performance tables are in [benchmark-results.md](benchmark-results.md).
