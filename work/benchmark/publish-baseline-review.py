import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from runpy import run_path
from statistics import median

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
OUT=WORK/"baseline-review"
core=run_path(str(HERE/"review-baseline.py"))
read=core["read"]
write=core["write"]
GROUPS=core["GROUPS"]
HEADINGS=core["HEADINGS"]
PROFILES=core["PROFILES"]
MATERIAL=core["MATERIAL"]
TITLE="| Instr set | Function | GfxMath vs Magnum | Perf lead | Winner |"
WINNERS=("GfxMath","MagnumMath","Tie","Inconclusive")


def counts(rows):
    c=Counter(row["winner"] for row in rows)
    return [c[key] for key in WINNERS]


def count_table(rows):
    lines=["| Group | Instruction set | GfxMath wins | MagnumMath wins | Ties | Inconclusive | Total |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for group in GROUPS:
        for isa in PROFILES:
            subset=[r for r in rows if r["group"]==group and r["isa"]==isa]
            lines.append(f"| {HEADINGS[group]} | {isa} | "+" | ".join(f"{n:,}" for n in (*counts(subset),len(subset)))+" |")
    for isa in PROFILES:
        subset=[r for r in rows if r["isa"]==isa]
        lines.append(f"| **All groups** | **{isa}** | "+" | ".join(f"**{n:,}**" for n in (*counts(subset),len(subset)))+" |")
    lines.append("| **All groups** | **Both** | "+" | ".join(f"**{n:,}**" for n in (*counts(rows),len(rows)))+" |")
    return "\n".join(lines)


def scope_table(rows,coverage):
    lines=["| Group | Matched declarations | Unmatched declarations | Metadata | Typed cases | Workloads per profile |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for group in GROUPS:
        inv=[r for r in coverage if r["benchmark_group"]==group]
        matches=sum(r["status"] in core["MATCHED"] for r in inv)
        unmatched=sum(r["status"]=="No match" for r in inv)
        metadata=sum(r["status"]=="Metadata" for r in inv)
        subset=[r for r in rows if r["group"]==group and r["isa"]=="SSE2"]
        typed=sum(r["workload"]=="cached" for r in subset)
        lines.append(f"| {HEADINGS[group]} | {matches:,} | {unmatched:,} | {metadata:,} | {typed:,} | {len(subset):,} |")
    return "\n".join(lines)


def workload_table(rows):
    lines=["| Instruction set | Workload | GfxMath wins | MagnumMath wins | Ties | Inconclusive |",
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    for isa in PROFILES:
        for name,filter_fn in (
            ("Cached scalar or single result",lambda r:r["workload"]=="cached" and r["lanes"]=="1"),
            ("Cached independent-lane batch",lambda r:r["workload"]=="cached" and r["lanes"]!="1"),
            ("Dependent single result",lambda r:r["workload"]=="dependent"),
            ("Large scalar or single result",lambda r:r["workload"]=="large" and r["lanes"]=="1"),
            ("Large independent-lane batch",lambda r:r["workload"]=="large" and r["lanes"]!="1"),
        ):
            subset=[r for r in rows if r["isa"]==isa and filter_fn(r)]
            lines.append(f"| {isa} | {name} | "+" | ".join(f"{n:,}" for n in counts(subset))+" |")
    return "\n".join(lines)


def candidate_groups(candidates):
    groups=defaultdict(list)
    for r in candidates:
        groups[r["group"],r["operation"],r["isa"],"scalar" if r["lanes"]=="1" else "SIMD",r["workload"]].append(r)
    result=[]
    for (group,op,isa,kind,workload),items in groups.items():
        worst=max(items,key=lambda r:float(r["perf_lead_x"]))
        expensive=max(items,key=lambda r:float(r["abs_gap_ns"]))
        result.append({"group":group,"operation":op,"isa":isa,"layout_class":kind,"workload":workload,
                       "loss_rows":len(items),"material_loss_rows":sum(r["material"]=="True" for r in items),
                       "maximum_lead_x":worst["perf_lead_x"],"maximum_lead_case":worst["case"],
                       "median_lead_x":f"{median(float(r['perf_lead_x']) for r in items):.6f}",
                       "maximum_gap_ns":expensive["abs_gap_ns"],"maximum_gap_case":expensive["case"]})
    result.sort(key=lambda r:(float(r["maximum_gap_ns"]),float(r["maximum_lead_x"])),reverse=True)
    write(OUT/"candidate-groups.csv",result)


def retest_table(rows):
    lines=["| Group | Repeated rows | Resolved to a win or tie | Final inconclusive | Fresh-only decisive |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for group in GROUPS:
        subset=[r for r in rows if r["group"]==group and int(r["review_pairs"])]
        resolved=sum(r["winner"]!="Inconclusive" for r in subset)
        fresh=sum(r["review_only_winner"]!="Inconclusive" for r in subset)
        lines.append(f"| {HEADINGS[group]} | {len(subset):,} | {resolved:,} | {len(subset)-resolved:,} | {fresh:,} |")
    subset=[r for r in rows if int(r["review_pairs"])]
    resolved=sum(r["winner"]!="Inconclusive" for r in subset)
    fresh=sum(r["review_only_winner"]!="Inconclusive" for r in subset)
    lines.append(f"| **All groups** | **{len(subset):,}** | **{resolved:,}** | **{len(subset)-resolved:,}** | **{fresh:,}** |")
    return "\n".join(lines)


def examples(rows):
    by_key={(r["group"],r["isa"],r["case"]):r for r in rows}
    pairs=[
        ("vec2","SSE2","floor_vec2d8_cached","The VCL double-lane round-and-correct sequence on SSE2 is more expensive than the scalar floor calls.","vec2-data/sse2-example-kernels.asm"),
        ("vec2","AVX2","swizzle_yx_vec2d8_cached","The direct GfxMath swizzle control reproduces wide stack temporaries, while Magnum's interleaved points permit adjacent-pair moves.","vec2-data/avx2-example-kernels.asm"),
        ("vec3","SSE2","sin_vec3d2_cached","GfxMath enters VCL's packed sine with range reduction and rounding helpers. Magnum calls scalar sine.","vec3-data/sse2-call-control.asm"),
        ("vec3","AVX2","add_vec3f_large","The legacy result uses 48 MiB across two input and one output record arrays, compared with Magnum's 36 MiB. The packed variant reduces that footprint.","vec3-data/avx2-example-kernels.asm"),
        ("vec4","AVX2","greaterThan_masked_vec4f_cached","The scalar GfxMath loop branches on coordinate bits. Magnum combines comparison and selection masks. The SIMD GfxMath counterpart leads.","vec4-data/avx2-example-kernels.asm"),
        ("vec4","SSE2","sin_vec4d2_cached","The VCL packed sine path incurs range reduction and rounding work. Magnum calls scalar sine for the four coordinates.","vec4-data/sse2-example-kernels.asm"),
        ("matrix","SSE2","multiply_vector_Matrix4d_dependent","Part of the feedback is written to and reloaded from GfxMath's stack slots before the packed multiply. Magnum keeps its X chain in scalar registers.","matrix-data/sse2-kernels.asm"),
        ("matrix","AVX2","rotation_vec3_Matrix4f_cached","GfxMath normalizes the supplied axis internally, including square root and division. The Magnum call uses the prepared unit axis.","matrix-data/avx2-kernels.asm"),
        ("quat","AVX2","rotate_Quatf_cached","The dot/cross formula and 128-bit GfxMath coordinate path incur different arithmetic and layout costs from Magnum's double-cross loop with cross-point vectorization.","quat-data/avx2-kernels.asm"),
        ("quat","AVX2","slerp_static_positive_Quatf8_cached","The GfxMath packed implementation extracts each lane, performs scalar SLERP with final normalization, and reinserts each output.","quat-data/avx2-kernels.asm"),
        ("vec2","AVX2","dot_vec2f8_cached","GfxMath consumes independent X and Y coordinates using packed 256-bit multiply/add. Magnum rearranges interleaved input points.","vec2-data/avx2-example-kernels.asm"),
        ("vec3","AVX2","mod_vec3f8_cached","The bounded-input GfxMath remainder formula uses packed arithmetic and truncation. Magnum calls scalar fmod per coordinate.","vec3-data/avx2-example-kernels.asm"),
        ("vec4","AVX2","dot_vec4f8_cached","The GfxMath loop uses four packed multiplies and three packed adds for eight XYZW dots. Magnum emits scalar arithmetic for eight points.","vec4-data/avx2-example-kernels.asm"),
        ("matrix","SSE2","inversed_Matrix4f_cached","The orthogonal-affine GfxMath specialization transposes the basis and uses reciprocal squared column lengths. Magnum computes a general adjugate/determinant inverse in the matched domain.","matrix-data/sse2-kernels.asm"),
        ("quat","AVX2","general_rotate_Quatf8_cached","GfxMath works directly on separate packed coordinate vectors for the quaternion-vector product and inverse. Magnum processes interleaved scalar records.","quat-data/avx2-kernels.asm"),
    ]
    blocks=[]
    for start,stop,title in ((0,10,"Representative MagnumMath leads"),(10,len(pairs),"Representative GfxMath leads")):
        lines=[f"### {title}", "",
               "| Group | ISA | Case | GfxMath / Magnum (ns/result) | Lead | Evidence and likely cause |",
               "| --- | --- | --- | ---: | ---: | --- |"]
        for group,isa,case,reason,link in pairs[start:stop]:
            r=by_key[group,isa,case]
            assert r["winner"]==("MagnumMath" if start==0 else "GfxMath"),(case,r["winner"])
            lines.append(f"| {HEADINGS[group]} | {isa} | {r['function']} ({r['dex_type']}, {r['workload']}) | "
                         f"{float(r['dex_ns']):.3f} / {float(r['magnum_ns']):.3f} | {float(r['perf_lead_x']):.2f}x | "
                         f"{reason} [Assembly]({link}) |")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def absolute_gap_table(candidates):
    best={}
    for r in candidates:
        key=(r["group"],r["operation"])
        if key not in best or float(r["abs_gap_ns"])>float(best[key]["abs_gap_ns"]):
            best[key]=r
    chosen=sorted(best.values(),key=lambda r:float(r["abs_gap_ns"]),reverse=True)[:10]
    lines=["| Group | ISA | Operation and type | Workload | GfxMath / Magnum (ns/result) | Gap (ns/result) |",
           "| --- | --- | --- | --- | ---: | ---: |"]
    for r in chosen:
        lines.append(f"| {HEADINGS[r['group']]} | {r['isa']} | {r['function']} ({r['dex_type']}) | {r['workload']} | "
                     f"{float(r['dex_ns']):.3f} / {float(r['magnum_ns']):.3f} | {float(r['abs_gap_ns']):.3f} |")
    return "\n".join(lines)


def build_review(rows,coverage,stats,candidates,leads):
    total=len(rows)
    review=stats["review_rows"]
    original_pairs=sum(int(r["original_sample_pairs"]) for r in rows)
    confirmed=counts(rows)
    mismatches=stats["kernel_audit_differences"]
    kernels=len(read(OUT/"kernel-evidence.csv"))
    identical_loops=sum(r["selected_loop_matches"]=="True" for r in leads)
    identical_kernels=sum(r["kernel_instruction_sequence_matches"]=="True" for r in leads)
    # Counts and source references are generated from the final review data.
    text=f"""# Completed benchmark baseline

Branch `gfxmath-tuning`. Slice 8 reconciles the five full timing slices at the recorded GfxMath and VCL revisions. The baseline contains **{total:,}** case/profile results with **{stats['timing_pairs']:,}** archived timing pairs. The five performance tables are in [benchmark-results.md](benchmark-results.md), and the combined machine-readable results are in [baseline-summary.csv](baseline-review/baseline-summary.csv).

## Final results

{count_table(rows)}

All counts represent timed variants, including separate precisions, layouts, lane widths, index permutations, and workload shapes. The large swizzle/index inventory contributes many rows. The [full case data](baseline-review/baseline-summary.csv) gives time and uncertainty for each comparison.

### Workload breakdown

{workload_table(rows)}

## Inventory reconciliation

{scope_table(rows,coverage)}

All {stats['matched']:,} matched declarations have typed cases validated and timed on both instruction sets. The {sum(r['status']=='No match' for r in coverage)} unmatched declarations retain their reasons in the inventory, as do the {sum(r['status']=='Metadata' for r in coverage)} metadata entries. Shared aliases and template instantiations map to the corresponding source line and case expansion. The baseline review recomputed the original statistics from their archived paired samples, checked the exact case sets and both profile correctness logs, and verified the recorded source hashes and revisions. [Inventory coverage](baseline-review/inventory-coverage.csv) / [Original inventory](benchmark-inventory.csv)

### Numeric contracts

The timing tables use the equivalent-output domains tested in the earlier slices. Vec3 rows distinguish packed, padded, and legacy storage. Vec4 cross products compare XYZ, and dot products and ordinary norms include W. Matrix rows preserve multiplication order, output W conventions, and the supported orthogonal-affine inverse domain. Quaternion rows distinguish unit from general rotation and compare shortest-path SLERP up to orientation sign.

The quaternion contract probes recorded 12 double SLERP disagreements per profile around GfxMath's 0.9995 linear-interpolation cutoff. The largest sign-aligned component difference was about 4.29e-7 under a 3e-13 double tolerance. The corresponding float cutoff cases passed their tolerance. The double cutoff discrepancy remains a numeric-contract finding with raw probe evidence, while the timed double SLERP rows cover equivalent domains. [SSE2 probes](quat-data/sse2-contracts.csv) / [AVX2 probes](quat-data/avx2-contracts.csv)

## Fresh retest of inconclusive cases

All {review:,} rows remaining inconclusive after their original retries were repeated in two additional fresh processes of 16 paired samples each. The {original_pairs:,} prior timing pairs were preserved, and {review*32:,} new pairs were added. The final classifications apply the same 3% band, 95% paired-median sign interval, and process-median agreement rule as the earlier slices to the combined samples. Cases with conflicting process classifications remain inconclusive.

{retest_table(rows)}

Fresh-only decisive counts describe the two new process rounds using the same rules. They provide a diagnostic for repeatability. The combined classification is authoritative for the result table. [Retest case IDs](baseline-review/retest-cases.json) / [Review build and timing environment](baseline-review/retest-environment.json)

The per-group calibration targets remain 0.70 ms for vec2, matrices, and quaternions, 0.35 ms for vec3, and 0.22 ms for vec4. Each timed pair retains its matching fixture, input precision, layout, and instruction profile. Logical CPU 4 and the original FMA-disabled compiler flags are retained. The vec2 executable was rebuilt from the recorded sources and byte-identical expansion.

## Generated-code review and tuning evidence

The review inspected {kernels:,} named timed kernels. {len(mismatches):,} static assembly audit summaries differ from the original records. The review rechecked the prescribed ISA restrictions and recorded selected-loop packed width, arithmetic, stack operands, rearrangements, static call counts, and detected math/memory call symbols. The compiled kernels use the requested ISA, and external scalar math calls use the installed runtime. Static loop instruction counts can represent different unroll factors and should be interpreted with the full loop and measured times. In {identical_loops:,} material rows the selected normalized loop instructions match, and in {identical_kernels:,} material rows the complete normalized kernel instruction sequences match. These comparisons retain their measured classifications and flag the need to examine alignment, code placement, and adapter effects when attributing a lead.

The material-lead evidence includes {len(leads):,} conclusive rows with a median lead of at least 1.15x. This reporting cutoff focuses assembly inspection and leaves the 3% winner threshold unchanged. Each row links to the exact case and the benchmark assembly shard, using the named symbol for each library. It records plausible contributors, including where a direct-call control is needed to isolate a code-generation effect.

- [Complete material-lead evidence](baseline-review/material-leads.csv)
- [Kernel evidence](baseline-review/kernel-evidence.csv)
- [All {len(candidates):,} confirmed MagnumMath wins](baseline-review/tuning-candidates.csv), ordered by relative lead with the absolute gap in ns per result.
- [Grouped tuning candidates](baseline-review/candidate-groups.csv), ordered by the maximum absolute gap within each operation, layout class, profile, and workload group.

{examples(rows)}

### Largest absolute gaps by operation

{absolute_gap_table(candidates)}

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
"""
    (WORK/"baseline-review.md").write_text(text,encoding="utf-8")


def publish(rows,stats):
    path=WORK/"benchmark-results.md"
    text=path.read_text(encoding="utf-8")
    top_start="<!-- slice-8-overview -->"
    top_end="<!-- end-slice-8-overview -->"
    if top_start in text:
        a=text.index(top_start); b=text.index(top_end,a)+len(top_end)
        text=text[:a]+text[b:].lstrip("\n")
    top=(f"{top_start}\n## Slice 8 baseline review\n\n"
         f"The completed baseline contains **{len(rows):,}** timing rows and **{stats['timing_pairs']:,}** paired samples. "
         f"Slice 8 repeated {stats['review_rows']:,} inconclusive rows in two fresh processes and combined their evidence using the original classification rules. "
         "The five tables below contain the reviewed timings. [Full baseline review](baseline-review.md) / [Combined summary](baseline-review/baseline-summary.csv) / "
         "[Tuning candidates](baseline-review/tuning-candidates.csv)\n\n"+count_table(rows)+f"\n\n{top_end}\n\n")
    idx=text.index("## Slice 2 pilot\n")
    text=text[:idx]+top+text[idx:]
    headings=list(HEADINGS.values())+["What the pilot exposed"]
    for i,group in enumerate(GROUPS):
        a=text.index(f"## {HEADINGS[group]}\n")
        b=text.index(f"## {headings[i+1]}\n",a)
        part=text[a:b]
        title_pos=part.index(TITLE)
        before=part[:title_pos]
        current=part[title_pos:].strip()
        orig=core["originals"](group)
        final=[r for r in rows if r["group"]==group]
        original_table=core["reporter"]["table"](orig)
        final_table=core["reporter"]["table"](final)
        assert current in (original_table,final_table),(group,"published table did not match archived results")
        marker="<!-- slice-8-table-note -->"
        if marker in before:
            before=before[:before.index(marker)]
        repeated=sum(int(r["review_pairs"])>0 for r in final)
        resolved=sum(r["original_winner"]=="Inconclusive" and r["winner"]!="Inconclusive" for r in final)
        note=(f"{marker}\n**Slice 8 reviewed table.** Earlier slice notes describe the original measurements. "
              f"The final table includes {repeated:,} repeated rows, of which {resolved:,} resolved to a win or tie. "
              f"[Final case summary](baseline-review/{group}-summary.csv) / [Fresh retest IDs](baseline-review/retest-cases.json).\n"
              "<!-- end-slice-8-table-note -->\n\n")
        text=text[:a]+before+note+final_table+"\n\n"+text[b:]
    path.write_text(text,encoding="utf-8")
    p=WORK/"bench-slices.md"
    s=p.read_text()
    old="The report links to raw data and records plausible causes of material leads for [tuning](tuning-slices.md). |"
    new="The report links to raw data and records plausible causes of material leads for [tuning](tuning-slices.md). [Completed review](baseline-review.md) |"
    if old in s:
        p.write_text(s.replace(old,new),encoding="utf-8")
    else:
        assert new in s


def main():
    stats=json.loads((OUT/"review-statistics.json").read_text())
    rows=read(OUT/"baseline-summary.csv")
    coverage=read(OUT/"inventory-coverage.csv")
    candidates=read(OUT/"tuning-candidates.csv")
    leads=read(OUT/"material-leads.csv")
    candidate_groups(candidates)
    build_review(rows,coverage,stats,candidates,leads)
    publish(rows,stats)
    print("Published final benchmark review and tuning candidate groups.")


if __name__=="__main__":
    main()
