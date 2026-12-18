import argparse
import csv
import gzip
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from runpy import run_path
from statistics import median, quantiles

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
OUT=WORK/"baseline-review"
GROUPS={"vec2":"vec2","vec3":"vec3","vec4":"vec4","matrix":"Matrix4","quat":"Quaternion"}
HEADINGS={"vec2":"vec2","vec3":"vec3","vec4":"vec4","matrix":"Matrix","quat":"Quaternion"}
PROFILES=("SSE2","AVX2")
MATCHED={"Match","Adapter","Restricted"}
MATERIAL=1.15
SAMPLES=16
runner=run_path(str(HERE/"run-vec2.py"))["main"].__globals__
reporter=run_path(str(HERE/"report-vec2.py"))["summarize"].__globals__
pilot=reporter["PILOT"]
asm_pilot=runner["PILOT"]
SYMBOL=asm_pilot["SYMBOL"]
INSTRUCTION=asm_pilot["INSTRUCTION"]


def read(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write(path,rows):
    rows=list(rows)
    assert rows,path
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def source_data(group):
    return WORK/f"{group}-data"


def build_data(group):
    return WORK/f"{group}-build"


def originals(group):
    return read(source_data(group)/"summary.csv")


def expansion(group):
    return read(source_data(group)/"expansion.csv")


def workloads(cases):
    return {f"{r['case']}_{shape}":r for r in cases for shape,enabled in
            (("cached",True),("dependent",r["dependent"]=="True"),("large",r["large"]=="True")) if enabled}


def verify_sources(group,build=False):
    data=source_data(group)
    env=json.loads((data/"environment.json").read_text())
    for name,digest in env["source_sha256"].items():
        assert sha(WORK.parent/name)==digest,(group,name,"source fingerprint changed")
    for repo,key in ((WORK.parent,"gfxmath_revision"),(WORK.parent.parent/"vcl2-xa64","vcl2_xa64_revision")):
        actual=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
        assert actual==env[key],(group,key,actual,env[key])
    assert env["seed"]=="0x6d2b79f5" and env["logical_cpu"]==4
    if build:
        root=build_data(group)
        assert sha(root/"expansion.csv")==sha(data/"expansion.csv"),group
        for isa in ("sse2","avx2"):
            flags=(root/isa/"flags.txt").read_text(encoding="utf-8-sig").splitlines()
            assert flags==env["flags"][isa],(group,isa,"flags changed")
            compiler=(root/isa/"compiler.txt").read_text(encoding="utf-8-sig").strip()
            assert compiler==env["compiler"],(group,isa,"compiler changed")
            assert (root/isa/f"{group}.exe").is_file(),(group,isa)
    return env


def prepare():
    OUT.mkdir(exist_ok=True)
    selected={}
    for group in GROUPS:
        verify_sources(group)
        rows=originals(group)
        selected[group]={isa.lower():sorted(r["case"] for r in rows if r["isa"]==isa and r["winner"]=="Inconclusive") for isa in PROFILES}
    (OUT/"retest-cases.json").write_text(json.dumps(selected,indent=2)+"\n",encoding="utf-8")
    print("Review retest selection:",{g:{k:len(v) for k,v in p.items()} for g,p in selected.items()},flush=True)
    return selected


def retest():
    selected=prepare()
    environment={"started_utc":datetime.now(timezone.utc).isoformat(),"logical_cpu":4,
                 "rounds":[6,7],"pairs_per_round":16,"groups":{}}
    for group in GROUPS:
        env=verify_sources(group,build=True)
        environment["groups"][group]={"baseline_environment_sha256":sha(source_data(group)/"environment.json"),
            "target_sample_ns":env["target_sample_ns"],
            "executables":{isa:sha(build_data(group)/isa/f"{group}.exe") for isa in ("sse2","avx2")}}
    (OUT/"retest-environment.json").write_text(json.dumps(environment,indent=2)+"\n",encoding="utf-8")
    asm_pilot["pin"](4)
    for number in (6,7):
        order=tuple(reversed(GROUPS)) if number==6 else tuple(GROUPS)
        for group in order:
            path=OUT/"raw"/group
            path.mkdir(parents=True,exist_ok=True)
            runner.update(GROUP=group,BUILD=build_data(group),DATA=path)
            for isa in (("avx2","sse2") if number==6 else ("sse2","avx2")):
                ids=selected[group][isa]
                for start in range(0,len(ids),120):
                    runner["collect"](isa,ids[start:start+120],f"review-{number}-{start//120}",magnum_first=number%2==0)
            print(f"{group} review round {number} complete",flush=True)


def inventory_coverage():
    inventory=read(WORK/"benchmark-inventory.csv")
    covered=[]
    for group,family in GROUPS.items():
        data=source_data(group)
        exp=expansion(group)
        mapping=defaultdict(list)
        for case in exp:
            for line in case["gfxmath_lines"].split("/"):
                mapping[int(line)].append(case["case"])
        relevant=[r for r in inventory if r["family"]==family]
        expected={int(r["gfxmath_line"]) for r in relevant if r["status"] in MATCHED}
        assert set(mapping)==expected,(group,expected-set(mapping),set(mapping)-expected)
        for row in relevant:
            cases=mapping[int(row["gfxmath_line"])] if row["status"] in MATCHED else []
            if not cases:
                assert row["comparison_contract"],row
            covered.append({**row,"benchmark_group":group,"typed_cases_on_source_line":len(cases),
                            "coverage":"Timed on both profiles" if cases else "Inventory exclusion",
                            "expansion":f"../{group}-data/expansion.csv"})
    write(OUT/"inventory-coverage.csv",covered)
    return covered


def verify_original(group):
    env=verify_sources(group)
    data=source_data(group)
    definition=workloads(expansion(group))
    rows=originals(group)
    assert len(rows)==len(definition)*2==2*env["initial_cases_per_isa"]
    assert {(r["isa"],r["case"]) for r in rows}=={(isa,k) for isa in PROFILES for k in definition}
    assert all(r["function"]==definition[r["case"]]["function"] and
               r["dex_type"]==definition[r["case"]]["dex_type"] for r in rows),group
    for isa in PROFILES:
        checks=read(data/f"{isa.lower()}-check.csv.gz")
        assert len(checks)==len(definition) and {r["case"] for r in checks}==definition.keys()
        assert all(r["status"]=="checked" for r in checks)
        assert (data/f"{isa.lower()}-check.txt").read_text().find("failures=0")>=0
    reporter.update(GROUP=group,DATA=data)
    recalculated=reporter["summarize"]()
    by_id={(r["isa"],r["case"]):r for r in rows}
    for r in recalculated:
        old=by_id[r["isa"],r["case"]]
        assert all(str(v)==old[k] for k,v in r.items()),(group,r["isa"],r["case"])
    print(f"{group}: verified {len(rows)} original rows against raw paired samples",flush=True)
    return rows


def group_samples(group,isa,ids,selected):
    data=source_data(group)
    repeats=json.loads((data/"retry-cases.json").read_text())[isa]
    assert set(ids)<=set(repeats)
    groups=defaultdict(dict)
    files=defaultdict(list)
    paths=[(n,data/f"{isa}-round-{n}.csv.gz") for n in (1,2,3)]
    for number in (4,5):
        paths.extend((number,data/f"{isa}-retry-{number}-{i}.csv.gz") for i in range((len(repeats)+119)//120))
    for number in (6,7):
        paths.extend((number,OUT/"raw"/group/f"{isa}-review-{number}-{i}.csv.gz")
                     for i in range((len(selected)+119)//120))
    for number,path in paths:
        found=defaultdict(list)
        with gzip.open(path,"rt",encoding="utf-8-sig",newline="") as file:
            for row in csv.DictReader(file):
                if row["case"] in ids:
                    found[row["case"]].append(row)
        for key,rows in found.items():
            assert number not in groups[key] and len(rows)==SAMPLES
            assert [int(r["sample"]) for r in rows]==list(range(SAMPLES))
            assert [int(r["dex_first"]) for r in rows]==[int((i%2==0)!=(number%2==0)) for i in range(SAMPLES)]
            assert all(r["status"]=="ok" and float(r["dex_ns"])>0 and float(r["magnum_ns"])>0 for r in rows)
            groups[key][number]=rows
            if number>=6:
                files[key].append(str(path.relative_to(OUT)).replace("\\","/"))
    assert set(groups)==set(ids)
    assert all(set(v)==set(range(1,8)) for v in groups.values()),(group,isa)
    return groups,files


def estimate(groups):
    rows=[r for g in groups for r in g]
    dex=[float(r["dex_ns"]) for r in rows]
    mag=[float(r["magnum_ns"]) for r in rows]
    ratios=[m/d for d,m in zip(dex,mag,strict=True)]
    by_round=[median(float(r["magnum_ns"])/float(r["dex_ns"]) for r in g) for g in groups]
    low,high=pilot["median_interval"](ratios)
    interval=pilot["decision"](low,high)
    stable=all(pilot["decision"](v,v)==interval for v in by_round)
    d,m=median(dex),median(mag)
    dq=quantiles(dex,n=10,method="inclusive")
    mq=quantiles(mag,n=10,method="inclusive")
    return {"sample_pairs":len(rows),"processes":len(groups),"dex_ns":f"{d:.6f}","magnum_ns":f"{m:.6f}",
            "perf_lead_x":f"{max(d,m)/min(d,m):.6f}","dex_p10_ns":f"{dq[0]:.6f}","dex_p90_ns":f"{dq[-1]:.6f}",
            "magnum_p10_ns":f"{mq[0]:.6f}","magnum_p90_ns":f"{mq[-1]:.6f}",
            "median_magnum_over_dex":f"{median(ratios):.6f}","ratio_ci95_low":f"{low:.6f}","ratio_ci95_high":f"{high:.6f}",
            "interval_outcome":interval,"winner":interval if stable else "Inconclusive",
            "round_ratio_medians":"/".join(f"{r:.6f}" for r in by_round)}


def merge(group,rows,selected):
    out=[]
    for isa in PROFILES:
        ids=set(selected[isa.lower()])
        assert ids=={r["case"] for r in rows if r["isa"]==isa and r["winner"]=="Inconclusive"}
        groups,files=group_samples(group,isa.lower(),ids,selected[isa.lower()])
        for row in rows:
            if row["isa"]!=isa:
                continue
            r=dict(row)
            r.update(original_winner=row["winner"],original_dex_ns=row["dex_ns"],original_magnum_ns=row["magnum_ns"],
                     original_sample_pairs=row["sample_pairs"],review_pairs=0,review_only_winner="",review_only_ratio_ci95_low="",
                     review_only_ratio_ci95_high="",review_round_medians="",review_raw_files="",group=group)
            r["raw_round1"]=f"../{group}-data/{row['raw_round1']}"
            if row["case"] in ids:
                all_groups=groups[row["case"]]
                combined=estimate([all_groups[n] for n in range(1,8)])
                recent=estimate([all_groups[n] for n in (6,7)])
                r.update(combined,review_pairs=32,review_only_winner=recent["winner"],
                         review_only_ratio_ci95_low=recent["ratio_ci95_low"],review_only_ratio_ci95_high=recent["ratio_ci95_high"],
                         review_round_medians=recent["round_ratio_medians"],review_raw_files=";".join(files[row["case"]]))
            out.append(r)
    write(OUT/f"{group}-summary.csv",out)
    return out


def operation(row):
    name=row["case"].rsplit("_",1)[0]
    name=re.split(r"_(?:vec[234][fd]|Matrix4[fd]|Quat[fd])",name,maxsplit=1)[0]
    if name.startswith("swizzle_"):
        return "named swizzles"
    if re.fullmatch(r"get\d+",name):
        return "indexed get"
    if re.fullmatch(r"set\d+",name):
        return "indexed set"
    if name.startswith("slerp_"):
        return "slerp"
    return name


def parsed_code(lines):
    return [match.groups() for line in lines if (match:=INSTRUCTION.match(line))]


def loop_body(code):
    loops=[]
    for end,(address,instruction,operands) in enumerate(code):
        target=re.match(r"0x([0-9a-f]+)\b",operands)
        if instruction.startswith("j") and target and int(target[1],16)<int(address,16):
            body=[entry for entry in code[:end+1] if int(entry[0],16)>=int(target[1],16)]
            if body:
                loops.append(body)
    def width(loop):
        return max((256 if "ymm" in arg else 128 for _,op,arg in loop if asm_pilot["PACKED"].fullmatch(op)),default=0)
    return max(loops,key=lambda body:(width(body),len(body))) if loops else code


def instruction_signature(code):
    normalized=[]
    for address,op,operands in code:
        arg=operands.split("#",1)[0].strip()
        target=re.match(r"0x([0-9a-f]+)\b",arg)
        if target and (op.startswith("j") or op.startswith("call")):
            arg=f"relative:{int(target[1],16)-int(address,16)}"
        normalized.append(op+" "+arg)
    return hashlib.sha256("\n".join(normalized).encode()).hexdigest()


def detailed_kernel(isa,name,lines):
    code=parsed_code(lines)
    assert code,name
    try:
        base=asm_pilot["summarize_kernel"](isa,name,lines)
    except AssertionError as error:
        if error.args!=(name,):
            raise
        base={"isa":isa,"kernel":name,"packed_width_bits":0,"loop_instructions":0,"loop_rearrangements":0,
              "function_calls":sum(op.startswith("call") for _,op,_ in code)}
    loop=loop_body(code)
    symbols=set()
    for line in lines:
        if "IMAGE_REL_AMD64_REL32" in line:
            sym=line.split()[-1]
            if re.search(r"(?:sinf?|cosf?|acosf?|expf?|powf?|fmodf?|floorf?|ceilf?|sqrtf?|roundf?|memcpy|memmove)$",sym):
                symbols.add(sym)
    base.update({"loop_stack_refs":sum(bool(re.search(r"\[(?:rsp|rbp)\b",arg)) for _,_,arg in loop),
                 "loop_branches":sum(op.startswith("j") for _,op,_ in loop),
                 "loop_scalar_math":sum(bool(re.fullmatch(r"v?(?:add|sub|mul|div|max|min|sqrt)(?:ss|sd)",op)) for _,op,_ in loop),
                 "loop_packed_math":sum(bool(asm_pilot["PACKED"].fullmatch(op)) for _,op,_ in loop),
                 "loop_ymm_refs":sum(bool(re.search(r"\bymm\d+\b",arg)) for _,_,arg in loop),
                 "math_and_memory_symbols":"/".join(sorted(symbols)),
                 "static_total_instructions":len(code),
                 "loop_memory_refs":sum("[" in arg for _,_,arg in loop),
                 "loop_aligned_moves":sum("[" in arg and bool(re.fullmatch(r"v?mov(?:aps|apd|dqa)",op)) for _,op,arg in loop),
                 "loop_unaligned_moves":sum("[" in arg and bool(re.fullmatch(r"v?mov(?:ups|upd|dqu)",op)) for _,op,arg in loop),
                 "loop_instruction_sha256":instruction_signature(loop),
                 "kernel_instruction_sha256":instruction_signature(code),
                 "loop_opcode_histogram":"/".join(f"{op}={count}" for op,count in sorted(Counter(op for _,op,_ in loop).items()))})
    return base


def representatives(rows):
    selected={}
    for row in rows:
        if row["winner"] not in {"GfxMath","MagnumMath"} or float(row["perf_lead_x"])<MATERIAL:
            continue
        key=(row["group"],row["isa"],operation(row),row["winner"],row["workload"],row["lanes"]=="1")
        score=(float(row["perf_lead_x"]),abs(float(row["dex_ns"])-float(row["magnum_ns"])))
        if key not in selected or score>selected[key][0]:
            selected[key]=(score,row)
    return [row for _,row in selected.values()]


def audit_assembly(group,rows,examples):
    old={(r["isa"],r["kernel"]):r for r in read(source_data(group)/"assembly-summary.csv")}
    found={}
    changed=[]
    for isa in PROFILES:
        lower=isa.lower()
        expected={r[k] for r in rows if r["isa"]==isa for k in ("dex_kernel","magnum_kernel")}
        sample={r[k] for r in examples if r["group"]==group and r["isa"]==isa for k in ("dex_kernel","magnum_kernel")}
        path=OUT/"assembly"/f"{group}-{lower}-representative-kernels.asm"
        path.parent.mkdir(exist_ok=True)
        def record(name,body):
            key=(lower,name)
            assert key not in found,key
            features=detailed_kernel(lower,name,body)
            features['assembly_file']=f'../{group}-build/{lower}/{shard.name}'
            original=old[key]
            if any(str(features[k])!=original[k] for k in original):
                changed.append(key)
            found[key]=features
            if name in sample:
                dest.write("".join(body).rstrip()+"\n\n")
        with path.open("w",encoding="utf-8") as dest:
            for shard in sorted((build_data(group)/lower).glob("shard-*.asm")):
                name=None
                body=[]
                with shard.open(encoding="utf-8-sig") as file:
                    for line in file:
                        symbol=SYMBOL.match(line)
                        if symbol or line.startswith("Disassembly of section"):
                            if name:
                                record(name,body)
                            name=symbol[1] if symbol and symbol[1] in expected else None
                            body=[line] if name else []
                        elif name:
                            body.append(line)
                    if name:
                        record(name,body)
        assert {k for profile,k in found if profile==lower}==expected,(group,isa)
    assert found.keys()==old.keys(),group
    print(f"{group}: inspected {len(found)} generated kernels, {len(changed)} audit differences",flush=True)
    return found,changed


def explain(row,d,m):
    group,op=row["group"],operation(row)
    win=row["winner"]
    result=[]
    simd=int(row["lanes"])>1
    if group=="matrix":
        if op in {"inverse","inversed"}:
            result.append("GfxMath uses the orthogonal-scaled affine inverse specialization; Magnum evaluates the general adjugate/determinant inverse.")
        elif op in {"inverseNoScale","inversedNoScale"}:
            result.append("Both exploit the orthonormal affine basis, with different transpose and inverse-translation code generation.")
        elif op.startswith(("rotation_","rotate_absolute","then_rotate")):
            result.append("GfxMath normalizes the supplied axis internally; the Magnum rotation uses the prepared unit axis.")
        elif op.startswith(("then_translate","then_scale","multiply_matrix","multiplied_with")):
            result.append("GfxMath performs native column arithmetic; the Magnum adapter invokes its matrix product.")
        elif op.startswith("transform_point") or op=="point_operator":
            result.append("Affine XYZ comparison includes Magnum's homogeneous division, while GfxMath observes XYZ directly.")
        elif op.startswith(("cartesian_batch","direction_batch")):
            result.append("The GfxMath API processes four points per matrix; the Magnum adapter calls its scalar transform for each point.")
    if group=="quat":
        if op=="slerp":
            if "transition" in row["case"]:
                result.append("GfxMath takes the normalized linear fallback while Magnum may take the trigonometric path in the tested float domain.")
            else:
                result.append("GfxMath normalizes the interpolation result; the packed overload also extracts and reinserts individual scalar lanes." if simd
                              else "GfxMath normalizes the interpolation result; the Magnum algorithm uses its own weights and precision-dependent fallback.")
        elif op=="rotate":
            result.append("The GfxMath dot/cross formula and Magnum double-cross formula have different arithmetic and layout costs.")
        elif op=="rotateSSE2":
            result.append("Both use the double-cross unit-quaternion formula, with different coordinate storage and generated loops.")
        elif op=="general_rotate":
            result.append("Both implement the nonunit Hamilton-product rotation through inverse; their component layout and codegen differ.")
    if group in {"vec2","vec3","vec4"}:
        if op=="mod" and simd:
            result.append("GfxMath uses the quotient/truncation remainder formula on packed inputs; Magnum applies scalar fmod per coordinate.")
        elif row["isa"]=="SSE2" and simd and row["precision"]=="double" and op in {"pow_scalar","pow_vector","pow_vector_layout"}:
            result.append("VCL double-lane pow performs a Pade log approximation, compensated exponent reduction, rounding, and a high-order exp polynomial; Magnum calls scalar pow.")
        elif row["isa"]=="SSE2" and simd and row["precision"]=="double" and op in {"sin","cos","floor","ceil"}:
            result.append("VCL's SSE2 double-lane math uses emulated rounding or range reduction; the Magnum path uses scalar math calls.")
        elif op.endswith("_masked") and group=="vec4":
            result.append("GfxMath branches on selected coordinate bits; Magnum combines comparison bits with the selection mask.")
    db,mb=int(row["dex_total_bytes"]),int(row["magnum_total_bytes"])
    if max(db,mb)>1.05*min(db,mb):
        result.append(f"Allocated input/output footprint {db:,} / {mb:,} bytes can affect {'larger-array traffic' if row['workload']=='large' else 'record access'}.")
    if d["packed_width_bits"]!=m["packed_width_bits"]:
        result.append(f"Selected loops expose packed arithmetic widths {d['packed_width_bits']} / {m['packed_width_bits']} bits.")
    if d["loop_stack_refs"]!=m["loop_stack_refs"] and max(d["loop_stack_refs"],m["loop_stack_refs"])>=2:
        result.append(f"Selected loops contain {d['loop_stack_refs']} / {m['loop_stack_refs']} stack operand references; temporary copies or spills may contribute.")
    if d["function_calls"]!=m["function_calls"]:
        result.append(f"Kernel static call counts differ ({d['function_calls']} / {m['function_calls']}).")
    if d["loop_rearrangements"]!=m["loop_rearrangements"] and max(d["loop_rearrangements"],m["loop_rearrangements"])>=4:
        result.append(f"Selected loops show {d['loop_rearrangements']} / {m['loop_rearrangements']} rearrangement instructions, with potentially different unroll factors.")
    if d["loop_instruction_sha256"]==m["loop_instruction_sha256"]:
        result.append("Normalized selected-loop instructions match. Alignment, code placement, or other execution paths may contribute to the measured gap.")
    else:
        if d["loop_instructions"]!=m["loop_instructions"]:
            result.append(f"Selected static loop sizes are {d['loop_instructions']} / {m['loop_instructions']} instructions, potentially with different unroll factors.")
        if d["loop_aligned_moves"]!=m["loop_aligned_moves"] or d["loop_unaligned_moves"]!=m["loop_unaligned_moves"]:
            result.append(f"Aligned packed memory moves {d['loop_aligned_moves']} / {m['loop_aligned_moves']}; unaligned packed moves {d['loop_unaligned_moves']} / {m['loop_unaligned_moves']}.")
        if not result:
            result.append("The normalized loop instructions differ at similar static sizes; a matched direct-call control is needed to isolate the bottleneck.")
    return " ".join(result)


def evidence(all_rows):
    samples=representatives(all_rows)
    by_group={}
    all_kernels=[]
    changed=[]
    for group in GROUPS:
        rows=[r for r in all_rows if r["group"]==group]
        features,diffs=audit_assembly(group,rows,samples)
        by_group[group]=features
        all_kernels.extend({"group":group,**r} for r in features.values())
        changed.extend((group,*key) for key in diffs)
    write(OUT/"kernel-evidence.csv",all_kernels)
    selected_keys={(r["group"],r["isa"],r["case"]) for r in samples}
    leads=[]
    candidates=[]
    for row in all_rows:
        if row["winner"] not in {"GfxMath","MagnumMath"}:
            continue
        group,isa=row["group"],row["isa"].lower()
        features=by_group[group]
        d=features[isa,row["dex_kernel"]]
        m=features[isa,row["magnum_kernel"]]
        result={"group":group,"isa":row["isa"],"operation":operation(row),"case":row["case"],"function":row["function"],
                "dex_type":row["dex_type"],"workload":row["workload"],"lanes":row["lanes"],"gfxmath_lines":row["gfxmath_lines"],
                "winner":row["winner"],"dex_ns":row["dex_ns"],"magnum_ns":row["magnum_ns"],"perf_lead_x":row["perf_lead_x"],
                "abs_gap_ns":f"{abs(float(row['dex_ns'])-float(row['magnum_ns'])):.6f}",
                "ratio_ci95_low":row["ratio_ci95_low"],"ratio_ci95_high":row["ratio_ci95_high"],
                "material":float(row["perf_lead_x"])>=MATERIAL,"dex_expression":row["dex_expression"],
                "magnum_expression":row["magnum_expression"],
                "dex_total_bytes":row["dex_total_bytes"],"magnum_total_bytes":row["magnum_total_bytes"],
                "dex_kernel":row["dex_kernel"],"magnum_kernel":row["magnum_kernel"],
                 "observations":explain(row,d,m),"summary":f"{group}-summary.csv",
                "selected_loop_matches":d["loop_instruction_sha256"]==m["loop_instruction_sha256"],
                "kernel_instruction_sequence_matches":d["kernel_instruction_sha256"]==m["kernel_instruction_sha256"],
                "representative_assembly":f"assembly/{group}-{isa}-representative-kernels.asm" if (group,row["isa"],row["case"]) in selected_keys else ""}
        for side,values in (("dex",d),("magnum",m)):
            result.update({side+"_"+k:v for k,v in values.items() if k not in {"isa","kernel"}})
        if result["material"]:
            leads.append(result)
        if row["winner"]=="MagnumMath":
            candidates.append(result)
    order=lambda r:(float(r["perf_lead_x"]),float(r["abs_gap_ns"]))
    write(OUT/"material-leads.csv",sorted(leads,key=order,reverse=True))
    write(OUT/"tuning-candidates.csv",sorted(candidates,key=order,reverse=True))
    return leads,candidates,samples,changed


def finalize():
    selected=json.loads((OUT/"retest-cases.json").read_text())
    coverage=inventory_coverage()
    all_rows=[]
    originals_by_group={}
    for group in GROUPS:
        verify_sources(group,build=True)
        rows=verify_original(group)
        originals_by_group[group]=rows
        all_rows.extend(merge(group,rows,selected[group]))
    write(OUT/"baseline-summary.csv",all_rows)
    leads,candidates,samples,changed=evidence(all_rows)
    stats={"inventory":len(coverage),"matched":sum(r["status"] in MATCHED for r in coverage),
           "rows":len(all_rows),"timing_pairs":sum(int(r["sample_pairs"]) for r in all_rows),
           "review_rows":sum(int(r["review_pairs"])>0 for r in all_rows),
           "material_leads":len(leads),"remaining_magnum_leads":len(candidates),"representatives":len(samples),
           "kernel_audit_differences":changed,
           "groups":{}}
    for group in GROUPS:
        stats["groups"][group]={}
        for isa in PROFILES:
            rows=[r for r in all_rows if r["group"]==group and r["isa"]==isa]
            old=[r for r in originals_by_group[group] if r["isa"]==isa]
            stats["groups"][group][isa]={"rows":len(rows),"baseline":dict(Counter(r["winner"] for r in old)),
                                         "reviewed":dict(Counter(r["winner"] for r in rows)),
                                         "review_only":dict(Counter(r["review_only_winner"] for r in rows if int(r["review_pairs"])>0)),
                                         "samples":sum(int(r["sample_pairs"]) for r in rows)}
    (OUT/"review-statistics.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")
    print(f"Review complete: {len(all_rows)} rows, {stats['review_rows']} rechecked, {len(leads)} material leads, {len(candidates)} Magnum wins.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("prepare","retest","finalize"))
    args=parser.parse_args()
    {"prepare":prepare,"retest":retest,"finalize":finalize}[args.phase]()


if __name__=="__main__":
    main()
