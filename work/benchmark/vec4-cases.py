import csv
from collections import Counter
import itertools
from dataclasses import replace
from pathlib import Path
import re
from runpy import run_path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
BUILD = WORK / "vec4-build"
SHARDS = 56
base = run_path(str(HERE / "vec3-cases.py"))
Case = base["Case"]
cases = []


def add(lines, name, label, fields, dex, magnum, reference, *,
        domain="Signed", widths="all", dep=False, bulk=False, output="Point"):
    lines = (lines,) if isinstance(lines,int) else tuple(lines)
    cases.append(Case(lines,name,label,fields,dex,magnum,reference,domain,widths,dep,bulk,output))


def length(a):
    return f"std::sqrt(dot({a},{a}))"


mapped = {
    1601:2341,1603:2343,1606:2346,1618:2379,1634:2387,1638:2407,1656:2422,1666:2432,
    1711:2477,1720:2495,1729:2513,1738:2531,1747:2548,1749:2560,1751:2572,1753:2584,1755:2596,
    1772:2624,1779:2638,1785:2652,1792:2666,1802:2694,1805:2707,1808:2720,1811:2733,
    1814:2872,1819:2902,1821:2914,1823:2916,1825:2918,1827:2920,1829:2922,
    1832:2925,1839:2933,1842:2940,1850:2948,4788:4891,4798:4902,4804:4908,4809:4913,
    4814:4918,4820:4924,4827:4931,4839:4936,4844:4941,4850:4952,4862:4957,4867:4962,4873:4973,
    5183:5286,5189:5292,5195:5298,5201:5304,5207:5310,5221:(5071,5324,5330,5336),
    5230:(5342,5347,5352),5246:5358,5259:5364,5271:5376,5277:5382,
}
for case in base["cases"]:
    line = case.lines[0]
    if case.widths in {"mixed","converted","broadcast"} or (line>=1000 and line not in mapped):
        continue
    r,m,label = case.reference,case.magnum,case.label
    if case.name in {"sum","free_add"}: r = "a.x+a.y+a.z+a.w"
    if case.name == "free_add": label = "horizontal_add (XYZW)"
    if case.name == "product": r = "a.x*a.y*a.z*a.w"
    if case.name.startswith("horizontal_"):
        r = r.replace("a.y,a.z","a.y,a.z,a.w")
    if case.name in {"gt","ge","lt","le","step"}:
        r = r[:-1]+","+r.split(",")[-1][:-1].replace(".z",".w")+"}"
    if case.output == "Predicate":
        r = r[:-1]+" && "+r.split(" && ")[-1][:-1].replace(".z",".w")+")"
    if case.name in {"exp","sin","cos"}:
        m = m[:-1]+","+m.split(",")[-1][:-1].replace(".z()",".w()")+"}"
    if case.name == "pow_vector":
        m = m[:-1]+",mm::pow(a.w(),b.w())}"
    if case.name == "distance": m = "(a-b).length()"
    if case.name == "distance_squared": m = "(a-b).dot()"
    lines = mapped.get(line,line)
    cases.append(replace(case, lines=(lines,) if isinstance(lines,int) else lines, magnum=m, reference=r,label=label,
                         dex="dex::horizontal_add(a)" if case.name=="free_add" else case.dex))

add(752,"hadd","hadd (XYZW)","v","dex::hadd(a)","a.sum()","a.x+a.y+a.z+a.w",dep=True,output="Scalar")
add(764,"dot_free","free dot (XYZW)","vv","dex::dot(a,b)","mm::dot(a,b)","dot(a,b)",dep=True,output="Scalar")
for line,name,xyz,w in (
    (1132,"vec4Zero",(0,0,0),0),(1135,"vec4PosX",(1,0,0),0),(1138,"vec4PosY",(0,1,0),0),
    (1141,"vec4PosZ",(0,0,1),0),(1144,"vec4PosW",(0,0,0),1),(1147,"vec4NegX",(-1,0,0),0),
    (1150,"vec4NegY",(0,-1,0),0),(1153,"vec4NegZ",(0,0,-1),0),(1156,"vec4NegW",(0,0,0),-1),
):
    m = ",".join(f"T({v})" for v in xyz)
    r = ",".join(map(str,xyz))
    add(line,name+"_w",name+" (supplied W)","s",f"dex::{name}<decltype(D{{}}.x)>(a)",
        f"M{{{m},a}}",f"R{{{r},a}}")
    add(line,name+"_default",name+" (default W)","",f"dex::{name}<decltype(D{{}}.x)>()",
        f"M{{{m},T({w})}}",f"R{{{r},{w}}}")

add(2350,"ctor_xyzw","coordinate construction (XYZW)","ssss","D{a,b,c,d}","M{a,b,c,d}","R{a,b,c,d}")
add(2350,"ctor_xyz","coordinate construction (default W)","sss","D{a,b,c}","M{a,b,c,T(0)}","R{a,b,c,0}")
add(2353,"ctor_xy_vec2","construction (XY, vec2)","ss2","D(a,b,c)","M{a,b,c.x(),c.y()}","R{a,b,c.x,c.y}")
add(2355,"ctor_x_vec2_w","construction (X, vec2, W)","s2s","D(a,b,c)","M{a,b.x(),b.y(),c}","R{a,b.x,b.y,c}")
add(2357,"ctor_vec2_zw","construction (vec2, ZW)","2ss","D(a,b,c)","M{a.x(),a.y(),b,c}","R{a.x,a.y,b,c}")
add(2357,"ctor_vec2_z","construction (vec2, default W)","2s","D(a,b)","M{a.x(),a.y(),b,T(0)}","R{a.x,a.y,b,0}")
add(2357,"ctor_vec2","construction (vec2, default ZW)","2","D(a)","M{a.x(),a.y(),T(0),T(0)}","R{a.x,a.y,0,0}")
add(2359,"ctor_vec2_vec2","construction (vec2, vec2)","22","D(a,b)","M{a.x(),a.y(),b.x(),b.y()}","R{a.x,a.y,b.x,b.y}")
add(2363,"ctor_x_vec3","construction (X, vec3)","s3","D(a,b)","M{a,b.x(),b.y(),b.z()}","R{a,b.x,b.y,b.z}")
for line,field,kind,widths in ((2365,"3","legacy","all"),(2369,"c","packed","scalar"),(2369,"e","padded","scalar")):
    add(line,f"ctor_{kind}_w",f"construction ({kind} vec3, W)",field+"s","D(a,b)","M{a,b}","R{a.x,a.y,a.z,b}",widths=widths)
    add(line,f"ctor_{kind}_default",f"construction ({kind} vec3, default W)",field,
        "D(a)","M{a,T(0)}","R{a.x,a.y,a.z,0}",widths=widths)
add(2378,"ctor_copy","copy construction","v","D(a)","M(a)","a",bulk=True)
add(2383,"ctor_broadcast","scalar point broadcast","p","D(a)","M(a)","a",widths="native")
add(2392,"ctor_precision","precision-converting constructor","x","D(a)","M(a)","R{T(a.x),T(a.y),T(a.z),T(a.w)}",
    widths="scalar")
add(2398,"ctor_pointer","coordinate-array pointer construction","a","D(a._)","M(a.values)","a",bulk=True)
add(2403,"with_w","withW (replace W)","vs","a.withW(b)","M{a.xyz(),b}","R{a.x,a.y,a.z,b}",dep=True)

for name,line,op in (("greaterThan",2774,">"),("greaterThanOrEquals",2799,">="),
                     ("lessThan",2824,"<"),("lessThanOrEquals",2849,"<=")):
    ref = " && ".join(f"(!(c&{1<<i}) || a.{k}{op}b.{k})" for i,k in enumerate("xyzw"))
    add(line,name+"_masked",name+" (coordinate mask)","vvg",f"a.{name}(b,c)",
        f"((a {op} b) | ~mm::BitVector<4>{{static_cast<unsigned char>(c&15)}}).all()",f"double({ref})",
        output="Predicate")

add(2885,"cross","cross (XYZ result)","vv","a.cross(b).xyz()","mm::cross(a.xyz(),b.xyz())","cross(a,b)",
    dep=True,bulk=True,output="Point3")
add(2954,"lerp_member","member lerp (XYZW)","vvs","D(a).lerp(b,c)","mm::lerp(a,b,c)","a+(b-a)*R(c)",
    domain="Weight",dep=True)
add(2957,"nlerp","nlerp (XYZW)","vvs","D(a).nlerp(b,c)","mm::lerp(a,b,c).normalized()",
    "const auto v=a+(b-a)*R(c); return v/R(std::sqrt(dot(v,v)))",domain="Weight",dep=True)
for line,name,op,ref in ((4946,"horizontal_min3","min","std::min({a.x,a.y,a.z})"),
                         (4967,"horizontal_max3","max","std::max({a.x,a.y,a.z})"),
                         (4978,"horizontal_add3","sum","a.x+a.y+a.z")):
    add(line,name,name+" (XYZ)","v",f"dex::{name}(a)",f"a.xyz().{op}()",ref,dep=True,output="Scalar")

with (WORK/"benchmark-inventory.csv").open(newline="",encoding="utf-8") as file:
    matched = [r for r in csv.DictReader(file)
               if r["family"]=="vec4" and r["status"] in {"Match","Adapter","Restricted"}]
swizzles={}
for row in matched:
    if 3162<=int(row["gfxmath_line"])<=4478:
        swizzles.setdefault(row["magnum_call"].replace(" ",""),[]).append(row)

OUTPUT = ("Scalar","Point2","Point3","Point")
for call,rows in swizzles.items():
    coords = re.findall(r"'([xyzw])'",call)
    names = [row["dex_api"].split("::")[-1] for row in rows]
    canonical = "".join(coords)
    name = canonical if canonical in names else names[0]
    rank = len(coords)
    ref = ("R2" if rank==2 else "R3" if rank==3 else "R")+"{"+",".join("a."+c for c in coords)+"}"
    add([int(row["gfxmath_line"]) for row in rows],"swizzle_"+canonical,"/".join(names),"v",f"a.{name}()",call,ref,
        output=OUTPUT[rank-1])

for rank,get_line,set_line in ((1,4483,4491),(2,4500,4509),(3,4519,4528),(4,4538,4546)):
    for indices in itertools.product(range(4),repeat=rank):
        template = ",".join(map(str,indices))
        ident = "".join(map(str,indices))
        coords = ["a."+"xyzw"[i] for i in indices]
        arguments = "bcde"[:rank]
        args = ",".join(arguments)
        ref = "; ".join(f"{coordinate}={arg}" for coordinate,arg in zip(coords,arguments))+"; return a"
        scatter = f"a[{indices[0]}]=b; return a" if rank==1 else f"mm::scatter<{template}>(a,mm::Vector<{rank},T>{{{args}}})"
        gather = f"a[{indices[0]}]" if rank==1 else f"mm::gather<{template}>(a)"
        result_type = {2:"R2",3:"R3",4:"R"}.get(rank)
        result = coords[0] if rank==1 else result_type+"{"+",".join(coords)+"}"
        add(get_line,"get"+ident,f"get<{template}>","v",f"a.template get<{template}>()",gather,result,output=OUTPUT[rank-1])
        add(set_line,"set"+ident,f"set<{template}>","v"+"s"*rank,
            f"a.template set<{template}>({args}); return a",scatter,ref)

for line,name in ((4561,"store"),(4580,"store_a")):
    add(line,name,name+" (XYZW)","v",f"a.{name}(out.values)",
        "std::copy_n(a.data(),4,out.values)","a",
        output="Array",bulk=name=="store")
for line,name,field in ((4618,"load","a"),(4637,"load_a","b")):
    add(line,name,name+" (XYZW)",field,f"out.{name}(a._)","M(a.values)","a",bulk=name=="load")
add(4677,"load_double","load (double to float)","h","out.load(a.values)",
    "M(mm::Vector<4,double>(a.values))","R{T(a.x),T(a.y),T(a.z),T(a.w)}",widths="float")

for line,name,letter,field in ((5613,"toFloat","f","v"),(5616,"toFloat","f","x"),(5619,"toDouble","d","x"),
                               (5622,"toDouble","d","v"),(5735,"to_type<T>","f","x"),(5735,"to_type<T>","d","x"),
                               (5735,"to_type<T>","f","v"),(5735,"to_type<T>","d","v")):
    tag = "identity" if field=="v" else "converted"
    add(line,f"convert_{line}_{letter}_{tag}",name+" ("+tag+")",field,f"dex::{name}(a)","M(a)",
        "R{T(a.x),T(a.y),T(a.z),T(a.w)}",widths={"f":"float","d":"double"}[letter])

FIELD = {
    "v":"Vector","s":"Scalar","m":"Mask","i":"Index","p":"UniformPoint","u":"UniformScalar",
    "x":"ConvertedPoint","a":"Value","b":"AlignedValue","h":"DoubleArray","g":"Bits",
    "2":"Two","3":"Three","c":"PackedThree","e":"PaddedThree",
}
DIRECT = {"load","load_a","load_double","store","store_a"}


def body(expr):
    if "; return " in expr or expr.startswith("return "):
        return expr+";"
    return "return "+expr+";"


def render(case):
    fields=", ".join(FIELD[c] for c in case.fields)
    text=[f"struct {case.name}_spec {{",f"    using Fields = std::tuple<{fields}>;",
          f"    static constexpr Domain domain = Domain::{case.domain};",
          f"    static constexpr Output mode = Output::{case.output};",
          f"    static constexpr bool dotFeedback = {str(case.name in {'dot','dot_free'}).lower()};"]
    if case.name in DIRECT:
        text.extend(["    static constexpr bool directWrite = true;",
                     f"    static constexpr bool aligned = {str(case.name.endswith('_a')).lower()};",
                     "    template<class Out,class In>",
                     f"    static __forceinline void write(Out& out,const In& a) {{ {case.dex}; }}"])
    if case.output=="Array":
        text.extend(["    template<class Out,class In>",
                     f"    static __forceinline void writeMag(Out& out,const In& a) {{ {case.magnum}; }}"])
    keys=",".join("abcde"[:len(case.fields)])
    for name in ("gfxmath","magnum","reference"):
        if name=="gfxmath" and case.name in DIRECT:
            continue
        expression = case.dex if name=="gfxmath" else getattr(case,name)
        if name=="magnum" and case.output=="Array":
            expression = f"Array4<T,aligned> out; {expression}; return out"
        mutates = expression.startswith(("a=", "a =","a[","a.insert","a.template set","return a.normalize")) or re.match(r"(?:return )?a(?:\.[xyzw])?\s*[*/+\-]?=",expression)
        binding = "auto" if mutates else "const auto&"
        unpack = f"{binding} [{keys}] = std::tie(args...); " if keys and not mutates else (
            f"auto [{keys}] = std::tuple{{args...}}; " if keys else "")
        text.extend(["    template<class T,class D,class M,class R,class... A>",
                     f"    static __forceinline auto {name}(const A&... args) {{ {unpack}{body(expression)} }}"])
    return "\n".join([*text,"};",""])


def variants(case):
    for letter,native in (("f",(4,8,16)),("d",(2,4,8))):
        for width in (1,*native):
            if (case.widths=="native" and width==1 or case.widths in {"scalar","float","double"} and width!=1
                or case.widths in {"float","double"} and case.widths[0]!=letter):
                continue
            yield letter,width


def components(case):
    if case.name in {"cross","horizontal_min3","horizontal_max3","horizontal_add3"}:
        return "XYZ; ignores W"
    if case.name=="with_w":
        return "XYZ from input vector; W from replacement scalar"
    if case.name.endswith("_masked"):
        return "Selected XYZW mask bits 1, 2, 4, 8; empty selection is true"
    if case.name.startswith(("swizzle_","get","set")):
        return "Coordinates in the named order or template indices; repeated set indices use the last argument"
    if case.name in {"extract","index","insert"}:
        return "XYZW of one independent lane"
    return "XYZW"


def main():
    accounted={line for case in cases for line in case.lines}
    expected={int(r["gfxmath_line"]) for r in matched}
    assert accounted==expected,(expected-accounted,accounted-expected)
    assert len({c.name for c in cases})==len(cases)
    BUILD.mkdir(exist_ok=True)
    expansion=[]
    cases_by_shard=[[] for _ in range(SHARDS)]
    specs_by_shard=[{} for _ in range(SHARDS)]
    for case in cases:
        for letter,width in variants(case):
            alias=f"vec4{letter}"+(str(width) if width!=1 else "")
            name=f"{case.name}_{alias}"
            t="float" if letter=="f" else "double"
            dep=case.dependent and width==1
            bulk=case.bulk and width==1
            shard=len(expansion)%SHARDS
            specs_by_shard[shard][case.name]=case
            cases_by_shard[shard].append(
                f'VEC4_CASE({name}, {case.name}_spec, {t}, {width}, "{alias}", "{case.label}", '
                f'{str(dep).lower()}, {str(bulk).lower()})')
            expansion.append((name,case.label,"/".join(map(str,case.lines)),alias,width,dep,bulk,case.dex,
                              case.magnum,case.reference,case.domain,components(case)))
    for i,(shard,specs) in enumerate(zip(cases_by_shard,specs_by_shard)):
        (BUILD/f"cases-{i}.inc").write_text("\n".join(shard)+"\n",encoding="ascii")
        (BUILD/f"specs-{i}.inc").write_text("\n".join(render(c) for c in specs.values()),encoding="ascii")
    (BUILD/"shards.inc").write_text("".join(f"SHARD({i})\n" for i in range(SHARDS)),encoding="ascii")
    assert len({r[0] for r in expansion})==len(expansion)
    with (BUILD/"expansion.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(("case","function","gfxmath_lines","dex_type","lanes","dependent","large",
                         "dex_expression","magnum_expression","oracle","domain","components"))
        writer.writerows(expansion)
    print(f"{len(matched)} matched inventory rows, {len(swizzles)} named coordinate orders, {len(cases)} callable variants, "
          f"{len(expansion)} typed cases, {sum(1+r[5]+r[6] for r in expansion)} workloads per profile")


if __name__=="__main__":
    main()
