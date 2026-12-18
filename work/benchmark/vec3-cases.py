import itertools
from collections import defaultdict
from dataclasses import replace
from runpy import run_path
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
BUILD = WORK / "vec3-build"
SHARDS = 24
base = run_path(str(HERE / "vec2-cases.py"))
Case = base["Case"]
cases = []


def add(lines, name, label, fields, dex, magnum, reference, *,
        domain="Signed", widths="all", dep=False, bulk=False, output="Point"):
    lines = (lines,) if isinstance(lines, int) else tuple(lines)
    cases.append(Case(lines, name, label, fields, dex, magnum, reference, domain, widths, dep, bulk, output))


def length(a):
    return f"std::sqrt(dot({a},{a}))"


with (WORK / "benchmark-inventory.csv").open(newline="", encoding="utf-8") as file:
    matched = [r for r in csv.DictReader(file)
               if r["family"] == "vec3" and r["status"] in {"Match", "Adapter", "Restricted"}]

mapped = {
    1240:1601, 1242:1603, 1244:1606, 1254:1618, 1256:1634, 1270:1638, 1283:1656, 1293:1666,
    1338:1711, 1346:1720, 1354:1729, 1362:1738, 1370:1747, 1372:1749, 1374:1751, 1376:1753,
    1378:1755, 1385:1772, 1389:1779, 1392:1785, 1396:1792, 1403:1802, 1406:1805, 1409:1808,
    1412:1811, 1415:1819, 1417:1821, 1419:1814, 1421:1823, 1423:1825, 1426:1832, 1434:1839,
    4701:4788, 4710:4798, 4716:4804, 4721:4809, 4726:4814, 4732:4820, 4739:4827, 4744:4839,
    4749:4844, 4755:4850, 4760:4862, 4765:4867, 4771:4873, 5078:5183, 5084:5189, 5090:5195,
    5096:5201, 5102:5207, 5071:5221, 5134:5230, 5150:5246, 5156:5259, 5168:5271, 5174:5277,
}
for case in base["cases"]:
    line = case.lines[0]
    if line >= 1000 and line not in mapped:
        continue
    r, m = case.reference, case.magnum
    if case.name in {"sum", "free_add"}: r = "a.x+a.y+a.z"
    if case.name == "product": r = "a.x*a.y*a.z"
    if case.name == "dot": r = "dot(a,b)"
    if case.name == "length": r = length("a")
    if case.name == "length_squared": r = "dot(a,a)"
    if case.name in {"normalize","normalized"}: r = f"a/R({length('a')})"
    if case.name.startswith("horizontal_"):
        r = f"std::{case.name.removeprefix('horizontal_')}({{a.x,a.y,a.z}})"
    if case.name in {"gt", "ge", "lt", "le"}:
        r = r[:-1] + "," + r.split(",")[1][:-1].replace(".y", ".z") + "}"
    if case.output == "Predicate":
        r = r[:-1] + " && " + r.split(" && ")[1][:-1].replace(".y", ".z") + ")"
    if case.name == "step": r = "R{double(b.x>=a.x),double(b.y>=a.y),double(b.z>=a.z)}"
    if case.name in {"exp", "sin", "cos", "pow_vector"}:
        m = m[:-1] + "," + m.split(",")[-1].rstrip("}").replace(".y()", ".z()") + "}"
        if case.name == "pow_vector":
            m = "M{mm::pow(a.x(),b.x()),mm::pow(a.y(),b.y()),mm::pow(a.z(),b.z())}"
    cases.append(replace(case, lines=(mapped.get(line,line),), reference=r, magnum=m,
                         bulk=case.name in {"assign","add","mul","dot","abs"}))

add(1608,"ctor_xyz","coordinate construction","sss","D{a,b,c}","M{a,b,c}","R{a,b,c}")
add(1611,"ctor_x_vec2","construction (X, vec2)","s2","D(a,b)","M{a,b.x(),b.y()}","R{a,b.x,b.y}")
add(1613,"ctor_vec2_z","construction (vec2, Z)","2s","D(a,b)","M{a,b}","R{a.x,a.y,b}")
add(1613,"ctor_vec2","construction (vec2, default Z)","2","D(a)","M{a,T(0)}","R{a.x,a.y,0}")
add((1615,1616),"ctor_copy","copy construction","v","D(a)","M(a)","a",bulk=True)
add(1625,"ctor_layout","layout-converting constructor","o","D(a)","M(a)","a",widths="mixed",bulk=True)
add(1625,"ctor_precision","precision-converting constructor","x","D(a)","M(a)","R{T(a.x),T(a.y),T(a.z)}",
    widths="converted")
add(1625,"ctor_point_broadcast","scalar point broadcast","p","D(a)","M(a)","a",widths="broadcast")
add(1628,"ctor_vec4","construction from vec4","4","D(a)","a.xyz()","a",widths="scalar")
add(1628,"ctor_vec4_broadcast","scalar vec4 broadcast","q","D(a)","a.xyz()","a",widths="native")
add(1631,"ctor_native_vec4","construction from SIMD vec4","4","D(a)","a.xyz()","a",widths="native")
add(1816,"cross","cross","vv","a.cross(b)","mm::cross(a,b)","cross(a,b)",dep=True,bulk=True)
add(1827,"distance","distance","vv","a.distance(b)","mm::Distance::pointPoint(a,b)",length("a-b"),
    dep=True,output="Scalar")
add(1829,"distance_squared","distanceSquared","vv","a.distanceSquared(b)","mm::Distance::pointPointSquared(a,b)",
    "dot(a-b,a-b)",dep=True,output="Scalar")
add(1842,"normalizex","normalizex (in place)","v","return a.normalizex()","a=a.normalized(); return a",
    f"a/R({length('a')})",dep=True)
add(1850,"normalizedx","normalizedx","v","a.normalizedx()","a.normalized()",f"a/R({length('a')})",dep=True)

groups = defaultdict(list)
for row in matched:
    if 1908 <= int(row["gfxmath_line"]) <= 2126:
        groups[row["magnum_call"].replace(" ", "")].append(row)
for call, rows in groups.items():
    coords = call.split("<")[1].split(">")[0].replace("'", "").split(",")
    name = "".join(coords)
    rank = len(coords)
    aliases = [row["dex_api"].split("::")[-1].split("(")[0] for row in rows]
    add([int(row["gfxmath_line"]) for row in rows], "swizzle_"+name, "/".join(aliases),
        "v", f"a.{name}()", call, ("R2" if rank==2 else "R")+"{"+",".join("a."+c for c in coords)+"}",
        output="Point2" if rank==2 else "Point")

for rank, get_line, set_line in ((1,2131,2138),(2,2146,2154),(3,2162,2169)):
    for indices in itertools.product(range(3), repeat=rank):
        template = ",".join(map(str,indices))
        ident = "".join(map(str,indices))
        coords = ["a."+"xyz"[i] for i in indices]
        args = ",".join("bcd"[:rank])
        ref = "; ".join(f"{coord}={arg}" for coord,arg in zip(coords,"bcd"[:rank]))+"; return a"
        scatter = f"a[{indices[0]}]=b; return a" if rank==1 else f"mm::scatter<{template}>(a,mm::Vector<{rank},T>{{{args}}})"
        gather = f"a[{indices[0]}]" if rank==1 else f"mm::gather<{template}>(a)"
        result = coords[0] if rank==1 else ("R2" if rank==2 else "R")+"{"+",".join(coords)+"}"
        add(get_line,"get"+ident,f"get<{template}>","v",f"a.template get<{template}>()",gather,result,
            output=("Scalar","Point2","Point")[rank-1])
        add(set_line,"set"+ident,f"set<{template}>","v"+"s"*rank,
            f"a.template set<{template}>({args}); return a",scatter,ref)

for line, name in ((2182,"store"),(2192,"store_a")):
    add(line,name,name,"v",f"a.{name}(out.values)",
        "Array3<T> out; std::copy_n(a.data(),3,out.values); return out","a",
        output="Array",bulk=name=="store")
for line, name in ((2205,"load"),(2215,"load_a")):
    add(line,name,name,"a",f"out.{name}(a._)","M(a.values)","a",bulk=name=="load")
add(2227,"load_double","load (double to float)","h","out.load(a.values)",
    "M(mm::Vector<3,double>(a.values))","R{T(a.x),T(a.y),T(a.z)}",widths="float")

for name,line in (("select",4788),("min",4834),("max",4857),("step",5240),("pow_vector",5254)):
    base_case = next(c for c in cases if c.name==name)
    cases.append(replace(base_case, name=name+"_layout", lines=(line,), label=base_case.label+" (mixed layout)",
                         fields="vo"+base_case.fields[2:], widths="mixed", bulk=False))
for line,name,letter,field in ((5563,"toFloat","f","v"),(5564,"toFloat","f","x"),
                               (5566,"toDouble","d","x"),(5567,"toDouble","d","v"),
                               (5735,"to_type<T>","f","x"),(5735,"to_type<T>","d","x"),
                               (5735,"to_type<T>","f","v"),(5735,"to_type<T>","d","v")):
    tag = "identity" if field=="v" else "converted"
    add(line,f"convert_{line}_{letter}_{tag}",name+" ("+tag+")",field,f"dex::{name}(a)","M(a)",
        "R{T(a.x),T(a.y),T(a.z)}",widths={"f":"float","d":"double"}[letter])

LAYOUTS = {"legacy":"", "packed":"pc", "padded":"pd"}


def variants(case):
    for letter, native in (("f",(4,8,16)),("d",(2,4,8))):
        for width, layout in [(1,k) for k in LAYOUTS]+[(w,"legacy") for w in native]:
            mode = case.widths
            if (mode in {"native","broadcast"} and width==1 or
                mode in {"scalar","mixed","converted","float","double"} and width!=1 or
                mode in {"float","double"} and mode[0]!=letter):
                continue
            others = list(LAYOUTS) if mode in {"mixed","converted","broadcast"} else [layout]
            for other in others:
                if mode=="mixed" and other==layout:
                    continue
                yield letter,width,layout,other



def render_spec(case):
    ordinary = base["render_case"](case)
    if case.name not in {"load","load_a","load_double","store","store_a"}:
        return ordinary
    start = ordinary.index("    template<class T,")
    stop = ordinary.index("    template<class T,",start+1)
    write = f"""    static constexpr bool directWrite = true;
    template<class Out,class In>
    static __forceinline void write(Out& out,const In& a) {{
        {case.dex};
    }}
"""
    return ordinary[:start]+write+ordinary[stop:]


def main():
    actual = {line for case in cases for line in case.lines}
    expected = {int(row["gfxmath_line"]) for row in matched}
    assert actual==expected, (expected-actual,actual-expected)
    BUILD.mkdir(exist_ok=True)
    render = base["render_case"]
    render.__globals__["body"] = lambda expr: expr + ";" if "; return " in expr or expr.startswith("return ") else "return "+expr+";"
    render.__globals__["FIELD"].update({"2":"Two","4":"Four","q":"UniformFour","o":"OtherPoint","h":"DoubleArray"})
    (BUILD/"specs.inc").write_text("\n".join(render_spec(c) for c in cases),encoding="ascii")
    expansion = []
    shards = [[] for _ in range(SHARDS)]
    for case in cases:
        for letter,width,layout,other in variants(case):
            alias = f"vec3{letter}"+(LAYOUTS[layout] if width==1 else str(width))
            source = other if other!=layout or case.widths=="broadcast" else ""
            ident = f"{case.name}_{alias}"+(f"_from_{source}" if source else "")
            label = case.label+(f" [{source} operand]" if source else "")
            dep = case.dependent and width==1
            bulk = case.bulk and width==1
            T = "float" if letter=="f" else "double"
            shards[len(expansion)%SHARDS].append(
                f'VEC3_CASE({ident}, {case.name}_spec, {T}, {width}, {layout}, {other}, "{alias}", "{label}", '
                f'{str(dep).lower()}, {str(bulk).lower()})')
            expansion.append((ident,label,"/".join(map(str,case.lines)),alias,width,dep,bulk,
                              case.dex,case.magnum,case.reference,case.domain,layout,other))
    for i, shard in enumerate(shards):
        (BUILD/f"cases-{i}.inc").write_text("\n".join(shard)+"\n",encoding="ascii")
    (BUILD/"shards.inc").write_text("".join(f"SHARD({i})\n" for i in range(SHARDS)),encoding="ascii")
    assert len({r[0] for r in expansion}) == len(expansion)
    with (BUILD/"expansion.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(("case","function","gfxmath_lines","dex_type","lanes","dependent","large","dex_expression",
                         "magnum_expression","oracle","domain","layout","operand_layout"))
        writer.writerows(expansion)
    print(f"{len(matched)} matched inventory rows, {len(cases)} operation variants, {len(expansion)} typed cases, "
          f"{sum(1+r[5]+r[6] for r in expansion)} workloads per profile")


if __name__=="__main__":
    main()

