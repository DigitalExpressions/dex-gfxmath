import csv
from dataclasses import dataclass
from pathlib import Path


WORK = Path(__file__).resolve().parents[1]
BUILD = WORK / "vec2-build"
FIELD = {
    "v": "Vector", "s": "Scalar", "m": "Mask", "i": "Index",
    "p": "UniformPoint", "u": "UniformScalar", "x": "ConvertedPoint", "a": "Value",
}


@dataclass(frozen=True)
class Case:
    lines: tuple
    name: str
    label: str
    fields: str
    dex: str
    magnum: str
    reference: str
    domain: str
    widths: str
    dependent: bool
    bulk: bool
    output: str


cases = []


def add(lines, name, label, fields, dex, magnum, reference, *,
        domain="Signed", widths="all", dep=False, bulk=False, output="Point"):
    source = (lines,) if isinstance(lines, int) else tuple(lines)
    cases.append(Case(source, name, label, fields, dex, magnum, reference, domain, widths, dep, bulk, output))


for op, three, four in (("min", 626, 631), ("max", 648, 653)):
    add(three, f"{op}3", f"{op}(a,b,c)", "vvv", f"dex::{op}(a,b,c)",
        f"mm::{op}(a,mm::{op}(b,c))", f"{op}(a,{op}(b,c))", dep=True)
    add(four, f"{op}4", f"{op}(a,b,c,d)", "vvvv", f"dex::{op}(a,b,c,d)",
        f"mm::{op}(a,mm::{op}(b,mm::{op}(c,d)))", f"{op}(a,{op}(b,{op}(c,d)))", dep=True)

add(660, "clamp", "clamp(a,lo,hi)", "vvv", "dex::clamp(a,b,c)", "mm::clamp(a,b,c)", "clamp(a,b,c)",
    domain="Bounds", dep=True)
add(665, "saturate", "saturate", "v", "dex::saturate(a)", "mm::clamp(a,T(0),T(1))", "clamp(a,R(0),R(1))",
    dep=True)
add(688, "mod", "mod", "vv", "dex::mod(a,b)", "mm::fmod(a,b)", "binary(a,b,[](double x,double y){return std::fmod(x,y);})",
    dep=True)
for op, line in (("lerp", 735), ("mix", 747)):
    add(line, op + "_scalar", op + "(scalar weight)", "vvs",
        f"dex::{op}(a,b,{'c' if op == 'lerp' else 'D(c)'})",
        "mm::lerp(a,b,c)", "a+(b-a)*R(c)", domain="Weight", dep=True)
    add(line, op + "_vector", op + "(coordinate weights)", "vvv",
        f"dex::{op}(a,b,c)", "mm::lerp(a,b,c)", "a+(b-a)*c", domain="Weight", dep=True)

add(1240, "ctor_zero", "default construction", "", "D{}", "M{}", "R(0)")
add(1242, "ctor_splat", "component splat", "s", "D(a)", "M(a)", "R(a)")
add(1244, "ctor_scalar_broadcast", "scalar broadcast", "u", "D(a)", "M(a)", "R(a)", widths="native")
add(1246, "ctor_xy", "coordinate construction", "ss", "D{a,b}", "M{a,b}", "R{a,b}")
add(1249, "ctor_copy", "copy construction", "v", "D(a)", "M(a)", "a", widths="native")
add(1250, "ctor_copy_scalar", "copy construction", "v", "D(a)", "M(a)", "a", widths="scalar", bulk=True)
add(1253, "ctor_point_broadcast", "scalar point broadcast", "p", "D(a)", "M(a)", "a", widths="native")
add(1254, "assign", "operator=", "vv", "a = b; return a", "a = b; return a", "b", bulk=True)
add(1256, "ctor_value", "Value construction", "a", "D(a)", "M(a.values)", "a")
add(1261, "ctor_precision", "precision-converting constructor", "x", "D(a)", "M(a)", "R{T(a.x), T(a.y)}",
    widths="scalar", bulk=True)
add(1266, "convert_precision", "explicit precision conversion operator", "x", "a.operator D()", "M(a)", "R{T(a.x), T(a.y)}",
    widths="scalar")
add(1270, "insert", "insert lane", "vip", "a.insert(b,c); return a", "a[b]=c; return a", "c",
    output="Insert")
add(1283, "extract", "extract lane", "vi", "a.extract(b)", "a[b]", "a", output="Extract")
add(1293, "index", "operator[] lane", "vi", "a[b]", "a[b]", "a", output="Extract")

for op, token, compound, binary in (("add", "+", 1338, 1370), ("sub", "-", 1346, 1372),
                                     ("mul", "*", 1354, 1376), ("div", "/", 1362, 1378)):
    add(compound, op + "_assign", f"operator{token}=(vector)", "vv", f"return a {token}= b",
        f"a {token}= b; return a", f"a {token} b", dep=True)
    add(binary, op, f"operator{token}(vector)", "vv", f"a {token} b", f"a {token} b", f"a {token} b",
        dep=True, bulk=True)
    add(compound, op + "_assign_scalar", f"operator{token}=(scalar)", "vs", f"return a {token}= D(b)",
        f"a {token}= {'M(b)' if token in '+-' else 'b'}; return a", f"a {token} R(b)", dep=True)
    add(binary, op + "_right_scalar", f"operator{token}(right scalar)", "vs", f"a {token} D(b)",
        f"a {token} {'M(b)' if token in '+-' else 'b'}", f"a {token} R(b)", dep=True)

add(1374, "negate", "unary minus", "v", "-a", "-a", "-a", dep=True)
for name, tok, line, pred, pline in (("gt", ">", 1385, "greaterThan", 1403),
                                    ("ge", ">=", 1389, "greaterThanOrEquals", 1406),
                                    ("lt", "<", 1392, "lessThan", 1409),
                                    ("le", "<=", 1396, "lessThanOrEquals", 1412)):
    add(line, name, f"operator{tok} numeric", "vv", f"a {tok} b", f"M(a {tok} b)",
        f"R{{double(a.x {tok} b.x),double(a.y {tok} b.y)}}")
    add(pline, pred, pred, "vv", f"a.{pred}(b)", f"(a {tok} b).all()",
        f"double(a.x {tok} b.x && a.y {tok} b.y)", output="Predicate")

for ident, line, d, m, r in (
    ("sum", 1415, "a.sum()", "a.sum()", "a.x+a.y"),
    ("product", 1417, "a.prod()", "a.product()", "a.x*a.y"),
    ("dot", 1419, "a.dot(b)", "mm::dot(a,b)", "a.x*b.x+a.y*b.y"),
    ("length", 1421, "a.length()", "a.length()", "std::sqrt(a.x*a.x+a.y*a.y)"),
    ("length_squared", 1423, "a.lengthSquared()", "a.dot()", "a.x*a.x+a.y*a.y"),
    ("free_add", 4771, "dex::add(a)", "a.sum()", "a.x+a.y"),
    ("horizontal_min", 4749, "dex::horizontal_min(a)", "a.min()", "std::min(a.x,a.y)"),
    ("horizontal_max", 4765, "dex::horizontal_max(a)", "a.max()", "std::max(a.x,a.y)"),
):
    add(line, ident, ident, "vv" if ident == "dot" else "v", d, m, r,
        dep=True, bulk=ident in {"dot","length_squared"}, output="Scalar")

add(1426, "normalize", "normalize (in place)", "v", "return a.normalize()",
    "a = a.normalized(); return a", "a/R(std::sqrt(a.x*a.x+a.y*a.y))", dep=True)
add(1434, "normalized", "normalized", "v", "a.normalized()", "a.normalized()",
    "a/R(std::sqrt(a.x*a.x+a.y*a.y))", dep=True)

for line, name, x, y in ((1470,"xy","x","y"),(1472,"uu","x","x"),(1474,"xx","x","x"),(1476,"uv","x","y"),
                         (1478,"yx","y","x"),(1480,"vu","y","x"),(1482,"yy","y","y"),(1484,"vv","y","y")):
    add(line, "swizzle_"+name, name+"()", "v", f"a.{name}()", f"mm::gather<'{x}','{y}'>(a)", f"R{{a.{x},a.{y}}}")
for i, x in enumerate(("x", "y")):
    add(1489, f"get{i}", f"get<{i}>", "v", f"a.template get<{i}>()", f"a[{i}]", f"a.{x}", output="Scalar")
    add(1497, f"set{i}", f"set<{i}>", "vs", f"a.template set<{i}>(b); return a",
        f"a[{i}]=b; return a", f"a.{x}=b; return a")
    for j, y in enumerate(("x", "y")):
        add(1505, f"get{i}{j}", f"get<{i},{j}>", "v", f"a.template get<{i},{j}>()",
            f"mm::gather<{i},{j}>(a)", f"R{{a.{x},a.{y}}}")
        add(1513, f"set{i}{j}", f"set<{i},{j}>", "vss", f"a.template set<{i},{j}>(b,c); return a",
            f"mm::scatter<{i},{j}>(a,M{{b,c}})", f"a.{x}=b; a.{y}=c; return a")

add(4701, "select", "select", "vvm", "dex::select(c,a,b)", "mm::lerp(b,a,c)", "c?a:b")
add(4710, "change_sign", "if_changeSign", "vm", "dex::if_changeSign(b,a)", "mm::lerp(a,-a,b)", "b?-a:a")
for line, name, op in ((4716,"add","+"),(4721,"sub","-"),(4726,"mul","*"),(4732,"div","/")):
    add(line, name+"_left_scalar", f"operator{op}(left scalar)", "vs", f"b {op} a",
        f"{'M(b)' if op in '+-' else 'b'} {op} a", f"R(b) {op} a", dep=True)
for op, line in (("min",4739),("max",4755)):
    add(line, op, f"{op}(vector)", "vv", f"dex::{op}(a,b)", f"mm::{op}(a,b)", f"{op}(a,b)", dep=True, bulk=True)
    add(line+5, op+"_scalar", f"{op}(scalar)", "vs", f"dex::{op}(a,b)", f"mm::{op}(a,b)", f"{op}(a,R(b))", dep=True)

for line, name in ((5078,"abs"),(5084,"exp"),(5090,"sqrt"),(5096,"sin"),(5102,"cos"),(5168,"floor"),(5174,"ceil")):
    mag = f"mm::{name}(a)"
    if name == "exp":
        mag = "M{mm::exp(a.x()),mm::exp(a.y())}"
    if name in {"sin","cos"}:
        mag = f"M{{mm::{name}(mm::Rad<T>{{a.x()}}),mm::{name}(mm::Rad<T>{{a.y()}})}}"
    add(line, name, name, "v", f"dex::{name}(a)", mag, f"unary(a,[](double x){{return std::{name}(x);}})",
        domain="Positive" if name == "sqrt" else "Signed", dep=True, bulk=name in {"abs","sqrt"})

add((5071,5116,5122,5128), "sign", "sign (nonzero)", "v", "dex::sign(a)", "mm::sign(a)",
    "unary(a,[](double x){return x<0?-1.0:1.0;})", dep=True)
add((5134,5139,5144), "step", "step", "vv", "dex::step(a,b)", "M(b>=a)",
    "R{double(b.x>=a.x),double(b.y>=a.y)}")
add(5150, "pow_vector", "pow(coordinate exponents)", "vv", "dex::pow(a,b)",
    "M{mm::pow(a.x(),b.x()),mm::pow(a.y(),b.y())}", "binary(a,b,[](double x,double y){return std::pow(x,y);})",
    domain="Positive", dep=True)
add(5156, "pow_scalar", "pow(scalar exponent)", "vs", "dex::pow(a,b)", "mm::pow(a,b)",
    "binary(a,R(b),[](double x,double y){return std::pow(x,y);})", domain="Positive", dep=True)


def widths(case):
    all_widths = [(letter, width) for letter, native in (("f",(4,8,16)),("d",(2,4,8)))
                  for width in (1,*native)]
    return [(letter,width) for letter,width in all_widths
            if case.widths=="all" or (case.widths=="scalar")==(width==1)]


def body(expression):
    if expression.startswith("return ") or expression.endswith("return a"):
        return expression + ";"
    return "return " + expression + ";"


def render_case(case):
    name = case.name
    keys = list("abcd"[:len(case.fields)])
    fields = ", ".join(FIELD[c] for c in case.fields)
    spec = [
        f"struct {name}_spec {{",
        f"    using Fields = std::tuple<{fields}>;",
        f"    static constexpr Domain domain = Domain::{case.domain};",
        f"    static constexpr Output mode = Output::{case.output};",
        f"    static constexpr bool dotFeedback = {'true' if case.name == 'dot' else 'false'};",
        "    template<class T, class D, class M, class R, class... A>",
        "    static __forceinline auto gfxmath(A... args) {",
    ]
    unpack = f"auto [{','.join(keys)}] = std::tuple{{args...}}; " if keys else ""
    for i, expr in enumerate((case.dex,case.magnum,case.reference)):
        if i:
            spec.extend(["    }", "    template<class T, class D, class M, class R, class... A>",
                         f"    static __forceinline auto {('gfxmath','magnum','reference')[i]}(A... args) {{"])
        spec.append(f"        {unpack}{body(expr)}")
    spec.extend(["    }", "};", ""])
    return "\n".join(spec)


def main():
    BUILD.mkdir(exist_ok=True)
    with (WORK / "benchmark-inventory.csv").open(newline="", encoding="utf-8") as file:
        matched = [r for r in csv.DictReader(file) if r["family"] == "vec2" and r["status"] in {"Match","Adapter","Restricted"}]
    target_lines = {int(r["gfxmath_line"]) for r in matched}
    actual = {line for case in cases for line in case.lines}
    if target_lines != actual:
        raise ValueError(f"Uncovered source lines: {target_lines-actual}, unknown lines: {actual-target_lines}")
    expansion = []
    with (BUILD / "specs.inc").open("w", encoding="ascii") as handle:
        for case in cases:
            handle.write(render_case(case)+"\n")
    with (BUILD / "cases.inc").open("w", encoding="ascii") as handle:
        for i, case in enumerate(cases):
            handle.write(f"#if BENCH_SHARD == {i % 8}\n")
            for letter,width in widths(case):
                T = "float" if letter=="f" else "double"
                alias = f"vec2{letter}" + (str(width) if width!=1 else "")
                ident = f"{case.name}_{alias}"
                dep = case.dependent and width==1
                bulk = case.bulk and width==1
                handle.write(f'VEC2_CASE({ident}, {case.name}_spec, {T}, {width}, "{alias}", "{case.label}", '
                             f'{str(dep).lower()}, {str(bulk).lower()})\n')
                expansion.append((ident, case, alias, width, dep, bulk))
            handle.write("#endif\n")
    with (BUILD / "expansion.csv").open("w", encoding="utf-8", newline="") as file:
        writer=csv.writer(file)
        writer.writerow(("case","function","gfxmath_lines","dex_type","lanes","dependent","large","dex_expression",
                         "magnum_expression","oracle","domain"))
        for ident,case,alias,width,dep,bulk in expansion:
            writer.writerow((ident,case.label,"/".join(map(str,case.lines)),alias,width,dep,bulk,
                             case.dex,case.magnum,case.reference,case.domain))
    print(f"{len(matched)} matched inventory rows, {len(cases)} operation variants, {len(expansion)} typed cases, "
          f"{sum(1+dep+bulk for _,_,_,_,dep,bulk in expansion)} workloads per profile")


if __name__ == "__main__":
    main()
