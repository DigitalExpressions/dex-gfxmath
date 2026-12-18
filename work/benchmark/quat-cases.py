import csv
from dataclasses import dataclass
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
BUILD=WORK/"quat-build"
SHARDS=6
cases=[]


@dataclass(frozen=True)
class Case:
    line:int
    name:str
    label:str
    fields:str
    dex:str
    magnum:str
    reference:str
    mode:str
    feedback:str
    interp:str
    bulk:bool
    float_only:bool
    contract:str
    direct:bool


def add(line,name,label,fields,dex,magnum,reference,*,mode="Quaternion",feedback="None",
        interp="None",bulk=False,float_only=False,contract="",direct=False):
    if not contract:
        contract="All four XYZW quaternion components."
    cases.append(Case(line,name,label,fields,dex,magnum,reference,mode,feedback,interp,bulk,float_only,contract,direct))


add(6940,"identity","default construction","","D{}","M{}","Ref{0,0,0,1}")
add(6942,"ctor_vec4","construction from vec4","v","D(a)","M{a.xyz(),a.w()}","a")
add(6944,"ctor_xyzw","coordinate construction (XYZW)","ssss","D(a,b,c,d)","M{M3{a,b,c},d}","Ref{a,b,c,d}")
add(6946,"ctor_copy","copy construction","q","D(a)","M(a)","a",bulk=True)
add(6953,"axis_angle","fromAxisAngle (unit XYZ axis)","at","D::fromAxisAngle(a,b)","M::rotation(mm::Rad<T>{b},a.xyz())",
    "axisAngle(a,b)",feedback="Angle",contract="Unit XYZ axis; W ignored; positive Z rotation takes +X toward +Y.")
for line,name in ((6981,"normalize"),(6987,"normalized"),(6990,"normalizex"),(6996,"normalizedx")):
    inplace=name in ("normalize","normalizex")
    dx=f"D value(a); value.{name}(); return value" if inplace else f"a.{name}()"
    mg="M value(a); value=value.normalized(); return value" if inplace else "a.normalized()"
    add(line,name,name+(" (in place)" if inplace else ""),"q",dx,mg,"unit(a)",feedback="RawX",
        bulk=name=="normalized",contract="Finite nonzero quaternion, bounded norm; reference is unit length.")
add(7001,"hamilton","operator* (Hamilton product)","qq","a*b","a*b","hamilton(a,b)",feedback="RawX",bulk=True,
    contract="All four components; B acts first; no normalization.")
add(7015,"general_rotate","operator* (nonunit rotation, XYZ)","qv","(a*b).xyz()","a.transformVector(b.xyz())",
    "rotateReference(a,b)",mode="XYZ",feedback="PointX",bulk=True,
    contract="Finite nonzero quaternion; q*v*inverse(q); input W ignored and XYZ result observed.")
add(7028,"assign","operator=","q","out=a","out=a","a",direct=True,bulk=True)
for line,name in ((7042,"rotateSSE2"),(7058,"rotate")):
    add(line,name,name+" (unit quaternion, XYZ)","ud",f"a.{name}(b).xyz()","a.transformVectorNormalized(b.xyz())",
        "rotateReference(a,b)",mode="XYZ",feedback="PointX",bulk=True,
        contract="Unit quaternion, finite direction with W zero; XYZ result observed.")
add(7068,"inverse_unit","inverseUnitQ (unit conjugate)","u","a.inverseUnitQ()","a.conjugated()","conjugate(a)",
    contract="Unit quaternion; negate XYZ, retain W.")
add(7073,"inverse","inverse (nonunit)","q","a.inverse()","a.inverted()","inverse(a)",feedback="RawX",bulk=True,
    contract="Finite nonzero quaternion, representable squared norm and quotient.")
for line,kind in ((7108,"member"),(7120,"static")):
    for mode,label in (("Positive","positive dot"),("Negative","negative dot"),("Near","near-identical"),
                       ("NearNegative","near-opposite sign"),("Transition","near cutoff, float")):
        dx="D value(a); value.slerp(b,c); return value" if kind=="member" else "D::slerp(a,b,c)"
        mg="M value(a); value=mm::slerpShortestPath(value,b,c); return value" if kind=="member" else "mm::slerpShortestPath(a,b,c)"
        add(line,f"slerp_{kind}_{mode.lower()}",f"slerp ({kind}, {label})","uuw",dx,mg,
            "slerpReference(a,b,c)",mode="Orientation",feedback="Weight",interp=mode,
            float_only=mode=="Transition",contract="Unit inputs, shortest orientation path, t in [0,1], compare up to common sign.")


FIELD={"q":"RawQuat","u":"UnitQuat","v":"Vec4","d":"Direction","a":"Axis","s":"Scalar","t":"Angle","w":"Weight"}


def body(expr):
    if "; return " in expr or expr.startswith("return "):
        return expr+";"
    return "return "+expr+";"


def render(case):
    lines=[f"struct {case.name}_spec {{",
           "    using Fields=std::tuple<"+",".join(FIELD[c] for c in case.fields)+">;",
           f"    static constexpr Mode mode=Mode::{case.mode};",
           f"    static constexpr Feedback feedback=Feedback::{case.feedback};",
           f"    static constexpr Interpolation interp=Interpolation::{case.interp};",
           f"    static constexpr bool directWrite={str(case.direct).lower()};"]
    if case.direct:
        lines.extend(["    template<class Out,class In>",
                      "    static __forceinline void write(Out& out,const In& a) { out=a; }"])
    for lib,expr in (("gfxmath",case.dex),("magnum",case.magnum),("reference",case.reference)):
        if case.direct and lib!="reference":
            continue
        keys=",".join("abcd"[:len(case.fields)])
        unpack=f"const auto& [{keys}]=std::tie(args...); " if keys else ""
        lines.extend(["    template<class T,class D,class M,class... A>",
                      f"    static __forceinline auto {lib}(const A&... args) {{",
                      "        using M3=mm::Vector3<T>;",
                      f"        {unpack}{body(expr)}","    }"])
    return "\n".join([*lines,"};",""])


def main():
    with (WORK/"benchmark-inventory.csv").open(newline="",encoding="utf-8") as file:
        matched=[r for r in csv.DictReader(file) if r["family"]=="Quaternion" and r["status"] in {"Match","Adapter","Restricted"}]
    expected={int(r["gfxmath_line"]) for r in matched}
    assert expected=={c.line for c in cases}
    BUILD.mkdir(exist_ok=True)
    typed=[]
    groups=[[] for _ in range(SHARDS)]
    specs=[{} for _ in range(SHARDS)]
    for case in cases:
        for t,T,widths,large_width in (("f","float",(1,4,8,16),8),("d","double",(1,2,4,8),4)):
            if case.float_only and t=="d":
                continue
            for n in widths:
                type_name=f"Quat{t}"+(str(n) if n!=1 else "")
                id=case.name+"_"+type_name
                dep=case.feedback!="None" and n==1
                bulk=case.bulk and n in (1,large_width)
                shard=len(typed)%SHARDS
                groups[shard].append(
                    f'QUAT_CASE({id}, {case.name}_spec, {T}, {n}, "{type_name}", "{case.label}", '
                    f'{str(dep).lower()}, {str(bulk).lower()})')
                specs[shard][case.name]=case
                typed.append((id,case.label,case.line,type_name,n,dep,bulk,case.dex,case.magnum,case.reference,case.contract,
                              "shortest sign" if case.interp!="None" else "none",case.feedback))
    for i,group in enumerate(groups):
        (BUILD/f"cases-{i}.inc").write_text("\n".join(group)+"\n",encoding="ascii")
        (BUILD/f"specs-{i}.inc").write_text("\n".join(render(c) for c in specs[i].values()),encoding="ascii")
    (BUILD/"shards.inc").write_text("".join(f"SHARD({i})\n" for i in range(SHARDS)),encoding="ascii")
    assert len({r[0] for r in typed})==len(typed)
    with (BUILD/"expansion.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.writer(file)
        writer.writerow(("case","function","gfxmath_lines","dex_type","lanes","dependent","large","dex_expression",
                         "magnum_expression","oracle","components","conversion","feedback"))
        writer.writerows(typed)
    print(f"{len(matched)} matched inventory rows, {len(cases)} operation variants, {len(typed)} typed cases, "
          f"{sum(1+r[5]+r[6] for r in typed)} workloads per profile")


if __name__=="__main__":
    main()
