import csv
from dataclasses import dataclass
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
BUILD=WORK/"matrix-build"
SHARDS=6
cases=[]


@dataclass(frozen=True)
class Case:
    line: int
    name: str
    label: str
    fields: str
    dex: str
    magnum: str
    oracle: str
    output: str
    variant: str
    feedback: str
    bulk: bool
    contract: str
    direct: bool


def add(line,name,label,fields,dex,magnum,oracle,*,output="Matrix",variant="matrix",
        feedback="None",bulk=False,contract="",direct=False):
    if not contract:
        contract={"Matrix":"All 16 column-major entries.","XYZ":"Observe XYZ.","XYZW":"Observe XYZW.",
                  "BatchXYZ":"Observe XYZ for each of four points."}[output]
    cases.append(Case(line,name,label,fields,dex,magnum,oracle,output,variant,feedback,bulk,contract,direct))


add(6314,"ctor_identity","identity constructor (int tag)","","D(1)","M{}","identity()")
add(6316,"ctor_copy","copy constructor","G","D(a)","M(a)","a",bulk=True)
add(6328,"ctor_columns","constructor (four columns)","4444","D(a,b,c,d)","M{a,b,c,d}","RM{{a,b,c,d}}")
add(6328,"ctor_columns_default","constructor (three vec4 columns)","444","D(a,b,c)","M{a,b,c,M4{T(0),T(0),T(0),T(1)}}","RM{{a,b,c,RV{0,0,0,1}}}")
add(6333,"ctor_basis","constructor (three vec3 columns)","333","D(a,b,c)","M{M4{a,T(0)},M4{b,T(0)},M4{c,T(0)},M4{T(0),T(0),T(0),T(1)}}",
    "RM{{withW(a,0),withW(b,0),withW(c,0),RV{0,0,0,1}}}")
add(6339,"assign","operator=","G","out=a","out=a","a",bulk=True,direct=True)

add(6351,"transform_point_legacy","transformPoint (affine legacy overload)","Ap","a.transformPoint(b)","a.transformPoint(b)",
    "point(a,b)",output="XYZ",variant="legacy",feedback="PointX",bulk=True,contract="Affine, input W one, observe XYZ.")
add(6358,"transform_point_layout","transformPoint (affine layout template)","Ap","a.template transformPoint<Layout>(b)","a.transformPoint(b)",
    "point(a,b)",output="XYZ",variant="layouts",feedback="PointX",bulk=True,contract="Affine, input W one, preserve input layout.")
add(6366,"point_operator","operator* (affine point)","Ap","a*b","a.transformPoint(b)",
    "point(a,b)",output="XYZ",variant="layouts",feedback="PointX",contract="Affine, input W one, observe XYZ.")

for field,shape in (("A","affine"),("P","projective")):
    add(6374,"point4_"+shape,f"transformPoint (vec4 {shape})",field+"q","a.transformPoint(b)","a*M4{b.xyz(),T(1)}",
        "point(a,b)",output="XYZW",feedback="PointX",contract="Input W replaced by one; complete homogeneous result.")
    add(6427,"cartesian3_"+shape,f"transformPointCartesian (vec3 {shape})",field+"p","a.transformPointCartesian(b)",
        "MP3(a.transformPoint(M3(b)))","project(a,cast<T>(b))",output="XYZ",variant="mixed_layouts",feedback="PointX",
        bulk=shape=="projective",contract="Cast point XYZ to matrix precision, homogeneous divide, convert result to point precision.")
    add(6438,"cartesian4_"+shape,f"transformPointCartesian (vec4 {shape})",field+"q","a.transformPointCartesian(b)",
        "const auto h=a*M4{M3(b.xyz()),T(1)}; return MP4(h/h.w())",
        "project(a,cast<T>(b))",output="XYZW",variant="mixed",feedback="PointX",
        contract="Input W replaced by one; divide all four coordinates by nonzero output W; result in point precision.")
    add(6448,"cartesian_batch_"+shape,f"transformPointCartesian (four points {shape})",field+"b","a.template transformPointCartesian<F>(b)",
        "MP3(a.transformPoint(M3(b)))","project(a,cast<T>(b))",output="BatchXYZ",variant="mixed",
        bulk=shape=="projective",contract="Four XYZ points use one matrix; convert point precision at the API boundary.")

add(6489,"direction3","transformDir (vec3)","Ap","a.transformDir(b)","MP3(a.transformVector(M3(b)))",
    "direction(a,cast<T>(b))",output="XYZ",variant="mixed_layouts",feedback="PointX",bulk=True,
    contract="Input W zero; preserve point precision and layout; ignore translation.")
for field,shape in (("A","affine"),("P","projective")):
    add(6500,"direction4_"+shape,f"transformDir (vec4 {shape})",field+"q","a.transformDir(b)","MP4(a*M4{M3(b.xyz()),T(0)})",
        "direction(a,cast<T>(b))",output="XYZW",variant="mixed",feedback="PointX",
        contract="Input W zero; keep computed output W, convert to point precision.")
add(6511,"direction_batch_zero","transformDir (four points, zero translation)","Zb","a.template transformDir<F>(b)",
    "MP3(a.transformVector(M3(b)))","direction(a,cast<T>(b))",output="BatchXYZ",variant="same",
    bulk=True,contract="Four directions through a matrix with zero translation.")
add(6511,"direction_batch_affine","transformDir (four points, affine)","Ab","a.template transformDir<F>(b)",
    "MP3(a.transformVector(M3(b)))","direction(a,cast<T>(b))",output="BatchXYZ",variant="same",
    bulk=True,contract="Four directions through an affine matrix with nonzero translation.")
add(6511,"direction_batch_mixed","transformDir (four points, mixed precision)","Ab","a.template transformDir<F>(b)",
    "MP3(a.transformVector(M3(b)))","direction(a,cast<T>(b))",output="BatchXYZ",variant="different",
    bulk=True,contract="Mixed-precision fallback transforms four directions; translation may be nonzero.")

add(6548,"identity","identity()","","D::identity()","M{}","identity()")
for line,name,field,vec in ((6551,"translation","3","a"),(6554,"translation","4","a.xyz()"),
                           (6565,"scale","3","a"),(6568,"scale","4","a.xyz()"),(6571,"scale","s","M3(a)")):
    mag="translation" if name=="translation" else "scaling"
    ref="translation(a)" if name=="translation" else ("scale(RV{a,a,a,1})" if field=="s" else "scale(a)")
    kind={"3":"vec3","4":"vec4","s":"scalar"}[field]
    add(line,f"{name}_{kind}",f"{name} ({kind})",field,f"D::{name}(a)",f"M::{mag}({vec})",ref,
        contract="Construct an affine matrix; XYZ coordinates define the operation.")
for line,field in ((6558,"u"),(6562,"v")):
    kind="vec3" if field=="u" else "vec4"
    axis="b" if field=="u" else "b.xyz()"
    add(line,"rotation_"+kind,"rotation ("+kind+")","t"+field,"D::rotation(a,b)",
        f"M::rotation(mm::Rad<T>{{-a}},{axis})","rotation(-a,b)",feedback="Angle",
        contract="Unit XYZ axis; negative right-handed angle, W ignored.")
add(6574,"set_identity","setIdentity","","out.setIdentity()","out=M{}","identity()",direct=True)
add(6584,"set_inv_identity","setInvIdentity","","out.setInvIdentity()","out=M{mm::IdentityInit,T(-1)}","negativeIdentity()",direct=True)
add(6594,"get_translation","getTranslation","P","a.getTranslation()","a.translation()","a.c[3]",output="XYZ")
add(6602,"get_translation4","getTranslation4","P","a.getTranslation4()","a[3]","a.c[3]",output="XYZW")
for line,field in ((6607,"3"),(6616,"4")):
    kind="vec3" if field=="3" else "vec4"
    axis="b" if field=="3" else "b.xyz()"
    add(line,"translate_absolute_"+kind,"translateAbsolute ("+kind+")","G"+field,
        "D result(a); result.translateAbsolute(b); return result",
        f"M result(a); result[3]=M4{{{axis},T(1)}}; return result","replaceTranslation(a,b)")
for line,field in ((6624,"3"),(6628,"4")):
    kind="vec3" if field=="3" else "vec4"
    axis="b" if field=="3" else "b.xyz()"
    add(line,"then_translate_"+kind,"thenTranslate ("+kind+")","A"+field,
        "D result(a); result.thenTranslate(b); return result",
        f"M result(a); result=result*M::translation({axis}); return result","a*translation(b)",
        feedback="MatrixFirst",contract="Right multiplication, translation acts first.")
add(6631,"get_scale","getScale (diagonal XYZ)","G","a.getScale()","a.diagonal().xyz()","diagonal(a)",output="XYZ")
add(6634,"get_scale4","getScale4 (diagonal XYZ, W=1)","G","a.getScale4()","M4{a.diagonal().xyz(),T(1)}",
    "withW(diagonal(a),1)",output="XYZW")
for line,field in ((6639,"3"),(6650,"4")):
    kind="vec3" if field=="3" else "vec4"
    add(line,"scale_absolute_"+kind,"scaleAbsolute ("+kind+")","G"+field,
        "D result(a); result.scaleAbsolute(b); return result",
        "M result(a); result[0][0]=b[0]; result[1][1]=b[1]; result[2][2]=b[2]; return result","replaceScale(a,b)")
for line,field in ((6660,"3"),(6664,"4"),(6668,"s")):
    kind={"3":"vec3","4":"vec4","s":"scalar"}[field]
    arg={"3":"b","4":"b.xyz()","s":"M3(b)"}[field]
    ref="scale(RV{b,b,b,1})" if field=="s" else "scale(b)"
    add(line,"then_scale_"+kind,"thenScale ("+kind+")","A"+field,
        "D result(a); result.thenScale(b); return result",
        f"M result(a); result=result*M::scaling({arg}); return result","a*"+ref,
        feedback="MatrixFirst",contract="Right multiplication, scale acts first.")
for line,name,mode in ((6672,"getEulerRotation","XYZ"),(6690,"getEulerRotation4","XYZW")):
    euler="const auto e=mm::Quaternion<T>::fromMatrix(a.rotationScaling()).toEuler(); "
    result="M3{-T(e[0]),-T(e[1]),-T(e[2])}" if mode=="XYZ" else "M4{-T(e[0]),-T(e[1]),-T(e[2]),T(0)}"
    add(line,name,name+" (radians)","R",f"a.{name}()",euler+"return "+result,"euler(a)",
        output=mode,contract="Proper rotation away from gimbal lock; XYZ angles for Rz*Ry*Rx, sign convention converted.")
for line,field in ((6695,"u"),(6722,"v")):
    kind="vec3" if field=="u" else "vec4"
    axis="c" if field=="u" else "c.xyz()"
    mag=f"M result(a); const auto r=M::rotation(mm::Rad<T>{{-b}},{axis}); for(int i=0;i<3;++i) result[i]=r[i]; return result"
    add(line,"rotate_absolute_"+kind,"rotateAbsolute ("+kind+")","Gt"+field,
        "D result(a); result.rotateAbsolute(b,c); return result",mag,"replaceRotation(a,rotation(-b,c))",
        feedback="ThenAngle",contract="Replace basis, preserve entire translation column, unit XYZ axis.")
for line,field in ((6727,"u"),(6732,"v")):
    kind="vec3" if field=="u" else "vec4"
    axis="c" if field=="u" else "c.xyz()"
    add(line,"then_rotate_"+kind,"thenRotate ("+kind+")","At"+field,
        "D result(a); result.thenRotate(b,c); return result",
        f"M result(a); result=result*M::rotation(mm::Rad<T>{{-b}},{axis}); return result","a*rotation(-b,c)",
        feedback="ThenAngle",contract="Right multiplication with negative right-handed rotation angle.")
add(6735,"transpose","transpose (in place)","G","D result(a); result.transpose(); return result","a.transposed()","transpose(a)",feedback="MatrixFirst")
add(6749,"transposed","transposed","G","a.transposed()","a.transposed()","transpose(a)",feedback="MatrixFirst")
add(6761,"multiply_vector","multiply (vec4 XYZW)","G4","a.multiply(b)","a*b","a*b",output="XYZW",feedback="PointX",bulk=True)
add(6770,"multiply_replace_w","multiply (vec4, replace output W)","G4s",
    "T replacement=c; return a.multiply(b,replacement)","M4{(a*b).xyz(),c}","withW(a*b,c)",
    output="XYZW",feedback="PointX",contract="Input W participates, output W overwritten by supplied scalar.")
add(6781,"multiply_matrix","multiply (matrix in place)","GG","D result(a); result.multiply(b); return result",
    "M result(a); result=result*b; return result","a*b",feedback="MatrixFirst",bulk=True,contract="A*B; B acts first.")
add(6789,"multiplied_with","multipliedWith (matrix)","GG","a.multipliedWith(b)","a*b","a*b",
    feedback="MatrixFirst",bulk=True,contract="A*B; B acts first.")
for line,name,domain,mag in ((6793,"inversedNoScale","R","invertedRigid"),(6809,"inverseNoScale","R","invertedRigid"),
                             (6818,"inversed","I","inverted"),(6838,"inverse","I","inverted")):
    inplace=name in ("inverseNoScale","inverse")
    dex=f"D result(a); result.{name}(); return result" if inplace else f"a.{name}()"
    add(line,name,name+(" (rigid affine)" if domain=="R" else " (orthogonal scaled affine)"),domain,
        dex,f"a.{mag}()","inverse(a)",feedback="TranslationX",bulk=True,
        contract="Proper rigid basis" if domain=="R" else "Orthogonal scaled columns, nonsingular affine matrix; matched subset of Magnum general inverse.")
for line,name,field in ((6849,"rotationAlign","u"),(6870,"rotationAlign4","v")):
    a="a" if field=="u" else "a.xyz()"
    b="b" if field=="u" else "b.xyz()"
    add(line,name,name+" (unit directions)",field*2,f"D result; result.{name}(a,b); return result",
        f"M::from(mm::Quaternion<T>::rotation({b},{a}).toMatrix(),M3{{}})",
        "align(b,a)",contract="Unit nonantiparallel axes, target argument first in GfxMath and source first in MagnumMath.")
add(6874,"column_read","column (wrapped read)","Gi","D4(const_cast<D&>(a).column(b))","a[b&3]","a.c[b&3]",output="XYZW",
    contract="Observe four coordinates from the selected writable column reference; index wraps using i&3.")
add(6874,"column_write","column (wrapped update)","Gi4","D result(a); result.column(b)=c.vcl; return result",
    "M result(a); result[b&3]=c; return result","replaceColumn(a,b,c)",
    contract="Write to the selected column reference and observe the complete updated matrix.")

FIELD={"G":"Dense","A":"Affine","P":"Projective","R":"Rigid","I":"Scaled","Z":"ZeroTranslation",
       "3":"Vec3","4":"Vec4","p":"Point3","q":"Point4","b":"Batch3","u":"Axis3","v":"Axis4","s":"Scalar",
       "t":"Angle","i":"Index"}


def body(expr):
    if "; return " in expr or expr.startswith("return "):
        return expr+";"
    return "return "+expr+";"


def render(case):
    lines=[f"struct {case.name}_spec {{",
           "    using Fields=std::tuple<"+",".join(FIELD[c] for c in case.fields)+">;",
           f"    static constexpr Mode mode=Mode::{case.output};",
           f"    static constexpr Feedback feedback=Feedback::{case.feedback};",
           f"    static constexpr bool direct={str(case.direct).lower()};"]
    if case.direct:
        for lib,expr in (("writeDex",case.dex),("writeMag",case.magnum)):
            args=",const A&... args" if case.fields else ""
            binding="const auto& [a]=std::tie(args...); " if case.fields else ""
            lines.extend(["    template<class C,class Out,class... A>",
                          f"    static __forceinline void {lib}(Out& out{args}) {{",
                          "        using D=typename C::D; using M=typename C::M; using T=typename C::T;",
                          f"        {binding}{expr};","    }"])
    for lib,expr in (("gfxmath",case.dex),("magnum",case.magnum),("reference",case.oracle)):
        if case.direct and lib!="reference":
            continue
        keys=",".join("abcd"[:len(case.fields)])
        unpack=f"const auto& [{keys}]=std::tie(args...); " if keys else ""
        if case.direct and lib=="reference" and case.fields:
            unpack="const auto& [a]=std::tie(args...); "
        lines.extend(["    template<class C,class... A>",
                      f"    static __forceinline auto {lib}(const A&... args) {{",
                      "        using T=typename C::T; using F=typename C::F; using D=typename C::D; using M=typename C::M;",
                      "        using M3=mm::Vector3<T>; using M4=mm::Vector4<T>; using MP3=mm::Vector3<F>; using MP4=mm::Vector4<F>;",
                      "        using D4=dex::vec4<T>; static constexpr auto Layout=C::layout;",
                      f"        {unpack}{body(expr)}","    }"])
    return "\n".join([*lines,"};",""])


def variants(case):
    for t in ("f","d"):
        fs=(t,) if case.variant in {"matrix","legacy","layouts","same"} else (
            ("d" if t=="f" else "f"),) if case.variant=="different" else ("f","d")
        for f in fs:
            layouts=("legacy","packed","padded") if case.variant in {"layouts","mixed_layouts"} else ("legacy",)
            for layout in layouts:
                yield t,f,layout


def main():
    with (WORK/"benchmark-inventory.csv").open(newline="",encoding="utf-8") as file:
        matched=[r for r in csv.DictReader(file) if r["family"]=="Matrix4" and r["status"] in {"Match","Adapter","Restricted"}]
    expected={int(r["gfxmath_line"]) for r in matched}
    actual={c.line for c in cases}
    assert expected==actual,(expected-actual,actual-expected)
    BUILD.mkdir(exist_ok=True)
    typed=[]
    groups=[[] for _ in range(SHARDS)]
    specs=[{} for _ in range(SHARDS)]
    for case in cases:
        for t,f,layout in variants(case):
            type_name=f"Matrix4{t}"
            if "p" in case.fields or "q" in case.fields or "b" in case.fields:
                dim="4" if "q" in case.fields else "3"
                suffix={"legacy":"","packed":"pc","padded":"pd"}[layout]
                if case.output=="BatchXYZ": suffix="4"
                type_name+=f"/vec{dim}{f}{suffix}"
            id=case.name+"_"+type_name.replace("/","_")
            dependent=case.feedback!="None"
            n=4 if case.output=="BatchXYZ" else 1
            T={"f":"float","d":"double"}[t]
            F={"f":"float","d":"double"}[f]
            shard=len(typed)%SHARDS
            groups[shard].append(
                f'MATRIX_CASE({id}, {case.name}_spec, {T}, {F}, {layout}, "{type_name}", "{case.label}", '
                f'{str(dependent).lower()}, {str(case.bulk).lower()})')
            specs[shard][case.name]=case
            typed.append((id,case.label,case.line,type_name,n,dependent,case.bulk,case.dex,case.magnum,case.oracle,case.contract,
                          "same" if t==f else "mixed",case.feedback))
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
