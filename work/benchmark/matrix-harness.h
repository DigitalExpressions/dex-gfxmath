#pragma once

#include "vec2-harness.h"

namespace matrixbench {
namespace mm=Magnum::Math;
using vecbench::Session;
using vecbench::Description;
using vecbench::Errors;
using vecbench::Kernel;

using RV=std::array<double,4>;
struct RM { std::array<RV,4> c{}; };

inline RM identity() {
    RM r{};
    for(int i=0;i<4;++i) r.c[i][i]=1;
    return r;
}
inline RM negativeIdentity() {
    RM r{};
    for(int i=0;i<4;++i) r.c[i][i]=-1;
    return r;
}
inline RV withW(RV v,double w) { v[3]=w; return v; }
inline RV operator*(const RM& m,const RV& v) {
    RV r{};
    for(int row=0;row<4;++row)
        for(int col=0;col<4;++col) r[row]+=m.c[col][row]*v[col];
    return r;
}
inline RM operator*(const RM& a,const RM& b) {
    RM r;
    for(int i=0;i<4;++i) r.c[i]=a*b.c[i];
    return r;
}
inline RV point(const RM& m,RV v) { return m*withW(v,1); }
inline RV direction(const RM& m,RV v) { return m*withW(v,0); }
inline RV project(const RM& m,RV v) {
    auto h=point(m,v);
    const double w=h[3];
    for(auto& x:h) x/=w;
    return h;
}
template<class T> RV cast(RV v) {
    for(auto& x:v) x=static_cast<T>(x);
    return v;
}
inline RM translation(RV p) {
    RM r=identity();
    r.c[3]=withW(p,1);
    return r;
}
inline RM scale(RV s) {
    RM r=identity();
    for(int i=0;i<3;++i) r.c[i][i]=s[i];
    return r;
}
inline RM replaceTranslation(RM m,RV p) { m.c[3]=withW(p,1); return m; }
inline RM replaceScale(RM m,RV v) {
    for(int i=0;i<3;++i) m.c[i][i]=v[i];
    return m;
}
inline RM replaceColumn(RM m,int i,RV v) { m.c[i&3]=v; return m; }
inline RM replaceRotation(RM m,const RM& r) {
    for(int i=0;i<3;++i) m.c[i]=r.c[i];
    return m;
}
inline RV diagonal(const RM& m) { return {m.c[0][0],m.c[1][1],m.c[2][2],m.c[3][3]}; }
inline RM transpose(const RM& m) {
    RM r;
    for(int i=0;i<4;++i)
        for(int j=0;j<4;++j) r.c[i][j]=m.c[j][i];
    return r;
}
inline RV unit(RV a) {
    const double len=std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]);
    for(int i=0;i<3;++i) a[i]/=len;
    return a;
}
inline RM rotation(double angle,RV axis) {
    axis=unit(axis);
    const double c=std::cos(angle),s=std::sin(angle);
    const auto x=axis[0],y=axis[1],z=axis[2];
    RM cross{{RV{0,z,-y,0},RV{-z,0,x,0},RV{y,-x,0,0},RV{0,0,0,0}}};
    RM r=identity();
    for(int i=0;i<3;++i)
        for(int j=0;j<3;++j) r.c[i][j]=c*(i==j)+(1-c)*axis[i]*axis[j]+s*cross.c[i][j];
    return r;
}
inline RV euler(const RM& a) {
    // Independent Rz * Ry * Rx decomposition, expressed in the dex angle convention.
    return {-std::atan2(a.c[1][2],a.c[2][2]),std::asin(std::clamp(a.c[0][2],-1.,1.)),
            -std::atan2(a.c[0][1],a.c[0][0]),0};
}
inline RM align(RV source,RV target) {
    source=unit(source);
    target=unit(target);
    RV axis{source[1]*target[2]-source[2]*target[1],source[2]*target[0]-source[0]*target[2],
            source[0]*target[1]-source[1]*target[0],0};
    const auto cosine=std::clamp(source[0]*target[0]+source[1]*target[1]+source[2]*target[2],-1.,1.);
    const double sine=std::sqrt(axis[0]*axis[0]+axis[1]*axis[1]+axis[2]*axis[2]);
    return sine<1e-14 ? identity() : rotation(std::atan2(sine,cosine),axis);
}
inline RM inverse(const RM& m) {
    // Double-precision Gauss-Jordan reference with pivoting, independent of both inverse implementations.
    double a[4][8]{};
    for(int r=0;r<4;++r) {
        for(int c=0;c<4;++c) a[r][c]=m.c[c][r];
        a[r][r+4]=1;
    }
    for(int c=0;c<4;++c) {
        int pivot=c;
        for(int r=c+1;r<4;++r)
            if(std::abs(a[r][c])>std::abs(a[pivot][c])) pivot=r;
        for(int i=0;i<8;++i) std::swap(a[c][i],a[pivot][i]);
        const double divisor=a[c][c];
        for(double& v:a[c]) v/=divisor;
        for(int r=0;r<4;++r) if(r!=c) {
            const double factor=a[r][c];
            for(int i=0;i<8;++i) a[r][i]-=factor*a[c][i];
        }
    }
    RM result;
    for(int r=0;r<4;++r) for(int c=0;c<4;++c) result.c[c][r]=a[r][c+4];
    return result;
}

struct Dense {};
struct Affine {};
struct Projective {};
struct Rigid {};
struct Scaled {};
struct ZeroTranslation {};
struct Vec3 {};
struct Vec4 {};
struct Point3 {};
struct Point4 {};
struct Batch3 {};
struct Axis3 {};
struct Axis4 {};
struct Scalar {};
struct Angle {};
struct Index {};
enum class Mode { Matrix, XYZ, XYZW, BatchXYZ };
enum class Feedback { None, PointX, MatrixFirst, TranslationX, Angle, ThenAngle };

inline RV randomVector(pilot::Random& rng,bool edge) {
    RV r=rng.point<4>();
    if(edge) r[3]=2.75;
    return r;
}
template<class Field>
RM randomMatrix(pilot::Random& rng,bool edge) {
    RM r=identity();
    if constexpr (std::is_same_v<Field,Rigid> || std::is_same_v<Field,Scaled>) {
        const double x=rng.coordinate()*.8, y=rng.coordinate()*.7,z=rng.coordinate()*.9;
        r=rotation(z,{0,0,1,0})*rotation(y,{0,1,0,0})*rotation(x,{1,0,0,0});
        if constexpr (std::is_same_v<Field,Scaled>)
            r=r*scale({.6+std::abs(rng.coordinate()),(edge?-1.:1.)*(.7+std::abs(rng.coordinate())),
                       .8+std::abs(rng.coordinate()),1});
    } else {
        for(int c=0;c<3;++c) for(int row=0;row<3;++row)
            r.c[c][row]=rng.coordinate()*.7+(c==row?1.:0.);
    }
    if constexpr (!std::is_same_v<Field,ZeroTranslation>) {
        r.c[3]=withW(randomVector(rng,edge),1);
        if(edge) r.c[3][0]=1.25;
    }
    if constexpr (std::is_same_v<Field,Dense>) {
        for(int c=0;c<4;++c) r.c[c][3]=rng.coordinate()*.8+(c==3?.7:0.);
    } else if constexpr (std::is_same_v<Field,Projective>) {
        for(int c=0;c<3;++c) r.c[c][3]=.1*rng.coordinate();
        r.c[3][3]=1.2+.1*rng.coordinate();
    }
    return r;
}
template<class Field> inline constexpr bool isMatrix =
    std::is_same_v<Field,Dense> || std::is_same_v<Field,Affine> || std::is_same_v<Field,Projective> ||
    std::is_same_v<Field,Rigid> || std::is_same_v<Field,Scaled> || std::is_same_v<Field,ZeroTranslation>;

template<class Spec,class MatrixScalar,class PointScalar,dex::vec3_layout Layout>
struct Fixture {
    using T=MatrixScalar;
    using F=PointScalar;
    using D=dex::Matrix4<T>;
    using M=mm::Matrix4<T>;
    using DP3=dex::vec3<F,Layout>;
    using MP3=mm::Vector3<F>;
    static constexpr auto layout=Layout;
    using Self=Fixture<Spec,T,F,Layout>;
    using Fields=typename Spec::Fields;
    using Indices=std::make_index_sequence<std::tuple_size_v<Fields>>;
    static constexpr bool batch=Spec::mode==Mode::BatchXYZ;
    static constexpr bool directWrite=Spec::direct;
    static constexpr std::size_t lanes=batch?4:1;
    using FeedbackScalar=std::conditional_t<Spec::feedback==Feedback::PointX,F,T>;

    template<class Field>
    static auto field(pilot::Random& rng,bool edge) {
        if constexpr(isMatrix<Field>) {
            const auto v=randomMatrix<Field>(rng,edge);
            std::array<dex::vec4<T>,4> dx;
            std::array<mm::Vector4<T>,4> mg;
            for(int c=0;c<4;++c) {
                dx[c]=pilot::point<dex::vec4<T>,T>(v.c[c]);
                mg[c]=pilot::point<mm::Vector4<T>,T>(v.c[c]);
            }
            return pilot::Pair{D(dx[0],dx[1],dx[2],dx[3]),M{mg[0],mg[1],mg[2],mg[3]}};
        } else if constexpr(std::is_same_v<Field,Index>) {
            const int i=static_cast<int>(rng.coordinate()*64);
            return pilot::Pair{i,i};
        } else if constexpr(std::is_same_v<Field,Scalar> || std::is_same_v<Field,Angle>) {
            const T value=T(rng.coordinate()*(std::is_same_v<Field,Angle>?1.4:1.));
            return pilot::Pair{value,value};
        } else if constexpr(std::is_same_v<Field,Batch3>) {
            std::array<F,4> x,y,z;
            std::array<MP3,4> mg;
            for(int i=0;i<4;++i) {
                const auto p=randomVector(rng,edge);
                x[i]=F(p[0]);y[i]=F(p[1]);z[i]=F(p[2]);
                mg[i]={x[i],y[i],z[i]};
            }
            using L=dex::Vector_t<F,4>;
            return pilot::Pair{dex::V3_t<F,4>{L().load(x.data()),L().load(y.data()),L().load(z.data())},mg};
        } else {
            auto v=randomVector(rng,edge);
            if constexpr (std::is_same_v<Field,Axis3> || std::is_same_v<Field,Axis4>) {
                // Both directions lie in a bounded cone about +Z, away from antiparallel alignment.
                v=unit({.65*v[0],.65*v[1],1.2,v[3]});
            }
            if constexpr (std::is_same_v<Field,Point3>) {
                return pilot::Pair{DP3{F(v[0]),F(v[1]),F(v[2])},MP3{F(v[0]),F(v[1]),F(v[2])}};
            } else if constexpr (std::is_same_v<Field,Point4>) {
                return pilot::Pair{pilot::point<dex::vec4<F>,F>(v),pilot::point<mm::Vector4<F>,F>(v)};
            } else if constexpr (std::is_same_v<Field,Vec3> || std::is_same_v<Field,Axis3>) {
                return pilot::Pair{dex::vec3<T>{T(v[0]),T(v[1]),T(v[2])},mm::Vector3<T>{T(v[0]),T(v[1]),T(v[2])}};
            } else {
                return pilot::Pair{pilot::point<dex::vec4<T>,T>(v),pilot::point<mm::Vector4<T>,T>(v)};
            }
        }
    }
    template<std::size_t... I>
    static auto make(pilot::Random& rng,bool edge,std::index_sequence<I...>) {
        auto parts=std::tuple{field<std::tuple_element_t<I,Fields>>(rng,edge)...};
        return pilot::Pair{std::tuple{std::get<I>(parts).dex...},std::tuple{std::get<I>(parts).magnum...}};
    }
    static auto inputs(pilot::Random& rng,bool edge=false) { return make(rng,edge,Indices{}); }
    using DexIn=decltype(std::declval<decltype(inputs(std::declval<pilot::Random&>()))>().dex);
    using MagIn=decltype(std::declval<decltype(inputs(std::declval<pilot::Random&>()))>().magnum);

    template<class Out>
    static __forceinline void writeDex(Out& out,const DexIn& row) {
        std::apply([&](const auto&... a){ Spec::template writeDex<Self>(out,a...); },row);
    }
    template<class Out>
    static __forceinline void writeMag(Out& out,const MagIn& row) {
        std::apply([&](const auto&... a){ Spec::template writeMag<Self>(out,a...); },row);
    }
    static __forceinline auto gfx(const DexIn& row) {
        if constexpr(Spec::direct) {
            D out;
            writeDex(out,row);
            return out;
        } else return std::apply([](const auto&... a){return Spec::template gfxmath<Self>(a...);},row);
    }
    template<class Out>
    static __forceinline void magInto(Out& out,const MagIn& row) {
        if constexpr(Spec::direct) writeMag(out,row);
        else if constexpr(batch) {
            const auto& m=std::get<0>(row);
            const auto& points=std::get<1>(row);
            for(int i=0;i<4;++i) out[i]=Spec::template magnum<Self>(m,points[i]);
        } else out=std::apply([](const auto&... a){return Spec::template magnum<Self>(a...);},row);
    }
    static __forceinline auto mag(const MagIn& row) {
        if constexpr(batch) {
            std::array<MP3,4> out;
            magInto(out,row);
            return out;
        } else if constexpr(Spec::direct) {
            M out;
            magInto(out,row);
            return out;
        } else return std::apply([](const auto&... a){return Spec::template magnum<Self>(a...);},row);
    }
    using DexOut=decltype(gfx(std::declval<const DexIn&>()));
    using MagOut=decltype(mag(std::declval<const MagIn&>()));

    template<class V> static RV refVector(const V& v) {
        RV r{};
        for(int i=0;i<int(V::Size);++i) r[i]=double(v[i]);
        return r;
    }
    template<class Field,class Value>
    static auto refInput(const Value& v,std::size_t lane) {
        if constexpr(isMatrix<Field>) {
            RM r;
            for(int col=0;col<4;++col) for(int row=0;row<4;++row) r.c[col][row]=double(v[col][row]);
            return r;
        } else if constexpr(std::is_same_v<Field,Index>) return v;
        else if constexpr(std::is_same_v<Field,Scalar> || std::is_same_v<Field,Angle>) return double(v);
        else if constexpr(std::is_same_v<Field,Batch3>) return refVector(v[lane]);
        else return refVector(v);
    }
    template<std::size_t... I>
    static auto expected(const MagIn& row,std::size_t lane,std::index_sequence<I...>) {
        return Spec::template reference<Self>(refInput<std::tuple_element_t<I,Fields>>(std::get<I>(row),lane)...);
    }
    static auto expected(const MagIn& row,std::size_t lane=0) { return expected(row,lane,Indices{}); }

    static void compare(Errors& err,const DexOut& dx,const MagOut& mg,const auto& expected,std::size_t lane,double tol) {
        if constexpr(Spec::mode==Mode::Matrix) {
            for(int c=0;c<4;++c) for(int i=0;i<4;++i)
                err.add(double(dx.col[c].extract(i)),double(mg[c][i]),expected.c[c][i],tol);
        } else if constexpr(batch) {
            const auto p=dx.extract(int(lane));
            err.add(double(p.x),double(mg[lane][0]),expected[0],tol);
            err.add(double(p.y),double(mg[lane][1]),expected[1],tol);
            err.add(double(p.z),double(mg[lane][2]),expected[2],tol);
        } else {
            err.add(double(dx.x),double(mg[0]),expected[0],tol);
            err.add(double(dx.y),double(mg[1]),expected[1],tol);
            err.add(double(dx.z),double(mg[2]),expected[2],tol);
            if constexpr(Spec::mode==Mode::XYZW) err.add(double(dx.w),double(mg[3]),expected[3],tol);
        }
    }

    template<bool Dex,class Row>
    static __forceinline void perturb(Row& row,FeedbackScalar previous) {
        const auto delta=previous*FeedbackScalar(.015625);
        if constexpr(Spec::feedback==Feedback::PointX) {
            if constexpr(Dex) std::get<1>(row).x+=delta;
            else std::get<1>(row).x()+=delta;
        } else if constexpr(Spec::feedback==Feedback::MatrixFirst || Spec::feedback==Feedback::TranslationX) {
            constexpr int c=Spec::feedback==Feedback::MatrixFirst?0:3;
            auto& m=std::get<0>(row);
            if constexpr(Dex) m.col[c].insert(0,m.col[c].extract(0)+delta);
            else m[c][0]+=delta;
        } else if constexpr(Spec::feedback==Feedback::Angle) std::get<0>(row)+=delta;
        else if constexpr(Spec::feedback==Feedback::ThenAngle) std::get<1>(row)+=delta;
    }

    template<bool Dex,class Out>
    static __forceinline FeedbackScalar feedbackValue(const Out& out) {
        if constexpr(Spec::mode==Mode::Matrix) {
            constexpr int c=Spec::feedback==Feedback::TranslationX?3:0;
            if constexpr(Dex) return out.col[c].extract(0);
            else return out[c][0];
        } else if constexpr(Dex) return out.x;
        else return out[0];
    }
    static FeedbackScalar refFeedback(const auto& out) {
        if constexpr(Spec::mode==Mode::Matrix)
            return FeedbackScalar(out.c[Spec::feedback==Feedback::TranslationX?3:0][0]);
        else return FeedbackScalar(out[0]);
    }
};

template<class C,bool Dex,bool Dependent>
__forceinline void runKernel(const void* ptr,void* dest,std::size_t blocks) {
    using I=std::conditional_t<Dex,typename C::DexIn,typename C::MagIn>;
    using O=std::conditional_t<Dex,typename C::DexOut,typename C::MagOut>;
    const auto* in=static_cast<const I*>(ptr);
    auto* out=static_cast<O*>(dest);
    if constexpr(Dependent) {
        typename C::FeedbackScalar previous=.25;
        O result;
        for(std::size_t i=0;i<blocks;++i) {
            auto row=in[i];
            C::template perturb<Dex>(row,previous);
            if constexpr(Dex) result=C::gfx(row);
            else C::magInto(result,row);
            previous=C::template feedbackValue<Dex>(result);
        }
        *out=result;
    } else {
        for(std::size_t i=0;i<blocks;++i) {
            if constexpr(Dex) {
                if constexpr(C::directWrite) C::writeDex(out[i],in[i]);
                else out[i]=C::gfx(in[i]);
            } else C::magInto(out[i],in[i]);
        }
    }
}

template<class Spec,class T,class F,dex::vec3_layout Layout,bool Dependent=false>
void execute(Session& s,const char* id,const char* operation,const char* type,const char* workload,
             std::size_t blocks,Kernel dex,Kernel magnum) {
    using C=Fixture<Spec,T,F,Layout>;
    const std::string full=std::string(id)+"_"+workload;
    if(!s.selected.empty() && !s.selected.contains(full)) return;
    ++s.cases;
    if(s.list) { std::cout<<full<<'\n'; return; }
    const auto outputs=Dependent?1:blocks;
    constexpr double tol=(std::is_same_v<T,float> || std::is_same_v<F,float>) ?
        (Dependent?3e-5:8e-6) : (Dependent?2e-12:3e-13);
    const char* precision=std::is_same_v<T,F>?(std::is_same_v<T,float>?"float":"double"):
        (std::is_same_v<T,float>?"float/double":"double/float");
    const Description desc{full.c_str(),operation,type,precision,workload,C::lanes,blocks,blocks*C::lanes,
        sizeof(typename C::DexIn),sizeof(typename C::MagIn),sizeof(typename C::DexOut),sizeof(typename C::MagOut),outputs,tol};

    pilot::Random rng;
    std::vector<typename C::DexIn> di;
    std::vector<typename C::MagIn> mi;
    di.reserve(blocks); mi.reserve(blocks);
    for(std::size_t i=0;i<blocks;++i) {
        auto pair=C::inputs(rng);
        di.push_back(pair.dex);
        mi.push_back(pair.magnum);
    }
    std::vector<typename C::DexOut> dout(outputs);
    std::vector<typename C::MagOut> mout(outputs);
    dex(di.data(),dout.data(),blocks);
    magnum(mi.data(),mout.data(),blocks);
    const auto validate=[&] {
        Errors errors;
        if constexpr(Dependent) {
            typename C::FeedbackScalar previous=.25;
            auto expected=C::expected(mi[0]);
            for(auto row:mi) {
                C::template perturb<false>(row,previous);
                expected=C::expected(row);
                previous=C::refFeedback(expected);
            }
            C::compare(errors,dout[0],mout[0],expected,0,tol);
        } else {
            for(std::size_t j=0;j<blocks;++j)
                for(std::size_t i=0;i<C::lanes;++i)
                    C::compare(errors,dout[j],mout[j],C::expected(mi[j],i),i,tol);
        }
        return errors;
    };
    auto correctness=validate();
    if constexpr(!Dependent) {
        const auto edge=C::inputs(rng,true);
        const auto dx=C::gfx(edge.dex);
        const auto mg=C::mag(edge.magnum);
        for(std::size_t i=0;i<C::lanes;++i) C::compare(correctness,dx,mg,C::expected(edge.magnum,i),i,tol);
    }
    if(!correctness.passed) {
        ++s.failures;
        vecbench::emit(desc,"failed",-1,-1,0,0,0,0,correctness);
        return;
    }
    if(s.checkOnly) {
        vecbench::emit(desc,"checked",-1,-1,0,0,0,0,correctness);
        return;
    }
    vecbench::measure(s,desc,dex,magnum,di.data(),mi.data(),dout.data(),mout.data(),correctness);
    const auto after=validate();
    if(!after.passed) {
        ++s.failures;
        vecbench::emit(desc,"failed_after_timing",-1,-1,0,0,0,0,after);
    }
}
}
