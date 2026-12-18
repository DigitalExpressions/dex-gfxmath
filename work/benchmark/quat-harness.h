#pragma once

#include "vec2-harness.h"

namespace quatbench {
namespace mm=Magnum::Math;
using vecbench::Session;
using vecbench::Description;
using vecbench::Errors;
using vecbench::Kernel;

using Ref=std::array<double,4>;
inline double dot(Ref a,Ref b) {
    double sum=0;
    for(int i=0;i<4;++i) sum+=a[i]*b[i];
    return sum;
}
inline Ref scale(Ref a,double s) {
    for(auto& c:a) c*=s;
    return a;
}
inline Ref unit(Ref q) { return scale(q,1/std::sqrt(dot(q,q))); }
inline Ref conjugate(Ref q) { return {-q[0],-q[1],-q[2],q[3]}; }
inline Ref inverse(Ref q) { return scale(conjugate(q),1/dot(q,q)); }
inline Ref hamilton(Ref a,Ref b) {
    return {a[3]*b[0]+a[0]*b[3]+a[1]*b[2]-a[2]*b[1],
            a[3]*b[1]-a[0]*b[2]+a[1]*b[3]+a[2]*b[0],
            a[3]*b[2]+a[0]*b[1]-a[1]*b[0]+a[2]*b[3],
            a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2]};
}
inline Ref rotateReference(Ref q,Ref v) {
    v[3]=0;
    return hamilton(hamilton(q,v),inverse(q));
}
inline Ref axisAngle(Ref axis,double angle) {
    const double s=std::sin(angle*.5);
    return {axis[0]*s,axis[1]*s,axis[2]*s,std::cos(angle*.5)};
}
inline Ref slerpReference(Ref a,Ref b,double t) {
    a=unit(a);
    b=unit(b);
    double d=dot(a,b);
    if(d<0) { b=scale(b,-1); d=-d; }
    d=std::clamp(d,0.,1.);
    double w0=1-t,w1=t;
    if(d<1-1e-12) {
        const double angle=std::acos(d),denominator=std::sin(angle);
        w0=std::sin((1-t)*angle)/denominator;
        w1=std::sin(t*angle)/denominator;
    }
    Ref r;
    for(int i=0;i<4;++i) r[i]=w0*a[i]+w1*b[i];
    return unit(r);
}
inline Ref sameSign(Ref q,Ref expected) { return dot(q,expected)<0?scale(q,-1):q; }

struct RawQuat {};
struct UnitQuat {};
struct Vec4 {};
struct Direction {};
struct Axis {};
struct Scalar {};
struct Angle {};
struct Weight {};
enum class Mode { Quaternion, XYZ, Orientation };
enum class Feedback { None, RawX, PointX, Angle, Weight };
enum class Interpolation { None, Positive, Negative, Near, NearNegative, Transition };

inline Ref randomAxis(pilot::Random& rng,bool edge) {
    Ref v=rng.point<4>();
    v[2]+=v[2]>=0?.5:-.5;
    const auto len=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    for(int i=0;i<3;++i) v[i]/=len;
    if(edge) v[3]=2.75;
    return v;
}
inline Ref randomUnit(pilot::Random& rng) {
    auto q=rng.point<4>();
    q[3]+=q[3]>=0?.5:-.5;
    return unit(q);
}
inline std::pair<Ref,Ref> randomSlerp(pilot::Random& rng,Interpolation mode,bool edge) {
    const Ref a=randomUnit(rng);
    const auto axis=randomAxis(rng,false);
    const auto u=(1+rng.coordinate())*.5;
    double angle=.35+2.55*u;
    if(mode==Interpolation::Near || mode==Interpolation::NearNegative) angle=edge?0:1e-7*(1+u);
    else if(mode==Interpolation::Transition) angle=.025+.035*u;
    Ref b=unit(hamilton(a,axisAngle(axis,angle)));
    if(mode==Interpolation::Negative || mode==Interpolation::NearNegative) b=scale(b,-1);
    return {a,b};
}

template<class T> Ref reference(const mm::Quaternion<T>& a) {
    const auto v=a.vector();
    return {double(v[0]),double(v[1]),double(v[2]),double(a.scalar())};
}
template<class T> Ref reference(const mm::Vector4<T>& v) {
    return {double(v[0]),double(v[1]),double(v[2]),double(v[3])};
}
template<class T> mm::Quaternion<T> magQuat(Ref q) {
    return {{T(q[0]),T(q[1]),T(q[2])},T(q[3])};
}
template<class T> dex::Quaternion<T> dexQuat(Ref q) {
    return {T(q[0]),T(q[1]),T(q[2]),T(q[3])};
}

inline void compareReference(Errors& errors,Ref dx,Ref mg,Ref ref,Mode mode,double tol) {
    if(mode==Mode::Orientation) {
        dx=sameSign(dx,ref);
        mg=sameSign(mg,ref);
        errors.add(std::sqrt(dot(dx,dx)),std::sqrt(dot(mg,mg)),1,tol);
    }
    for(int i=0;i<(mode==Mode::XYZ?3:4);++i)
        errors.add(dx[i],mg[i],ref[i],tol);
}

template<class Spec,class T,std::size_t N>
struct Fixture {
    using L=dex::Vector_t<T,N>;
    using D=dex::Quaternion<L>;
    using M=mm::Quaternion<T>;
    using Fields=typename Spec::Fields;
    using Indices=std::make_index_sequence<std::tuple_size_v<Fields>>;
    static constexpr bool directWrite=Spec::directWrite;

    static L pack(const std::array<T,N>& data) {
        if constexpr(N==1) return data[0];
        else return L().load(data.data());
    }
    static auto quaternionInput(const std::array<Ref,N>& q) {
        std::array<T,N> x,y,z,w;
        std::array<M,N> mag;
        for(std::size_t i=0;i<N;++i) {
            x[i]=T(q[i][0]);y[i]=T(q[i][1]);z[i]=T(q[i][2]);w[i]=T(q[i][3]);
            mag[i]={{x[i],y[i],z[i]},w[i]};
        }
        return pilot::Pair{D{pack(x),pack(y),pack(z),pack(w)},mag};
    }

    template<class Field>
    static auto input(pilot::Random& rng,bool edge) {
        if constexpr(std::is_same_v<Field,RawQuat> || std::is_same_v<Field,UnitQuat>) {
            std::array<Ref,N> q;
            for(std::size_t i=0;i<N;++i) {
                q[i]=randomUnit(rng);
                if constexpr(std::is_same_v<Field,RawQuat>)
                    q[i]=scale(q[i],edge?.5:.55+1.9*(1+rng.coordinate())*.5);
            }
            return quaternionInput(q);
        } else if constexpr(std::is_same_v<Field,Scalar> || std::is_same_v<Field,Angle> || std::is_same_v<Field,Weight>) {
            std::array<T,N> values;
            for(std::size_t i=0;i<N;++i) {
                const double r=rng.coordinate();
                if constexpr(std::is_same_v<Field,Weight>) values[i]=edge?T(i%2):T(.1+.8*(1+r)*.5);
                else if constexpr(std::is_same_v<Field,Angle>) values[i]=edge?T(1.5707963267948966):T(3*r);
                else values[i]=T(r);
            }
            return pilot::Pair{pack(values),values};
        } else {
            std::array<T,N> x,y,z,w;
            std::array<mm::Vector4<T>,N> mag;
            for(std::size_t i=0;i<N;++i) {
                auto p=rng.point<4>();
                if constexpr(std::is_same_v<Field,Axis>) p=randomAxis(rng,edge);
                else if constexpr(std::is_same_v<Field,Direction>) {
                    p[3]=0;
                    if(edge && i%2==0) p={0,0,0,0};
                } else if(edge) p[3]=2.75;
                x[i]=T(p[0]);y[i]=T(p[1]);z[i]=T(p[2]);w[i]=T(p[3]);
                mag[i]={x[i],y[i],z[i],w[i]};
            }
            return pilot::Pair{dex::vec4<L>{pack(x),pack(y),pack(z),pack(w)},mag};
        }
    }
    template<std::size_t... I>
    static auto make(pilot::Random& rng,bool edge,std::index_sequence<I...>) {
        auto parts=std::tuple{input<std::tuple_element_t<I,Fields>>(rng,edge)...};
        return pilot::Pair{std::tuple{std::get<I>(parts).dex...},std::tuple{std::get<I>(parts).magnum...}};
    }
    static auto inputs(pilot::Random& rng,bool edge=false) {
        if constexpr(Spec::interp==Interpolation::None) return make(rng,edge,Indices{});
        else {
            std::array<Ref,N> a,b;
            for(std::size_t i=0;i<N;++i) {
                const auto pair=randomSlerp(rng,Spec::interp,edge);
                a[i]=pair.first;b[i]=pair.second;
            }
            const auto first=quaternionInput(a),second=quaternionInput(b);
            const auto weight=input<Weight>(rng,edge);
            return pilot::Pair{std::tuple{first.dex,second.dex,weight.dex},
                               std::tuple{first.magnum,second.magnum,weight.magnum}};
        }
    }

    using DexIn=decltype(std::declval<decltype(inputs(std::declval<pilot::Random&>()))>().dex);
    using MagIn=decltype(std::declval<decltype(inputs(std::declval<pilot::Random&>()))>().magnum);
    static __forceinline void writeDex(D& out,const DexIn& row) { Spec::write(out,std::get<0>(row)); }

    static __forceinline auto gfx(const DexIn& row) {
        if constexpr(directWrite) {
            D out;
            writeDex(out,row);
            return out;
        } else return std::apply([](const auto&... a){return Spec::template gfxmath<T,D,M>(a...);},row);
    }
    template<std::size_t... I>
    static __forceinline auto pointMag(const MagIn& row,std::size_t lane,std::index_sequence<I...>) {
        return Spec::template magnum<T,D,M>(std::get<I>(row)[lane]...);
    }
    template<class Out>
    static __forceinline void magInto(Out& out,const MagIn& row) {
        if constexpr(directWrite) {
            for(std::size_t i=0;i<N;++i) Spec::write(out[i],std::get<0>(row)[i]);
        } else {
            for(std::size_t i=0;i<N;++i) out[i]=pointMag(row,i,Indices{});
        }
    }
    static __forceinline auto mag(const MagIn& row) {
        if constexpr(directWrite) {
            std::array<M,N> points;
            magInto(points,row);
            return points;
        } else {
            using Point=decltype(pointMag(row,0,Indices{}));
            std::array<Point,N> points;
            magInto(points,row);
            return points;
        }
    }
    using DexOut=decltype(gfx(std::declval<const DexIn&>()));
    using MagOut=decltype(mag(std::declval<const MagIn&>()));

    template<class Value>
    static auto oracleInput(const Value& v) {
        if constexpr(std::is_arithmetic_v<Value>) return double(v);
        else return reference(v);
    }
    template<std::size_t... I>
    static auto expected(const MagIn& row,std::size_t lane,std::index_sequence<I...>) {
        return Spec::template reference<T,D,M>(oracleInput(std::get<I>(row)[lane])...);
    }
    static auto expected(const MagIn& row,std::size_t lane=0) { return expected(row,lane,Indices{}); }

    static double scalar(const L& v,std::size_t lane) {
        if constexpr(N==1) return double(v);
        else return double(v.extract(int(lane)));
    }
    static Ref dexRef(const DexOut& out,std::size_t lane) {
        Ref r{scalar(out.x,lane),scalar(out.y,lane),scalar(out.z,lane),0};
        if constexpr(Spec::mode!=Mode::XYZ) r[3]=scalar(out.w,lane);
        return r;
    }
    static Ref magRef(const MagOut& out,std::size_t i) {
        if constexpr(Spec::mode==Mode::XYZ) return {double(out[i][0]),double(out[i][1]),double(out[i][2]),0};
        else return reference(out[i]);
    }
    static void validate(Errors& errors,const DexOut& dx,const MagOut& mg,const Ref& ref,std::size_t lane,double tol) {
        compareReference(errors,dexRef(dx,lane),magRef(mg,lane),ref,Spec::mode,tol);
    }
    template<bool Dex,class Row>
    static __forceinline void perturb(Row& row,T previous) {
        const T delta=previous*T(.015625);
        if constexpr(Spec::feedback==Feedback::RawX) {
            if constexpr(Dex) std::get<0>(row).x+=delta;
            else std::get<0>(row)[0].vector().x()+=delta;
        } else if constexpr(Spec::feedback==Feedback::PointX) {
            if constexpr(Dex) std::get<1>(row).x+=delta;
            else std::get<1>(row)[0].x()+=delta;
        } else if constexpr(Spec::feedback==Feedback::Angle) {
            if constexpr(Dex) std::get<1>(row)+=delta;
            else std::get<1>(row)[0]+=delta;
        } else if constexpr(Spec::feedback==Feedback::Weight) {
            if constexpr(Dex) std::get<2>(row)+=delta;
            else std::get<2>(row)[0]+=delta;
        }
    }
    template<bool Dex,class Out>
    static __forceinline T feedbackValue(const Out& out) {
        T x;
        if constexpr(Dex) x=out.x;
        else if constexpr(Spec::mode==Mode::XYZ) x=out[0][0];
        else x=out[0].vector()[0];
        if constexpr(Spec::feedback==Feedback::Weight) return std::abs(x);
        else return x;
    }
    static T refFeedback(const Ref& ref) {
        if constexpr(Spec::feedback==Feedback::Weight) return T(std::abs(ref[0]));
        else return T(ref[0]);
    }
};

template<class C,bool Dex,bool Dependent>
__forceinline void runKernel(const void* ptr,void* dest,std::size_t blocks) {
    using I=std::conditional_t<Dex,typename C::DexIn,typename C::MagIn>;
    using O=std::conditional_t<Dex,typename C::DexOut,typename C::MagOut>;
    const auto* in=static_cast<const I*>(ptr);
    auto* out=static_cast<O*>(dest);
    if constexpr(Dependent) {
        using T=decltype(C::refFeedback(Ref{}));
        T previous=.25;
        O result;
        for(std::size_t i=0;i<blocks;++i) {
            auto row=in[i];
            C::template perturb<Dex>(row,previous);
            if constexpr(Dex) result=C::gfx(row);
            else C::magInto(result,row);
            previous=C::template feedbackValue<Dex>(result);
        }
        *out=result;
    } else for(std::size_t i=0;i<blocks;++i) {
        if constexpr(Dex) {
            if constexpr(C::directWrite) C::writeDex(out[i],in[i]);
            else out[i]=C::gfx(in[i]);
        } else C::magInto(out[i],in[i]);
    }
}

template<class Spec,class T,std::size_t N,bool Dependent=false>
void execute(Session& s,const char* id,const char* operation,const char* type,const char* workload,
             std::size_t points,Kernel dex,Kernel magnum) {
    using C=Fixture<Spec,T,N>;
    const std::string full=std::string(id)+"_"+workload;
    if(!s.selected.empty() && !s.selected.contains(full)) return;
    ++s.cases;
    if(s.list) { std::cout<<full<<'\n'; return; }
    const auto blocks=points/N,outputs=Dependent?1:blocks;
    constexpr double tol=std::is_same_v<T,float>?(Dependent?3e-5:8e-6):(Dependent?2e-12:3e-13);
    const Description desc{full.c_str(),operation,type,std::is_same_v<T,float>?"float":"double",workload,N,blocks,points,
        sizeof(typename C::DexIn),sizeof(typename C::MagIn),sizeof(typename C::DexOut),sizeof(typename C::MagOut),outputs,tol};

    pilot::Random rng;
    std::vector<typename C::DexIn> di;
    std::vector<typename C::MagIn> mi;
    di.reserve(blocks); mi.reserve(blocks);
    for(std::size_t i=0;i<blocks;++i) {
        const auto pair=C::inputs(rng);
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
            T previous=.25;
            Ref expected=C::expected(mi[0]);
            for(auto row:mi) {
                C::template perturb<false>(row,previous);
                expected=C::expected(row);
                previous=C::refFeedback(expected);
            }
            C::validate(errors,dout[0],mout[0],expected,0,tol);
        } else for(std::size_t j=0;j<blocks;++j)
            for(std::size_t i=0;i<N;++i) C::validate(errors,dout[j],mout[j],C::expected(mi[j],i),i,tol);
        return errors;
    };
    auto correctness=validate();
    if constexpr(!Dependent) {
        const auto edge=C::inputs(rng,true);
        const auto dx=C::gfx(edge.dex);
        const auto mg=C::mag(edge.magnum);
        for(std::size_t i=0;i<N;++i) C::validate(correctness,dx,mg,C::expected(edge.magnum,i),i,tol);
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
