#pragma once

#include "vec2-harness.h"

namespace vecbench3 {
namespace mm = Magnum::Math;
using vecbench::Session;
using vecbench::Description;
using vecbench::Errors;
using vecbench::Kernel;
using vecbench::Domain;
using vecbench::Vector;
using vecbench::Scalar;
using vecbench::Mask;
using vecbench::Index;
using vecbench::UniformPoint;
using vecbench::UniformScalar;
using vecbench::ConvertedPoint;
using vecbench::Value;
using R2 = vecbench::R;

struct R {
    double x,y,z;
    R() : R(0) {}
    explicit R(double value) : R(value,value,value) {}
    R(double x,double y,double z) : x(x),y(y),z(z) {}
};

inline R operator+(R a,R b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
inline R operator-(R a,R b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
inline R operator-(R a) { return {-a.x,-a.y,-a.z}; }
inline R operator*(R a,R b) { return {a.x*b.x,a.y*b.y,a.z*b.z}; }
inline R operator/(R a,R b) { return {a.x/b.x,a.y/b.y,a.z/b.z}; }
inline R min(R a,R b) { return {std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)}; }
inline R max(R a,R b) { return {std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)}; }
inline R clamp(R a,R b,R c) { return max(b,min(a,c)); }
inline double dot(R a,R b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline R cross(R a,R b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
template<class Fn> R unary(R a,Fn fn) { return {fn(a.x),fn(a.y),fn(a.z)}; }
template<class Fn> R binary(R a,R b,Fn fn) { return {fn(a.x,b.x),fn(a.y,b.y),fn(a.z,b.z)}; }
inline double first(R a) { return a.x; }
inline double first(double a) { return a; }
template<class T>
void compare(Errors& errors,T d,T m,T expected,double tolerance) { errors.add(d,m,expected,tolerance); }
inline void compare(Errors& errors,R d,R m,R expected,double tolerance) {
    errors.add(d.x,m.x,expected.x,tolerance);
    errors.add(d.y,m.y,expected.y,tolerance);
    errors.add(d.z,m.z,expected.z,tolerance);
}

struct Two {};
struct Four {};
struct UniformFour {};
struct OtherPoint {};
struct DoubleArray {};
enum class Output { Point, Point2, Scalar, Predicate, Extract, Insert, Array };
template<class T> struct Array3 { T values[3]; };
template<class Field> inline constexpr bool perLane =
    vecbench::perLane<Field> && !std::is_same_v<Field,UniformFour>;

template<class Spec,class T,std::size_t N,dex::vec3_layout Layout,dex::vec3_layout OtherLayout>
struct Fixture {
    using Other = std::conditional_t<std::is_same_v<T,float>,double,float>;
    using L = typename dex::Vector_t<T,static_cast<int>(N)>;
    using B = dex::BoolType<L>;
    using D = dex::vec3<L,Layout>;
    using M = mm::Vector3<T>;
    using Fields = typename Spec::Fields;
    using Indices = std::make_index_sequence<std::tuple_size_v<Fields>>;
    static constexpr bool singleLaneOutput = Spec::mode == Output::Extract;
    static constexpr bool specialMagnum = singleLaneOutput || Spec::mode == Output::Insert;
    static constexpr T feedback = Spec::dotFeedback ? T(.125) : T(.015625);

    static L pack(const std::array<T,N>& data) {
        if constexpr (N==1) return data[0];
        else return L().load(data.data());
    }
    static B mask(const std::array<bool,N>& data) {
        if constexpr (N==1) return data[0];
        else return [&]<std::size_t... I>(std::index_sequence<I...>) {return B{data[I]...};}
            (std::make_index_sequence<N>{});
    }

    template<std::size_t Position> static double coordinate(pilot::Random& random,bool edge,std::size_t j) {
        const double r = random.coordinate();
        const double magnitude = edge ? .25 + .125 * (j % 4) : .25 + std::abs(r);
        if constexpr (Spec::domain==Domain::Bounds && Position!=0)
            return Position==1 ? -magnitude : magnitude;
        if constexpr (Spec::domain==Domain::Weight && Position==2) return (r+1)*.5;
        if constexpr (Spec::domain==Domain::Positive) return magnitude;
        return r<0 ? -magnitude : magnitude;
    }

    template<class Field,std::size_t Pos> static auto input(pilot::Random& random,bool edge) {
        if constexpr (std::is_same_v<Field,Index>) {
            std::size_t index = static_cast<std::size_t>((random.coordinate()+1)*512) % N;
            return pilot::Pair{int(index),index};
        } else if constexpr (std::is_same_v<Field,UniformScalar>) {
            const auto v = T(coordinate<Pos>(random,edge,0));
            return pilot::Pair{v,v};
        } else if constexpr (std::is_same_v<Field,UniformPoint>) {
            const T x=coordinate<Pos>(random,edge,0), y=coordinate<Pos>(random,edge,1);
            const T z=coordinate<Pos>(random,edge,2);
            using Point = dex::vec3<T,Spec::mode==Output::Insert ? Layout : OtherLayout>;
            return pilot::Pair{Point{x,y,z},M{x,y,z}};
        } else if constexpr (std::is_same_v<Field,UniformFour>) {
            const T x=coordinate<Pos>(random,edge,0), y=coordinate<Pos>(random,edge,1);
            const T z=coordinate<Pos>(random,edge,2), w=coordinate<Pos>(random,edge,3);
            return pilot::Pair{dex::vec4<T>{x,y,z,w},mm::Vector4<T>{x,y,z,w}};
        } else if constexpr (std::is_same_v<Field,ConvertedPoint>) {
            static_assert(N==1);
            const auto x=Other(coordinate<Pos>(random,edge,0)*1.0123456789);
            const auto y=Other(coordinate<Pos>(random,edge,1)*1.0765432109);
            const auto z=Other(coordinate<Pos>(random,edge,2)*1.0543210987);
            return pilot::Pair{dex::vec3<Other,OtherLayout>{x,y,z},std::array{mm::Vector3<Other>{x,y,z}}};
        } else if constexpr (std::is_same_v<Field,DoubleArray>) {
            const Array3<double> data{{coordinate<Pos>(random,edge,0), coordinate<Pos>(random,edge,1),
                                       coordinate<Pos>(random,edge,2)}};
            return pilot::Pair{data,std::array{data}};
        } else if constexpr (std::is_same_v<Field,Mask>) {
            std::array<bool,N> values;
            for (std::size_t i=0;i<N;++i) values[i]=edge ? i%2==0 : random.coordinate()<0;
            return pilot::Pair{mask(values),values};
        } else {
            std::array<T,N> x,y,z,w;
            for (std::size_t i=0;i<N;++i) {
                x[i]=T(coordinate<Pos>(random,edge,i));
                if constexpr (!std::is_same_v<Field,Scalar>) {
                    y[i]=T(coordinate<Pos>(random,edge,i+1));
                    if constexpr (!std::is_same_v<Field,Two>) z[i]=T(coordinate<Pos>(random,edge,i+2));
                    if constexpr (std::is_same_v<Field,Four>) w[i]=T(coordinate<Pos>(random,edge,i+3));
                }
            }
            if constexpr (std::is_same_v<Field,Scalar>) return pilot::Pair{pack(x),x};
            else if constexpr (std::is_same_v<Field,Two>) {
                std::array<mm::Vector2<T>,N> values;
                for (std::size_t i=0;i<N;++i) values[i]={x[i],y[i]};
                return pilot::Pair{dex::vec2<L>{pack(x),pack(y)},values};
            } else if constexpr (std::is_same_v<Field,Four>) {
                std::array<mm::Vector4<T>,N> values;
                for (std::size_t i=0;i<N;++i) values[i]={x[i],y[i],z[i],w[i]};
                return pilot::Pair{dex::vec4<L>{pack(x),pack(y),pack(z),pack(w)},values};
            } else if constexpr (std::is_same_v<Field,Value>) {
                std::array<Array3<T>,N> values;
                for (std::size_t i=0;i<N;++i) values[i]={{x[i],y[i],z[i]}};
                return pilot::Pair{typename D::Value{{pack(x),pack(y),pack(z)}},values};
            } else {
                std::array<M,N> values;
                for (std::size_t i=0;i<N;++i) values[i]=M{x[i],y[i],z[i]};
                using Point = std::conditional_t<std::is_same_v<Field,OtherPoint>,dex::vec3<L,OtherLayout>,D>;
                return pilot::Pair{Point{pack(x),pack(y),pack(z)},values};
            }
        }
    }

    template<std::size_t... I> static auto makeInputs(pilot::Random& random,bool edge,std::index_sequence<I...>) {
        if constexpr (sizeof...(I)==0) return pilot::Pair{std::tuple{},std::tuple{}};
        else {
            auto fields=std::tuple{input<std::tuple_element_t<I,Fields>,I>(random,edge)...};
            return pilot::Pair{std::tuple{std::get<I>(fields).dex...},std::tuple{std::get<I>(fields).magnum...}};
        }
    }
    static auto inputs(pilot::Random& random,bool edge=false) { return makeInputs(random,edge,Indices{}); }
    using DexIn = decltype(std::declval<decltype(inputs(std::declval<pilot::Random&>()))>().dex);
    using MagIn = decltype(std::declval<decltype(inputs(std::declval<pilot::Random&>()))>().magnum);

    static constexpr bool directWrite=requires { Spec::directWrite; };

    static __forceinline auto gfx(const DexIn& row) {
        if constexpr (directWrite) {
            using Out = std::conditional_t<Spec::mode==Output::Array,Array3<L>,D>;
            Out out;
            Spec::write(out,std::get<0>(row));
            return out;
        } else {
            const auto value=std::apply([](const auto&... x){ return Spec::template gfxmath<T,D,M,R>(x...); },row);
            if constexpr (Spec::mode==Output::Predicate && N==1) return std::uint8_t(value);
            else return value;
        }
    }

    template<class F,class X> static __forceinline const auto& lane(const X& value,std::size_t i) {
        if constexpr (perLane<F>) return value[i];
        else return value;
    }

    template<std::size_t... I>
    static __forceinline auto pointMag(const MagIn& row,std::size_t i,std::index_sequence<I...>) {
        return Spec::template magnum<T,D,M,R>(lane<std::tuple_element_t<I,Fields>>(std::get<I>(row),i)...);
    }

    static __forceinline auto mag(const MagIn& row) {
        if constexpr (specialMagnum) {
            return std::apply([](const auto&... x){ return Spec::template magnum<T,D,M,R>(x...); },row);
        } else {
            using Point = decltype(pointMag(row,0,Indices{}));
            std::array<Point,N> points;
            for (std::size_t i=0;i<N;++i) points[i]=pointMag(row,i,Indices{});
            return points;
        }
    }

    using DexOut = decltype(gfx(std::declval<const DexIn&>()));
    using MagOut = decltype(mag(std::declval<const MagIn&>()));

    static __forceinline void write(DexOut& out,const DexIn& row) {
        Spec::write(out,std::get<0>(row));
    }


    template<class F,class X> static auto oracleInput(const X& value,std::size_t i) {
        const auto& v=lane<F>(value,i);
        if constexpr (std::is_same_v<F,Scalar> || std::is_same_v<F,UniformScalar>) return double(v);
        else if constexpr (std::is_same_v<F,Mask> || std::is_same_v<F,Index>) return v;
        else if constexpr (std::is_same_v<F,Value> || std::is_same_v<F,DoubleArray>)
            return R{double(v.values[0]),double(v.values[1]),double(v.values[2])};
        else if constexpr (std::is_same_v<F,Two>) return R2{double(v[0]),double(v[1])};
        else return R{double(v[0]),double(v[1]),double(v[2])};
    }

    template<std::size_t... I>
    static auto expected(const MagIn& row,std::size_t i,std::index_sequence<I...>) {
        if constexpr (Spec::mode==Output::Insert) {
            if (i!=std::get<1>(row)) return oracleInput<Vector>(std::get<0>(row),i);
        }
        if constexpr (singleLaneOutput) i=std::get<1>(row);
        return Spec::template reference<T,D,M,R>(oracleInput<std::tuple_element_t<I,Fields>>(std::get<I>(row),i)...);
    }

    static auto expected(const MagIn& row,std::size_t i) { return expected(row,i,Indices{}); }

    template<class V> static double scalar(const V& value,std::size_t i) {
        if constexpr (N==1) return double(value);
        else return double(value.extract(int(i)));
    }

    static auto pointDex(const DexOut& out,std::size_t i) {
        if constexpr (singleLaneOutput) return R{double(out.x),double(out.y),double(out.z)};
        else if constexpr (Spec::mode==Output::Point || Spec::mode==Output::Insert)
            return R{scalar(out.x,i),scalar(out.y,i),scalar(out.z,i)};
        else if constexpr (Spec::mode==Output::Point2)
            return R2{scalar(out.x,i),scalar(out.y,i)};
        else if constexpr (Spec::mode==Output::Array)
            return R{scalar(out.values[0],i),scalar(out.values[1],i),scalar(out.values[2],i)};
        else return scalar(out,i);
    }

    static auto pointMagOut(const MagOut& out,std::size_t i) {
        if constexpr (singleLaneOutput) return R{double(out[0]),double(out[1]),double(out[2])};
        else if constexpr (Spec::mode==Output::Point || Spec::mode==Output::Insert)
            return R{double(out[i][0]),double(out[i][1]),double(out[i][2])};
        else if constexpr (Spec::mode==Output::Point2) return R2{double(out[i][0]),double(out[i][1])};
        else if constexpr (Spec::mode==Output::Array)
            return R{double(out[i].values[0]),double(out[i].values[1]),double(out[i].values[2])};
        else return double(out[i]);
    }

    static constexpr std::size_t outputsPerBlock=singleLaneOutput ? 1 : N;
    static constexpr std::size_t itemsPerBlock=(singleLaneOutput || Spec::mode==Output::Insert) ? 1 : N;

    static __forceinline T feedbackValue(const DexOut& out) {
        if constexpr (Spec::mode==Output::Point) return out.x;
        else return out;
    }
    static __forceinline T feedbackValue(const MagOut& out) {
        if constexpr (Spec::mode==Output::Point) return out[0][0];
        else return out[0];
    }
};

template<class F,bool Dex,bool Dependent>
__forceinline void kernel(const void* ptr,void* dest,std::size_t blocks) {
    using I = std::conditional_t<Dex,typename F::DexIn,typename F::MagIn>;
    using O = std::conditional_t<Dex,typename F::DexOut,typename F::MagOut>;
    auto* out=static_cast<O*>(dest);
    const auto* input=static_cast<const I*>(ptr);
    if constexpr (Dependent) {
        const auto run=[](const I& row) {
            if constexpr (Dex) return F::gfx(row);
            else return F::mag(row);
        };
        auto previous=decltype(F::feedback)(.25);
        O result{};
        for (std::size_t i=0;i<blocks;++i) {
            auto row=input[i];
            if constexpr (Dex) std::get<0>(row).x += previous*F::feedback;
            else std::get<0>(row)[0].x() += previous*F::feedback;
            result=run(row);
            previous=F::feedbackValue(result);
        }
        *out=result;
    } else {
        for (std::size_t i=0;i<blocks;++i) {
            if constexpr (Dex && F::directWrite) F::write(out[i],input[i]);
            else if constexpr (Dex) out[i]=F::gfx(input[i]);
            else out[i]=F::mag(input[i]);
        }
    }
}

template<class Spec,class T,std::size_t N,dex::vec3_layout Layout,dex::vec3_layout Other,bool Dependent=false>
void execute(Session& s,const char* id,const char* operation,const char* type,const char* workload,
             std::size_t points,Kernel dex,Kernel magnum) {
    using F=Fixture<Spec,T,N,Layout,Other>;
    const std::string full=std::string(id)+"_"+workload;
    if (!s.selected.empty() && !s.selected.contains(full)) return;
    ++s.cases;
    if (s.list) {
        std::cout << full << '\n';
        return;
    }
    const auto blocks=points/N;
    const auto outputs=Dependent ? 1 : blocks;
    constexpr double tolerance=std::is_same_v<T,float> ? (Dependent ? 3e-5 : 6e-6) : (Dependent ? 1e-12 : 8e-14);
    const Description desc{full.c_str(),operation,type,std::is_same_v<T,float> ? "float" : "double",workload,N,
                           blocks,blocks*F::itemsPerBlock,sizeof(typename F::DexIn),sizeof(typename F::MagIn),
                           sizeof(typename F::DexOut),sizeof(typename F::MagOut),outputs,tolerance};
    pilot::Random random;
    std::vector<typename F::DexIn> di;
    std::vector<typename F::MagIn> mi;
    di.reserve(blocks); mi.reserve(blocks);
    for (std::size_t i=0;i<blocks;++i) {
        auto pair=F::inputs(random);
        di.push_back(pair.dex);
        mi.push_back(pair.magnum);
    }
    std::vector<typename F::DexOut> dout(outputs);
    std::vector<typename F::MagOut> mout(outputs);
    dex(di.data(),dout.data(),blocks);
    magnum(mi.data(),mout.data(),blocks);
    const auto validate=[&] {
        Errors e;
        if constexpr (Dependent) {
            T previous=T(.25);
            auto reference=F::expected(mi[0],0);
            for (auto row: mi) {
                std::get<0>(row)[0].x()+=previous*F::feedback;
                reference=F::expected(row,0);
                previous=T(first(reference));
            }
            compare(e,F::pointDex(dout[0],0),F::pointMagOut(mout[0],0),reference,tolerance);
        } else {
            for (std::size_t j=0;j<blocks;++j)
                for (std::size_t i=0;i<F::outputsPerBlock;++i)
                    compare(e,F::pointDex(dout[j],i),F::pointMagOut(mout[j],i),F::expected(mi[j],i),tolerance);
        }
        return e;
    };
    auto correctness=validate();
    if constexpr (!Dependent) {
        const auto edge=F::inputs(random,true);
        const auto gd=F::gfx(edge.dex);
        const auto gm=F::mag(edge.magnum);
        for (std::size_t i=0;i<F::outputsPerBlock;++i)
            compare(correctness,F::pointDex(gd,i),F::pointMagOut(gm,i),F::expected(edge.magnum,i),tolerance);
    }
    if (!correctness.passed) {
        ++s.failures;
        emit(desc,"failed",-1,-1,0,0,0,0,correctness);
        return;
    }
    if (s.checkOnly) {
        emit(desc,"checked",-1,-1,0,0,0,0,correctness);
        return;
    }
    measure(s,desc,dex,magnum,di.data(),mi.data(),dout.data(),mout.data(),correctness);
    const auto after=validate();
    if (!after.passed) {
        ++s.failures;
        emit(desc,"failed_after_timing",-1,-1,0,0,0,0,after);
    }
}
}
