#pragma once

#include "pilot-kernels.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace vecbench {
namespace mm = Magnum::Math;

struct R {
    double x, y;
    R() : R(0) {}
    explicit R(double s) : R(s,s) {}
    R(double x, double y) : x(x), y(y) {}
};

inline R operator+(R a,R b) { return {a.x+b.x,a.y+b.y}; }
inline R operator-(R a,R b) { return {a.x-b.x,a.y-b.y}; }
inline R operator-(R a) { return {-a.x,-a.y}; }
inline R operator*(R a,R b) { return {a.x*b.x,a.y*b.y}; }
inline R operator/(R a,R b) { return {a.x/b.x,a.y/b.y}; }
inline R min(R a,R b) { return {std::min(a.x,b.x),std::min(a.y,b.y)}; }
inline R max(R a,R b) { return {std::max(a.x,b.x),std::max(a.y,b.y)}; }
inline R clamp(R a,R b,R c) { return max(b,min(a,c)); }
template<class Fn> R unary(R a,Fn fn) { return {fn(a.x),fn(a.y)}; }
template<class Fn> R binary(R a,R b,Fn fn) { return {fn(a.x,b.x),fn(a.y,b.y)}; }
inline double first(R a) { return a.x; }
inline double first(double a) { return a; }

struct Vector {};
struct Scalar {};
struct Mask {};
struct Index {};
struct UniformPoint {};
struct UniformScalar {};
struct ConvertedPoint {};
struct Value {};
enum class Domain { Signed, Positive, Bounds, Weight };
enum class Output { Point, Scalar, Predicate, Extract, Insert };

struct Session {
    bool checkOnly = false;
    bool magnumFirst = false;
    bool list = false;
    std::unordered_set<std::string> selected;
    std::size_t cases = 0;
    std::size_t failures = 0;
};

using Kernel = void (*)(const void*,void*,std::size_t);

struct Description {
    const char* id;
    const char* operation;
    const char* type;
    const char* precision;
    const char* workload;
    std::size_t lanes, records, items;
    std::size_t dexIn, magIn, dexOut, magOut, outputs;
    double tolerance;
};

struct Errors {
    double dex=0, magnum=0, pair=0;
    bool passed = true;

    void add(double d, double m, double expected, double tolerance) {
        const auto de=std::abs(d-expected), me=std::abs(m-expected), pe=std::abs(d-m);
        dex=std::max(dex,de);
        magnum=std::max(magnum,me);
        pair=std::max(pair,pe);
        const auto bound=tolerance*(1.0+std::abs(expected));
        passed &= de<=bound && me<=bound && pe<=2*bound;
    }

    void add(R d,R m,R r,double tolerance) {
        add(d.x,m.x,r.x,tolerance);
        add(d.y,m.y,r.y,tolerance);
    }
};

void measure(Session&,const Description&,Kernel,Kernel,const void*,const void*,void*,void*,const Errors&);
void emit(const Description&,const char*,int,int,std::size_t,std::size_t,double,double,const Errors&);

inline constexpr std::size_t cachedPoints = 1024;
inline constexpr std::size_t largePoints = 1048576;

template<class T> struct Array2 { T values[2]; };

template<class Field> inline constexpr bool perLane =
    !std::is_same_v<Field,Index> && !std::is_same_v<Field,UniformPoint> && !std::is_same_v<Field,UniformScalar>;

template<class Spec,class T,std::size_t N>
struct Fixture {
    using Other = std::conditional_t<std::is_same_v<T,float>,double,float>;
    using D = dex::V2_t<T,static_cast<int>(N)>;
    using L = typename dex::Vector_t<T,static_cast<int>(N)>;
    using B = dex::BoolType<L>;
    using M = mm::Vector2<T>;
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
            const auto x=T(coordinate<Pos>(random,edge,0)), y=T(coordinate<Pos>(random,edge,1));
            return pilot::Pair{dex::vec2<T>{x,y},M{x,y}};
        } else if constexpr (std::is_same_v<Field,ConvertedPoint>) {
            static_assert(N==1);
            const auto x=Other(coordinate<Pos>(random,edge,0)*1.0123456789);
            const auto y=Other(coordinate<Pos>(random,edge,1)*1.0765432109);
            return pilot::Pair{dex::vec2<Other>{x,y},std::array{mm::Vector2<Other>{x,y}}};
        } else if constexpr (std::is_same_v<Field,Mask>) {
            std::array<bool,N> values;
            for (std::size_t i=0;i<N;++i) values[i]=edge ? i%2==0 : random.coordinate()<0;
            return pilot::Pair{mask(values),values};
        } else {
            std::array<T,N> x,y;
            for (std::size_t i=0;i<N;++i) {
                x[i]=T(coordinate<Pos>(random,edge,i));
                if constexpr (!std::is_same_v<Field,Scalar>) y[i]=T(coordinate<Pos>(random,edge,i+1));
            }
            if constexpr (std::is_same_v<Field,Scalar>) return pilot::Pair{pack(x),x};
            else if constexpr (std::is_same_v<Field,Value>) {
                std::array<Array2<T>,N> values;
                for (std::size_t i=0;i<N;++i) values[i]={{x[i],y[i]}};
                return pilot::Pair{typename D::Value{{pack(x),pack(y)}},values};
            } else {
                std::array<M,N> values;
                for (std::size_t i=0;i<N;++i) values[i]=M{x[i],y[i]};
                return pilot::Pair{D{pack(x),pack(y)},values};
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

    static __forceinline auto gfx(const DexIn& row) {
        const auto value=std::apply([](const auto&... x){ return Spec::template gfxmath<T,D,M,R>(x...); },row);
        if constexpr (Spec::mode==Output::Predicate && N==1) return std::uint8_t(value);
        else return value;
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

    template<class F,class X> static auto oracleInput(const X& value,std::size_t i) {
        const auto& v=lane<F>(value,i);
        if constexpr (std::is_same_v<F,Scalar> || std::is_same_v<F,UniformScalar>) return double(v);
        else if constexpr (std::is_same_v<F,Mask> || std::is_same_v<F,Index>) return v;
        else if constexpr (std::is_same_v<F,Value>) return R{double(v.values[0]),double(v.values[1])};
        else return R{double(v[0]),double(v[1])};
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

    static auto pointDex(const DexOut& out,std::size_t i) {
        if constexpr (singleLaneOutput) return R{double(out.x),double(out.y)};
        else if constexpr (Spec::mode==Output::Point || Spec::mode==Output::Insert) {
            const auto point=out.extract(int(i));
            return R{double(point.x),double(point.y)};
        } else if constexpr (N==1) return double(out);
        else return double(out.extract(int(i)));
    }

    static auto pointMagOut(const MagOut& out,std::size_t i) {
        if constexpr (singleLaneOutput) return R{double(out[0]),double(out[1])};
        else if constexpr (Spec::mode==Output::Point || Spec::mode==Output::Insert)
            return R{double(out[i][0]),double(out[i][1])};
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
            if constexpr (Dex) out[i]=F::gfx(input[i]);
            else out[i]=F::mag(input[i]);
        }
    }
}

template<class Spec,class T,std::size_t N,bool Dependent=false>
void execute(Session& s,const char* id,const char* operation,const char* type,const char* workload,
             std::size_t points,Kernel dex,Kernel magnum) {
    using F=Fixture<Spec,T,N>;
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
            e.add(F::pointDex(dout[0],0),F::pointMagOut(mout[0],0),reference,tolerance);
        } else {
            for (std::size_t j=0;j<blocks;++j)
                for (std::size_t i=0;i<F::outputsPerBlock;++i)
                    e.add(F::pointDex(dout[j],i),F::pointMagOut(mout[j],i),F::expected(mi[j],i),tolerance);
        }
        return e;
    };
    auto correctness=validate();
    if constexpr (!Dependent) {
        const auto edge=F::inputs(random,true);
        const auto gd=F::gfx(edge.dex);
        const auto gm=F::mag(edge.magnum);
        for (std::size_t i=0;i<F::outputsPerBlock;++i)
            correctness.add(F::pointDex(gd,i),F::pointMagOut(gm,i),F::expected(edge.magnum,i),tolerance);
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
