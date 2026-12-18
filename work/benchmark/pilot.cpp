#include "pilot-kernels.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace pilot {
using Kernel = void (*)(const void*, void*, std::size_t);
using Clock = std::chrono::steady_clock;

inline constexpr std::size_t cachedCount = 1024;
inline constexpr std::size_t largeCount = 1048576;
inline constexpr int samples = 16;
inline constexpr double targetNanoseconds = 3'000'000;

struct Case {
    const char* group;
    const char* id;
    const char* function;
    const char* dexType;
    const char* precision;
    const char* layout;
};

struct Session {
    bool checkOnly;
    bool magnumFirst;
    std::size_t cases = 0;
    std::size_t failures = 0;
};

struct Validation {
    double dexError = 0;
    double magError = 0;
    double pairError = 0;
    bool passed = true;

    template<class D, class M, std::size_t N>
    void add(const D& result, const M& comparison, const std::array<double,N>& expected, double tolerance) {
        const auto d = coordinates(result);
        const auto m = coordinates(comparison);
        for (std::size_t i = 0; i < N; ++i) {
            const auto de = std::abs(d[i] - expected[i]);
            const auto me = std::abs(m[i] - expected[i]);
            const auto pe = std::abs(d[i] - m[i]);
            dexError = std::max(dexError,de);
            magError = std::max(magError,me);
            pairError = std::max(pairError,pe);
            const double bound = tolerance * (1.0 + std::abs(expected[i]));
            passed &= de <= bound && me <= bound && pe <= 2.0 * bound;
        }
    }
};

__declspec(noinline) double elapsed(Kernel run, const void* input, void* output,
                                   std::size_t count, std::size_t repeats) {
    const auto start = Clock::now();
    for (std::size_t i = 0; i < repeats; ++i) run(input,output,count);
    return std::chrono::duration<double,std::nano>(Clock::now()-start).count();
}

std::size_t calibrate(Kernel run, const void* input, void* output, std::size_t count) {
    std::size_t repeats = 1;
    for (;;) {
        const auto ns = elapsed(run,input,output,count,repeats);
        if (ns >= 200'000)
            return std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(targetNanoseconds * repeats / ns)));
        repeats *= 2;
    }
}

template<class Op>
bool verifyEdges(double tolerance) {
    using T = typename Op::Scalar;
    using DIn = typename Op::DexIn;
    using MIn = typename Op::MagIn;
    using D = decltype(std::declval<DIn>().a);
    using M = decltype(std::declval<MIn>().a);
    Validation check;
    if constexpr (requires { Op::operators(std::declval<Random&>()); }) {
        const MIn m{};
        if constexpr (std::is_same_v<M, mm::Quaternion<T>>) {
            const DIn d{D{},typename Op::DexPoint{T(0),T(1),T(-1),T(0)}};
            const MIn x{m.a,typename Op::MagOut{T(0),T(1),T(-1)}};
            check.add(Op::dex(d),Op::magnum(x),Op::reference(x),tolerance);
            const DIn halfTurn{D{T(0),T(0),T(1),T(0)},d.b};
            const MIn y{M{{T(0),T(0),T(1)},T(0)},x.b};
            check.add(Op::dex(halfTurn),Op::magnum(y),Op::reference(y),tolerance);
        } else {
            const DIn d{D(1),typename Op::DexOut{T(0),T(1),T(-1)}};
            const MIn x{m.a,typename Op::MagOut{T(0),T(1),T(-1)}};
            check.add(Op::dex(d),Op::magnum(x),Op::reference(x),tolerance);
            const DIn translated{D::translation(typename Op::DexOut{T(1),T(-1),T(2)}),d.b};
            const MIn y{M::translation(typename Op::MagOut{T(1),T(-1),T(2)}),x.b};
            check.add(Op::dex(translated),Op::magnum(y),Op::reference(y),tolerance);
        }
    } else {
        const DIn d{D(T(0)),D(T(-1))};
        const MIn m{M(T(0)),M(T(-1))};
        check.add(Op::dex(d),Op::magnum(m),Op::reference(m),tolerance);
        const DIn signedDot{D(T(-1)),D(T(1))};
        const MIn magSignedDot{M(T(-1)),M(T(1))};
        check.add(Op::dex(signedDot),Op::magnum(magSignedDot),Op::reference(magSignedDot),tolerance);
    }
    return check.passed;
}

template<class Op, bool Chain>
void execute(Session& session, const Case& info, const char* workload, std::size_t count,
             Kernel dex, Kernel magnum) {
    using DI = std::conditional_t<Chain,typename Op::DexChainIn,typename Op::DexIn>;
    using MI = std::conditional_t<Chain,typename Op::MagChainIn,typename Op::MagIn>;
    using DO = typename Op::DexOut;
    using MO = typename Op::MagOut;
    using T = typename Op::Scalar;
    constexpr double tolerance = std::is_same_v<T,float> ? (Chain ? 1e-4 : 4e-6) : (Chain ? 2e-12 : 4e-14);
    const std::size_t outputs = Chain ? 1 : count;
    ++session.cases;
    Random random;
    std::vector<DI> di;
    std::vector<MI> mi;
    di.reserve(count);
    mi.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto row = [&] {
            if constexpr (Chain) return Op::chainInputs(random);
            else return Op::inputs(random);
        }();
        di.push_back(row.dex);
        mi.push_back(row.magnum);
    }
    std::vector<DO> dout(outputs);
    std::vector<MO> mout(outputs);
    dex(di.data(),dout.data(),count);
    magnum(mi.data(),mout.data(),count);

    const auto validate = [&] {
        Validation result;
        if constexpr (Chain) {
            auto previous = Op::referenceInitial();
            for (const auto& row : mi) previous = Op::referenceStep(previous,row);
            result.add(dout[0],mout[0],previous,tolerance);
        } else {
            for (std::size_t i = 0; i < count; ++i)
                result.add(dout[i],mout[i],Op::reference(mi[i]),tolerance);
        }
        return result;
    };
    const auto emit = [&](const char* status, int sample, int dexFirst, std::size_t dexPasses,
                          std::size_t magPasses, double dexNs, double magNs, const Validation& v) {
        std::cout << info.group << ',' << info.id << '_' << workload << ',' << info.function
                  << ',' << info.dexType << ',' << info.precision << ',' << info.layout << ',' << workload
                  << ',' << count << ',' << status << ',' << sample << ',' << dexFirst
                  << ',' << dexPasses << ',' << magPasses << ',' << dexNs << ',' << magNs
                  << ',' << sizeof(DI) << ',' << sizeof(MI) << ',' << sizeof(DO) << ',' << sizeof(MO)
                  << ',' << count*sizeof(DI)+outputs*sizeof(DO) << ',' << count*sizeof(MI)+outputs*sizeof(MO)
                  << ',' << v.dexError << ',' << v.magError << ',' << v.pairError << ',' << tolerance << '\n';
    };
    const auto baseline = validate();
    const bool edges = verifyEdges<Op>(tolerance);
    if (!baseline.passed || !edges) {
        ++session.failures;
        emit(edges ? "failed" : "failed_edges",-1,-1,0,0,0,0,baseline);
        return;
    }
    if (session.checkOnly) {
        emit("checked",-1,-1,0,0,0,0,baseline);
        return;
    }
    const auto dp = calibrate(dex,di.data(),dout.data(),count);
    const auto mp = calibrate(magnum,mi.data(),mout.data(),count);
    for (int i = 0; i < samples; ++i) {
        const bool first = (i % 2 == 0) != session.magnumFirst;
        double d, m;
        if (first) {
            d = elapsed(dex,di.data(),dout.data(),count,dp);
            m = elapsed(magnum,mi.data(),mout.data(),count,mp);
        } else {
            m = elapsed(magnum,mi.data(),mout.data(),count,mp);
            d = elapsed(dex,di.data(),dout.data(),count,dp);
        }
        emit("ok",i,first,dp,mp,d/(dp*count),m/(mp*count),baseline);
    }
    const auto after = validate();
    if (!after.passed) {
        ++session.failures;
        emit("failed_after_timing",-1,-1,0,0,0,0,after);
    }
}

#define PILOT_CASE(id, op, group, function, type, precision, layout, large) \
    extern "C" __declspec(noinline) void dex_##id##_independent(const void* a, void* b, std::size_t n) { \
        kernel<op,true,false>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void mag_##id##_independent(const void* a, void* b, std::size_t n) { \
        kernel<op,false,false>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void dex_##id##_dependent(const void* a, void* b, std::size_t n) { \
        kernel<op,true,true>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void mag_##id##_dependent(const void* a, void* b, std::size_t n) { \
        kernel<op,false,true>(a,b,n); \
    } \
    void run_##id(Session& s) { \
        constexpr Case info{group,#id,function,type,precision,layout}; \
        execute<op,false>(s,info,"cached",cachedCount,dex_##id##_independent,mag_##id##_independent); \
        execute<op,true>(s,info,"dependent",cachedCount,dex_##id##_dependent,mag_##id##_dependent); \
        if constexpr (large) execute<op,false>(s,info,"large",largeCount,dex_##id##_independent,mag_##id##_independent); \
    }

#define DOT_CASE(id, family, scalar, magType, n, layout, large) \
    using id##_op = Dot<scalar,dex::id,mm::magType<scalar>,n>; \
    PILOT_CASE(dot_##id,id##_op,family,"dot",#id,#scalar,layout,large)

DOT_CASE(vec2f,"vec2",float,Vector2,2,"scalar",false)
DOT_CASE(vec2d,"vec2",double,Vector2,2,"scalar",false)
DOT_CASE(vec3f,"vec3",float,Vector3,3,"legacy",true)
DOT_CASE(vec3d,"vec3",double,Vector3,3,"legacy",true)
DOT_CASE(vec3fpc,"vec3",float,Vector3,3,"packed",true)
DOT_CASE(vec3dpc,"vec3",double,Vector3,3,"packed",true)
DOT_CASE(vec3fpd,"vec3",float,Vector3,3,"padded",true)
DOT_CASE(vec3dpd,"vec3",double,Vector3,3,"padded",true)
DOT_CASE(vec4f,"vec4",float,Vector4,4,"scalar",false)
DOT_CASE(vec4d,"vec4",double,Vector4,4,"scalar",false)

using MatrixF = Transform<float,false>;
using MatrixD = Transform<double,false>;
using QuatF = Transform<float,true>;
using QuatD = Transform<double,true>;
PILOT_CASE(point_matrix4f,MatrixF,"matrix","transformPoint","Matrix4f","float","legacy XYZ",false)
PILOT_CASE(point_matrix4d,MatrixD,"matrix","transformPoint","Matrix4d","double","legacy XYZ",false)
PILOT_CASE(rotate_quatf,QuatF,"quaternion","rotate","Quatf","float","XYZ output",false)
PILOT_CASE(rotate_quatd,QuatD,"quaternion","rotate","Quatd","double","XYZ output",false)

void runAll(Session& s) {
    run_dot_vec2f(s); run_dot_vec2d(s);
    run_dot_vec3f(s); run_dot_vec3d(s);
    run_dot_vec3fpc(s); run_dot_vec3dpc(s);
    run_dot_vec3fpd(s); run_dot_vec3dpd(s);
    run_dot_vec4f(s); run_dot_vec4d(s);
    run_point_matrix4f(s); run_point_matrix4d(s);
    run_rotate_quatf(s); run_rotate_quatd(s);
}
}

int main(int argc, char** argv) {
    pilot::Session session{};
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--check") session.checkOnly = true;
        else if (flag == "--magnum-first") session.magnumFirst = true;
        else return EXIT_FAILURE;
    }
    std::cerr << "VCL INSTRSET=" << INSTRSET << " FMA=off seed=0x" << std::hex
              << pilot::seed << " MXCSR=0x" << _mm_getcsr() << std::dec << '\n';
    std::cout << std::setprecision(12)
              << "group,case,function,dex_type,precision,layout,workload,records,status,sample,dex_first,"
                 "dex_passes,magnum_passes,dex_ns,magnum_ns,dex_input_stride,magnum_input_stride,dex_output_stride,"
                 "magnum_output_stride,dex_total_bytes,magnum_total_bytes,dex_max_abs,magnum_max_abs,pair_max_abs,tolerance\n";
    pilot::runAll(session);
    std::cerr << "Cases=" << session.cases << " failures=" << session.failures << '\n';
    return session.cases == 34 && session.failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
