#pragma once

#define GFXMATH_ALL
#include "GfxMath.h"
#include "MagnumMath.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#if INSTRSET != BENCH_ISA || defined(__FMA__)
#error The baseline must target the requested ISA with FMA disabled.
#endif
#if (BENCH_ISA == 2 && (defined(__SSE3__) || defined(__AVX__))) || \
    (BENCH_ISA == 8 && (!defined(__AVX2__) || defined(__AVX512F__)))
#error Incorrect benchmark target.
#endif

namespace pilot {
namespace mm = Magnum::Math;

inline constexpr std::uint32_t seed = 0x6d2b79f5;

struct Random {
    std::uint32_t state = seed;

    double coordinate() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return (int(state >> 22) - 512) / 512.0;
    }

    template<std::size_t N> std::array<double, N> point() {
        std::array<double, N> result;
        for (auto& x : result) x = coordinate();
        return result;
    }
};

template<class D, class M> struct Pair {
    D dex;
    M magnum;
};

template<class A, class B> struct Row {
    A a;
    B b;
};

template<class V, class T, std::size_t N>
V point(const std::array<double, N>& a) {
    return [&]<std::size_t... I>(std::index_sequence<I...>) { return V{T(a[I])...}; }
        (std::make_index_sequence<N>{});
}

template<class T> std::array<double, 1> coordinates(T v) requires std::is_arithmetic_v<T> {
    return {double(v)};
}

template<class T> std::array<double, 3> coordinates(const dex::vec3<T>& v) {
    return {double(v.x), double(v.y), double(v.z)};
}

template<std::size_t N, class T> std::array<double, N> coordinates(const mm::Vector<N, T>& v) {
    std::array<double, N> out;
    for (std::size_t i = 0; i < N; ++i) out[i] = double(v[i]);
    return out;
}

template<class T, class D, class M, std::size_t N>
struct Dot {
    using Scalar = T;
    using DexIn = Row<D, D>;
    using MagIn = Row<M, M>;
    using DexOut = T;
    using MagOut = T;
    using DexChainIn = DexIn;
    using MagChainIn = MagIn;
    using Reference = std::array<double, 1>;

    static Pair<DexIn, MagIn> inputs(Random& random) {
        const auto a = random.point<N>();
        const auto b = random.point<N>();
        return {{point<D, T>(a), point<D, T>(b)}, {point<M, T>(a), point<M, T>(b)}};
    }

    static auto chainInputs(Random& random) { return inputs(random); }
    static T dexInitial() { return T(0.25); }
    static T magInitial() { return T(0.25); }
    static Reference referenceInitial() { return {0.25}; }

    static __forceinline T dex(const DexIn& row) { return row.a.dot(row.b); }
    static __forceinline T magnum(const MagIn& row) { return mm::dot(row.a, row.b); }

    static __forceinline T dexStep(T previous, const DexChainIn& row) {
        auto a = row.a;
        a.x += previous * T(0.125);
        return a.dot(row.b);
    }

    static __forceinline T magStep(T previous, const MagChainIn& row) {
        auto a = row.a;
        a[0] += previous * T(0.125);
        return mm::dot(a, row.b);
    }

    static Reference reference(const MagIn& row, double previous = 0) {
        double result = (double(row.a[0]) + previous * 0.125) * double(row.b[0]);
        for (std::size_t i = 1; i < N; ++i) result += double(row.a[i]) * double(row.b[i]);
        return {result};
    }

    static Reference referenceStep(Reference previous, const MagChainIn& row) {
        return reference(row, previous[0]);
    }
};

template<class T, bool Rotation>
struct Transform {
    using Scalar = T;
    using DexOperator = std::conditional_t<Rotation, dex::Quaternion<T>, dex::Matrix4<T>>;
    using MagOperator = std::conditional_t<Rotation, mm::Quaternion<T>, mm::Matrix4<T>>;
    using DexPoint = std::conditional_t<Rotation, dex::vec4<T>, dex::vec3<T>>;
    using DexIn = Row<DexOperator, DexPoint>;
    using MagIn = Row<MagOperator, mm::Vector3<T>>;
    using DexOut = dex::vec3<T>;
    using MagOut = mm::Vector3<T>;
    using DexChainIn = DexOperator;
    using MagChainIn = MagOperator;
    using Reference = std::array<double, 3>;

    static Pair<DexOperator, MagOperator> operators(Random& random) {
        if constexpr (Rotation) {
            const auto v = random.point<3>();
            const double w = 1.5 + 0.5 * random.coordinate();
            const double inv = 1.0 / std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + w*w);
            const T x = T(v[0]*inv), y = T(v[1]*inv), z = T(v[2]*inv), s = T(w*inv);
            return {DexOperator{x,y,z,s}, MagOperator{{x,y,z},s}};
        } else {
            std::array<std::array<double, 4>, 4> c;
            for (std::size_t j = 0; j < c.size(); ++j) {
                for (std::size_t i = 0; i < 3; ++i) c[j][i] = random.coordinate() * 0.125;
                c[j][3] = 0;
            }
            for (std::size_t i = 0; i < 3; ++i) c[i][i] += 0.625;
            c[3][3] = 1;
            return {{point<dex::vec4<T>, T>(c[0]),point<dex::vec4<T>, T>(c[1]),
                     point<dex::vec4<T>, T>(c[2]),point<dex::vec4<T>, T>(c[3])},
                    {point<mm::Vector4<T>, T>(c[0]),point<mm::Vector4<T>, T>(c[1]),
                     point<mm::Vector4<T>, T>(c[2]),point<mm::Vector4<T>, T>(c[3])}};
        }
    }

    static Pair<DexIn, MagIn> inputs(Random& random) {
        const auto op = operators(random);
        const auto v = random.point<3>();
        return {{op.dex,DexPoint{T(v[0]),T(v[1]),T(v[2])}}, {op.magnum,point<MagOut, T>(v)}};
    }

    static auto chainInputs(Random& random) { return operators(random); }
    static Reference referenceInitial() { return {0.25, -0.5, 0.75}; }
    static DexOut dexInitial() { return point<DexOut, T>(referenceInitial()); }
    static MagOut magInitial() { return point<MagOut, T>(referenceInitial()); }

    static __forceinline DexOut dex(const DexIn& row) {
        if constexpr (Rotation) {
            const auto r = row.a.rotate(row.b);
            return {r.x,r.y,r.z};
        } else return row.a.transformPoint(row.b);
    }

    static __forceinline MagOut magnum(const MagIn& row) { return magStep(row.b, row.a); }

    static __forceinline DexOut dexStep(const DexOut& previous, const DexChainIn& op) {
        if constexpr (Rotation) {
            const auto r = op.rotate(dex::vec4<T>{previous,T(0)});
            return {r.x,r.y,r.z};
        } else return op.transformPoint(previous);
    }

    static __forceinline MagOut magStep(const MagOut& previous, const MagChainIn& op) {
        if constexpr (Rotation) return op.transformVectorNormalized(previous);
        else return op.transformPoint(previous);
    }

    static Reference referenceStep(Reference previous, const MagChainIn& op) {
        const auto [px,py,pz] = previous;
        if constexpr (Rotation) {
            const double x=op.vector().x(), y=op.vector().y(), z=op.vector().z(), w=op.scalar();
            const double n = x*x + y*y + z*z + w*w;
            const double u = 2.0/n;
            return {(1-u*(y*y+z*z))*px + u*(x*y-z*w)*py + u*(x*z+y*w)*pz,
                    u*(x*y+z*w)*px + (1-u*(x*x+z*z))*py + u*(y*z-x*w)*pz,
                    u*(x*z-y*w)*px + u*(y*z+x*w)*py + (1-u*(x*x+y*y))*pz};
        } else {
            Reference result;
            for (std::size_t i = 0; i < 3; ++i)
                result[i] = double(op[0][i])*px + double(op[1][i])*py + double(op[2][i])*pz + double(op[3][i]);
            return result;
        }
    }

    static Reference reference(const MagIn& row) { return referenceStep(coordinates(row.b),row.a); }
};

template<class Op, bool Dex, bool Chain> __forceinline void kernel(const void* input, void* output, std::size_t count) {
    using I = std::conditional_t<Chain,
        std::conditional_t<Dex, typename Op::DexChainIn, typename Op::MagChainIn>,
        std::conditional_t<Dex, typename Op::DexIn, typename Op::MagIn>>;
    using O = std::conditional_t<Dex, typename Op::DexOut, typename Op::MagOut>;
    const auto* rows = static_cast<const I*>(input);
    auto* out = static_cast<O*>(output);
    if constexpr (Chain) {
        O previous;
        if constexpr (Dex) previous = Op::dexInitial();
        else previous = Op::magInitial();
        for (std::size_t i = 0; i < count; ++i) {
            if constexpr (Dex) previous = Op::dexStep(previous,rows[i]);
            else previous = Op::magStep(previous,rows[i]);
        }
        *out = previous;
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            if constexpr (Dex) out[i] = Op::dex(rows[i]);
            else out[i] = Op::magnum(rows[i]);
        }
    }
}
}
