#define GFXMATH_ALL
#include "GfxMath.h"
#include "MagnumMath.hpp"
#include <cstdio>

#if defined(__FMA__) || INSTRSET != EXPECTED_ISA
#error The compiler must use the requested ISA with FMA disabled.
#endif

namespace mm = Magnum::Math;
int checks;
int failures;

template<class A, class B> void check(A a, B b, int line) {
    ++checks;
    if (std::abs(double(a) - double(b)) <= 2e-6 * (1 + std::abs(double(b)))) return;
    ++failures;
    if (failures < 20) std::fprintf(stderr, "line %d: %.17g != %.17g\n", line, double(a), double(b));
}

#define CHECK(a, b) check((a), (b), __LINE__)

template<class D, class M> void checkVector(D a, const M& b, int line) {
    check(a.x, b[0], line);
    check(a.y, b[1], line);
    if constexpr (D::size() >= 3) check(a.z, b[2], line);
    if constexpr (D::size() == 4) check(a.w, b[3], line);
}

template<class D, class M> void checkSwizzles(const D& a, const M& m) {
    if constexpr (D::size() == 2) {
#include "swizzles2.inc"
    } else if constexpr (D::size() == 3) {
#include "swizzles3.inc"
    } else {
#include "swizzles4.inc"
    }
}

#define CHECK_VECTOR(d, m) checkVector((d), (m), __LINE__)

template<class D, class M, class T> void conversions(D a, M m, T) {
    const T low = 1, high = 5, p = T(.25);
    const D b(T(4)), c(T(3)), d(T(2));
    const M mb(T(4)), mc(T(3)), md(T(2));
    CHECK_VECTOR(dex::min(a,b,c,d), mm::min(m,mm::min(mb,mm::min(mc,md))));
    CHECK_VECTOR(dex::clamp(a, D(low), D(high)), mm::clamp(m, low, high));
    CHECK_VECTOR(dex::saturate(a), mm::clamp(m,T(0),T(1)));
    CHECK_VECTOR(dex::lerp(a, b, p), mm::lerp(m,mb,p));
    CHECK_VECTOR(dex::mix(a,b,D(p)), mm::lerp(m,mb,p));
    CHECK_VECTOR(dex::mod(a,c), mm::fmod(m,mc));
    CHECK_VECTOR(dex::pow(a,T(2)), mm::pow(m,T(2)));
    CHECK_VECTOR(a > b, M(m > mb));
    CHECK(a.greaterThan(b), (m > mb).all());
    CHECK_VECTOR(dex::step(b,a), M(m >= mb));
    CHECK_VECTOR(dex::select(true,a,b), mm::lerp(mb,m,true));
    CHECK_VECTOR(dex::if_changeSign(true,a), mm::lerp(m,-m,true));
    CHECK_VECTOR(dex::sign(a), mm::sign(m));
    CHECK_VECTOR(dex::floor(a), mm::floor(m));
    CHECK_VECTOR(a.normalized(), m.normalized());
    CHECK(a.template get<1>(), m[1]);
    if constexpr (D::size() == 4) {
        CHECK(dex::hadd(a), m.sum());
        CHECK(dex::dot(a, b), mm::dot(m, mb));
        CHECK(a.greaterThan(b, 5), ((m > mb) | ~mm::BitVector<4>{static_cast<unsigned char>(5)}).all());
    }
    a.template set<0,0>(T(7),T(8));
    using V2=mm::Vector2<T>;
    const M scattered=mm::scatter<0,0>(m,V2{7,8});
    CHECK_VECTOR(a, scattered);
}

template<class T> void matrixAndQuaternion() {
    using D3=dex::vec3<T>;
    using D4=dex::vec4<T>;
    using DM=dex::Matrix4<T>;
    using DQ=dex::Quaternion<T>;
    using M=mm::Matrix4<T>;
    using Q=mm::Quaternion<T>;
    using V3=mm::Vector3<T>;
    using V4=mm::Vector4<T>;
    using R=mm::Rad<T>;
    const auto angle=T(.23);
    const D3 from{1,0,0}, target{0,1,0}, dp{2,3,4};
    const V3 mf{1,0,0}, mt{0,1,0}, mp{2,3,4};
    const auto dq=DQ::fromAxisAngle(D4(target, T(0)),angle);
    const auto mq=Q::rotation(R{angle},mt);
    CHECK_VECTOR(dq.rotate(D4(dp, T(0))), (V4{mq.transformVectorNormalized(mp),T(0)}));
    CHECK_VECTOR(dq.rotateSSE2(D4(dp, T(0))), (V4{mq.transformVectorNormalized(mp),T(0)}));
    const auto dq2=dq*dq;
    const auto mq2=mq*mq;
    CHECK_VECTOR(DQ::slerp(dq,dq2,T(.35)).q, mm::slerpShortestPath(mq,mq2,T(.35)).xyzw());
    CHECK_VECTOR((dq2 * D4(dp, T(0))), (V4{mq2.transformVector(mp),T(0)}));
    DM dm(1);
    dm.rotationAlign(target,from);
    const M alignment=M::from(Q::rotation(mf,mt).toMatrix(),V3{});
    CHECK_VECTOR(dm.transformPoint(dp), alignment.transformPoint(mp));
    const auto dMat=DM::rotation(angle,D3{0,0,1}).multipliedWith(DM::rotation(T(.37),D3{0,1,0})).multipliedWith(DM::rotation(T(-.42),D3{1,0,0}));
    const auto mMat=M::rotationZ(R{-angle})*M::rotationY(R{T(-.37)})*M::rotationX(R{T(.42)});
    CHECK_VECTOR(dMat.transformPoint(dp), mMat.transformPoint(mp));
    const auto angles=Q::fromMatrix(mMat.rotationScaling()).toEuler();
    CHECK_VECTOR(dMat.getEulerRotation(), (V3{-T(angles.x()),-T(angles.y()),-T(angles.z())}));
    const auto dTr=DM::translation(D3{1,-2,3});
    const auto mTr=M::translation(V3{1,-2,3});
    CHECK_VECTOR(dTr.transformDir(dp),mTr.transformVector(mp));
    CHECK_VECTOR(dTr.transformPointCartesian(D4(dp,T(9))), (V4{mTr.transformPoint(mp),T(1)}));
    CHECK_VECTOR(dTr.inversedNoScale().transformPoint(dp),mTr.invertedRigid().transformPoint(mp));
    CHECK_VECTOR(dTr.inversed().transformPoint(dp),mTr.inverted().transformPoint(mp));
}

int main(int argc, char**) {
    const float x=float(argc)+0.25f;
    const double y=double(x);
    const mm::Vector3<float> mf{x,2,3};
    const mm::Vector3<double> md{y,2,3};
    checkSwizzles(dex::vec2f{x,2}, mm::Vector2<float>{x,2});
    checkSwizzles(dex::vec2d{y,2}, mm::Vector2<double>{y,2});
    checkSwizzles(dex::vec3f{x,2,3},mf);
    checkSwizzles(dex::vec3fpc{x,2,3},mf);
    checkSwizzles(dex::vec3fpd{x,2,3},mf);
    checkSwizzles(dex::vec3d{y,2,3},md);
    checkSwizzles(dex::vec3dpc{y,2,3},md);
    checkSwizzles(dex::vec3dpd{y,2,3},md);
    checkSwizzles(dex::vec4f{x,2,3,4},mm::Vector4<float>{x,2,3,4});
    checkSwizzles(dex::vec4d{y,2,3,4},mm::Vector4<double>{y,2,3,4});
    conversions(dex::vec2f{x,2},mm::Vector2<float>{x,2},x);
    conversions(dex::vec2d{y,2},mm::Vector2<double>{y,2},y);
    conversions(dex::vec3fpc{x,2,3},mf,x);
    conversions(dex::vec3dpd{y,2,3},md,y);
    conversions(dex::vec4f{x,2,3,4},mm::Vector4<float>{x,2,3,4},x);
    conversions(dex::vec4d{y,2,3,4},mm::Vector4<double>{y,2,3,4},y);
    matrixAndQuaternion<float>();
    matrixAndQuaternion<double>();
    CHECK_VECTOR(dex::vec4PosX<float>(x), (mm::Vector4<float>{1,0,0,x}));
    CHECK_VECTOR(dex::vec4NegW<double>(y), (mm::Vector4<double>{0,0,0,y}));
    std::printf("INSTRSET=%d, %d component checks, %d failures\n", INSTRSET, checks, failures);
    return failures != 0;
}
