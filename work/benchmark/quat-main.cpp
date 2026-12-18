#include "quat-harness.h"

#include <iomanip>

namespace vecbench {
using Clock = std::chrono::steady_clock;
constexpr double targetNanoseconds=700'000;
constexpr int samples=16;

__declspec(noinline) double elapsed(Kernel run,const void* input,void* output,std::size_t blocks,std::size_t repeats) {
    const auto start=Clock::now();
    for (std::size_t i=0;i<repeats;++i) run(input,output,blocks);
    return std::chrono::duration<double,std::nano>(Clock::now()-start).count();
}

std::size_t calibrate(Kernel run,const void* input,void* output,std::size_t blocks) {
    std::size_t repeats=1;
    for (;;) {
        const auto ns=elapsed(run,input,output,blocks,repeats);
        if (ns>=100'000)
            return std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(targetNanoseconds*repeats/ns)));
        repeats*=2;
    }
}

void emit(const Description& c,const char* status,int sample,int dexFirst,std::size_t dp,std::size_t mp,
          double d,double m,const Errors& err) {
    std::cout << c.id << ",\"" << c.operation << "\"," << c.type << ',' << c.precision << ',' << c.workload
              << ',' << c.lanes << ',' << c.records << ',' << c.items << ',' << status << ',' << sample
              << ',' << dexFirst << ',' << dp << ',' << mp << ',' << d << ',' << m
              << ',' << c.dexIn << ',' << c.magIn << ',' << c.dexOut << ',' << c.magOut
              << ',' << c.records*c.dexIn+c.outputs*c.dexOut << ',' << c.records*c.magIn+c.outputs*c.magOut
              << ',' << err.dex << ',' << err.magnum << ',' << err.pair << ',' << c.tolerance << '\n';
}

void measure(Session& s,const Description& c,Kernel dex,Kernel magnum,const void* di,const void* mi,
             void* dout,void* mout,const Errors& correctness) {
    const auto dp=calibrate(dex,di,dout,c.records);
    const auto mp=calibrate(magnum,mi,mout,c.records);
    for (int i=0;i<samples;++i) {
        const bool first=(i%2==0)!=s.magnumFirst;
        double d,m;
        if (first) {
            d=elapsed(dex,di,dout,c.records,dp);
            m=elapsed(magnum,mi,mout,c.records,mp);
        } else {
            m=elapsed(magnum,mi,mout,c.records,mp);
            d=elapsed(dex,di,dout,c.records,dp);
        }
        emit(c,"ok",i,first,dp,mp,d/(dp*c.items),m/(mp*c.items),correctness);
    }
}

}

namespace quatbench {
#define SHARD(i) void runShard##i(vecbench::Session&);
#include "shards.inc"
#undef SHARD
}

namespace quatbench {
template<class T> Ref ref(const dex::Quaternion<T>& q) {
    return {double(q.x),double(q.y),double(q.z),double(q.w)};
}
template<class T> Ref ref(const dex::vec4<T>& v) {
    return {double(v.x),double(v.y),double(v.z),double(v.w)};
}
template<class T> Ref ref(const mm::Vector3<T>& v) {
    return {double(v[0]),double(v[1]),double(v[2]),0};
}
template<class T> __declspec(noinline) auto probeDexSlerp(const dex::Quaternion<T>& a,const dex::Quaternion<T>& b,T t) {
    return dex::Quaternion<T>::slerp(a,b,t);
}
template<class T> __declspec(noinline) auto probeMagSlerp(const mm::Quaternion<T>& a,const mm::Quaternion<T>& b,T t) {
    return mm::slerpShortestPath(a,b,t);
}
template<class T>
void probeResult(const char* contract,double separation,int sign,double t,double inputDot,Ref dx,Ref mg,Ref expected,Mode mode) {
    constexpr double tolerance=std::is_same_v<T,float>?8e-6:3e-13;
    Errors errors;
    compareReference(errors,dx,mg,expected,mode,tolerance);
    std::cout << (std::is_same_v<T,float>?"float":"double") << ',' << contract << ','
              << separation << ',' << sign << ',' << t << ',' << inputDot << ','
              << errors.dex << ',' << errors.magnum << ',' << errors.pair << ',' << tolerance << ','
              << (errors.passed?"equivalent":"mismatch") << '\n';
}
template<class T>
void probes() {
    const auto a=axisAngle({1,0,0,0},.8);
    const auto da=dexQuat<T>(a);
    const auto ma=magQuat<T>(a);
    for(double delta:{0.,1e-7,.0001,.02,.04,.062,.064,.7,2.4,3.141592653589793}) {
        for(int sign:{1,-1}) {
            const auto b=scale(hamilton(a,axisAngle({0,1,0,0},delta)),sign);
            const auto db=dexQuat<T>(b);
            const auto mb=magQuat<T>(b);
            const auto actualA=reference(ma),actualB=reference(mb);
            for(double t:{0.,.25,.5,.75,1.}) {
                const T weight=T(t);
                probeResult<T>("slerp",delta,sign,t,dot(actualA,actualB),
                    ref(probeDexSlerp(da,db,weight)),reference(probeMagSlerp(ma,mb,weight)),
                    slerpReference(actualA,actualB,double(weight)),Mode::Orientation);
            }
        }
    }
    for(double signedAngle:{1.5707963267948966,-1.5707963267948966}) {
        const auto d=dex::Quaternion<T>::fromAxisAngle(dex::vec4<T>{0,0,1,5},T(signedAngle));
        const auto m=mm::Quaternion<T>::rotation(mm::Rad<T>{T(signedAngle)},mm::Vector3<T>{0,0,1});
        const Ref p{1,0,0,0};
        const auto expected=rotateReference(axisAngle({0,0,1,0},signedAngle),p);
        probeResult<T>("axis_angle",signedAngle,1,0,1,ref(d),reference(m),
                       axisAngle({0,0,1,0},signedAngle),Mode::Quaternion);
        const dex::vec4<T> v{1,0,0,0};
        const mm::Vector3<T> mv{1,0,0};
        probeResult<T>("rotate",signedAngle,1,0,1,ref(d.rotate(v)),ref(m.transformVectorNormalized(mv)),expected,Mode::XYZ);
        probeResult<T>("rotateSSE2",signedAngle,1,0,1,ref(d.rotateSSE2(v)),ref(m.transformVectorNormalized(mv)),expected,Mode::XYZ);
        const auto scaledD=dexQuat<T>(scale(ref(d),2));
        const auto scaledM=magQuat<T>(scale(reference(m),2));
        probeResult<T>("general_rotate",signedAngle,1,0,1,ref(scaledD*dex::vec4<T>{1,0,0,3}),
                       ref(scaledM.transformVector(mv)),expected,Mode::XYZ);
    }
    const auto a0=axisAngle({0,0,1,0},1.5707963267948966);
    const auto b0=axisAngle({1,0,0,0},1.5707963267948966);
    const Ref p{0,1,0,0};
    const auto productD=dexQuat<T>(a0)*dexQuat<T>(b0);
    const auto productM=magQuat<T>(a0)*magQuat<T>(b0);
    probeResult<T>("hamilton_order",0,1,0,1,ref(productD.rotate(dex::vec4<T>{0,1,0,0})),
                   ref(productM.transformVectorNormalized(mm::Vector3<T>{0,1,0})),
                   rotateReference(a0,rotateReference(b0,p)),Mode::XYZ);
}
int contractChecks() {
    std::cout << std::setprecision(17)
              << "precision,contract,separation,sign,t,input_dot,dex_max_abs,magnum_max_abs,pair_max_abs,tolerance,status\n";
    probes<float>();
    probes<double>();
    return EXIT_SUCCESS;
}
}

int main(int argc,char** argv) {
    if(argc==2 && std::string_view(argv[1])=="--contracts") return quatbench::contractChecks();
    vecbench::Session s;
    for (int i=1;i<argc;++i) {
        const std::string_view flag(argv[i]);
        if (flag=="--check") s.checkOnly=true;
        else if (flag=="--magnum-first") s.magnumFirst=true;
        else if (flag=="--list") s.list=true;
        else if (flag=="--case" && i+1<argc) s.selected.emplace(argv[++i]);
        else return EXIT_FAILURE;
    }
    if (!s.list) {
        std::cerr << "VCL INSTRSET=" << INSTRSET << " FMA=off seed=0x" << std::hex
                  << pilot::seed << " MXCSR=0x" << _mm_getcsr() << std::dec << '\n';
        std::cout << std::setprecision(12)
                  << "case,function,dex_type,precision,workload,lanes,records,items,status,sample,dex_first,"
                     "dex_passes,magnum_passes,dex_ns,magnum_ns,dex_input_stride,magnum_input_stride,dex_output_stride,"
                     "magnum_output_stride,dex_total_bytes,magnum_total_bytes,dex_max_abs,magnum_max_abs,pair_max_abs,tolerance\n";
    }
#define SHARD(i) quatbench::runShard##i(s);
#include "shards.inc"
#undef SHARD
    std::cerr << "Cases=" << s.cases << " failures=" << s.failures << '\n';
    const bool selected=s.selected.empty() ? s.cases>0 : s.cases==s.selected.size();
    return selected && s.failures==0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
