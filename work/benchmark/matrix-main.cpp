#include "vec2-harness.h"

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

namespace matrixbench {
#define SHARD(i) void runShard##i(vecbench::Session&);
#include "shards.inc"
#undef SHARD
}

template<class T,class F>
__declspec(noinline) dex::V3_t<F,4> probeDirection(const dex::Matrix4<T>& m,const dex::V3_t<F,4>& p) {
    return m.template transformDir<F>(p);
}

template<class T,class F>
void directionProbe(bool translated) {
    using L=dex::Vector_t<F,4>;
    const T tx=translated?T(10):T(0),ty=translated?T(20):T(0),tz=translated?T(30):T(0);
    const auto d=dex::Matrix4<T>::translation(dex::vec3<T>{tx,ty,tz});
    const auto m=pilot::mm::Matrix4<T>::translation(pilot::mm::Vector3<T>{tx,ty,tz});
    const dex::V3_t<F,4> input{L{F(1),F(2),F(3),F(4)},L{F(2),F(3),F(4),F(5)},L{F(-1),F(-2),F(-3),F(-4)}};
    const auto result=probeDirection<T,F>(d,input);
    for(int lane=0;lane<4;++lane) {
        const auto p=input.extract(lane);
        const auto a=result.extract(lane);
        const auto b=m.transformVector(pilot::mm::Vector3<T>{T(p.x),T(p.y),T(p.z)});
        const bool same=a.x==F(b[0]) && a.y==F(b[1]) && a.z==F(b[2]);
        std::cout << (std::is_same_v<T,float>?"float":"double") << ','
                  << (std::is_same_v<F,float>?"float":"double") << ',' << translated << ',' << lane << ','
                  << a.x << ',' << a.y << ',' << a.z << ',' << b[0] << ',' << b[1] << ',' << b[2] << ','
                  << (same?"equivalent":"mismatch") << '\n';
    }
}

int contractChecks() {
    std::cout << "matrix_precision,point_precision,translated,lane,dex_x,dex_y,dex_z,magnum_x,magnum_y,magnum_z,status\n";
    for(bool translated:{false,true}) {
        directionProbe<float,float>(translated);
        directionProbe<double,double>(translated);
        directionProbe<float,double>(translated);
        directionProbe<double,float>(translated);
    }
    return EXIT_SUCCESS;
}

int main(int argc,char** argv) {
    if(argc==2 && std::string_view(argv[1])=="--contracts") return contractChecks();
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
#define SHARD(i) matrixbench::runShard##i(s);
#include "shards.inc"
#undef SHARD
    std::cerr << "Cases=" << s.cases << " failures=" << s.failures << '\n';
    const bool selected=s.selected.empty() ? s.cases>0 : s.cases==s.selected.size();
    return selected && s.failures==0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
