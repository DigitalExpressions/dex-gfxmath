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

void runShard0(Session&);
void runShard1(Session&);
void runShard2(Session&);
void runShard3(Session&);
void runShard4(Session&);
void runShard5(Session&);
void runShard6(Session&);
void runShard7(Session&);
}

int main(int argc,char** argv) {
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
    vecbench::runShard0(s); vecbench::runShard1(s); vecbench::runShard2(s); vecbench::runShard3(s);
    vecbench::runShard4(s); vecbench::runShard5(s); vecbench::runShard6(s); vecbench::runShard7(s);
    std::cerr << "Cases=" << s.cases << " failures=" << s.failures << '\n';
    const bool selected=s.selected.empty() ? s.cases>0 : s.cases==s.selected.size();
    return selected && s.failures==0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
