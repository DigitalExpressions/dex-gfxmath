#include "pilot-kernels.h"

namespace mm = Magnum::Math;
using D = dex::V3_t<float,8>;
using V = D::Value;
using MD = std::array<mm::Vector3<float>,8>;
using DS = dex::V3_t<double,2>;
using MS = std::array<mm::Vector3<double>,2>;

extern "C" __declspec(noinline) void control_dex_get(const D* in,D* out,std::size_t n) {
    for (std::size_t i=0;i<n;++i) out[i]=in[i].get<0,1,2>();
}

extern "C" __declspec(noinline) void control_dex_load(const V* in,D* out,std::size_t n) {
    for (std::size_t i=0;i<n;++i) out[i].load(in[i]._);
}

extern "C" __declspec(noinline) void control_dex_load_return(const V* in,D* out,std::size_t n) {
    for (std::size_t i=0;i<n;++i) {
        D point;
        point.load(in[i]._);
        out[i]=point;
    }
}

extern "C" __declspec(noinline) void control_mag_get(const MD* in,MD* out,std::size_t n) {
    for (std::size_t i=0;i<n;++i)
        for (std::size_t j=0;j<8;++j)
            out[i][j]=mm::gather<0,1,2>(in[i][j]);
}

extern "C" __declspec(noinline) void control_dex_sin(const DS* in,DS* out,std::size_t n) {
    for (std::size_t i=0;i<n;++i) out[i]=dex::sin(in[i]);
}

extern "C" __declspec(noinline) void control_mag_sin(const MS* in,MS* out,std::size_t n) {
    for (std::size_t i=0;i<n;++i)
        for (std::size_t j=0;j<2;++j) {
            const auto& a=in[i][j];
            out[i][j]={mm::sin(mm::Rad<double>{a.x()}),mm::sin(mm::Rad<double>{a.y()}),
                       mm::sin(mm::Rad<double>{a.z()})};
        }
}
