#include "vec4-harness.h"

namespace vecbench4 {
#include SPECS_FILE

#define VEC4_CASE(id,spec,T,N,type,label,dep,bulk) \
    extern "C" __declspec(noinline) void dex_##id##_independent(const void* a,void* b,std::size_t n) { \
        runKernel<Fixture<spec,T,N>,true,false>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void mag_##id##_independent(const void* a,void* b,std::size_t n) { \
        runKernel<Fixture<spec,T,N>,false,false>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void dex_##id##_dependent(const void* a,void* b,std::size_t n) { \
        if constexpr (dep) runKernel<Fixture<spec,T,N>,true,dep>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void mag_##id##_dependent(const void* a,void* b,std::size_t n) { \
        if constexpr (dep) runKernel<Fixture<spec,T,N>,false,dep>(a,b,n); \
    }
#include CASES_FILE
#undef VEC4_CASE

#define SHARD_NAME_IMPL(i) runShard##i
#define SHARD_NAME(i) SHARD_NAME_IMPL(i)
void SHARD_NAME(BENCH_SHARD)(Session& session) {
#define VEC4_CASE(id,spec,T,N,type,label,dep,bulk) \
    vecbench4::execute<spec,T,N>(session,#id,label,type,"cached",vecbench::cachedPoints,dex_##id##_independent,mag_##id##_independent); \
    if constexpr (dep) \
        vecbench4::execute<spec,T,N,dep>(session,#id,label,type,"dependent",vecbench::cachedPoints,dex_##id##_dependent,mag_##id##_dependent); \
    if constexpr (bulk) \
        vecbench4::execute<spec,T,N>(session,#id,label,type,"large",vecbench::largePoints,dex_##id##_independent,mag_##id##_independent);
#include CASES_FILE
#undef VEC4_CASE
}
}
