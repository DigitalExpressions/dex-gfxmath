#include "vec2-harness.h"

namespace vecbench {
#include "specs.inc"

#define VEC2_CASE(id,spec,T,N,type,label,dep,bulk) \
    extern "C" __declspec(noinline) void dex_##id##_independent(const void* a,void* b,std::size_t n) { \
        kernel<Fixture<spec,T,N>,true,false>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void mag_##id##_independent(const void* a,void* b,std::size_t n) { \
        kernel<Fixture<spec,T,N>,false,false>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void dex_##id##_dependent(const void* a,void* b,std::size_t n) { \
        if constexpr (dep) kernel<Fixture<spec,T,N>,true,dep>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void mag_##id##_dependent(const void* a,void* b,std::size_t n) { \
        if constexpr (dep) kernel<Fixture<spec,T,N>,false,dep>(a,b,n); \
    }
#include "cases.inc"
#undef VEC2_CASE

#define SHARD_NAME_IMPL(i) runShard##i
#define SHARD_NAME(i) SHARD_NAME_IMPL(i)
void SHARD_NAME(BENCH_SHARD)(Session& session) {
#define VEC2_CASE(id,spec,T,N,type,label,dep,bulk) \
    execute<spec,T,N>(session,#id,label,type,"cached",cachedPoints,dex_##id##_independent,mag_##id##_independent); \
    if constexpr (dep) \
        execute<spec,T,N,dep>(session,#id,label,type,"dependent",cachedPoints,dex_##id##_dependent,mag_##id##_dependent); \
    if constexpr (bulk) \
        execute<spec,T,N>(session,#id,label,type,"large",largePoints,dex_##id##_independent,mag_##id##_independent);
#include "cases.inc"
#undef VEC2_CASE
}
}
