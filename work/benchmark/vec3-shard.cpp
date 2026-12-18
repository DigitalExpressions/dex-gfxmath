#include "vec3-harness.h"

namespace vecbench3 {
#include "specs.inc"

#define VEC3_CASE(id,spec,T,N,L,O,type,label,dep,bulk) \
    extern "C" __declspec(noinline) void dex_##id##_independent(const void* a,void* b,std::size_t n) { \
        kernel<Fixture<spec,T,N,dex::vec3_layout::L,dex::vec3_layout::O>,true,false>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void mag_##id##_independent(const void* a,void* b,std::size_t n) { \
        kernel<Fixture<spec,T,N,dex::vec3_layout::L,dex::vec3_layout::O>,false,false>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void dex_##id##_dependent(const void* a,void* b,std::size_t n) { \
        if constexpr (dep) kernel<Fixture<spec,T,N,dex::vec3_layout::L,dex::vec3_layout::O>,true,dep>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void mag_##id##_dependent(const void* a,void* b,std::size_t n) { \
        if constexpr (dep) kernel<Fixture<spec,T,N,dex::vec3_layout::L,dex::vec3_layout::O>,false,dep>(a,b,n); \
    }
#include CASES_FILE
#undef VEC3_CASE

#define SHARD_NAME_IMPL(i) runShard##i
#define SHARD_NAME(i) SHARD_NAME_IMPL(i)
void SHARD_NAME(BENCH_SHARD)(Session& session) {
#define VEC3_CASE(id,spec,T,N,L,O,type,label,dep,bulk) \
    execute<spec,T,N,dex::vec3_layout::L,dex::vec3_layout::O>(session,#id,label,type,"cached",vecbench::cachedPoints,dex_##id##_independent,mag_##id##_independent); \
    if constexpr (dep) \
        execute<spec,T,N,dex::vec3_layout::L,dex::vec3_layout::O,dep>(session,#id,label,type,"dependent",vecbench::cachedPoints,dex_##id##_dependent,mag_##id##_dependent); \
    if constexpr (bulk) \
        execute<spec,T,N,dex::vec3_layout::L,dex::vec3_layout::O>(session,#id,label,type,"large",vecbench::largePoints,dex_##id##_independent,mag_##id##_independent);
#include CASES_FILE
#undef VEC3_CASE
}
}
