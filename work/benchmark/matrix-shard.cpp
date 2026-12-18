#include "matrix-harness.h"

namespace matrixbench {
#include SPECS_FILE

#define MATRIX_CASE(id,spec,T,F,layout,type,label,dep,bulk) \
    extern "C" __declspec(noinline) void dex_##id##_independent(const void* a,void* b,std::size_t n) { \
        runKernel<Fixture<spec,T,F,dex::vec3_layout::layout>,true,false>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void mag_##id##_independent(const void* a,void* b,std::size_t n) { \
        runKernel<Fixture<spec,T,F,dex::vec3_layout::layout>,false,false>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void dex_##id##_dependent(const void* a,void* b,std::size_t n) { \
        if constexpr (dep) runKernel<Fixture<spec,T,F,dex::vec3_layout::layout>,true,dep>(a,b,n); \
    } \
    extern "C" __declspec(noinline) void mag_##id##_dependent(const void* a,void* b,std::size_t n) { \
        if constexpr (dep) runKernel<Fixture<spec,T,F,dex::vec3_layout::layout>,false,dep>(a,b,n); \
    }
#include CASES_FILE
#undef MATRIX_CASE

#define SHARD_NAME_IMPL(i) runShard##i
#define SHARD_NAME(i) SHARD_NAME_IMPL(i)
void SHARD_NAME(BENCH_SHARD)(Session& session) {
#define MATRIX_CASE(id,spec,T,F,layout,type,label,dep,bulk) \
    matrixbench::execute<spec,T,F,dex::vec3_layout::layout>(session,#id,label,type,"cached",vecbench::cachedPoints/(spec::mode==Mode::BatchXYZ?4:1),dex_##id##_independent,mag_##id##_independent); \
    if constexpr (dep) \
        matrixbench::execute<spec,T,F,dex::vec3_layout::layout,dep>(session,#id,label,type,"dependent",vecbench::cachedPoints/(spec::mode==Mode::BatchXYZ?4:1),dex_##id##_dependent,mag_##id##_dependent); \
    if constexpr (bulk) \
        matrixbench::execute<spec,T,F,dex::vec3_layout::layout>(session,#id,label,type,"large",262144,dex_##id##_independent,mag_##id##_independent);
#include CASES_FILE
#undef MATRIX_CASE
}
}
