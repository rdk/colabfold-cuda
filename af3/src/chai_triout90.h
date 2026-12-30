// Single-pass shared-weight dual triangle output + 512-wide pair transition for Chai-1 on Hopper (sm_90a).
// Built in af3/src/chai_triout90_tu.cu, guarded by LF_CHAI_SHARED_TRIOUT (16-bit --no-fp8 jobs only, default 1; --define=LF_CHAI_SHARED_TRIOUT=0 disables),
// LF_CHAI_SHARED_TRIOUT8 (8-bit, default 0), and LF_AF3_MAIN_TU.
// --define=LF_CHAI_SHARED_TRIOUT8=1 adds the 8-bit path; =0/=0 emits zero symbols and keeps tri90::triOutDualTrans{16,}.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

#ifndef LF_CHAI_SHARED_TRIOUT
#define LF_CHAI_SHARED_TRIOUT 1
#endif
#ifndef LF_CHAI_SHARED_TRIOUT8
#define LF_CHAI_SHARED_TRIOUT8 0
#endif

namespace chai_dt90 {
#if (LF_CHAI_SHARED_TRIOUT || LF_CHAI_SHARED_TRIOUT8) && defined(LF_AF3_MAIN_TU)
void verifySharedDeviceWeights(const float* gi1, const float* gi2,
                               const float* bi1, const float* bi2,
                               const float* go1, const float* go2,
                               const float* bo1, const float* bo2,
                               const half* wg1, const half* wg2,
                               const half* wo1, const half* wo2,
                               uint32_t* dDiff, cudaStream_t s);
#endif
#if LF_CHAI_SHARED_TRIOUT && defined(LF_AF3_MAIN_TU)
bool launch16(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
              const half* wp, const half* tw1, const half* tw2,
              const float* gi, const float* bi, const float* go, const float* bo,
              const float* gtr, const float* btr, unsigned* pvOvf,
              uint64_t nr, uint64_t nc, uint64_t pr, uint64_t pc, int sms, cudaStream_t s);
#endif
#if LF_CHAI_SHARED_TRIOUT8 && defined(LF_AF3_MAIN_TU)
bool launch8(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
             const half* wp, const uint8_t* w8, const uint8_t* tw1e, const uint8_t* tw2e,
             float sg, float trS1, float trS2,
             const float* gi, const float* bi, const float* go, const float* bo,
             const float* gtr, const float* btr, unsigned* pvOvf,
             uint64_t nr, uint64_t nc, uint64_t pr, uint64_t pc, int sms, cudaStream_t s);
#endif
}  // namespace chai_dt90
