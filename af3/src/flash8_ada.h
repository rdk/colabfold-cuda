// flash8_ada.h - Ada (sm_89) 0-ULP bit-exact Blocked-Floyd-Warshall FP8 pair attention (flash8 & flash8hSm12K).
// Separate translation unit (flash8_ada_tu.cu) so af3.cu's SASS is untouched when compiled off
// (--define=LF_FLASH8_ADA_BFW=0).
//
// Cuts BOTH K+V AND Bias L2/HBM traffic 2.0x on L40/L40S/RTX 4090 (sm_89, >70 SMs) for n >= 768:
//   - flash8BfwFp32K : BQ=128, RR=6, BK=64 (80 KB SMEM, 384t, 168r, 0 B spills), 0-ULP bit-exact to flash8
//   - flash8hBfwK    : BQ=128, RR=8, BK=64 (96 KB SMEM, 512t, 128r, 0 B spills), ldsm4 Bias + mma8h_lsum,
//                      0-ULP bit-exact to flash8hSm12K (Ovf1 + pvOvf sticky fallback)
#pragma once
#ifndef LF_FLASH8_ADA_BFW
#define LF_FLASH8_ADA_BFW 1
#endif
#ifndef LF_FLASH8H_ADA_OPT
#define LF_FLASH8H_ADA_OPT 0
#endif
#if LF_FLASH8H_ADA_OPT < 0 || LF_FLASH8H_ADA_OPT > 1
#error "LF_FLASH8H_ADA_OPT must be 0 or 1"
#endif
#ifndef LF_FLASH8_ADA_BFW_SMS
#define LF_FLASH8_ADA_BFW_SMS 128      // (RTX 4090 128 SMs / 72 MB L2 timed; <128 SMs still to be timed)
#endif
// At 140 SMs and above the two accumulation modes use independent
// thresholds for an odd number of 64-query tiles. Even counts are unchanged.
#ifndef LF_FLASH8_ADA_BFW_ODD_140
#define LF_FLASH8_ADA_BFW_ODD_140 800
#endif
#ifndef LF_FLASH8_ADA_BFW_H16_ODD_140
#define LF_FLASH8_ADA_BFW_H16_ODD_140 800
#endif
#ifndef LF_FLASH8_ADA_BFW_ODD_128
#define LF_FLASH8_ADA_BFW_ODD_128 896  // FP32 odd-q64 floor on 128..139 SMs (832 regresses +0.44% vs 72 MB L2)
#endif
#ifndef LF_FLASH8_ADA_BFW_H16_MIN_128
#define LF_FLASH8_ADA_BFW_H16_MIN_128 1000
#endif
#ifndef LF_FLASH8_ADA_BFW_H16_ODD_128
#define LF_FLASH8_ADA_BFW_H16_ODD_128 1153
#endif
#ifndef LF_FLASH8_ADA_BFW_LT128
#define LF_FLASH8_ADA_BFW_LT128 0      // opt-in for 58..127-SM Ada (timed on L4 58-SM 16F/32F=1.035x & RTX 4070 Ti S 66-SM fmla32=0; consumer fmla32=1 TBD)
#endif
#ifndef LF_FLASH8_ADA_BFW_L4
#define LF_FLASH8_ADA_BFW_L4 1         // default-ON for datacenter NVIDIA L4 only (58 SMs, >=20 GiB, name contains "L4" and not "L40"; excludes 12 GB 58-SM laptop Ada GPUs) from n >= LF_FLASH8_ADA_BFW_MIN_LT128 (1000); 59..127-SM consumer fmla32=1 stays opt-in via LT128
#endif
#ifndef LF_FLASH8_ADA_BFW_MIN_LT128
#define LF_FLASH8_ADA_BFW_MIN_LT128 1000 // skips L=800 odd q64=13 regression (+0.86% L4 / +0.62% 66-SM def)
#endif
#ifndef LF_FLASH8H_BFW_SM12
#define LF_FLASH8H_BFW_SM12 1
#endif
#ifndef LF_FLASH8H_BFW_SM12_SMS
#define LF_FLASH8H_BFW_SM12_SMS 150      // RTX 5090 (170 SMs) & RTX PRO 6000 (188 SMs); lower via --define for 70/84 SMs
#endif
#ifndef LF_FLASH8H_BFW_SM121
#define LF_FLASH8H_BFW_SM121 1           // DGX Spark GB10 (cc 121, 48 SMs, LPDDR5x); 0 disables on sm_121
#endif
#ifndef LF_FLASH8H_BFW_SM12_MIN
#define LF_FLASH8H_BFW_SM12_MIN 768
#endif
#ifndef LF_FLASH8H_BFW_SM12_ODD
#define LF_FLASH8H_BFW_SM12_ODD 800      // 96 MB L2 (>=140-SM Ada & RTX 5090/PRO 6000): unlocks L=800 (q64=13) & L=1033 (q64=17)
#endif
#include "grid_qg_pack.h"
#include "vsmooth_sm89.h"
#if LF_FLASH8_ADA_BFW || LF_FLASH8H_BFW_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace flash8_ada {
constexpr int BQ = 128, BK = 64, RR_FP32 = 6, RR_H16 = 8;
constexpr size_t SMEM_FP32 = 2u * (RR_FP32 * (BK * 32 + 32 * BK) + BQ * BK * 2); // 81,920 B (80 KB)
constexpr size_t SMEM_H16  = 2u * (RR_H16  * (BK * 32 + 32 * BK) + BQ * BK * 2); // 98,304 B (96 KB <= 99 KB sm_120 opt-in)
static_assert(SMEM_H16 == 98304u && SMEM_H16 <= 99u * 1024u, "SMEM_H16 fits 99 KB max dynamic SMEM");

#if LF_FLASH8_ADA_BFW
// Verify native sm_89 SASS (CUDA >= 12.8) and raise max dynamic SMEM. Call once outside CUDA graph capture.
bool readyFp32();
bool readyH16();

void launchFp32(bool spec, bool nogate,
                const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int biasStride,
                half* out, int n, int NK, int heads, size_t rows, int sw, cudaStream_t stream
#if LF_GRID_QG_PACK
                , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
                , const float* vCorr = nullptr
#endif
                );

void launchH16(bool nogate,
               const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int biasStride,
               half* out, int n, int NK, int heads, size_t rows, int sw, unsigned* pvOvf, cudaStream_t stream
#if LF_GRID_QG_PACK
               , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
               , const float* vCorr = nullptr
#endif
               );
#endif

#if LF_FLASH8H_BFW_SM12
// Verify native sm_120 / sm_121 SASS and raise max dynamic SMEM to 96 KB. Call once outside CUDA graph capture.
bool readyH16Sm12();

void launchH16Sm12(bool q8, bool nogate,
                   const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int biasStride,
                   half* out, int n, int NK, int heads, size_t rows, float scale, int sw, unsigned* pvOvf,
                   cudaStream_t stream
#if LF_GRID_QG_PACK
                   , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
                   , const float* vCorr = nullptr
#endif
                   );
#endif
}  // namespace flash8_ada
#endif
