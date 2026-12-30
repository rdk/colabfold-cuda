// ef2rhad8_tu.cu - Separate TU for sm_80+ RHad64+INT8 hybrid denoiser kernels (empty when LF_EF2_DN8=0).
#include "ef2rhad8.h"

#if LF_EF2_DN8
#include <algorithm>
#include <cmath>
#include <cuda_bf16.h>
#include <type_traits>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
namespace {

__device__ __forceinline__ uint32_t dnSu(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ uint32_t dnAsU32(__half2 h) {
  uint32_t u;
  asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h));
  return u;
}
__device__ __forceinline__ uint32_t dnPack2H(float a, float b) {
  return dnAsU32(__floats2half2_rn(a, b));
}
__device__ __forceinline__ void dnCpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void dnCpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void dnCpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void dnLdsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ float dnSigmTanh(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

}  // namespace
#endif

// =================================================================================================
// Section 3: sm_80+ balanced RHad64 + INT8 hybrid token-block kernels (m16n8k32.s32.s8.s8.s32)
// =================================================================================================
namespace ef2dn8 {

static_assert(SMEM_128 == 49152 && 2 * (SMEM_128 + 1024) <= 101376, "2 CTAs/SM fit in 100 KB SMEM");
static_assert(SMEM_64 == 36864 && 2 * (SMEM_64 + 1024) <= 101376, "2 CTAs/SM fit in 100 KB SMEM");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define EF2DN8_DEV 1
static __global__ void __launch_bounds__(32) ef2Dn8ProbeK() {}
#else
#define EF2DN8_DEV 0
static __global__ void __launch_bounds__(32) ef2Dn8ProbeK() {}
#endif

#if EF2DN8_DEV
static constexpr uint64_t RHAD64_SIGN = 0x965a3c69a5c3695aULL;  // exact 32/64 popcount

__device__ __forceinline__ void dn8MmaS8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t dn8Swz64(int row, int c16) {
  return (uint32_t)(row * 64 + ((c16 ^ ((row >> 1) & 3)) << 4));
}
__device__ __forceinline__ void fwht64Warp(float& a, float& b, int lane) {
  const float s0 = ((RHAD64_SIGN >> (lane * 2)) & 1ULL) ? -1.f : 1.f;
  const float s1 = ((RHAD64_SIGN >> (lane * 2 + 1)) & 1ULL) ? -1.f : 1.f;
  a *= s0;
  b *= s1;
  const float u = a + b, v = a - b;
  a = u;
  b = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const float pa = __shfl_xor_sync(0xFFFFFFFFu, a, off);
    const float pb = __shfl_xor_sync(0xFFFFFFFFu, b, off);
    const bool hi = (lane & off) != 0;
    a = hi ? (pa - a) : (a + pa);
    b = hi ? (pb - b) : (b + pb);
  }
  a *= 0.125f;
  b *= 0.125f;
}
__device__ __forceinline__ int8_t quantI8(float v, float invS) {
  const int qi = __float2int_rn(v * invS);
  return (int8_t)max(-127, min(127, qi));
}
__device__ __forceinline__ uint16_t pack2I8(float a, float b, float invS) {
  const uint8_t qa = (uint8_t)quantI8(a, invS);
  const uint8_t qb = (uint8_t)quantI8(b, invS);
  return (uint16_t)qa | ((uint16_t)qb << 8);
}
__device__ __forceinline__ void markBadH2(uint32_t hu, uint32_t& bad) {
  bad |= ((hu & 0x7C00u) == 0x7C00u) | ((hu & 0x7C000000u) == 0x7C000000u);
}
__device__ __forceinline__ float2 ldF2FromH2(const half* p, int idx) {
  return __half22float2(__ldg(reinterpret_cast<const __half2*>(p) + idx));
}
__device__ __forceinline__ uint32_t dnAbsBits(float v) {
  return __float_as_uint(v) & 0x7fffffffu;
}
__device__ __forceinline__ float dnQnan() {
  return __uint_as_float(0x7fc00000u);
}
#endif

// Pack W[K, srcLd] cols [srcColOff .. srcColOff+N-1] -> RHad64 along K -> row-major W8[N, K] + colScale[N].
__global__ void packRhadI8ColWK(const half* w, int8_t* w8, float* colScale,
                                int K, int N, int srcLd, int srcColOff) {
#if EF2DN8_DEV
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = blockIdx.x * 8 + warp;
  if (col >= N || K <= 0 || K > 768 || (K & 63) != 0) return;
  __shared__ float sbuf[8][768];
  const int ng = K >> 6;
  uint32_t uMax = 0u;
  for (int gr = 0; gr < ng; ++gr) {
    const int k0 = gr * 64 + lane * 2;
    float a = __half2float(__ldg(w + (size_t)k0 * srcLd + srcColOff + col));
    float b = __half2float(__ldg(w + (size_t)(k0 + 1) * srcLd + srcColOff + col));
    fwht64Warp(a, b, lane);
    sbuf[warp][k0] = a;
    sbuf[warp][k0 + 1] = b;
    uMax = max(uMax, max(dnAbsBits(a), dnAbsBits(b)));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xFFFFFFFFu, uMax, o));
  const bool nonFinite = (uMax >= 0x7f800000u);
  const bool valid = !nonFinite && (uMax != 0u);
  const float am = __uint_as_float(uMax);
  const float invS = valid ? (127.f / am) : 0.f;
  if (lane == 0) colScale[col] = nonFinite ? dnQnan() : (valid ? (am / 127.f) : 0.f);
  uint16_t* dst = reinterpret_cast<uint16_t*>(w8 + (size_t)col * K);
  for (int gr = 0; gr < ng; ++gr) {
    const int k0 = gr * 64 + lane * 2;
    dst[k0 >> 1] = valid ? pack2I8(sbuf[warp][k0], sbuf[warp][k0 + 1], invS) : 0u;
  }
#else
  (void)w; (void)w8; (void)colScale; (void)K; (void)N; (void)srcLd; (void)srcColOff;
#endif
}

// Pack W_up[K, 2*Hd] -> [Hd/64][128_n (64 gate, 64 val)][K] int8 + [Hd/64][128] colScale.
__global__ void packUpSwiI8WK(const half* wup, int8_t* w8, float* colScale, int K, int Hd) {
#if EF2DN8_DEV
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gcol = blockIdx.x * 8 + warp;
  const int totalN = Hd * 2;
  if (gcol >= totalN) return;
  const int ch = gcol >> 7;
  const int nl = gcol & 127;
  const int srcCol = (nl < 64) ? (ch * 64 + nl) : (Hd + ch * 64 + (nl - 64));
  if (K <= 0 || K > 768 || (K & 63) != 0) return;
  __shared__ float sbuf[8][768];
  const int ng = K >> 6;
  uint32_t uMax = 0u;
  for (int gr = 0; gr < ng; ++gr) {
    const int k0 = gr * 64 + lane * 2;
    float a = __half2float(__ldg(wup + (size_t)k0 * totalN + srcCol));
    float b = __half2float(__ldg(wup + (size_t)(k0 + 1) * totalN + srcCol));
    fwht64Warp(a, b, lane);
    sbuf[warp][k0] = a;
    sbuf[warp][k0 + 1] = b;
    uMax = max(uMax, max(dnAbsBits(a), dnAbsBits(b)));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xFFFFFFFFu, uMax, o));
  const bool nonFinite = (uMax >= 0x7f800000u);
  const bool valid = !nonFinite && (uMax != 0u);
  const float am = __uint_as_float(uMax);
  const float invS = valid ? (127.f / am) : 0.f;
  if (lane == 0) colScale[gcol] = nonFinite ? dnQnan() : (valid ? (am / 127.f) : 0.f);
  uint16_t* dst = reinterpret_cast<uint16_t*>(w8 + (size_t)gcol * K);
  for (int gr = 0; gr < ng; ++gr) {
    const int k0 = gr * 64 + lane * 2;
    dst[k0 >> 1] = valid ? pack2I8(sbuf[warp][k0], sbuf[warp][k0 + 1], invS) : 0u;
  }
#else
  (void)wup; (void)w8; (void)colScale; (void)K; (void)Hd;
#endif
}

// Pack W_dn[Hd, C] -> RHad64 per 64-elem block along Hd -> W8[C, Hd] + blkScale[Hd/64, C].
__global__ void packDownBlk64I8WK(const half* wdn, int8_t* w8, float* blkScale, int Hd, int C) {
#if EF2DN8_DEV
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = blockIdx.x * 8 + warp;
  const int bk = blockIdx.y;
  if (col >= C) return;
  const int k0 = bk * 64 + lane * 2;
  float a = __half2float(__ldg(wdn + (size_t)k0 * C + col));
  float b = __half2float(__ldg(wdn + (size_t)(k0 + 1) * C + col));
  fwht64Warp(a, b, lane);
  uint32_t uMax = max(dnAbsBits(a), dnAbsBits(b));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xFFFFFFFFu, uMax, o));
  const bool nonFinite = (uMax >= 0x7f800000u);
  const bool valid = !nonFinite && (uMax != 0u);
  const float am = __uint_as_float(uMax);
  const float invS = valid ? (127.f / am) : 0.f;
  if (lane == 0) blkScale[(size_t)bk * C + col] = nonFinite ? dnQnan() : (valid ? (am / 127.f) : 0.f);
  uint16_t* dst = reinterpret_cast<uint16_t*>(w8 + (size_t)col * Hd + bk * 64);
  dst[lane] = valid ? pack2I8(a, b, invS) : 0u;
#else
  (void)wdn; (void)w8; (void)blkScale; (void)Hd; (void)C;
#endif
}

__global__ void packQK16K(const half* wqkvg, half* wqk, int C) {
#if EF2DN8_DEV
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)C * (2 * C);
  if (t >= tot) return;
  const int r = (int)(t / (2 * C)), c = (int)(t % (2 * C));
  wqk[t] = wqkvg[(size_t)r * (4 * C) + c];
#else
  (void)wqkvg; (void)wqk; (void)C;
#endif
}

// Fast register-only RHad64 + per-row INT8 quantizer for K=768 (192t = 6 warps, 1 row/CTA, 0 SMEM data round-trip).
__global__ void __launch_bounds__(192, 4)
rhad64QuantRow768K(const half* x, int8_t* x8, float* xScale, int M, uint32_t* ovf) {
#if EF2DN8_DEV
  const int row = (int)blockIdx.x;
  if (row >= M) return;
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  __shared__ uint32_t wmax[6];
  const half* xr = x + (size_t)row * 768;
  const int i0 = warp * 64 + lane * 2;
  const int i1 = i0 + 384;
  float2 v0 = ldF2FromH2(xr, i0 >> 1);
  float2 v1 = ldF2FromH2(xr, i1 >> 1);
  const uint32_t bad = (!isfinite(v0.x) || !isfinite(v0.y) || !isfinite(v1.x) || !isfinite(v1.y)) ? 1u : 0u;
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
  fwht64Warp(v0.x, v0.y, lane);
  fwht64Warp(v1.x, v1.y, lane);
  uint32_t uMax = max(max(dnAbsBits(v0.x), dnAbsBits(v0.y)), max(dnAbsBits(v1.x), dnAbsBits(v1.y)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xFFFFFFFFu, uMax, o));
  if (lane == 0) wmax[warp] = uMax;
  __syncthreads();
  uint32_t gmaxBits = wmax[0];
#pragma unroll
  for (int i = 1; i < 6; ++i) gmaxBits = max(gmaxBits, wmax[i]);
  const bool nonFinite = (gmaxBits >= 0x7f800000u);
  const bool valid = !nonFinite && (gmaxBits != 0u);
  if (nonFinite && threadIdx.x == 0 && ovf) atomicExch(ovf, 1u);
  const float gmax = __uint_as_float(gmaxBits);
  const float invS = valid ? (127.f / gmax) : 0.f;
  if (threadIdx.x == 0) xScale[row] = nonFinite ? dnQnan() : (valid ? (gmax / 127.f) : 0.f);
  uint16_t* dst = reinterpret_cast<uint16_t*>(x8 + (size_t)row * 768);
  dst[i0 >> 1] = valid ? pack2I8(v0.x, v0.y, invS) : 0u;
  dst[i1 >> 1] = valid ? pack2I8(v1.x, v1.y, invS) : 0u;
#else
  (void)x; (void)x8; (void)xScale; (void)M; (void)ovf;
#endif
}

// Fused adaLNHalf768 + RHad64 + per-row INT8 quantizer (192t = 6 warps, 1 row/CTA, 0 SMEM data round-trip).
template <bool HAS_O, bool WRITE_H16, bool OH>
__global__ void __launch_bounds__(192, 4)
dn8AdaLN768K(float* a, const half* g, const float* gb, const half* sh,
             half* xh, int8_t* x8, float* xScale,
             int ld, const void* o, const half* og, const float* ogb,
             int T1, uint32_t* ovf) {
#if EF2DN8_DEV
  const int row = (int)blockIdx.x;
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int grow = (T1 > 0) ? (row % T1) : row;
  __shared__ float wsum[6];
  __shared__ float wvar[6];
  __shared__ uint32_t wmax[6];
  const int c0 = warp * 64 + lane * 2;
  const int c1 = c0 + 384;
  const int p0 = c0 >> 1, p1 = c1 >> 1;

  float2* ar = reinterpret_cast<float2*>(a + (size_t)row * 768);
  float2 x0 = ar[p0];
  float2 x1 = ar[p1];
  if constexpr (HAS_O) {
    const float2 ug0 = ldF2FromH2(og + (size_t)grow * ld, p0);
    const float2 ug1 = ldF2FromH2(og + (size_t)grow * ld, p1);
    const float2 ub0 = __ldg(reinterpret_cast<const float2*>(ogb) + p0);
    const float2 ub1 = __ldg(reinterpret_cast<const float2*>(ogb) + p1);
    const float2 f0 = make_float2(dnSigmTanh(ug0.x + ub0.x), dnSigmTanh(ug0.y + ub0.y));
    const float2 f1 = make_float2(dnSigmTanh(ug1.x + ub1.x), dnSigmTanh(ug1.y + ub1.y));
    float2 o0, o1;
    if constexpr (OH) {
      const half* op = reinterpret_cast<const half*>(o) + (size_t)row * 768;
      o0 = ldF2FromH2(op, p0);
      o1 = ldF2FromH2(op, p1);
    } else {
      const float2* op = reinterpret_cast<const float2*>(reinterpret_cast<const float*>(o) + (size_t)row * 768);
      o0 = __ldg(op + p0);
      o1 = __ldg(op + p1);
    }
    x0.x = __fadd_rn(x0.x, __fmul_rn(o0.x, f0.x));
    x0.y = __fadd_rn(x0.y, __fmul_rn(o0.y, f0.y));
    x1.x = __fadd_rn(x1.x, __fmul_rn(o1.x, f1.x));
    x1.y = __fadd_rn(x1.y, __fmul_rn(o1.y, f1.y));
    ar[p0] = x0;
    ar[p1] = x1;
  }

  float s = (x0.x + x0.y) + (x1.x + x1.y);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
  if (lane == 0) wsum[warp] = s;
  const float2 g0 = ldF2FromH2(g + (size_t)grow * ld, p0);
  const float2 g1 = ldF2FromH2(g + (size_t)grow * ld, p1);
  const float2 gb0 = __ldg(reinterpret_cast<const float2*>(gb) + p0);
  const float2 gb1 = __ldg(reinterpret_cast<const float2*>(gb) + p1);
  const float2 sh0 = ldF2FromH2(sh + (size_t)grow * ld, p0);
  const float2 sh1 = ldF2FromH2(sh + (size_t)grow * ld, p1);
  __syncthreads();

  const float mean = ((wsum[0] + wsum[1]) + (wsum[2] + wsum[3]) + (wsum[4] + wsum[5])) * (1.f / 768.f);
  const float d0x = x0.x - mean, d0y = x0.y - mean, d1x = x1.x - mean, d1y = x1.y - mean;
  float qd = (d0x * d0x + d0y * d0y) + (d1x * d1x + d1y * d1y);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) qd += __shfl_xor_sync(0xFFFFFFFFu, qd, off);
  if (lane == 0) wvar[warp] = qd;
  __syncthreads();
  const float var = ((wvar[0] + wvar[1]) + (wvar[2] + wvar[3]) + (wvar[4] + wvar[5])) * (1.f / 768.f);
  const float inv = rsqrtf(var + 1e-5f);
  const bool badStat = !isfinite(mean) || !isfinite(var);

  float2 y0 = make_float2(__fadd_rn(d0x * inv * dnSigmTanh(g0.x + gb0.x), sh0.x),
                          __fadd_rn(d0y * inv * dnSigmTanh(g0.y + gb0.y), sh0.y));
  float2 y1 = make_float2(__fadd_rn(d1x * inv * dnSigmTanh(g1.x + gb1.x), sh1.x),
                          __fadd_rn(d1y * inv * dnSigmTanh(g1.y + gb1.y), sh1.y));

  if constexpr (WRITE_H16) {
    const __half2 h0 = __floats2half2_rn(y0.x, y0.y);
    const __half2 h1 = __floats2half2_rn(y1.x, y1.y);
    reinterpret_cast<__half2*>(xh + (size_t)row * 768)[p0] = h0;
    reinterpret_cast<__half2*>(xh + (size_t)row * 768)[p1] = h1;
    // Match exact FP16 rounding seen by the reference path before rotation.
    y0 = __half22float2(h0);
    y1 = __half22float2(h1);
  }
  const uint32_t bad = (badStat || !isfinite(y0.x) || !isfinite(y0.y) || !isfinite(y1.x) || !isfinite(y1.y)) ? 1u : 0u;
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);

  fwht64Warp(y0.x, y0.y, lane);
  fwht64Warp(y1.x, y1.y, lane);
  uint32_t uMax = max(max(dnAbsBits(y0.x), dnAbsBits(y0.y)), max(dnAbsBits(y1.x), dnAbsBits(y1.y)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) uMax = max(uMax, __shfl_xor_sync(0xFFFFFFFFu, uMax, off));
  if (lane == 0) wmax[warp] = uMax;
  __syncthreads();
  uint32_t gmaxBits = wmax[0];
#pragma unroll
  for (int i = 1; i < 6; ++i) gmaxBits = max(gmaxBits, wmax[i]);
  // badStat is folded into nonFinite (and reported via *ovf) so bad LN stats fail closed; no subnormal (v/am)*127 branch.
  // 0x02fe0000u = 127 * 2^-128 overflows 127.f/am; 0x02fe0001u rounds to FLT_MAX.
  const bool nonFinite = badStat || (gmaxBits >= 0x7f800000u);
  const bool valid = !nonFinite && (gmaxBits > 0x02fe0000u);
  if (nonFinite && threadIdx.x == 0 && ovf) atomicExch(ovf, 1u);
  const float gmax = __uint_as_float(gmaxBits);
  const float invS = valid ? (127.f / gmax) : 0.f;
  if (threadIdx.x == 0) xScale[row] = nonFinite ? dnQnan() : (valid ? (gmax / 127.f) : 0.f);
  uint16_t* dst = reinterpret_cast<uint16_t*>(x8 + (size_t)row * 768);
  dst[p0] = valid ? pack2I8(y0.x, y0.y, invS) : 0u;
  dst[p1] = valid ? pack2I8(y1.x, y1.y, invS) : 0u;
#else
  (void)a; (void)g; (void)gb; (void)sh; (void)xh; (void)x8; (void)xScale;
  (void)ld; (void)o; (void)og; (void)ogb; (void)T1; (void)ovf;
#endif
}

// 3-stage cp.async m16n8k32.s32.s8.s8.s32 GEMM (BM in {64, 128}, BN=128, BK=64, 256t = 2x4 warps).
template <int BM>
__global__ void __launch_bounds__(256, 2)
dn8I8GemmK(const int8_t* A, const float* rs, const int8_t* B, const float* cs,
            half* C, int M, int N, int K, int ldy, uint32_t* ovf) {
#if EF2DN8_DEV
  static_assert(BM == 64 || BM == 128, "BM");
  constexpr int MT = (BM == 128) ? 4 : 2;
  constexpr int SA_BYTES = BM * 64;
  constexpr int STG_BYTES = SA_BYTES + 128 * 64;
  constexpr int A_ITERS = (BM == 128) ? 2 : 1;

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = dnSu(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int g = lane >> 2, t = lane & 3;
  const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * 128;
  const int nKt = K >> 6;

  auto issue = [&](int kt, int st) {
    const uint32_t sA = sb + (uint32_t)(st * STG_BYTES);
    const uint32_t sB = sA + (uint32_t)SA_BYTES;
    const int k0 = kt << 6;
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
      const int u = i * 256 + tid;
      const int r = u >> 2, c16 = u & 3;
      const int gm = m0 + r;
      dnCpAsync16(sA + dn8Swz64(r, c16), (gm < M) ? (A + (size_t)gm * K + k0 + c16 * 16) : A, gm < M);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int u = i * 256 + tid;
      const int r = u >> 2, c16 = u & 3;
      const int gn = n0 + r;
      dnCpAsync16(sB + dn8Swz64(r, c16), (gn < N) ? (B + (size_t)gn * K + k0 + c16 * 16) : B, gn < N);
    }
    dnCpCommit();
  };

  issue(0, 0);
  if (nKt > 1) issue(1, 1);

  int acc[MT][4][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0;

  const int aRowOff = lane & 15, aColAdd = lane >> 4;
  const int bRowOff = ((lane >> 4) & 1) * 8 + (lane & 7), bColAdd = (lane >> 3) & 1;

  for (int kt = 0; kt < nKt; ++kt) {
    if (kt + 2 < nKt) dnCpWait<1>();
    else dnCpWait<0>();
    __syncthreads();
    if (kt + 2 < nKt) issue(kt + 2, (kt + 2) % 3);
    const uint32_t sA = sb + (uint32_t)((kt % 3) * STG_BYTES);
    const uint32_t sB = sA + (uint32_t)SA_BYTES;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[MT][4], bf[2][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        dnLdsm4(af[mt], sA + dn8Swz64(wm * (16 * MT) + mt * 16 + aRowOff, ks * 2 + aColAdd));
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
        dnLdsm4(bf[nt], sB + dn8Swz64(wn * 32 + nt * 16 + bRowOff, ks * 2 + bColAdd));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        dn8MmaS8(acc[mt][0], af[mt], bf[0][0], bf[0][1]);
        dn8MmaS8(acc[mt][1], af[mt], bf[0][2], bf[0][3]);
        dn8MmaS8(acc[mt][2], af[mt], bf[1][0], bf[1][1]);
        dn8MmaS8(acc[mt][3], af[mt], bf[1][2], bf[1][3]);
      }
    }
  }

  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = m0 + wm * (16 * MT) + mt * 16 + g, r1 = r0 + 8;
    const float s0 = (r0 < M) ? __ldg(rs + r0) : 0.f;
    const float s1 = (r1 < M) ? __ldg(rs + r1) : 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = n0 + wn * 32 + nt * 8 + t * 2;
      if (c < N) {
        const float2 cs2 = __ldg(reinterpret_cast<const float2*>(cs + c));
        if (r0 < M) {
          const uint32_t hu = dnPack2H((float)acc[mt][nt][0] * s0 * cs2.x, (float)acc[mt][nt][1] * s0 * cs2.y);
          markBadH2(hu, bad);
          *reinterpret_cast<uint32_t*>(C + (size_t)r0 * ldy + c) = hu;
        }
        if (r1 < M) {
          const uint32_t hu = dnPack2H((float)acc[mt][nt][2] * s1 * cs2.x, (float)acc[mt][nt][3] * s1 * cs2.y);
          markBadH2(hu, bad);
          *reinterpret_cast<uint32_t*>(C + (size_t)r1 * ldy + c) = hu;
        }
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)A; (void)rs; (void)B; (void)cs; (void)C; (void)M; (void)N; (void)K; (void)ldy; (void)ovf;
#endif
}

// Fused up + SwiGLU + RHad64 + per-64-block INT8 quantizer (BM in {64, 128}, BN=128, BK=64, 256t = 4x2 warps).
// Grid: (Hd/64, ceil(M/BM)). Writes gh8[M, Hd] + ghScale[Hd/64, M].
template <int BM>
__global__ void __launch_bounds__(256, 2)
dn8UpSwiI8K(const int8_t* A, const float* rs, const int8_t* B, const float* cs,
            int8_t* gh8, float* ghScale, int M, int K, int Hd, uint32_t* ovf) {
#if EF2DN8_DEV
  static_assert(BM == 64 || BM == 128, "BM");
  constexpr int MT = BM / 64;
  constexpr int SA_BYTES = BM * 64;
  constexpr int STG_BYTES = SA_BYTES + 128 * 64;
  constexpr int A_ITERS = BM / 64;

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = dnSu(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;  // wm in 0..3 (16*MT rows each), wn=0 gate (64 cols), wn=1 val (64 cols)
  const int g = lane >> 2, t = lane & 3;
  const int ch = (int)blockIdx.x;
  const int m0 = (int)blockIdx.y * BM;
  const int nKt = K >> 6;
  const int8_t* Bch = B + (size_t)ch * 128 * K;

  auto issue = [&](int kt, int st) {
    const uint32_t sA = sb + (uint32_t)(st * STG_BYTES);
    const uint32_t sB = sA + (uint32_t)SA_BYTES;
    const int k0 = kt << 6;
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
      const int u = i * 256 + tid;
      const int r = u >> 2, c16 = u & 3;
      const int gm = m0 + r;
      dnCpAsync16(sA + dn8Swz64(r, c16), (gm < M) ? (A + (size_t)gm * K + k0 + c16 * 16) : A, gm < M);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int u = i * 256 + tid;
      const int r = u >> 2, c16 = u & 3;
      dnCpAsync16(sB + dn8Swz64(r, c16), Bch + (size_t)r * K + k0 + c16 * 16, true);
    }
    dnCpCommit();
  };

  issue(0, 0);
  if (nKt > 1) issue(1, 1);

  int acc[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0;

  const int aRowOff = lane & 15, aColAdd = lane >> 4;
  const int bRowOff = ((lane >> 4) & 1) * 8 + (lane & 7), bColAdd = (lane >> 3) & 1;

  for (int kt = 0; kt < nKt; ++kt) {
    if (kt + 2 < nKt) dnCpWait<1>();
    else dnCpWait<0>();
    __syncthreads();
    if (kt + 2 < nKt) issue(kt + 2, (kt + 2) % 3);
    const uint32_t sA = sb + (uint32_t)((kt % 3) * STG_BYTES);
    const uint32_t sB = sA + (uint32_t)SA_BYTES;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        dnLdsm4(af[mt], sA + dn8Swz64(wm * (16 * MT) + mt * 16 + aRowOff, ks * 2 + aColAdd));
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        uint32_t bf[4];
        dnLdsm4(bf, sB + dn8Swz64(wn * 64 + nb * 16 + bRowOff, ks * 2 + bColAdd));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          dn8MmaS8(acc[mt][nb * 2],     af[mt], bf[0], bf[1]);
          dn8MmaS8(acc[mt][nb * 2 + 1], af[mt], bf[2], bf[3]);
        }
      }
    }
  }
  __syncthreads();

  // Recycle pipeline SMEM (>= 32,768 B) for gate[64][64] and val[64][64] float exchange per mt slice.
  float* sG = reinterpret_cast<float*>(smem);
  float* sV = sG + 4096;
  float* myS = wn ? sV : sG;
  const float* csch = cs + ch * 128 + wn * 64;
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    if (mt > 0) __syncthreads();
    const int sr0 = wm * 16 + g, sr1 = sr0 + 8;
    const int gm0 = m0 + wm * (16 * MT) + mt * 16 + g, gm1 = gm0 + 8;
    const float s0 = (gm0 < M) ? __ldg(rs + gm0) : 0.f;
    const float s1 = (gm1 < M) ? __ldg(rs + gm1) : 0.f;
    // Note: scatter wm slices to contiguous 64 rows so warps 0..7 read back linearly.
    const int localBase = wm * 16 + g;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c = nt * 8 + t * 2;
      const float2 cs2 = __ldg(reinterpret_cast<const float2*>(csch + c));
      *reinterpret_cast<float2*>(myS + localBase * 64 + c) = make_float2((float)acc[mt][nt][0] * s0 * cs2.x, (float)acc[mt][nt][1] * s0 * cs2.y);
      *reinterpret_cast<float2*>(myS + (localBase + 8) * 64 + c) = make_float2((float)acc[mt][nt][2] * s1 * cs2.x, (float)acc[mt][nt][3] * s1 * cs2.y);
    }
    (void)sr0; (void)sr1;
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
      const int sr = warp * 8 + rr;
      // Inverse map: local row sr belongs to wm_src = sr >> 4, row_in_16 = sr & 15.
      const int wmSrc = sr >> 4, ri = sr & 15;
      const int gm = m0 + wmSrc * (16 * MT) + mt * 16 + ri;
      if (gm < M) {
        const float2 gv = *reinterpret_cast<const float2*>(sG + sr * 64 + lane * 2);
        const float2 vv = *reinterpret_cast<const float2*>(sV + sr * 64 + lane * 2);
        float a = gv.x * dnSigmTanh(gv.x) * vv.x;
        float b = gv.y * dnSigmTanh(gv.y) * vv.y;
        fwht64Warp(a, b, lane);
        uint32_t uMax = max(dnAbsBits(a), dnAbsBits(b));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xFFFFFFFFu, uMax, o));
        const bool nonFinite = (uMax >= 0x7f800000u);
        if (nonFinite) bad = 1u;
        // 0x02fe0000u = 127 * 2^-128 overflows 127.f/am; 0x02fe0001u rounds to FLT_MAX.
        const bool valid = !nonFinite && (uMax > 0x02fe0000u);
        const float am = __uint_as_float(uMax);
        const float invS = valid ? (127.f / am) : 0.f;
        if (lane == 0) ghScale[(size_t)ch * M + gm] = nonFinite ? dnQnan() : (valid ? (am / 127.f) : 0.f);
        reinterpret_cast<uint16_t*>(gh8 + (size_t)gm * Hd + ch * 64)[lane] = valid ? pack2I8(a, b, invS) : 0u;
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)A; (void)rs; (void)B; (void)cs; (void)gh8; (void)ghScale; (void)M; (void)K; (void)Hd; (void)ovf;
#endif
}

// Block-scaled (BK=64) INT8 down projection: O[M, C] = sum_kt (gh8[:, kt] @ w8[:, kt]^T) * ghScale[kt, m] * blkScale[kt, c].
// BM in {64, 128}, BN=128, 256t (2x4 warps). BM=128 computes per-mt int32 p[4][4] to stay <= 128 regs (2 CTAs/SM, 0 spills).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
constexpr int DN8_DOWN128_MINB = 2;
#else
constexpr int DN8_DOWN128_MINB = 1;
#endif

template <int BM>
__global__ void __launch_bounds__(256, BM == 64 ? 2 : DN8_DOWN128_MINB)
dn8DownBlk64K(const int8_t* A, const float* rsBlk, const int8_t* B, const float* csBlk,
              half* O, int M, int C, int Hd, uint32_t* ovf) {
#if EF2DN8_DEV
  static_assert(BM == 64 || BM == 128, "BM");
  constexpr int MT = BM / 32;
  constexpr int SA_BYTES = BM * 64;
  constexpr int STG_BYTES = SA_BYTES + 128 * 64;
  constexpr int A_ITERS = BM / 64;

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = dnSu(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int g = lane >> 2, t = lane & 3;
  const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * 128;
  const int nKt = Hd >> 6;

  auto issue = [&](int kt, int st) {
    const uint32_t sA = sb + (uint32_t)(st * STG_BYTES);
    const uint32_t sB = sA + (uint32_t)SA_BYTES;
    const int k0 = kt << 6;
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
      const int u = i * 256 + tid;
      const int r = u >> 2, c16 = u & 3;
      const int gm = m0 + r;
      dnCpAsync16(sA + dn8Swz64(r, c16), (gm < M) ? (A + (size_t)gm * Hd + k0 + c16 * 16) : A, gm < M);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int u = i * 256 + tid;
      const int r = u >> 2, c16 = u & 3;
      const int gn = n0 + r;
      dnCpAsync16(sB + dn8Swz64(r, c16), (gn < C) ? (B + (size_t)gn * Hd + k0 + c16 * 16) : B, gn < C);
    }
    dnCpCommit();
  };

  issue(0, 0);
  if (nKt > 1) issue(1, 1);

  float accF[MT][4][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      accF[mt][nt][0] = accF[mt][nt][1] = accF[mt][nt][2] = accF[mt][nt][3] = 0.f;


  const int aRowOff = lane & 15, aColAdd = lane >> 4;
  const int bRowOff = ((lane >> 4) & 1) * 8 + (lane & 7), bColAdd = (lane >> 3) & 1;

  for (int kt = 0; kt < nKt; ++kt) {
    if (kt + 2 < nKt) dnCpWait<1>();
    else dnCpWait<0>();
    __syncthreads();
    if (kt + 2 < nKt) issue(kt + 2, (kt + 2) % 3);
    const uint32_t sA = sb + (uint32_t)((kt % 3) * STG_BYTES);
    const uint32_t sB = sA + (uint32_t)SA_BYTES;

    const float* rs = rsBlk + (size_t)kt * M;
    const float* cs = csBlk + (size_t)kt * C;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int cLane = n0 + wn * 32 + lane;
    const float csLane = (cLane < C) ? __ldg(cs + cLane) : 0.f;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int p[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) p[nt][0] = p[nt][1] = p[nt][2] = p[nt][3] = 0;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af[4], bf[4];
        dnLdsm4(af, sA + dn8Swz64(wm * (16 * MT) + mt * 16 + aRowOff, ks * 2 + aColAdd));
        dnLdsm4(bf, sB + dn8Swz64(wn * 32 + bRowOff, ks * 2 + bColAdd));
        dn8MmaS8(p[0], af, bf[0], bf[1]);
        dn8MmaS8(p[1], af, bf[2], bf[3]);
        dnLdsm4(bf, sB + dn8Swz64(wn * 32 + 16 + bRowOff, ks * 2 + bColAdd));
        dn8MmaS8(p[2], af, bf[0], bf[1]);
        dn8MmaS8(p[3], af, bf[2], bf[3]);
      }
      const int r0 = m0 + wm * (16 * MT) + mt * 16 + g, r1 = r0 + 8;
      const float s0 = (r0 < M) ? __ldg(rs + r0) : 0.f;
      const float s1 = (r1 < M) ? __ldg(rs + r1) : 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float cx = __shfl_sync(0xFFFFFFFFu, csLane, nt * 8 + t * 2);
        const float cy = __shfl_sync(0xFFFFFFFFu, csLane, nt * 8 + t * 2 + 1);
        accF[mt][nt][0] = fmaf((float)p[nt][0], s0 * cx, accF[mt][nt][0]);
        accF[mt][nt][1] = fmaf((float)p[nt][1], s0 * cy, accF[mt][nt][1]);
        accF[mt][nt][2] = fmaf((float)p[nt][2], s1 * cx, accF[mt][nt][2]);
        accF[mt][nt][3] = fmaf((float)p[nt][3], s1 * cy, accF[mt][nt][3]);
      }
    }
#else
    float2 cs2[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = n0 + wn * 32 + nt * 8 + t * 2;
      cs2[nt] = (c < C) ? __ldg(reinterpret_cast<const float2*>(cs + c)) : make_float2(0.f, 0.f);
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int p[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) p[nt][0] = p[nt][1] = p[nt][2] = p[nt][3] = 0;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af[4], bf[2][4];
        dnLdsm4(af, sA + dn8Swz64(wm * (16 * MT) + mt * 16 + aRowOff, ks * 2 + aColAdd));
        dnLdsm4(bf[0], sB + dn8Swz64(wn * 32 + bRowOff, ks * 2 + bColAdd));
        dnLdsm4(bf[1], sB + dn8Swz64(wn * 32 + 16 + bRowOff, ks * 2 + bColAdd));
        dn8MmaS8(p[0], af, bf[0][0], bf[0][1]);
        dn8MmaS8(p[1], af, bf[0][2], bf[0][3]);
        dn8MmaS8(p[2], af, bf[1][0], bf[1][1]);
        dn8MmaS8(p[3], af, bf[1][2], bf[1][3]);
      }
      const int r0 = m0 + wm * (16 * MT) + mt * 16 + g, r1 = r0 + 8;
      const float s0 = (r0 < M) ? __ldg(rs + r0) : 0.f;
      const float s1 = (r1 < M) ? __ldg(rs + r1) : 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        accF[mt][nt][0] = fmaf((float)p[nt][0], s0 * cs2[nt].x, accF[mt][nt][0]);
        accF[mt][nt][1] = fmaf((float)p[nt][1], s0 * cs2[nt].y, accF[mt][nt][1]);
        accF[mt][nt][2] = fmaf((float)p[nt][2], s1 * cs2[nt].x, accF[mt][nt][2]);
        accF[mt][nt][3] = fmaf((float)p[nt][3], s1 * cs2[nt].y, accF[mt][nt][3]);
      }
    }
#endif
  }

  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = m0 + wm * (16 * MT) + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = n0 + wn * 32 + nt * 8 + t * 2;
      if (c < C) {
        if (r0 < M) {
          const uint32_t hu = dnPack2H(accF[mt][nt][0], accF[mt][nt][1]);
          markBadH2(hu, bad);
          *reinterpret_cast<uint32_t*>(O + (size_t)r0 * C + c) = hu;
        }
        if (r1 < M) {
          const uint32_t hu = dnPack2H(accF[mt][nt][2], accF[mt][nt][3]);
          markBadH2(hu, bad);
          *reinterpret_cast<uint32_t*>(O + (size_t)r1 * C + c) = hu;
        }
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)A; (void)rsBlk; (void)B; (void)csBlk; (void)O; (void)M; (void)C; (void)Hd; (void)ovf;
#endif
}

bool ready(int cc) {
  if (cc < 80) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  cudaFuncAttributes pa{}, a{};
  cudaError_t err = cudaFuncGetAttributes(&pa, ef2Dn8ProbeK);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (pa.maxThreadsPerBlock != 32) return false;
  auto ok = [&](auto* fn, size_t smem) {
    a = {};
    err = cudaFuncGetAttributes(&a, fn);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (a.numRegs <= 4 || a.ptxVersion < 80) return false;
    if (smem != 0) {
      err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    return true;
  };
  if (!ok(packRhadI8ColWK, 0) ||
      !ok(packUpSwiI8WK, 0) ||
      !ok(packDownBlk64I8WK, 0) ||
      !ok(packQK16K, 0) ||
      !ok(rhad64QuantRow768K, 0) ||
      !ok(dn8AdaLN768K<false, true, false>, 0) ||
      !ok(dn8AdaLN768K<false, false, false>, 0) ||
      !ok(dn8AdaLN768K<true, true, true>, 0) ||
      !ok(dn8AdaLN768K<true, false, true>, 0) ||
      !ok(dn8AdaLN768K<true, true, false>, 0) ||
      !ok(dn8AdaLN768K<true, false, false>, 0) ||
      !ok(dn8I8GemmK<128>, SMEM_128) ||
      !ok(dn8I8GemmK<64>, SMEM_64) ||
      !ok(dn8UpSwiI8K<128>, SMEM_128) ||
      !ok(dn8UpSwiI8K<64>, SMEM_64) ||
      !ok(dn8DownBlk64K<128>, SMEM_128) ||
      !ok(dn8DownBlk64K<64>, SMEM_64)) {
    return false;
  }
  return true;
}

void packRhadI8ColW(const half* w, int8_t* w8, float* colScale,
                    int K, int N, int srcLd, int srcColOff, cudaStream_t stream) {
  if (K <= 0 || K > 768 || (K & 63) != 0 || N <= 0) return;
  packRhadI8ColWK<<<(unsigned)((N + 7) / 8), 256, 0, stream>>>(w, w8, colScale, K, N, srcLd, srcColOff);
}
void packUpSwiI8W(const half* wup, int8_t* w8, float* colScale,
                  int K, int Hd, cudaStream_t stream) {
  if (K <= 0 || K > 768 || (K & 63) != 0 || Hd <= 0) return;
  packUpSwiI8WK<<<(unsigned)((2 * Hd + 7) / 8), 256, 0, stream>>>(wup, w8, colScale, K, Hd);
}
void packDownBlk64I8W(const half* wdn, int8_t* w8, float* blkScale,
                      int Hd, int C, cudaStream_t stream) {
  dim3 grid((unsigned)((C + 7) / 8), (unsigned)(Hd >> 6));
  packDownBlk64I8WK<<<grid, 256, 0, stream>>>(wdn, w8, blkScale, Hd, C);
}
void packQK16(const half* wqkvg, half* wqk, int C, cudaStream_t stream) {
  const size_t n = (size_t)C * (2 * C);
  packQK16K<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(wqkvg, wqk, C);
}
void quantRow768(const half* x, int8_t* x8, float* xScale, int M,
                 uint32_t* ovf, cudaStream_t stream) {
  if (M <= 0) return;
  rhad64QuantRow768K<<<(unsigned)M, 192, 0, stream>>>(x, x8, xScale, M, ovf);
}
void launchAdaLN768(bool hasO, bool writeH16, bool oHalf,
                    float* a, const half* g, const float* gb, const half* sh,
                    half* xh, int8_t* x8, float* xScale,
                    int ld, const void* o, const half* og, const float* ogb,
                    int T1, int S, uint32_t* ovf, cudaStream_t stream) {
  const int M = T1 * S;
  if (M <= 0) return;
  const int t0 = S > 1 ? T1 : 0;
  if (!hasO) {
    if (writeH16) {
      dn8AdaLN768K<false, true, false><<<(unsigned)M, 192, 0, stream>>>(a, g, gb, sh, xh, x8, xScale, ld, o, og, ogb, t0, ovf);
    } else {
      dn8AdaLN768K<false, false, false><<<(unsigned)M, 192, 0, stream>>>(a, g, gb, sh, xh, x8, xScale, ld, o, og, ogb, t0, ovf);
    }
  } else if (oHalf) {
    if (writeH16) {
      dn8AdaLN768K<true, true, true><<<(unsigned)M, 192, 0, stream>>>(a, g, gb, sh, xh, x8, xScale, ld, o, og, ogb, t0, ovf);
    } else {
      dn8AdaLN768K<true, false, true><<<(unsigned)M, 192, 0, stream>>>(a, g, gb, sh, xh, x8, xScale, ld, o, og, ogb, t0, ovf);
    }
  } else {
    if (writeH16) {
      dn8AdaLN768K<true, true, false><<<(unsigned)M, 192, 0, stream>>>(a, g, gb, sh, xh, x8, xScale, ld, o, og, ogb, t0, ovf);
    } else {
      dn8AdaLN768K<true, false, false><<<(unsigned)M, 192, 0, stream>>>(a, g, gb, sh, xh, x8, xScale, ld, o, og, ogb, t0, ovf);
    }
  }
}
void launchI8Gemm(const int8_t* x8, const float* xScale,
                  const int8_t* w8, const float* wScale,
                  half* y, int M, int N, int K, int ldy,
                  uint32_t* ovf, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M >= 512) {
    dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 127) / 128));
    dn8I8GemmK<128><<<grid, 256, SMEM_128, stream>>>(x8, xScale, w8, wScale, y, M, N, K, ldy, ovf);
  } else {
    dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 63) / 64));
    dn8I8GemmK<64><<<grid, 256, SMEM_64, stream>>>(x8, xScale, w8, wScale, y, M, N, K, ldy, ovf);
  }
}
void launchUpSwiI8(const int8_t* x8, const float* xScale,
                   const int8_t* w8, const float* wScale,
                   int8_t* gh8, float* ghScale, int M, int K, int Hd,
                   uint32_t* ovf, cudaStream_t stream) {
  if (M <= 0 || Hd <= 0) return;
  if (M >= 512) {
    dim3 grid((unsigned)(Hd >> 6), (unsigned)((M + 127) / 128));
    dn8UpSwiI8K<128><<<grid, 256, SMEM_128, stream>>>(x8, xScale, w8, wScale, gh8, ghScale, M, K, Hd, ovf);
  } else {
    dim3 grid((unsigned)(Hd >> 6), (unsigned)((M + 63) / 64));
    dn8UpSwiI8K<64><<<grid, 256, SMEM_64, stream>>>(x8, xScale, w8, wScale, gh8, ghScale, M, K, Hd, ovf);
  }
}
void launchDownBlk64(const int8_t* gh8, const float* ghScale,
                     const int8_t* w8, const float* blkScale,
                     half* o, int M, int C, int Hd,
                     uint32_t* ovf, cudaStream_t stream) {
  if (M <= 0 || C <= 0 || Hd <= 0) return;
  if (M >= 2560) {
    dim3 grid((unsigned)((C + 127) / 128), (unsigned)((M + 127) / 128));
    dn8DownBlk64K<128><<<grid, 256, SMEM_128, stream>>>(gh8, ghScale, w8, blkScale, o, M, C, Hd, ovf);
  } else {
    dim3 grid((unsigned)((C + 127) / 128), (unsigned)((M + 63) / 64));
    dn8DownBlk64K<64><<<grid, 256, SMEM_64, stream>>>(gh8, ghScale, w8, blkScale, o, M, C, Hd, ovf);
  }
}

}  // namespace ef2dn8
#endif
