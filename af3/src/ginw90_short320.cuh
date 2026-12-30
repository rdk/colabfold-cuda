#pragma once
// Optional Hopper experiment, Mol-1 16-bit trunk at 193..256 tokens.
// Credit to Allen Goodman (0x00b1) for keeping short Q/K/V on chip,
// colabfold-agents #54 comments 8192348120 and 8224990835.
// One CTA owns one row and two adjacent heads. Four consumer warpgroups
// project all 256 positions once. Q and gate never leave the accumulators.
// K and V go through shared memory to all four query tiles. Reuse the
// shortGated32K F16 score, FP32 PV and BF16 output conventions.
#include "flash90_short_gated_kern.cuh"

namespace ginw90 {
namespace {
struct Panel320 {
  CUtensorMap mx, mw, mb;
  __nv_bfloat16* out;
  int n, ors, ops;
  float qs;
};

// Shared arena in units of 32 KiB. Three X+W stages span slots 1..6.
// Logical stage order is (3,4), (5,6), (1,2), (3,4), (5,6).
// Retire (1,2) then (3,4) into the bias ring, (5,6) into K and V.
// Slot 0 takes the first bias tile while projection is in flight.
constexpr int S320 = 32768, K320 = 5 * S320, V320 = 6 * S320;
constexpr int ONE320 = 7 * S320, BAR320 = ONE320 + 2048;
constexpr int SM320 = BAR320 + 16 * sizeof(uint64_t);
static_assert(SM320 == 231552 && SM320 <= 232448);

#if SG_FL90
__device__ __forceinline__ int stage320(int s) { return (1 + 2 * ((s + 1) % 3)) * S320; }

// Each lane has four half2s per 16 columns, alternating the two rows.
// Same max tree, peak threshold and rescale as shortGated32K<4,L,false,false,false>.
template<int N, bool FIRST>
__device__ __forceinline__ void step320(uint32_t (&a)[N/4], __half2& peak, __half2& threshold,
                                         float (&o)[16], float (&l)[4], uint32_t v, uint32_t ones) {
  using namespace fl90;
  auto maxRow = [&](int i) {
    __half2 m = __hmax2(sgAsH2(a[i]), sgAsH2(a[i+2]));
    if constexpr (N >= 32) m = __hmax2(m, __hmax2(sgAsH2(a[i+4]), sgAsH2(a[i+6])));
    if constexpr (N == 48) m = __hmax2(m, __hmax2(sgAsH2(a[i+8]), sgAsH2(a[i+10])));
    if constexpr (N == 64)
      m = __hmax2(m, __hmax2(__hmax2(sgAsH2(a[i+8]), sgAsH2(a[i+10])),
                             __hmax2(sgAsH2(a[i+12]), sgAsH2(a[i+14]))));
    return m;
  };
  const __half2 x = maxRow(0), y = maxRow(1);
  if (FIRST || __any_sync(~0u, __hgt2_mask(x, __low2half2(threshold)) | __hgt2_mask(y, __high2half2(threshold)))) {
    __half2 both = __hmax2(__lows2half2(x, y), __highs2half2(x, y));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
    both = __hmax2(both, peak);
    const float2 nf = __half22float2(both);
    if constexpr (!FIRST) {
      const float2 of = __half22float2(peak);
      const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        o[4*et] *= c0; o[4*et+1] *= c0; o[4*et+2] *= c1; o[4*et+3] *= c1;
      }
      l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
    }
    threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
    peak = both;
  }
  sgFenceF(o); sgFenceF(l);
  const uint32_t start = (v >> 4) + ((ones - v) << 12);
  const __half2 p0 = __low2half2(peak), p1 = __high2half2(peak);
#pragma unroll
  for (int j = 0; j < N / 16; ++j) {
    a[4*j]   = sgEx2h2(sgAsU32(__hsub2(sgAsH2(a[4*j]),   p0)));
    a[4*j+1] = sgEx2h2(sgAsU32(__hsub2(sgAsH2(a[4*j+1]), p1)));
    a[4*j+2] = sgEx2h2(sgAsU32(__hsub2(sgAsH2(a[4*j+2]), p0)));
    a[4*j+3] = sgEx2h2(sgAsU32(__hsub2(sgAsH2(a[4*j+3]), p1)));
    asm volatile("" : "+r"(a[4*j]), "+r"(a[4*j+1]), "+r"(a[4*j+2]), "+r"(a[4*j+3]) :: "memory");
    sgWgFence();
    const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)j * (64u - (64u << 16)));
    sgMmaOL(l, o, a + 4*j, vd);
  }
  sgWgCommit();
}

template<int H, int LAST>
__device__ __forceinline__ void attend320(const Panel320& p, uint8_t* smem,
                                           uint64_t* bf, uint64_t* be, const uint32_t (&d)[64]) {
  using namespace fl90;
  const int lane = threadIdx.x & 31, wg = threadIdx.x >> 7;
  const int row = blockIdx.x / 5, head = 2 * (blockIdx.x % 5) + H;
  const int warp = (threadIdx.x >> 5) & 3, q = lane & 3;
  const int brow = 16 * warp + (lane & 15);
  const uint32_t base = sgSu(smem);
  uint32_t qa[2][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 v = __half22float2(sgAsH2(d[8 * H + i]));
    qa[i/4][i%4] = sgPack2(v.x * p.qs, v.y * p.qs);
  }
  float o[16] = {}, l[4] = {};
  __half2 peak = __float2half2_rn(-INFINITY), threshold = peak;
  auto tile = [&](int t, auto width, auto first, auto last) {
    constexpr int N = decltype(width)::value;
    constexpr bool T0 = decltype(first)::value;
    const int u = H * 4 + t, s = u % 5;
    sgBarWait(bf + s, u / 5);
    const uint32_t b = base + s * S320 + wg * SG_BIAS_B;
    uint32_t a[N/4];
#pragma unroll
    for (int k = 0; k < N / 8; k += 2) {
      uint32_t r[4];
      sgLdsm4x(r, b + brow * 128 + (((k + (lane >> 4)) ^ (brow & 7)) << 4));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if constexpr (decltype(last)::value) {
          // Mask the zero-filled tail in registers
          // before QK, including the high half of an odd final pair.
          const int col = 192 + k * 8 + (j >> 1) * 8 + 2 * q;
          if (col >= p.n) r[j] = 0xfc00fc00u;
          else if (col + 1 == p.n) r[j] = (r[j] & 0xffffu) | 0xfc000000u;
        }
        a[2*k+j] = r[j];
      }
    }
    fence_proxy_async();
    __syncwarp();
    if (!lane) sgBarArrive(be + s);
    if constexpr (!T0) { sgWgWait0(); sgFenceF(o); sgFenceF(l); }
    const uint32_t kv = H * 16384 + 4096 * t;
    sgFenceR(a);
    sgWgFence();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint64_t kd = sgDesc64(base + K320 + kv + ks * 32);
      if constexpr (N == 64) sgMmaS16_64(a, qa[ks], kd);
      else if constexpr (N == 48) sgMmaS16_48(a, qa[ks], kd);
      else if constexpr (N == 32) sgMmaS16_32(a, qa[ks], kd);
      else sgMmaS16_16(a, qa[ks], kd);
    }
    sgWgCommit(); sgWgWait0(); sgFenceR(a);
    step320<N,T0>(a, peak, threshold, o, l, base + V320 + kv, base + ONE320);
  };
  tile(0, std::integral_constant<int,64>{}, std::true_type{}, std::false_type{});
#pragma unroll
  for (int t = 1; t <= 2; ++t)
    tile(t, std::integral_constant<int,64>{}, std::false_type{}, std::false_type{});
  tile(3, std::integral_constant<int,LAST>{}, std::false_type{}, std::true_type{});
  sgWgWait0(); sgFenceF(o); sgFenceF(l);

#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int i = 64 * wg + 16 * warp + 8 * side + (lane >> 2);
    const float inv = 1.f / l[2 * side];
    uint32_t r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gate = __half22float2(sgAsH2(d[48 + 8*H + 2*j + side]));
      float a, b;
      asm("tanh.approx.f32 %0, %1;" : "=f"(a) : "f"(0.5f * gate.x));
      asm("tanh.approx.f32 %0, %1;" : "=f"(b) : "f"(0.5f * gate.y));
      const float x = o[4*j + 2*side] * inv * fmaf(0.5f, a, 0.5f);
      const float y = o[4*j + 2*side + 1] * inv * fmaf(0.5f, b, 0.5f);
      const __nv_bfloat162 z = __floats2bfloat162_rn(x, y);
      r[j] = *reinterpret_cast<const uint32_t*>(&z);
    }
    const uint32_t e0 = __shfl_xor_sync(~0u, (q & 1) ? r[0] : r[1], 1);
    const uint32_t e1 = __shfl_xor_sync(~0u, (q & 1) ? r[2] : r[3], 1);
    const uint32_t a0 = (q & 1) ? e0 : r[0], a1 = (q & 1) ? r[1] : e0;
    const uint32_t a2 = (q & 1) ? e1 : r[2], a3 = (q & 1) ? r[3] : e1;
    const uint32_t f0 = __shfl_xor_sync(~0u, (q & 2) ? a0 : a2, 2);
    const uint32_t f1 = __shfl_xor_sync(~0u, (q & 2) ? a1 : a3, 2);
    if (i < p.n) {
      uint2* dst = reinterpret_cast<uint2*>(p.out + row * p.ors + i * p.ops + head * 32 + q * 8);
      dst[0] = (q & 2) ? make_uint2(f0, f1) : make_uint2(a0, a1);
      dst[1] = (q & 2) ? make_uint2(a2, a3) : make_uint2(f0, f1);
    }
  }
}
#endif

template<int LAST>
__global__ void __launch_bounds__(640, 1)
short320K(const __grid_constant__ Panel320 p) {
#if SG_FL90
  using namespace fl90;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const uint32_t base = sgSu(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR320);
  uint64_t* empty = full + 3;
  uint64_t* bf = empty + 3;
  uint64_t* be = bf + 5;
  if (!tid) {
    for (int s = 0; s < 3; ++s) { sgBarInit(full + s, 1); sgBarInit(empty + s, 16); }
    for (int s = 0; s < 5; ++s) { sgBarInit(bf + s, 1); sgBarInit(be + s, 16); }
    fence_barrier_init();
    prefetch_map(&p.mx); prefetch_map(&p.mw); prefetch_map(&p.mb);
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + ONE320)[tid] = 0x3c003c00u;
  fence_proxy_async();
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (wg == 4) {
    setmaxnreg_dec<32>();
    if (tid == 512) {
      const int row = blockIdx.x / 5, h2 = blockIdx.x % 5;
#pragma unroll
      for (int kc = 0; kc < 5; ++kc) {
        const int s = kc % 3;
        if (kc >= 3) sgBarWait(empty + s, 0);
        const uint32_t addr = base + stage320(s);
        sgBarExpect(full + s, 2 * S320);
        // mx = [row][n][320], zero-extend n to 256 without crossing rows.
        // mw = [4][320][320], gather the same two heads in Q,K,V,G order.
        sgTma3(addr, &p.mx, full + s, 64 * kc, 0, row);
        sgTma3(addr + S320, &p.mw, full + s, 64 * kc, 64 * h2, 0);
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (u == 1) sgBarWait(empty + 2, 0);  // last use of stage 2
        if (u == 3) sgBarWait(empty, 1);      // last use of stage 0
        const int s = u % 5;
        if (u >= 5) sgBarWait(be + s, 0);
        sgBarExpect(bf + s, S320);
        sgTma3(base + s * S320, &p.mb, bf + s, 64 * (u % 4), 0, 2 * h2 + u / 4);
      }
    }
    return;
  }

  setmaxnreg_inc<112>();
  uint32_t d[64];
#pragma unroll
  for (int kc = 0; kc < 5; ++kc) {
    const int s = kc % 3;
    const uint32_t addr = base + stage320(s);
    sgBarWait(full + s, kc / 3);
    const uint64_t x = smem_desc128(addr + wg * 8192), w = smem_desc128(addr + S320);
    sgWgFence();
    if (kc == 0) chunk256f16h<1>(d, x, w);
    else chunk256f16h<0>(d, x, w);
    sgWgCommit();
    if (kc) {
      wgmma_wait1();
      __syncwarp();
      if (!lane) sgBarArrive(empty + (kc-1) % 3);
    }
  }
  sgWgWait0();
  fence_regs_u64(d);
  // All 4 WGs have released the final W panel before anyone writes K,V.
  asm volatile("barrier.cta.sync 1, 512;" ::: "memory");
  const int r = ((tid >> 5) & 3) * 16 + (lane & 15);
#pragma unroll
  for (int section = 0; section < 4; ++section) {
    const int off = K320 + 16384 * section + 4096 * wg;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int col = ((j * 2 + (lane >> 4)) ^ ((r >> 1) & 3)) * 16;
      const int k = 16 + 8 * section + 4 * j;
      stsm_x4(base + off + r * 64 + col, d[k], d[k+1], d[k+2], d[k+3]);
    }
  }
  fence_proxy_async();
  asm volatile("barrier.cta.sync 1, 512;" ::: "memory");
  attend320<0,LAST>(p, smem, bf, be, d);
  attend320<1,LAST>(p, smem, bf, be, d);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

template<int LAST>
bool launch320(Params& p, unsigned grid, const half* w16, half* x,
               const Short320& to, cudaStream_t stream, bool capturing) {
  // Check both entries before writing anything. A generic sm_90 image also
  // reports binaryVersion 90 but contains only the trap, not the SM90a body.
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturing) return false;
    auto native = [](auto kernel, int threads) {
      cudaFuncAttributes a{};
      return cudaFuncGetAttributes(&a, kernel) == cudaSuccess && a.binaryVersion == 90 && a.ptxVersion >= 90 &&
             a.numRegs > 8 && a.maxThreadsPerBlock >= threads && a.sharedSizeBytes == 0;
    };
    ready = native(ginw90F16K256<320,true,true>, NTHR) && native(short320K<LAST>, 640);
    if (ready) {
      bool ln = false, att = false;
      lf_tu::setSmemOnce((ginw90F16K256<320,true,true>), ln, SHORT320_LN_SMEM, "short320 LN");
      lf_tu::setSmemOnce(short320K<LAST>, att, SM320, "short320 attention");
    }
  }
  if (!ready) return false;

  const auto f16 = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  const auto sw = CU_TENSOR_MAP_SWIZZLE_128B;
  constexpr uint64_t C = 320;
  const uint64_t n = p.n, st = p.stride;
  p.wRows = 0;
  p.tm_o = lf_tu::makeMap3(f16, x, {C, n*n, 1}, {C*2, n*n*C*2}, {64,64,1}, sw);
  Panel320 a{};
  a.mx = lf_tu::makeMap3(f16, x, {C, n, n}, {C*2, n*C*2}, {64,256,1}, sw);
  a.mw = lf_tu::makeMap3(f16, w16, {C, C, 4}, {C*2, C*C*2}, {64,64,4}, sw);
  a.mb = lf_tu::makeMap3(f16, p.bias, {n, n, 10}, {st*2, st*n*2}, {64,256,1}, sw);
  a.out = static_cast<__nv_bfloat16*>(to.out);
  a.n = p.n;
  a.ors = to.trOut ? 320 : p.n * 320;
  a.ops = to.trOut ? p.n * 320 : 320;
  a.qs = to.scale * fl90::SG_LOG2E;
  ginw90F16K256<320,true,true><<<std::min(2 * grid, (unsigned)p.tiles), NTHR, SHORT320_LN_SMEM, stream>>>(p);
  short320K<LAST><<<5 * p.n, 640, SM320, stream>>>(a);
  return true;
}
} // namespace

bool launchShort320TU(Params p, unsigned grid, const half* w16, half* x,
                      const Short320& to, cudaStream_t stream, bool capturing) {
  if (p.n < 193 || p.n > 256 || p.stride < p.n || (p.stride & 7) || !grid ||
      !w16 || !x || !p.bias || !to.out ||
      (((uintptr_t)x | (uintptr_t)w16 | (uintptr_t)p.bias | (uintptr_t)to.out) & 15u)) return false;
  if (p.n <= 208) return launch320<16>(p, grid, w16, x, to, stream, capturing);
  if (p.n <= 224) return launch320<32>(p, grid, w16, x, to, stream, capturing);
  if (p.n <= 240) return launch320<48>(p, grid, w16, x, to, stream, capturing);
  return launch320<64>(p, grid, w16, x, to, stream, capturing);
}
} // namespace ginw90
