// Output of Mol-1's 8 x 8 MSA attention. The staged residual remains
// FP32. The only FP16 rounding before projection is on the gated heads.
#pragma once
namespace glu90 {
struct MsaOut8 {
  const half *oh, *gate, *wo;
  const float *gamma, *beta;
  float* dst;
  int n, S, base, rows;
};
constexpr int MSA_A = 64 * 144, MSA_HEAD = 4 * MSA_A, MSA_RES = 3 * 64 * 68 * sizeof(float);

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ float* msaR(float* r, int y, int c) {
  return r + (c / 64 * 64 + y) * 68 + c % 64;
}

// Three groups own the three 64-channel panels. Match the K16 sequence
// of msa8cm::fromHeadsOutK and the two-element lane order of lnFloatE4K.
template <int NT, bool KEEP>
__device__ __forceinline__ void msaHead(const MsaOut8& p, int row0, uint8_t* work, float* residual, uint8_t* x) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t* a = work + 3 * MSA_A;
#pragma unroll
  for (int i = tid; i < 3 * 512; i += NT) {
    const int sl = i / 512, k = i / 8 % 64, q = i & 7;
    uint8_t* dst = work + sl * MSA_A + k * 144 + q * 16;
    const half* src = p.wo + k * 192 + sl * 64 + q * 8;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(su32(dst)), "l"(src) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
  for (int i = tid; i < 512; i += NT) {
    const int h = i & 7, y = i >> 3, row = row0 + y;
    uint4 rv{};
    if (row < p.rows) {
      const int flat = p.base + row, s = flat / p.n, token = flat - s * p.n;
      uint4 ov = *reinterpret_cast<const uint4*>(p.oh + (((size_t)h * p.n + token) * p.S + s) * 8);
      uint4 gv = *reinterpret_cast<const uint4*>(p.gate + (size_t)row * 64 + h * 8);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 o = __half22float2(reinterpret_cast<half2*>(&ov)[j]);
        const float2 g = __half22float2(reinterpret_cast<half2*>(&gv)[j]);
        reinterpret_cast<half2*>(&rv)[j] = __floats2half2_rn(o.x * sigm(g.x), o.y * sigm(g.y));
      }
    }
    *reinterpret_cast<uint4*>(a + y * 144 + h * 16) = rv;
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  if (tid < 384) {
    const int sl = tid / 128, wi = warp & 3;
    const uint8_t* w = work + sl * MSA_A;
    float acc[8][4]{};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint32_t va[4];
      const uint32_t sa = su32(a + (wi * 16 + (lane & 15)) * 144 + k * 32 + (lane >> 4) * 16);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(va[0]), "=r"(va[1]), "=r"(va[2]), "=r"(va[3]) : "r"(sa) : "memory");
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t vb[4];
        const uint32_t sb = su32(w + (k * 16 + (lane & 15)) * 144 + (j + (lane >> 4)) * 16);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(vb[0]), "=r"(vb[1]), "=r"(vb[2]), "=r"(vb[3]) : "r"(sb) : "memory");
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          float* d = acc[j + u];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                       : "r"(va[0]), "r"(va[1]), "r"(va[2]), "r"(va[3]), "r"(vb[2*u]), "r"(vb[2*u+1]));
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float* lo = msaR(residual, wi * 16 + lane / 4, sl * 64 + 8 * j + (lane & 3) * 2);
      *reinterpret_cast<float2*>(lo) = make_float2(acc[j][0], acc[j][1]);
      *reinterpret_cast<float2*>(lo + 8 * 68) = make_float2(acc[j][2], acc[j][3]);
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int y = warp; y < 64; y += NT / 32) {
    const int row = row0 + y;
    float v[6], sum = 0.f, vv = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int c = j * 64 + 2 * lane;
      auto* at = reinterpret_cast<float2*>(msaR(residual, y, c));
      float2 u{};
      if (row < p.rows) {
        auto* global = reinterpret_cast<float2*>(p.dst + (size_t)row * 192 + c);
        u = *global;
        u.x += at->x; u.y += at->y;
        if constexpr (!KEEP) *global = u;
      }
      if constexpr (KEEP) *at = u;
      v[j * 2] = u.x; v[j * 2 + 1] = u.y;
    }
    // Two-pass centered variance with exact /192 and pre-centered v to avoid cancellation (NAEV95).
#pragma unroll
    for (int j = 0; j < 6; ++j) sum += v[j];
#pragma unroll
    for (int j = 16; j; j >>= 1) sum += __shfl_xor_sync(~0u, sum, j);
    const float m = __fdiv_rn(sum, 192.f);
#pragma unroll
    for (int j = 0; j < 6; ++j) { v[j] -= m; vv = fmaf(v[j], v[j], vv); }
#pragma unroll
    for (int j = 16; j; j >>= 1) vv += __shfl_xor_sync(~0u, vv, j);
    const float r = rsqrtf(__fdiv_rn(vv, 192.f) + 1e-5f);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int c = j * 64 + 2 * lane;
      const float2 g = __ldg(reinterpret_cast<const float2*>(p.gamma + c));
      const float2 b = __ldg(reinterpret_cast<const float2*>(p.beta + c));
      const uint16_t q = (uint16_t)pack_e4x2(
          fmaf(v[2*j] * r, g.x, b.x) * F8_XSC,
          fmaf(v[2*j+1] * r, g.y, b.y) * F8_XSC);
      if constexpr (KEEP)
        *reinterpret_cast<uint16_t*>(x + c / 128 * 8192 + y * 128 + ((c % 128) ^ ((y & 7) << 4))) = q;
      else if (row < p.rows)
        *reinterpret_cast<uint16_t*>(x + (size_t)row * 192 + c) = q;
    }
  }
}
#endif

#if LF_MSA_OUT_GLU90
__global__ void __launch_bounds__(384, 2) msaNormK(MsaOut8 p, uint8_t* x) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(16) uint8_t mem[];
  msaHead<384, false>(p, blockIdx.x * 64, mem, reinterpret_cast<float*>(mem + MSA_HEAD), x);
#else
  if (!threadIdx.x) __trap();
#endif
}

void tu_launchMsaNorm(const half* oh, const half* gate, const half* wo, float* dst,
                      int n, int S, int base, int rows, const float* gamma, const float* beta,
                      uint8_t* x8, cudaStream_t stream) {
  constexpr int bytes = MSA_HEAD + MSA_RES;
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttrNamed(msaNormK, bytes, "glu90::msaNormK");
    attr = true;
  }
  const MsaOut8 p{oh, gate, wo, gamma, beta, dst, n, S, base, rows};
  msaNormK<<<(rows + 63) / 64, 384, bytes, stream>>>(p, x8);
}
#endif
}  // namespace glu90
