// Mol-1, Cm=192 and C=448. Share layerNormDualK's FP32 reduction and
// feed distinct rounded FP16 operands straight to the four projections.
// The two MSA contracts are gopm8::inK8Tiled and msa8cm::vgToHeadsK.
#pragma once

#ifndef LF_MSA_OPM_VG90
#define LF_MSA_OPM_VG90 0
#endif

namespace msa192 {
struct Projected {
  uint8_t* lr8 = nullptr;
  half *vh = nullptr, *gate = nullptr, *oh = nullptr;
};
#if LF_MSA_OPM_VG90 && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT

constexpr int CM = 192, R = 128, D = 64, BT = 4;
constexpr int A = CM * 2 + 16, B = D * 2 + 16;
constexpr int BYTES = 3 * CM * B + 2 * R * A + R * B + R * sizeof(float);
static_assert(BYTES <= 232448);

__global__ void __launch_bounds__(256, 1)
projectK(const float* __restrict__ msa, const float* __restrict__ mask,
         const float* s0w, const float* b0w, const float* s1w, const float* b1w,
         const half* lr, const half* vg, uint8_t* lt, uint8_t* rt,
         half* vh, half* gate, int S, int Sp, int n, int ldw, float scale) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(16) unsigned char mem[];
  unsigned char* opm = mem + 3 * CM * B;
  unsigned char* att = opm + R * A;
  unsigned char* tile = att + R * A;
  float* masks = reinterpret_cast<float*>(tile + R * B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3, r = 16 * warp + g, s0 = blockIdx.y * R;
  const int kl = lane & 15, cl = (lane >> 4) * 8;
  const int tok0 = blockIdx.x * BT;
  PDL_WAIT();
  if (tok0 < n) {
    // L and R are two consecutive [192,32] planes. V and G are [192,64].
#pragma unroll
    for (int i = tid; i < CM * 8; i += 256) {
      const int k = i >> 3, j = i & 7;
      cpAsync16(mem + k * B + j * 16, lr + (j >> 2) * CM * 32 + k * 32 + (j & 3) * 8, true);
    }
    cpCommit();
#pragma unroll
    for (int i = tid; i < CM * 8; i += 256) {
      const int off = (i >> 3) * B + (i & 7) * 16;
      cpAsync16(mem + CM * B + off, vg + i * 8, true);
      cpAsync16(mem + 2 * CM * B + off, vg + CM * D + i * 8, true);
    }
    cpCommit();
  }
  auto quantize = [](float v) {
    __nv_fp8_e4m3 e(v);
    return *reinterpret_cast<const uint8_t*>(&e);
  };
  for (int tok = tok0; tok < tok0 + BT; ++tok) {
    if (tok >= n) {
      // The attention GEMM also consumes the zero padding up to ldw.
#pragma unroll
      for (int i = tid; i < 8 * R; i += 256) {
        const int h = i / R, s = s0 + i % R;
        if (s < S) *reinterpret_cast<uint4*>(vh + (((size_t)h * ldw + tok) * S + s) * 8) = make_uint4(0, 0, 0, 0);
      }
      continue;
    }
    if (tid < R) masks[tid] = s0 + tid < S ? __ldg(mask + (size_t)(s0 + tid) * n + tok) * scale : 0.f;
    // Match layerNormDualK<float, half, 192> channel order with two-pass centered variance (NAEV95).
#pragma unroll 1
    for (int y = warp; y < R; y += 8) {
      const bool live = s0 + y < S;
      const size_t row = (size_t)(s0 + y) * n + tok;
      float x[6], sum = 0.f, vv = 0.f;
#pragma unroll
      for (int k = 0; k < 6; ++k) x[k] = live ? msa[row * CM + lane + k * 32] : 0.f;
#pragma unroll
      for (int k = 0; k < 6; ++k) sum += x[k];
#pragma unroll
      for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d);
      const float mean = __fdiv_rn(sum, (float)CM);
#pragma unroll
      for (int k = 0; k < 6; ++k) { x[k] -= mean; vv += x[k] * x[k]; }
#pragma unroll
      for (int d = 16; d; d >>= 1) vv += __shfl_xor_sync(~0u, vv, d);
      const float inv = rsqrtf(__fdiv_rn(vv, (float)CM) + 1e-5f);
#pragma unroll
      for (int k = 0; k < 6; ++k) {
        const int c = lane + 32 * k;
        const float z = x[k] * inv;
        reinterpret_cast<half*>(opm + y * A)[c] = fromF<half>(live ? z * __ldg(s0w + c) + __ldg(b0w + c) : 0.f);
        reinterpret_cast<half*>(att + y * A)[c] = fromF<half>(live ? z * __ldg(s1w + c) + __ldg(b1w + c) : 0.f);
      }
    }
    if (tok == tok0) cpWait<0>();
    __syncthreads();

#pragma unroll
    for (int proj = 0; proj < 3; ++proj) {
      unsigned char* x = proj == 0 ? opm : att;
      unsigned char* w = mem + proj * CM * B;
      float acc[8][4]{};
#pragma unroll
      for (int ks = 0; ks < CM / 16; ++ks) {
        uint32_t a[4];
        ldsm4(a, x + (warp * 16 + (lane & 15)) * A + ks * 32 + (lane >> 4) * 16);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          uint32_t b[4];
          ldsm4t(b, w + (ks * 16 + kl) * B + (j * 8 + cl) * 2);
          mma16816(acc[j], a, b[0], b[1]);
          mma16816(acc[j + 1], a, b[2], b[3]);
        }
      }
      if (proj == 0) {
        // Transpose L and R to [token,32,Sp]. The last 64-row half
        // is entirely outside the allocation when Sp % 128 == 64.
        constexpr int STR = R + 16;
        const float ma = masks[r], mb = masks[r + 8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint8_t* p = tile + (8 * j + 2 * q) * STR + r;
          p[0] = quantize(acc[j][0] * ma);
          p[STR] = quantize(acc[j][1] * ma);
          p[8] = quantize(acc[j][2] * mb);
          p[STR + 8] = quantize(acc[j][3] * mb);
        }
        __syncthreads();
        const int c = tid >> 3, seg = (tid & 7) * 16;
        if (s0 + seg < Sp) {
          const size_t dst = ((size_t)tok * 32 + c) * Sp + s0 + seg;
          *reinterpret_cast<uint4*>(lt + dst) = *reinterpret_cast<const uint4*>(tile + c * STR + seg);
          *reinterpret_cast<uint4*>(rt + dst) = *reinterpret_cast<const uint4*>(tile + (32 + c) * STR + seg);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int offs = (proj == 1 ? (j * R + r) * 16 : r * B + j * 16) + q * 4;
          const int step = proj == 1 ? 16 : B;
          *reinterpret_cast<half2*>(tile + offs) = __floats2half2_rn(acc[j][0], acc[j][1]);
          *reinterpret_cast<half2*>(tile + offs + 8 * step) = __floats2half2_rn(acc[j][2], acc[j][3]);
        }
        __syncthreads();
#pragma unroll
        for (int i = tid; i < 8 * R; i += 256) {
          const int y = proj == 1 ? i % R : i >> 3, s = s0 + y;
          if (s < S) {
            half* dst = proj == 1 ? vh + (((size_t)(i / R) * ldw + tok) * S + s) * 8
                                  : gate + ((size_t)s * n + tok) * D + (i & 7) * 8;
            const int src = proj == 1 ? i * 16 : y * B + (i & 7) * 16;
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tile + src);
          }
        }
      }
      __syncthreads();
    }
  }
  PDL_TRIGGER();
#else
  if (!threadIdx.x) __trap();
#endif
}

// This call takes the same whole-plane branch as layerNormDual2. Its
// attention buffers span the OPM, as msaatt.ln does on the separate path.
// Reserve all three now so the value layout always has exactly S rows.
inline bool project(const Trunk& t, const std::string& block, Projected& out) {
  const int S = t.S, n = t.n;
  if (t.C != 448 || t.Cm != CM || S <= OPM_SHALLOW || n <= 0 || t.Smax < S ||
      !hopperKernels() || !fp8TriHopper() || !fitsSmem(BYTES) || !t.msaMask ||
      M.flag("trunk.dialect.chaiMsaFeatures") || !gopm8::hasPlain8(CM, 32, true)) return false;
  const std::string op = block + ".outerProductMean", at = block + ".msaAttention1";
  if (M.meta(op + ".outerChannels", 0) != 32 || M.meta(at + ".heads", 0) != 8 ||
      M.meta(at + ".dimension", 0) != 8 || hasW(op + ".leftProjectionBias") ||
      hasW(op + ".rightProjectionBias") || hasW(at + ".outputProjectionBias")) return false;
  const int Sp = (S + 63) & ~63, ldw = (n + 7) & ~7;
  if ((Sp + R - 1) / R > 65535) return false;
  const size_t per = (size_t)n * 32 * 32;
  const size_t bi = std::max<size_t>(1, std::min<size_t>(n, (size_t)CHUNK / per));
  const size_t contract = 2 * bi * per * sizeof(half) + bi * n * t.C * sizeof(float);
  const size_t whole = (size_t)t.Smax * (2ull * n + ldw) * D * sizeof(half);
  const size_t operands = 2ull * n * 32 * (((size_t)t.Smax + 63) & ~size_t(63));
  if (!roomFor(whole + operands + contract + pendingCacheBytes(),
               {"msaatt.vg", "msaatt.vh", "msaatt.oh", "opm.lr8", "opm.Pt", "opm.Pp", "opm.X"})) return false;
  const std::string lr = concatColumns(op + ".lr~stack", 1, {{op + ".leftProjection", CM * 32, false},
                                                            {op + ".rightProjection", CM * 32, false}});
  const std::string vg = concatColumns(at + ".vg~stack", 1, {{at + ".vProjection", CM * D, false},
                                                           {at + ".gatingQuery", CM * D, false}});
  const half *wlr = Wh(lr), *wvg = Wh(vg);
  const float *go = W(op + ".layerNormInputScale"), *bo = W(op + ".layerNormInputOffset");
  const float *ga = W(at + ".actNormScale"), *ba = W(at + ".actNormOffset");
  out.lr8 = scratch<uint8_t>("opm.lr8", 2ull * n * 32 * Sp);
  out.vh = scratch<half>("msaatt.vh", (size_t)S * ldw * D);
  out.gate = scratch<half>("msaatt.vg", (size_t)S * n * D);
  out.oh = scratch<half>("msaatt.oh", (size_t)S * n * D);
  static LF_TLS bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(projectK, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES));
    attr = true;
  }
  pdlLaunch(projectK, dim3(ldw / BT, (Sp + R - 1) / R), dim3(256), BYTES,
            t.msa, t.msaMask, go, bo, ga, ba, wlr, wvg, out.lr8, out.lr8 + (size_t)n * 32 * Sp,
            out.vh, out.gate, S, Sp, n, ldw, 4.f);
  return true;
}
#endif
}  // namespace msa192
