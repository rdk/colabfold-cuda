// Included inside msa16. One query row per CTA, one key per warp, then one head per warp.
#pragma once
namespace pwa_pair {
constexpr int MAX_T = 4096, STATIC_BYTES = (2 + 8) * 256 * sizeof(float);
inline int stride(int T) { return (T + 31) & ~31; }

// Each lane keeps two groups of four as in layerNormVK. After the half-warp
// exchange the logical lane is 2*(lane%16) + lane/16, so XOR 1 comes last.
__device__ __forceinline__ float normSum(float v) {
#pragma unroll
  for (int d = 8; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d);
  return v + __shfl_xor_sync(~0u, v, 16);
}

__global__ void __launch_bounds__(256, 4)
pwaPairFuseK(const B16* __restrict__ pair, const float* __restrict__ scale, const float* __restrict__ offset,
             const half* __restrict__ W, half* __restrict__ wh, int T, int pad, int pitch) {
  __shared__ float sScale[256], sOffset[256], sW[8][256];
  extern __shared__ float logits[];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, i = blockIdx.x;
  // ltGemm reads W[c][h]. Transpose into eight channel groups per head.
  // XOR the two low bits of c into the bank so both staging and reads span 32 banks.
  const int k0 = (t >> 7) * 4 + (t & 3), bank = ((t >> 2) & 31) ^ ((t & 3) << 3);
  const int slot = k0 * 32 + bank;
  sScale[slot] = scale[t];
  sOffset[slot] = offset[t];
  const uint4 w = reinterpret_cast<const uint4*>(W)[t];
#pragma unroll
  for (int h = 0; h < 8; ++h) sW[h][slot] = __half2float(reinterpret_cast<const half*>(&w)[h]);
  __syncthreads();

  const int logical = 2 * (lane & 15) + (lane >> 4);
  for (int j = warp; j < T; j += 8) {
    uint4 raw = reinterpret_cast<const uint4*>(pair)[((size_t)i * T + j) * 32 + lane];
    const unsigned a = __shfl_xor_sync(~0u, lane < 16 ? raw.z : raw.x, 16);
    const unsigned b = __shfl_xor_sync(~0u, lane < 16 ? raw.w : raw.y, 16);
    if (lane < 16) { raw.z = a; raw.w = b; }
    else { raw.x = a; raw.y = b; }
    float x[8], sum = 0.f, q2 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      x[k] = __bfloat162float(reinterpret_cast<const B16*>(&raw)[k]);
      sum += x[k];
    }
    const float mean = normSum(sum) / 256.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) { x[k] -= mean; q2 += x[k] * x[k]; }
    const float var = normSum(q2) / 256.f;
    // isfinite(var) also catches non-finite mean since x[k] -= mean propagates into q2.
    const float inv = isfinite(var) ? rsqrtf(var + 1e-5f) : __int_as_float(0x7fc00000);
    // The half rounding matches layerNormVK. FP32 lane sums precede the XOR tree,
    // so a large common logit can change rounding relative to a serial dot product.
    float acc[8] = {};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int p = k * 32 + (logical ^ ((k & 3) << 3));
      const float y = __half2float(__float2half_rn(x[k] * inv * sScale[p] + sOffset[p]));
#pragma unroll
      for (int h = 0; h < 8; ++h) acc[h] = fmaf(y, sW[h][p], acc[h]);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
#pragma unroll
      for (int h = 0; h < 8; ++h) acc[h] += __shfl_xor_sync(~0u, acc[h], d);
    }
    if (lane == 0) {
#pragma unroll
      for (int h = 0; h < 8; ++h) logits[h * pitch + j] = acc[h];
    }
  }
  __syncthreads();

  float* row = logits + warp * pitch;
  float mx = -INFINITY, s = 0.f;
  for (int j = lane; j < T; j += 32) mx = fmaxf(mx, row[j]);
  for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, d));
  // fmaxf drops NaN in mx, but expf(row[j] - mx) propagates both mixed NaN and all-(-Inf) into s and 1/s; padded lanes stay 0.
  for (int j = lane; j < T; j += 32) {
    const float e = expf(row[j] - mx);
    row[j] = e;
    s += e;
  }
  for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(~0u, s, d);
  const float inv = 1.f / s;
  half* out = wh + ((size_t)warp * T + i) * pad;
  for (int j = lane; j < pad; j += 32) out[j] = __float2half_rn(j < T ? row[j] * inv : 0.f);
}

inline bool aligned(const void* p) { return p && ((uintptr_t)p & 15) == 0; }

inline bool ready(int T, int C, int heads, int pad) {
  if (cudaPeekAtLastError() != cudaSuccess || T <= 0 || T > MAX_T || C != 256 || heads != 8 ||
      pad < T || pad > MAX_T || (pad & 7) || (size_t)T > SIZE_MAX / (256 * sizeof(B16)) / T) return false;
  int dev;
  cudaStreamCaptureStatus st;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaStreamIsCapturing(STREAM, &st) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (st == cudaStreamCaptureStatusInvalidated) return false;
  struct DeviceInfo { bool ok; int maxDyn; };
  static std::map<int, DeviceInfo> devices;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto it = devices.find(dev);
  if (it == devices.end()) {
    if (st != cudaStreamCaptureStatusNone) return false;
    int limit = 0;
    cudaFuncAttributes attr{};
    if (cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        cudaFuncGetAttributes(&attr, (const void*)pwaPairFuseK) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    const bool ok = attr.binaryVersion > 0 && attr.maxThreadsPerBlock >= 256 &&
                    limit > (int)attr.sharedSizeBytes;
    int maxDyn = ok ? std::min(MAX_T * 32, limit - (int)attr.sharedSizeBytes) : 0;
    if (ok && maxDyn > attr.maxDynamicSharedSizeBytes) {
      if (cudaFuncSetAttribute((const void*)pwaPairFuseK,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, maxDyn) != cudaSuccess) {
        (void)cudaGetLastError();
        const int safeDyn = std::min(MAX_T * 32, std::max(0, limit - (int)attr.sharedSizeBytes - 1024));
        if (safeDyn > attr.maxDynamicSharedSizeBytes &&
            cudaFuncSetAttribute((const void*)pwaPairFuseK,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, safeDyn) == cudaSuccess) {
          maxDyn = safeDyn;
        } else {
          (void)cudaGetLastError();
          maxDyn = attr.maxDynamicSharedSizeBytes;
        }
      }
      if (cudaFuncGetAttributes(&attr, (const void*)pwaPairFuseK) == cudaSuccess) {
        maxDyn = std::min(maxDyn, attr.maxDynamicSharedSizeBytes);
      } else {
        (void)cudaGetLastError();
        maxDyn = 0;
      }
    }
    it = devices.emplace(dev, DeviceInfo{ok && maxDyn >= 32 * 32, maxDyn}).first;
  }
  return it->second.ok && 32 * stride(T) <= it->second.maxDyn;
}

inline half* weights(const B16* pair, int T, int C, int heads, bool hopper, const std::string& Bn) {
  if (!aligned(pair) || T <= 0 || T > MAX_T) return nullptr;
  const int pad = hopper ? (T + 63) / 64 * 64 : (T + 7) / 8 * 8;
  if (!ready(T, C, heads, pad)) return nullptr;
  const float *sc = F(Bn + "pairNormScale"), *of = F(Bn + "pairNormOffset");
  const half* W = Fh(Bn + "pairLogits");
  if (!aligned(sc) || !aligned(of) || !aligned(W)) return nullptr;
  half* wh = scratch<half>("msa.hw", (size_t)heads * T * pad);
  if (!aligned(wh) || cudaPeekAtLastError() != cudaSuccess) return nullptr;
  pwaPairFuseK<<<T, 256, 32 * stride(T), STREAM>>>(pair, sc, of, W, wh, T, pad, stride(T));
  CK(cudaPeekAtLastError());
  return wh;
}
}  // namespace pwa_pair
