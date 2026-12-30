// OpenDDE's BF16 pair -> FP16 LayerNorm -> FP16 products with FP32 sums.
// After grid16_80.cuh (#806, #1085). Keep one 128-row input tile while streaming
// 64 columns of weights at a time. Each warp holds 16 rows and part of a second
// 16 in registers. The rest of that second tile shares 48 KiB with the weight ring.
#include "ddeproj89.h"
#include <cuda_bf16.h>
#if LF_DDE_PROJ_SM89
namespace ddeproj89 {
using BF = __nv_bfloat16;
using E4 = __nv_fp8_e4m3;
using U = unsigned;
enum Kind { OUTGOING, INCOMING, ROW, COLUMN };

// Convert the stock weight tiles into [64 columns][32 input channels] panels.
// The output permutation puts pairs of adjacent values in the same thread.
// The triangle's 24 A/B tiles keep their original interleaving.
template<bool TRI>
__global__ void repack(const half* in, half* out) {
  int idx = 256 * blockIdx.x + threadIdx.x;
  int tile = idx / (64 * C), col = (idx / 32) % 64, k = (idx / (32 * 64) % 12) * 32 + idx % 32;
  int pc = (col & 32) + ((col >> 1) & 3) * 8 + ((col >> 3) & 3) * 2 + (col & 1);
  if constexpr (TRI) {
    int c = (tile < 24 ? col : pc) + (tile & 1) * 64;
    out[idx] = in[((tile / 2) * C + k) * 128 + c];
  } else {
    out[idx] = in[k * (4 * C) + 64 * tile + pc];
  }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 890
__device__ __forceinline__ int sw(int r, int c) { return 32 * r + (c ^ (((r >> 1) & 3) * 8)); }
__device__ __forceinline__ void ldm(U (&v)[4], U p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(p) : "memory");
}
__device__ __forceinline__ void mma(float (&d)[4], const U (&x)[4], U b0, U b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float sigmoid(float x) {   // sigmH in common.cuh
  float t;
  asm("tanh.approx.f32 %0,%1;" : "=f"(t) : "f"(x * .5f));
  return fmaf(t, .5f, .5f);
}
__device__ __forceinline__ void copy16(unsigned p, const half* w) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(p), "l"(w) : "memory");
}

struct Layout {
  U n, pitch, reciprocal, r0;
  // floor(2^32 / pitch) underestimates q / pitch by at most one.
  __device__ __forceinline__ U quotient(U q) const {
    U v = __umulhi(q, reciprocal);
    return v + (q - v * pitch >= pitch);
  }
  template<Kind K> __device__ __forceinline__ U src(U q) const {
    if constexpr (K == ROW) return q;
    U i = quotient(q), j = q - i * pitch;
    if constexpr (K == COLUMN) return j * n + r0 + i;
    if (i >= n || j >= n) return ~0u;
    return K == OUTGOING ? i * n + j : j * n + i;
  }
};

// Match lnPlaneK, layerNormK and lnPairRowsTransposedK sum reduction orders and
// half rounding, using unified two-pass centered variance for all kinds (NAEV95).
template<Kind K>
__device__ __forceinline__ void normalize(const BF* x, const float* sc, const float* of, half* s,
                                         int row, int rows, Layout layout, int warp, int lane) {
  constexpr int V = K == ROW ? 1 : 4;
#pragma unroll 2
  for (int r = 0; r < 16; ++r) {
    U q = layout.src<K>(row + r);
    bool valid = q != ~0u && row + r < rows;
    float v[12], sum = 0, ss = 0;
#pragma unroll
    for (int k = 0; k < 12 / V; ++k) {
      int c = (lane + 32 * k) * V;
      if constexpr (V == 4) {
        uint2 z = valid ? *reinterpret_cast<const uint2*>(x + (size_t)q * C + c) : uint2{};
        const BF* p = reinterpret_cast<const BF*>(&z);
#pragma unroll
        for (int e = 0; e < 4; ++e) v[k * 4 + e] = __bfloat162float(p[e]);
      } else {
        v[k] = valid ? __bfloat162float(x[(size_t)q * C + c]) : 0.f;
      }
    }
    if constexpr (K != ROW) {
#pragma unroll
      for (int j = 0; j < 12; j += 2) sum += v[j] + v[j + 1];
    } else {
#pragma unroll
      for (int j = 0; j < 12; ++j) sum += v[j];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    float mean = sum / C;
#pragma unroll
    for (int j = 0; j < 12; ++j) { float d = v[j] - mean; ss += d * d; }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
    float inv = rsqrtf(ss / C + 1.e-5f);
#pragma unroll
    for (int k = 0; k < 12 / V; ++k) {
      int c = (lane + 32 * k) * V;
      __align__(8) half out[V];
#pragma unroll
      for (int j = 0; j < V; ++j) out[j] = __float2half_rn((v[k * V + j] - mean) * inv * sc[c + j] + of[c + j]);
      int dst = ((c >> 5) * 4 + warp) * 512 + sw(r, c & 31);
      if constexpr (V == 4) *reinterpret_cast<uint2*>(s + dst) = *reinterpret_cast<uint2*>(out);
      else s[dst] = out[0];
    }
  }
  __syncwarp();
}
#endif

template<Kind K> __global__ void __launch_bounds__(128, 2)
project(const BF* __restrict__ x, const float* __restrict__ sc, const float* __restrict__ of,
        const half* __restrict__ packed, half* __restrict__ y, int rows, int live, U n, U pitch, U reciprocal,
        U r0, const float* mask, E4* __restrict__ a, E4* __restrict__ b) {
#if __CUDA_ARCH__ == 890
  extern __shared__ __align__(16) unsigned char mem[];
  U base = __cvta_generic_to_shared(mem);
  Layout layout{n, pitch, reciprocal, r0};
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane / 4, tig = lane % 4;
  int row = blockIdx.x * 128 + warp * 32;
  constexpr bool TRI = K == OUTGOING || K == INCOMING;
  constexpr int stages = TRI ? 3 : 4;
  int tiles = TRI ? live / 16 + 6 : 24;
  U first[24][4], second[2 * stages][4];
  U a0 = base + warp * 1024 + sw(lane % 16, (lane >> 4) * 8) * 2;
  normalize<K>(x, sc, of, (half*)mem, row, rows, layout, warp, lane);
#pragma unroll
  for (int i = 0; i < 24; ++i) ldm(first[i], (a0 + (i / 2) * 4096) ^ ((i & 1) * 32));
  __syncwarp();
  normalize<K>(x, sc, of, (half*)mem, row + 16, rows, layout, warp, lane);
#pragma unroll
  for (int i = 0; i < 2 * stages; ++i) ldm(second[i], (a0 + (i / 2) * 4096) ^ ((i & 1) * 32));
  __syncthreads();
  // Reuse the first stages * 4 KiB of the second input tile for weights.
  auto issue = [&](int step) {
    int t = step / 12, kc = step % 12;
    if constexpr (TRI) { if (t >= live / 16) t += 24 - live / 16; }   // skip dead A/B tiles, keep T2
    const half* p = packed + (step < tiles * 12 ? 12 * t + kc : 0) * 2048 + tid * 8;
    U offset = base + (step % stages) * 4096 + sw(tid >> 2, (tid & 3) * 8) * 2;
    copy16(offset, p);
    copy16(offset + 2048, p + 1024);
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < stages - 1; ++i) issue(i);
  U b0 = base + sw(lane % 8 + 8 * (lane >> 4), ((lane >> 3) & 1) * 8) * 2;
  for (int t = 0; t < tiles; ++t) {
    float acc[2][8][4] = {};
#pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
      asm volatile("cp.async.wait_group %0;" :: "n"(stages - 2) : "memory");
      __syncthreads();
      issue(t * 12 + kc + stages - 1);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        U a1[4];
        if (kc >= stages) ldm(a1, (a0 + kc * 4096) ^ (32 * h));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          U w[4];
          ldm(w, (b0 + (kc % stages) * 4096 + j * 1024) ^ (32 * h));
#pragma unroll
          for (int l = 0; l < 2; ++l) {
            mma(acc[0][2 * j + l], first[kc * 2 + h], w[2 * l], w[2 * l + 1]);
            if (kc < stages) mma(acc[1][2 * j + l], second[kc * 2 + h], w[2 * l], w[2 * l + 1]);
            else mma(acc[1][2 * j + l], a1, w[2 * l], w[2 * l + 1]);
          }
        }
      }
    }
    if constexpr (TRI) {
      if (t < live / 16) {
        // The last slot has been read. The next tile's two prefetched
        // panels occupy slots zero and one. Transpose A/B in slot two.
        __syncthreads();
        E4* sb = (E4*)(mem + 4096 * (stages - 1) + warp * 1024);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            U pr = layout.src<K>(row + m * 16 + g + h * 8);
            float mk = pr == ~0u ? 0.f : (mask ? mask[pr] : 1.f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                int u = 2 * h + e;
                sb[e * 512 + (j * 4 + tig) * 32 + m * 16 + g + h * 8] =
                    E4(acc[m][j][u] * sigmoid(acc[m][j + 4][u]) * mk);
              }
            }
          }
        }
        __syncwarp();
        // pitch is a multiple of 16, so a triangle has whole 128-row tiles.
        size_t at = (size_t)(t * 16 + lane / 2) * rows + row + (lane % 2) * 16;
        *reinterpret_cast<uint4*>(a + at) = reinterpret_cast<uint4*>(sb)[lane];
        *reinterpret_cast<uint4*>(b + at) = reinterpret_cast<uint4*>(sb)[lane + 32];
        continue;
      }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int r = row + m * 16 + g + h * 8;
        if (r >= rows) continue;
        U dest = r;
        if constexpr (K == INCOMING) {
          U i = layout.quotient(r);
          dest = (r - i * pitch) * pitch + i;
        }
        int stride = TRI ? C : 4 * C, offset = TRI ? (t - live / 16) * 64 : t * 64;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint4 val;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            reinterpret_cast<half2*>(&val)[k] = __floats2half2_rn(acc[m][4 * j + k][2 * h], acc[m][4 * j + k][2 * h + 1]);
          }
          *reinterpret_cast<uint4*>(y + (size_t)dest * stride + offset + 32 * j + tig * 8) = val;
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

// A binary built only for another architecture can run on Ada via PTX, but
// its project body above is empty. Require the actual sm_89 device pass.
cudaError_t probe(bool& enabled) {
  // Preserve unrelated errors for CK. Only a missing kernel selects the fallback.
  enabled = false;
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  cudaFuncAttributes attr{};
  status = cudaFuncGetAttributes(&attr, project<ROW>);
  if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice) {
    cudaError_t pending = cudaGetLastError();
    return pending == status ? cudaSuccess : pending;
  }
  if (status == cudaSuccess) enabled = attr.ptxVersion == 89 && attr.binaryVersion == 89;
  return status;
}

cudaError_t triangle(const float* pair, const float* sc, const float* of, const half* w, half* work, int n, int np,
                     int live, bool tr, const float* mask, E4* a, E4* b, half* t2, cudaStream_t stream) {
  repack<true><<<C * (5 * C) / 256, 256, 0, stream>>>(w, work);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  const BF* x = reinterpret_cast<const BF*>(pair);
  int rows = np * np;
  U mult = (1ull << 32) / np;
  if (tr) project<INCOMING><<<rows / 128, 128, SHARED, stream>>>(x, sc, of, work, t2, rows, live, n, np, mult, 0, mask, a, b);
  else project<OUTGOING><<<rows / 128, 128, SHARED, stream>>>(x, sc, of, work, t2, rows, live, n, np, mult, 0, mask, a, b);
  return cudaGetLastError();
}

cudaError_t grid(const float* pair, const float* sc, const float* of, const half* w, half* work, int n, int r0,
                 int rows, bool tr, half* out, cudaStream_t stream) {
  repack<false><<<C * (4 * C) / 256, 256, 0, stream>>>(w, work);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  const BF* x = reinterpret_cast<const BF*>(pair);
  U mult = (1ull << 32) / n;
  if (tr) project<COLUMN><<<(rows + 127) / 128, 128, SHARED, stream>>>(x, sc, of, work, out, rows, 0, n, n, mult, r0, nullptr, nullptr, nullptr);
  else project<ROW><<<(rows + 127) / 128, 128, SHARED, stream>>>(x + (size_t)r0 * n * C, sc, of, work, out, rows, 0, n, n, mult, 0, nullptr, nullptr, nullptr);
  return cudaGetLastError();
}
}  // namespace ddeproj89
#endif
