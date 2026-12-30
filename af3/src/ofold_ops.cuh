// OFold's building blocks (cf-af3 --model=ofold): the weights read straight out of af3-any-model's blob (one scope,
// diffuser/~/ofold, OTeam's PyTorch names and (out, in) layouts - colabfold-jax's converters/ofold.py is a rename),
// and the kernels every stage shares. float32 on the reference path (--f32); the default holds the weights in f16 on the
// card, runs the GEMMs and the experts on f16 tensor cores (float32 accumulation; the router float32 throughout) and
// keeps the pair in bf16 (the element types below).
// A transcription of colabfold-jax's network/ofold.py (held to genuine OFold, docs/parity_log.md there).
#pragma once
#include "common.cuh"
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace ofo {
#ifndef LF_OFOLD_GRAPH
#define LF_OFOLD_GRAPH 1
#endif
#ifndef LF_OFOLD_FUSE_ELEM
#define LF_OFOLD_FUSE_ELEM 1
#endif
#ifndef LF_OFOLD_TRIMULT80
#define LF_OFOLD_TRIMULT80 1
#endif
#ifndef LF_OFOLD_LIN80
#define LF_OFOLD_LIN80 1
#endif
#ifndef LF_OFOLD_LIN80_I8
#define LF_OFOLD_LIN80_I8 0
#endif
#ifndef LF_OFOLD_LIN80_I8_V2
#define LF_OFOLD_LIN80_I8_V2 0
#endif
#ifndef LF_OFOLD_LIN80_I8_V3
#define LF_OFOLD_LIN80_I8_V3 0
#endif
#ifndef LF_OFOLD_TRIMULT80_I8
#define LF_OFOLD_TRIMULT80_I8 0
#endif
// a fold's own device allocations (its trunk, its denoiser's context), freed together when the fold ends - a resident
// server's next job starts from nothing of this one's
inline LF_TLS std::vector<void*> FOLD_OWNED;
#if LF_OFOLD_GRAPH
template <class T> inline T* directAlloc(size_t n, bool upload = false);
template <class T> T* odallocT(size_t n) { T* p = directAlloc<T>(n); FOLD_OWNED.push_back((void*)p); return p; }
#else
template <class T> T* odallocT(size_t n) { T* p = dallocT<T>(n); FOLD_OWNED.push_back((void*)p); return p; }
#endif
inline float* odalloc(size_t n) { return odallocT<float>(n); }
inline void freeOwned(void* p) {   // one of them early, once nothing after reads it
  if (!p) return;
  for (auto it = FOLD_OWNED.begin(); it != FOLD_OWNED.end(); ++it) if (*it == p) { FOLD_OWNED.erase(it); CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(p)); return; }
}
#if LF_OFOLD_GRAPH
// Persistent free-list arena for ofo::tmp()/ofo::fr(): eliminates per-step cudaMallocAsync/cudaFreeAsync and keeps
// deterministic device addresses across CUDA Graph capture & replay. Handles arbitrary non-LIFO fr() order via
// sorted interval coalescing, and invokes ARENA_RELEASE_HOOKS before freeing any slab so cached graphs never dangle.
struct ArenaCaptureMiss {};
inline LF_TLS std::vector<std::function<void()>> ARENA_RELEASE_HOOKS;
struct TempArena {
  struct Slab { char* base; size_t size; };
  struct Block { char* ptr; size_t size; int slab; };
  struct Live { void* ptr; size_t size; int slab; };
  std::vector<Slab> slabs;
  std::vector<Block> freeList;
  std::vector<Live> live;
  uint64_t epoch = 1;
  size_t totalBytes = 0;
  bool forgetHooked = false;

  void notifyRelease() {
    for (auto& fn : ARENA_RELEASE_HOOKS) fn();
    ++epoch;
  }
  void ensureForgetHook();
  void* alloc(size_t bytes, bool allowFail = false) {
    if (bytes > SIZE_MAX - 255u) {
      if (allowFail) return nullptr;
      lfFailJob("ofold: temporary allocation size overflow");
    }
    const size_t need = (std::max<size_t>(bytes, 1) + 255u) & ~size_t(255u);
    size_t best = freeList.size();
    for (size_t i = 0; i < freeList.size(); ++i) {
      if (freeList[i].size >= need && (best == freeList.size() || freeList[i].size < freeList[best].size)) best = i;
    }
    if (best != freeList.size()) {
      Block b = freeList[best];
      if (b.size == need) freeList.erase(freeList.begin() + (ptrdiff_t)best);
      else { freeList[best].ptr += need; freeList[best].size -= need; }
      live.push_back({b.ptr, need, b.slab});
      return b.ptr;
    }
    if (capturingNow()) {
      throw ArenaCaptureMiss{};
    }
    ensureForgetHook();
    constexpr size_t MIN_SLAB = (size_t)64 << 20;
    constexpr size_t GROW_ALIGN = (size_t)16 << 20;
    size_t slabBytes = need >= MIN_SLAB ? ((need + GROW_ALIGN - 1) & ~(GROW_ALIGN - 1)) : MIN_SLAB;
    char* base = nullptr;
    cudaError_t err = devMalloc(&base, slabBytes);
    if (err != cudaSuccess && slabBytes > need) {
      cudaGetLastError();
      slabBytes = need;
      err = devMalloc(&base, slabBytes);
    }
    if (err != cudaSuccess) {
      cudaGetLastError();
      releaseIdle();
      slabBytes = need;
      err = devMalloc(&base, slabBytes);
    }
    if (err != cudaSuccess) {
      cudaGetLastError();
      if (allowFail) return nullptr;
      scratchReportOOM("ofold temporary arena", need);
      lfFailJob("ofold: out of device memory");
    }
    const int slabIdx = (int)slabs.size();
    slabs.push_back({base, slabBytes});
    totalBytes += slabBytes;
    if (slabBytes > need) freeList.push_back({base + need, slabBytes - need, slabIdx});
    live.push_back({base, need, slabIdx});
    return base;
  }
  void rollbackLive(size_t liveMark) {
    while (live.size() > liveMark) free(live.back().ptr);
  }
  void free(void* ptr) {
    if (!ptr) return;
    size_t idx = live.size();
    for (size_t i = live.size(); i-- > 0;) {
      if (live[i].ptr == ptr) { idx = i; break; }
    }
    if (idx == live.size()) return;
    const Live lv = live[idx];
    live.erase(live.begin() + (ptrdiff_t)idx);
    Block nb{static_cast<char*>(lv.ptr), lv.size, lv.slab};
    size_t pos = 0;
    while (pos < freeList.size() &&
           (freeList[pos].slab < nb.slab || (freeList[pos].slab == nb.slab && freeList[pos].ptr < nb.ptr))) ++pos;
    if (pos > 0 && freeList[pos - 1].slab == nb.slab && freeList[pos - 1].ptr + freeList[pos - 1].size == nb.ptr) {
      freeList[pos - 1].size += nb.size;
      if (pos < freeList.size() && freeList[pos].slab == nb.slab &&
          freeList[pos - 1].ptr + freeList[pos - 1].size == freeList[pos].ptr) {
        freeList[pos - 1].size += freeList[pos].size;
        freeList.erase(freeList.begin() + (ptrdiff_t)pos);
      }
    } else if (pos < freeList.size() && freeList[pos].slab == nb.slab && nb.ptr + nb.size == freeList[pos].ptr) {
      freeList[pos].ptr = nb.ptr;
      freeList[pos].size += nb.size;
    } else {
      freeList.insert(freeList.begin() + (ptrdiff_t)pos, nb);
    }
  }
  void releaseIdle() {
    if (slabs.empty() || capturingNow()) return;
    std::vector<char> idle(slabs.size(), 0);
    bool any = false;
    for (const Block& b : freeList) {
      if (b.slab >= 0 && (size_t)b.slab < slabs.size() &&
          b.ptr == slabs[b.slab].base && b.size == slabs[b.slab].size) {
        idle[b.slab] = 1;
        any = true;
      }
    }
    if (!any) return;
    notifyRelease();
    CK(cudaStreamSynchronize(STREAM));
    std::vector<int> remap(slabs.size(), -1);
    std::vector<Slab> kept;
    kept.reserve(slabs.size());
    for (size_t i = 0; i < slabs.size(); ++i) {
      if (idle[i]) {
        totalBytes -= slabs[i].size;
        CK(lfFree(slabs[i].base));
      } else {
        remap[i] = (int)kept.size();
        kept.push_back(slabs[i]);
      }
    }
    slabs.swap(kept);
    std::vector<Block> newFree;
    newFree.reserve(freeList.size());
    for (Block b : freeList) {
      if (!idle[b.slab]) { b.slab = remap[b.slab]; newFree.push_back(b); }
    }
    freeList.swap(newFree);
    for (Live& lv : live) lv.slab = remap[lv.slab];
  }
  void releaseAll() {
    notifyRelease();
    if (slabs.empty()) return;
    if (!capturingNow()) CK(cudaDeviceSynchronize());
    for (const Slab& s : slabs) CK(lfFree(s.base));
    slabs.clear();
    freeList.clear();
    live.clear();
    totalBytes = 0;
  }
};
inline TempArena& tempArena() {
  static LF_TLS TempArena a;
  return a;
}
// Context arrays and the per-pass uploads live outside the arena. On a
// failed request the cached slabs are still part of the device footprint.
// Retire only wholly idle slabs and retry after the graph release hooks.
template <class T> inline T* directAlloc(size_t n, bool upload) {
  if (capturingNow()) throw ArenaCaptureMiss{};
  if (n > SIZE_MAX / sizeof(T)) lfFailJob("ofold: direct allocation size overflow");
  const size_t bytes = std::max<size_t>(n, 1) * sizeof(T);
  T* p = nullptr;
  // Preserve the upload path's raw allocation. Its short-lived rows never
  // appear in a graph. Incrementing MEM_GEN here would prevent trunk reuse.
  auto allocate = [&] { return upload ? lfMalloc(&p, bytes) : devMalloc(&p, bytes); };
  cudaError_t err = allocate();
  if (err == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    tempArena().releaseIdle();
    err = allocate();
  }
  if (err == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    scratchReportOOM("ofold direct allocation", bytes);
    lfFailJob("ofold: out of device memory");
  }
  CK(err);
  return p;
}
inline void TempArena::ensureForgetHook() {
  if (forgetHooked) return;
  forgetHooked = true;
  FORGET_HOOKS.push_back([] { tempArena().releaseAll(); });
}
#endif
inline void freeFoldOwned() {
#if LF_OFOLD_GRAPH
  tempArena().releaseAll();
#endif
  CK(cudaDeviceSynchronize());
  for (void* p : FOLD_OWNED) CK(cudaFree(p));
  FOLD_OWNED.clear();
}


// ---------------------------------------------------------------- weights
inline const std::string SCOPE = "w/diffuser/~/ofold/";
inline bool hasP(const std::string& n) { return M.has(SCOPE + n); }
// a weight as the network reads it: its float32 copy (`f`, null once dropped from the card) and, on the default path,
// its f16 mirror (`h`, what the GEMMs read). Read as a float pointer (a LayerNorm's weight, a table a kernel indexes) it
// must still have its float32 copy: a dropped one is refused by name rather than read
struct Wp {
  const float* f = nullptr; const half* h = nullptr; const std::string* name = nullptr;
  Wp() = default;
  Wp(std::nullptr_t) {}
  Wp(const float* f_, const half* h_, const std::string* n_) : f(f_), h(h_), name(n_) {}
  operator const float*() const {
#if LF_OFOLD_MOE_LP
    if (!f && (h || name)) { fprintf(stderr, "ofold: %s has no float32 copy (held in f16/packed alone) and was read as float32\n", name ? name->c_str() : "a weight"); lfExit(1); }
#else
    if (!f && h) { fprintf(stderr, "ofold: %s is held in f16 alone and was read as float32\n", name ? name->c_str() : "a weight"); lfExit(1); }
#endif
    return f;
  }
  template <class I> Wp operator+(I o) const { return {f ? f + o : nullptr, h ? h + o : nullptr, name}; }
};
// the f16 mirrors (default path): every float tensor of the blob, built once at load, and the names whose float32 copy
// was then dropped (WEIGHTS_F16 in ofold.cuh)
inline LF_TLS std::map<std::string, const half*> HALF;
inline LF_TLS std::set<std::string> F32_DROPPED;
inline Wp P_(const std::string& n) {
  const std::string k = SCOPE + n;
  auto h = HALF.find(k);
  if (h == HALF.end()) {
#if LF_OFOLD_MOE_LP
    auto d = F32_DROPPED.find(k);
    if (d != F32_DROPPED.end()) return {nullptr, nullptr, &(*d)};
#endif
    return {W(k), nullptr, nullptr};
  }
  return {F32_DROPPED.count(k) ? nullptr : W(k), h->second, &h->first};
}
inline int dimP(const std::string& n, int k) { return (int)M.meta(SCOPE + n + "#" + std::to_string(k)); }
inline size_t lenP(const std::string& n) { return M.len(SCOPE + n); }
// layer l of a stacked tensor ([layers, ...])
inline Wp PL(const std::string& n, int l) { return P_(n) + (size_t)l * (lenP(n) / (size_t)dimP(n, 0)); }
// a layer's view: a name under prefix p, of layer l (l < 0: unstacked)
struct L {
  std::string p; int l = -1;
  L sub(const std::string& s) const { return {p + s + "/", l}; }
  Wp operator()(const std::string& n) const { return l < 0 ? P_(p + n) : PL(p + n, l); }
  bool has(const std::string& n) const { return hasP(p + n); }
  int dim(const std::string& n, int k) const { return dimP(p + n, l < 0 ? k : k + 1); }
  Wp opt(const std::string& n) const { return has(n) ? (*this)(n) : Wp(); }
};

// ---------------------------------------------------------------- temporaries (stream-ordered or persistent arena)
template <class T> inline T* tmp(size_t n, bool allowFail = false) {
  const size_t cnt = std::max<size_t>(n, 1);
  if (cnt > SIZE_MAX / sizeof(T)) {
    if (allowFail) return nullptr;
    lfFailJob("ofold: temporary allocation size overflow");
  }
#if LF_OFOLD_GRAPH
  return static_cast<T*>(tempArena().alloc(cnt * sizeof(T), allowFail));
#else
  T* p = nullptr;
  if (cudaMallocAsync(&p, cnt * sizeof(T), STREAM) != cudaSuccess) {
    (void)cudaGetLastError();
    if (allowFail) return nullptr;
    char buf[128];
    snprintf(buf, sizeof buf, "ofold: out of device memory (%.2f GB more wanted)", n * sizeof(T) / 1e9);
    lfFailStreamJob(buf);
  }
  return p;
#endif
}
inline float* tmpf(size_t n) { return tmp<float>(n); }
template <class T> inline void fr(T*& p) {
#if LF_OFOLD_GRAPH
  if (p) tempArena().free((void*)p);
#else
  if (p) CK(cudaFreeAsync(p, STREAM));
#endif
  p = nullptr;
}
inline void zero(void* p, size_t bytes) { CK(cudaMemsetAsync(p, 0, bytes, STREAM)); }
inline void copyD(float* d, const float* s, size_t n) { CK(cudaMemcpyAsync(d, s, n * 4, cudaMemcpyDeviceToDevice, STREAM)); }
template <class T> inline void copyT(T* d, const T* s, size_t n) { CK(cudaMemcpyAsync(d, s, n * sizeof(T), cudaMemcpyDeviceToDevice, STREAM)); }

// ---------------------------------------------------------------- element types
// The default path keeps the trunk's pair (and the recycled pair, the conditioner's pair, the confidence head's) in bf16,
// AlphaFold 3's activation precision, and hands a GEMM its LayerNorm's output in f16; --f32 keeps both in float32. A
// pair stage is written once over PT (float or bf16) with XT, its GEMM input, float or half alongside
using bf16 = __nv_bfloat16;
__device__ __forceinline__ float ldf(float v) { return v; }
__device__ __forceinline__ float ldf(half v) { return __half2float(v); }
__device__ __forceinline__ float ldf(bf16 v) { return __bfloat162float(v); }
template <class T> __device__ __forceinline__ T stf(float v);
template <> __device__ __forceinline__ float stf<float>(float v) { return v; }
template <> __device__ __forceinline__ half stf<half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ bf16 stf<bf16>(float v) { return __float2bfloat16_rn(v); }
template <class P> struct XOf { using T = half; };
template <> struct XOf<float> { using T = float; };

// ---------------------------------------------------------------- GEMM, row-major, torch weights
// Y[rows, out] = X[rows, in] W[out, in]^T (+ bias) + beta Y; TF32 unless EXACT (the activations' own products - attention,
// the triangle's contraction, the outer product - on the default path; a weight's GEMM takes the f16 one below)
#ifndef LF_OFOLD_MOE_LP
#define LF_OFOLD_MOE_LP 0
#endif
#if LF_OFOLD_MOE_LP
inline LF_TLS bool EXACT = false;
inline LF_TLS int OFOLD_LP_MODE = 0;  // 0: V3 baseline, 1: I8W6, 2: F16W6
inline LF_TLS bool OFOLD_COMPACT = false;
inline LF_TLS bool OFOLD_CARVEOUT = false;
inline LF_TLS bool OFOLD_W6_ATTN = false;
inline LF_TLS bool OFOLD_TRUNK_ONLY_I8 = false;
inline LF_TLS int OFOLD_IN_DIFFUSION = 0;
struct ScopedDiffusion {
  ScopedDiffusion() { ++OFOLD_IN_DIFFUSION; }
  ~ScopedDiffusion() { --OFOLD_IN_DIFFUSION; }
};
#else
inline bool EXACT = false;
#endif
inline void gemm(const float* X, const float* Wt, float* Y, size_t rows, int in, int out, const float* bias = nullptr,
                 float beta = 0.f, int ldx = 0, int ldy = 0, int ldw = 0);
__global__ void addBiasK(float* y, const float* b, size_t rows, int C, int ld) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  y[(t / C) * ld + t % C] += b[t % C];
}
#if LF_OFOLD_FUSE_ELEM
inline bool isAligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
inline bool isAligned8(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0; }
__global__ void addBiasVec4K(float* __restrict__ y, const float* __restrict__ b, size_t rows, int C4) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const int c4 = (int)(t % (size_t)C4);
  float4 yv = reinterpret_cast<const float4*>(y)[t];
  const float4 bv = reinterpret_cast<const float4*>(b)[c4];
  yv.x += bv.x; yv.y += bv.y; yv.z += bv.z; yv.w += bv.w;
  reinterpret_cast<float4*>(y)[t] = yv;
}
__global__ void toHalfContigVec4K(const float* __restrict__ x, half* __restrict__ y, size_t n4) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const float4 v = reinterpret_cast<const float4*>(x)[t];
  const half2 a = __floats2half2_rn(v.x, v.y);
  const half2 b = __floats2half2_rn(v.z, v.w);
  uint2 u;
  u.x = *reinterpret_cast<const unsigned int*>(&a);
  u.y = *reinterpret_cast<const unsigned int*>(&b);
  reinterpret_cast<uint2*>(y)[t] = u;
}
inline void addBiasDispatch(float* y, const float* b, size_t rows, int C, int ld) {
  if (ld == C && (C & 3) == 0 && isAligned16(y) && isAligned16(b)) {
    const int C4 = C >> 2;
    addBiasVec4K<<<blocks(rows * (size_t)C4), 256, 0, STREAM>>>(y, b, rows, C4);
  } else {
    addBiasK<<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(y, b, rows, C, ld);
  }
}
#endif
inline void gemm(const float* X, const float* Wt, float* Y, size_t rows, int in, int out, const float* bias, float beta,
                 int ldx, int ldy, int ldw) {
  if (!rows || !out) return;
  const float one = 1.f;
  ldx = ldx ? ldx : in; ldy = ldy ? ldy : out; ldw = ldw ? ldw : in;
  const size_t step = (size_t)1 << 30;   // (cuBLAS takes an int row count)
  for (size_t r0 = 0; r0 < rows; r0 += step) {
    const int n = (int)std::min(step, rows - r0);
    if (EXACT)
      CB(cublasSgemm(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, Wt, ldw, X + r0 * ldx, ldx, &beta, Y + r0 * ldy, ldy));
    else
      CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, Wt, CUDA_R_32F, ldw, X + r0 * ldx, CUDA_R_32F, ldx,
                      &beta, Y + r0 * ldy, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
#if LF_OFOLD_FUSE_ELEM
  if (bias) addBiasDispatch(Y, bias, rows, out, ldy);
#else
  if (bias) addBiasK<<<blocks(rows * out), 256, 0, STREAM>>>(Y, bias, rows, out, ldy);
#endif
}
// the default path's GEMM: the weight's f16 mirror, X in f16 (a LayerNorm's output written so) or converted a page at a
// time from float or bf16, float32 accumulation and output. --f32 takes the float32 weight and a float X alone
template <class TX>
__global__ void toHalfRowsK(const TX* __restrict__ x, half* __restrict__ y, size_t rows, int in, int ldx) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)in) return;
  y[t] = __float2half_rn(ldf(x[(t / in) * ldx + t % in]));
}
}  // namespace ofo
#include "ofold_dense_mx8.cuh"
#include "ofold_lin80.cuh"
namespace ofo {
template <class TX>
inline void gemm(const TX* X, const Wp& w, float* Y, size_t rows, int in, int out, const float* bias = nullptr,
                 float beta = 0.f, int ldx = 0, int ldy = 0, int ldw = 0) {
  if constexpr (std::is_same_v<TX, float>) {
    if (EXACT || !w.h) { gemm(X, (const float*)w, Y, rows, in, out, bias, beta, ldx, ldy, ldw); return; }
  } else {
    if (EXACT || !w.h) { fprintf(stderr, "ofold: a narrow GEMM input on the float32 path (%s)\n", w.name ? w.name->c_str() : "?"); lfExit(1); }
  }
  if (!rows || !out) return;
  const float one = 1.f;
  ldx = ldx ? ldx : in; ldy = ldy ? ldy : out; ldw = ldw ? ldw : in;
#if LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3
  if (lin80::tryLinI8<TX, float>(X, w.h, Y, rows, in, out, bias, beta, ldx, ldy, ldw)) return;
#endif
  if constexpr (std::is_same_v<TX, half>) {
#if LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
    if (dmx8::gemmHalfToFloat(X, w.h, Y, rows, in, out, beta, ldx, ldy, ldw)) {
#if LF_OFOLD_FUSE_ELEM
      if (bias) addBiasDispatch(Y, bias, rows, out, ldy);
#else
      if (bias) addBiasK<<<blocks(rows * out), 256, 0, STREAM>>>(Y, bias, rows, out, ldy);
#endif
      return;
    }
#endif
#if LF_OFOLD_LIN80
    if (lin80::tryGemm16LtS16816(X, w.h, Y, false, rows, in, out, beta, ldx, ldy, ldw)) {
#if LF_OFOLD_FUSE_ELEM
      if (bias) addBiasDispatch(Y, bias, rows, out, ldy);
#else
      if (bias) addBiasK<<<blocks(rows * out), 256, 0, STREAM>>>(Y, bias, rows, out, ldy);
#endif
      return;
    }
#endif
    const size_t step = (size_t)1 << 30;
    for (size_t r0 = 0; r0 < rows; r0 += step) {
      const int n = (int)std::min(step, rows - r0);
      CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, w.h, CUDA_R_16F, ldw, X + r0 * ldx, CUDA_R_16F, ldx, &beta,
                      Y + r0 * ldy, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  } else {
    const size_t page = std::max<size_t>(1, std::min<size_t>(rows, ((size_t)64 << 20) / in));   // (the f16 copy of X, ~128 MB)
    half* xh = tmp<half>(page * in);
    for (size_t r0 = 0; r0 < rows; r0 += page) {
      const size_t n = std::min(page, rows - r0);
#if LF_OFOLD_FUSE_ELEM
      if constexpr (std::is_same_v<TX, float>) {
        if (ldx == in && ((n * (size_t)in) & 3u) == 0 && isAligned16(X + r0 * ldx) && isAligned8(xh)) {
          toHalfContigVec4K<<<blocks((n * (size_t)in) >> 2), 256, 0, STREAM>>>(X + r0 * ldx, xh, (n * (size_t)in) >> 2);
        } else {
          toHalfRowsK<float><<<blocks(n * (size_t)in), 256, 0, STREAM>>>(X + r0 * ldx, xh, n, in, ldx);
        }
      } else {
        toHalfRowsK<TX><<<blocks(n * (size_t)in), 256, 0, STREAM>>>(X + r0 * ldx, xh, n, in, ldx);
      }
#else
      toHalfRowsK<<<blocks(n * in), 256, 0, STREAM>>>(X + r0 * ldx, xh, n, in, ldx);
#endif
#if LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
      if (dmx8::gemmHalfToFloat(xh, w.h, Y + r0 * ldy, n, in, out, beta, in, ldy, ldw)) continue;
#endif
#if LF_OFOLD_LIN80
      if (!lin80::tryGemm16LtS16816(xh, w.h, Y + r0 * ldy, false, n, in, out, beta, in, ldy, ldw))
#endif
      CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, (int)n, in, &one, w.h, CUDA_R_16F, ldw, xh, CUDA_R_16F, in, &beta,
                      Y + r0 * ldy, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    fr(xh);
  }
#if LF_OFOLD_FUSE_ELEM
  if (bias) addBiasDispatch(Y, bias, rows, out, ldy);
#else
  if (bias) addBiasK<<<blocks(rows * out), 256, 0, STREAM>>>(Y, bias, rows, out, ldy);
#endif
}
// Use pedantic FP32 for router logits unless the split TF32 experiment is enabled.
inline void gemmF32(const float* X, const float* Wt, float* Y, size_t rows, int in, int out) {
  if (!rows || !out) return;
#if LF_OFOLD_LIN80 && LF_OFOLD_LIN80_ROUTER
  if (!EXACT && lin80::tryRouterGemm80(X, Wt, Y, rows, in, out)) return;
#endif
  const float one = 1.f, zero_ = 0.f;
  CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, (int)rows, in, &one, Wt, CUDA_R_32F, in, X, CUDA_R_32F, in, &zero_, Y,
                  CUDA_R_32F, out, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
}
// C[b] (m x n, row-major, ldc) = A[b] (m x k, lda) B[b] (k x n, ldb) (transB: B[b] is n x k) - strided batch
inline void bgemm(const float* A, const float* B, float* C, int m, int n, int k, int batch, long long sA, long long sB,
                  long long sC, bool transB, int lda = 0, int ldb = 0, int ldc = 0, float beta = 0.f) {
  const float one = 1.f;
  lda = lda ? lda : k; ldb = ldb ? ldb : (transB ? k : n); ldc = ldc ? ldc : n;
  // row-major C = A B  <=>  column-major C^T = B^T A^T
  if (EXACT)
    CB(cublasSgemmStridedBatched(H, transB ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, B, ldb, sB, A, lda, sA,
                                 &beta, C, ldc, sC, batch));
  else
    CB(cublasGemmStridedBatchedEx(H, transB ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, B, CUDA_R_32F, ldb, sB,
                                  A, CUDA_R_32F, lda, sA, &beta, C, CUDA_R_32F, ldc, sC, batch,
                                  CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
// row-major C (m x n) = A^T B with A (k x m), B (k x n)
inline void gemmTN(const float* A, const float* B, float* C, int m, int n, int k, int lda, int ldb, int ldc) {
  const float one = 1.f, zero_ = 0.f;
  if (EXACT) CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, &one, B, ldb, A, lda, &zero_, C, ldc));
  else CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, &one, B, CUDA_R_32F, ldb, A, CUDA_R_32F, lda, &zero_, C,
                       CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
#if LF_OFOLD_TRIMULT80 || LF_OFOLD_TRIMULT80_I8 || LF_OFOLD_LIN80 || LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3 || LF_OFOLD_FLASH80_V2 || LF_OFOLD_FLASH80_HACC || LF_OFOLD_FLASH80_V3 || LF_OFOLD_FLASH80_V4 || LF_OFOLD_FLASH80_SPARSE
// FP16-in / FP16-out GEMM with FP32 Tensor Core accumulation: Y[rows, out] = X[rows, in] * W[out, in]^T
inline void gemmHalfOut(const half* X, const Wp& w, half* Y, size_t rows, int in, int out,
                        int ldx = 0, int ldy = 0, int ldw = 0) {
  if (!rows || !out) return;
#if LF_OFOLD_LIN80 || LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3
  lin80::gemmHalfOutRaw(X, w.h, Y, rows, in, out, ldx, ldy, ldw);
  return;
#else
  const float one = 1.f, zero_ = 0.f;
  ldx = ldx ? ldx : in; ldy = ldy ? ldy : out; ldw = ldw ? ldw : in;
  const size_t step = (size_t)1 << 30;
  for (size_t r0 = 0; r0 < rows; r0 += step) {
    const int n = (int)std::min(step, rows - r0);
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, w.h, CUDA_R_16F, ldw, X + r0 * ldx, CUDA_R_16F, ldx,
                    &zero_, Y + r0 * ldy, CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
#endif
}
#endif
#if LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3
// Pre-quantized INT8 GEMM convenience wrappers taking Wp.
inline bool gemmPreQuantI8(const int8_t* xI8, const float* xScale, const Wp& w, half* Y,
                           size_t rows, int in, int out, const float* bias = nullptr,
                           float beta = 0.f, int ldy = 0) {
  if (EXACT || !w.h) return false;
  return lin80::gemmPreQuantI8<half>(xI8, xScale, w.h, Y, rows, in, out, bias, beta, ldy);
}
inline bool gemmPreQuantI8(const int8_t* xI8, const float* xScale, const Wp& w, float* Y,
                           size_t rows, int in, int out, const float* bias = nullptr,
                           float beta = 0.f, int ldy = 0) {
  if (EXACT || !w.h) return false;
  return lin80::gemmPreQuantI8<float>(xI8, xScale, w.h, Y, rows, in, out, bias, beta, ldy);
}
#endif
#if LF_OFOLD_TRIMULT80 || LF_OFOLD_TRIMULT80_I8 || LF_OFOLD_LIN80
// Strided batched FP16-in / FP32-out GEMM with FP32 Tensor Core accumulation (s16816 on sm_80+, HMMA on sm_75+):
// Row-major C[b] (m x n, ldc) = op(A[b]) * op(B[b]), where op(X) = X^T if trans else X
inline void bgemm16(const half* A, const half* B, float* C, int m, int n, int k, int batch, long long sA, long long sB,
                    long long sC, bool transA, bool transB, int lda, int ldb, int ldc) {
  if (!m || !n || !k || !batch) return;
#if LF_OFOLD_TRIMULT80_I8
  if (!EXACT && lin80::tryTriBgemm16I8(A, B, C, m, n, k, batch, sA, sB, sC, transA, transB, lda, ldb, ldc)) return;
#endif
  const float one = 1.f, zero_ = 0.f;
  CB(cublasGemmStridedBatchedEx(H, transB ? CUBLAS_OP_T : CUBLAS_OP_N, transA ? CUBLAS_OP_T : CUBLAS_OP_N,
                                n, m, k, &one, B, CUDA_R_16F, ldb, sB, A, CUDA_R_16F, lda, sA, &zero_,
                                C, CUDA_R_32F, ldc, sC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
#endif

// ---------------------------------------------------------------- LayerNorm (torch: biased variance, eps 1e-5)
// y = (x - mean) rsqrt(var + eps) (* w) (+ b); a warp a row (some calls are in place: x and y may be one array)
template <class TI, class TO>
__global__ void lnK(const TI* x, TO* y, size_t rows, int C, int ldx, int ldy,
                    const float* __restrict__ w, const float* __restrict__ b, float eps) {
  size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const TI* xr = x + r * ldx;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += ldf(xr[c]);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) { float d = ldf(xr[c]) - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / C + eps);
  TO* yr = y + r * ldy;
  for (int c = lane; c < C; c += 32) {
    float t = (ldf(xr[c]) - mu) * inv;
    if (w) t *= w[c];
    if (b) t += b[c];
    yr[c] = stf<TO>(t);
  }
}
#if LF_OFOLD_FUSE_ELEM
// Single-read register-cached LayerNorm for OFold's warp-aligned widths (C = K * 32): preserves exact warp-stride-32
// reduction order (0-ULP bit-exact vs lnK) while eliminating 2 of 3 global reads of x.
template <class TI, class TO, int K>
__global__ void lnRegK(const TI* x, TO* y, size_t rows, int ldx, int ldy,
                       const float* __restrict__ w, const float* __restrict__ b, float eps) {
  constexpr int C = K * 32;
  size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const TI* xr = x + r * ldx;
  float xv[K];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const float val = ldf(xr[lane + k * 32]);
    xv[k] = val;
    s += val;
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float v = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const float d = xv[k] - mu;
    v += d * d;
  }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  TO* yr = y + r * ldy;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int c = lane + k * 32;
    float t = (xv[k] - mu) * inv;
    if (w) t *= w[c];
    if (b) t += b[c];
    yr[c] = stf<TO>(t);
  }
}
inline int lnBlockThreads(size_t rows) { return rows <= 512 ? 32 : (rows <= 2048 ? 64 : 256); }
#endif
template <class TI, class TO>
inline void ln(const TI* x, TO* y, size_t rows, int C, const float* w = nullptr, const float* b = nullptr,
               int ldx = 0, int ldy = 0, float eps = 1e-5f) {
  if (!rows) return;
  const int sx = ldx ? ldx : C, sy = ldy ? ldy : C;
#if LF_OFOLD_FUSE_ELEM
  const int bs = lnBlockThreads(rows);
  if (C == 64) { lnRegK<TI, TO, 2><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(x, y, rows, sx, sy, w, b, eps); return; }
  if (C == 128) { lnRegK<TI, TO, 4><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(x, y, rows, sx, sy, w, b, eps); return; }
  if (C == 256) { lnRegK<TI, TO, 8><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(x, y, rows, sx, sy, w, b, eps); return; }
  if (C == 384) { lnRegK<TI, TO, 12><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(x, y, rows, sx, sy, w, b, eps); return; }
  if (C == 768) { lnRegK<TI, TO, 24><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(x, y, rows, sx, sy, w, b, eps); return; }
  lnK<TI, TO><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(x, y, rows, C, sx, sy, w, b, eps);
#else
  lnK<TI, TO><<<blocks(rows * 32), 256, 0, STREAM>>>(x, y, rows, C, sx, sy, w, b, eps);
#endif
}

// ---------------------------------------------------------------- elementwise
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
// y = act(a) * b (act 0 sigmoid, 1 silu, 2 none); with optional per-row mask
__global__ void gateK(float* y, const float* a, const float* b, size_t n, int act, const float* rowMask, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  float g = act == 0 ? sigm(a[t]) : act == 1 ? silu(a[t]) : a[t];
  float v = g * b[t];
  if (rowMask) v *= rowMask[t / C];
  y[t] = v;
}
#if LF_OFOLD_FUSE_ELEM
// Both gate(g, g, v, ...) and gate(v, g, v, ...) load the two vectors before replacing one.
__global__ void gateVec4NoMaskK(float* y, const float* a, const float* b,
                                size_t n4, int act) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const float4 av = reinterpret_cast<const float4*>(a)[t];
  const float4 bv = reinterpret_cast<const float4*>(b)[t];
  float4 out;
  if (act == 0) {
    out = make_float4(sigm(av.x) * bv.x, sigm(av.y) * bv.y, sigm(av.z) * bv.z, sigm(av.w) * bv.w);
  } else if (act == 1) {
    out = make_float4(silu(av.x) * bv.x, silu(av.y) * bv.y, silu(av.z) * bv.z, silu(av.w) * bv.w);
  } else {
    out = make_float4(av.x * bv.x, av.y * bv.y, av.z * bv.z, av.w * bv.w);
  }
  reinterpret_cast<float4*>(y)[t] = out;
}
__global__ void gateVec4MaskK(float* __restrict__ y, const float* __restrict__ a, const float* __restrict__ b,
                              size_t n4, int act, const float* __restrict__ rowMask, int C4) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const float m = rowMask[t / (size_t)C4];
  const float4 av = reinterpret_cast<const float4*>(a)[t];
  const float4 bv = reinterpret_cast<const float4*>(b)[t];
  float4 out;
  if (act == 0) {
    out = make_float4(sigm(av.x) * bv.x * m, sigm(av.y) * bv.y * m, sigm(av.z) * bv.z * m, sigm(av.w) * bv.w * m);
  } else if (act == 1) {
    out = make_float4(silu(av.x) * bv.x * m, silu(av.y) * bv.y * m, silu(av.z) * bv.z * m, silu(av.w) * bv.w * m);
  } else {
    out = make_float4(av.x * bv.x * m, av.y * bv.y * m, av.z * bv.z * m, av.w * bv.w * m);
  }
  reinterpret_cast<float4*>(y)[t] = out;
}
#endif
inline void gate(float* y, const float* a, const float* b, size_t n, int act, const float* rowMask = nullptr, int C = 1) {
  if (!n) return;
#if LF_OFOLD_FUSE_ELEM
  if ((n & 3u) == 0 && isAligned16(y) && isAligned16(a) && isAligned16(b)) {
    if (!rowMask) { gateVec4NoMaskK<<<blocks(n >> 2), 256, 0, STREAM>>>(y, a, b, n >> 2, act); return; }
    if ((C & 3) == 0) { gateVec4MaskK<<<blocks(n >> 2), 256, 0, STREAM>>>(y, a, b, n >> 2, act, rowMask, C >> 2); return; }
  }
#endif
  gateK<<<blocks(n), 256, 0, STREAM>>>(y, a, b, n, act, rowMask, C);
}
// y[r, c] (+)= x[r, c] * s[r] (s may be null: 1)
__global__ void scaleRowsK(float* y, const float* x, const float* s, size_t rows, int C, int accumulate) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  float v = x[t] * (s ? s[t / C] : 1.f);
  y[t] = accumulate ? y[t] + v : v;
}
inline void scaleRows(float* y, const float* x, const float* s, size_t rows, int C, bool acc = false) {
  if (rows) scaleRowsK<<<blocks(rows * C), 256, 0, STREAM>>>(y, x, s, rows, C, acc ? 1 : 0);
}
template <class TY, class TX>
__global__ void addK(TY* y, const TX* x, size_t n, float a) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = stf<TY>(ldf(y[t]) + a * ldf(x[t]));
}
#if LF_OFOLD_FUSE_ELEM
__global__ void addFloatVec4K(float* __restrict__ y, const float* __restrict__ x, size_t n4, float a) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  float4 yv = reinterpret_cast<const float4*>(y)[t];
  const float4 xv = reinterpret_cast<const float4*>(x)[t];
  yv.x += a * xv.x; yv.y += a * xv.y; yv.z += a * xv.z; yv.w += a * xv.w;
  reinterpret_cast<float4*>(y)[t] = yv;
}
struct Bf16x4Pack { __nv_bfloat16 v[4]; };
__global__ void addBf16FloatVec4K(__nv_bfloat16* __restrict__ y, const float* __restrict__ x, size_t n4, float a) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const uint2 yu = reinterpret_cast<const uint2*>(y)[t];
  Bf16x4Pack p = *reinterpret_cast<const Bf16x4Pack*>(&yu);
  const float4 xv = reinterpret_cast<const float4*>(x)[t];
  p.v[0] = __float2bfloat16_rn(__bfloat162float(p.v[0]) + a * xv.x);
  p.v[1] = __float2bfloat16_rn(__bfloat162float(p.v[1]) + a * xv.y);
  p.v[2] = __float2bfloat16_rn(__bfloat162float(p.v[2]) + a * xv.z);
  p.v[3] = __float2bfloat16_rn(__bfloat162float(p.v[3]) + a * xv.w);
  reinterpret_cast<uint2*>(y)[t] = *reinterpret_cast<const uint2*>(&p);
}
#endif
template <class TY, class TX>
inline void add(TY* y, const TX* x, size_t n, float a = 1.f) {
  if (!n) return;
#if LF_OFOLD_FUSE_ELEM
  if constexpr (std::is_same_v<TY, float> && std::is_same_v<TX, float>) {
    if ((n & 3u) == 0 && isAligned16(y) && isAligned16(x)) {
      addFloatVec4K<<<blocks(n >> 2), 256, 0, STREAM>>>(y, x, n >> 2, a); return;
    }
  } else if constexpr (std::is_same_v<TY, __nv_bfloat16> && std::is_same_v<TX, float>) {
    if ((n & 3u) == 0 && isAligned8(y) && isAligned16(x)) {
      addBf16FloatVec4K<<<blocks(n >> 2), 256, 0, STREAM>>>(y, x, n >> 2, a); return;
    }
  }
#endif
  addK<TY, TX><<<blocks(n), 256, 0, STREAM>>>(y, x, n, a);
}
__global__ void reluK(float* y, const float* x, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = fmaxf(x[t], 0.f);
}
inline void relu(float* y, const float* x, size_t n) { if (n) reluK<<<blocks(n), 256, 0, STREAM>>>(y, x, n); }
// y = x * sigmoid(g + gb) elementwise over rows x C, g with leading dim ldg
__global__ void mulSigK(float* y, const float* g, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] *= sigm(g[t]);
}
#if LF_OFOLD_FUSE_ELEM
__global__ void mulSigVec4K(float* __restrict__ y, const float* __restrict__ g, size_t n4) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  float4 yv = reinterpret_cast<const float4*>(y)[t];
  const float4 gv = reinterpret_cast<const float4*>(g)[t];
  yv.x *= sigm(gv.x); yv.y *= sigm(gv.y); yv.z *= sigm(gv.z); yv.w *= sigm(gv.w);
  reinterpret_cast<float4*>(y)[t] = yv;
}
__global__ void mulSigToHalfVec4K(half* __restrict__ y, const float* __restrict__ o, const float* __restrict__ g, size_t n4) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const float4 ov = reinterpret_cast<const float4*>(o)[t];
  const float4 gv = reinterpret_cast<const float4*>(g)[t];
  const half2 a = __floats2half2_rn(ov.x * sigm(gv.x), ov.y * sigm(gv.y));
  const half2 b = __floats2half2_rn(ov.z * sigm(gv.z), ov.w * sigm(gv.w));
  uint2 u;
  u.x = *reinterpret_cast<const unsigned int*>(&a);
  u.y = *reinterpret_cast<const unsigned int*>(&b);
  reinterpret_cast<uint2*>(y)[t] = u;
}
__global__ void mulSigToHalfK(half* __restrict__ y, const float* __restrict__ o, const float* __restrict__ g, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = __float2half_rn(o[t] * sigm(g[t]));
}
inline void mulSigToHalf(half* y, const float* o, const float* g, size_t n) {
  if (!n) return;
  if ((n & 3u) == 0 && isAligned8(y) && isAligned16(o) && isAligned16(g)) {
    mulSigToHalfVec4K<<<blocks(n >> 2), 256, 0, STREAM>>>(y, o, g, n >> 2);
  } else {
    mulSigToHalfK<<<blocks(n), 256, 0, STREAM>>>(y, o, g, n);
  }
}
__global__ void mulSigPeriodBiasVec4K(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ g,
                                      const float* __restrict__ bias, size_t rows, int C4, size_t gRows) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const size_t r = t / (size_t)C4;
  const int c4 = (int)(t - r * (size_t)C4);
  const size_t gr = (r % gRows) * (size_t)C4 + (size_t)c4;
  float4 yv = reinterpret_cast<const float4*>(y)[t];
  const float4 xv = reinterpret_cast<const float4*>(x)[t];
  const float4 gv = reinterpret_cast<const float4*>(g)[gr];
  const float4 bv = bias ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
  yv.x = __fadd_rn(yv.x, __fmul_rn(xv.x, sigm(gv.x + bv.x)));
  yv.y = __fadd_rn(yv.y, __fmul_rn(xv.y, sigm(gv.y + bv.y)));
  yv.z = __fadd_rn(yv.z, __fmul_rn(xv.z, sigm(gv.z + bv.z)));
  yv.w = __fadd_rn(yv.w, __fmul_rn(xv.w, sigm(gv.w + bv.w)));
  reinterpret_cast<float4*>(y)[t] = yv;
}
__global__ void mulSigPeriodBiasK(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ g,
                                  const float* __restrict__ bias, size_t rows, int C, size_t gRows) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  const size_t r = t / (size_t)C;
  const int c = (int)(t - r * (size_t)C);
  const float gv = g[(r % gRows) * (size_t)C + c] + (bias ? bias[c] : 0.f);
  y[t] = __fadd_rn(y[t], __fmul_rn(x[t], sigm(gv)));
}
inline void mulSigPeriodBias(float* y, const float* x, const float* g, const float* bias, size_t rows, int C, size_t gRows) {
  if (!rows || !C) return;
  if ((C & 3) == 0 && isAligned16(y) && isAligned16(x) && isAligned16(g) && (!bias || isAligned16(bias))) {
    const int C4 = C >> 2;
    mulSigPeriodBiasVec4K<<<blocks(rows * (size_t)C4), 256, 0, STREAM>>>(y, x, g, bias, rows, C4, gRows);
  } else {
    mulSigPeriodBiasK<<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(y, x, g, bias, rows, C, gRows);
  }
}
// Fused LayerNorm + AdaptiveLayerNorm finish (and optional row valid mask before/after):
// exact warp-stride-32 reduction order (0-ULP bit-exact vs maskRows + lnK + adaFinishK + maskRows + toHalfRowsK).
template <class TO, bool MASKED, int K>
__global__ void lnAdaFinishRegK(TO* __restrict__ y, const float* __restrict__ x, const float* __restrict__ valid,
                                const float* __restrict__ ss, const float* __restrict__ sb,
                                size_t rows, size_t cRows, float eps) {
  constexpr int C = K * 32;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  TO* yr = y + r * (size_t)C;
  if constexpr (MASKED) {
    if (valid && valid[r] == 0.f) {
#pragma unroll
      for (int k = 0; k < K; ++k) yr[lane + k * 32] = stf<TO>(0.f);
      return;
    }
  }
  const float* xr = x + r * (size_t)C;
  float xv[K];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { const float val = xr[lane + k * 32]; xv[k] = val; s += val; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float v = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { const float d = xv[k] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  const float* sr = ss + (r % cRows) * (size_t)(2 * C);
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int c = lane + k * 32;
    const float xn = (xv[k] - mu) * inv;
    yr[c] = stf<TO>(sigm(sr[c] + sb[c]) * xn + sr[C + c]);
  }
}
template <class TO, bool MASKED>
__global__ void lnAdaFinishGenK(TO* __restrict__ y, const float* __restrict__ x, const float* __restrict__ valid,
                                const float* __restrict__ ss, const float* __restrict__ sb,
                                size_t rows, int C, size_t cRows, float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  TO* yr = y + r * (size_t)C;
  if constexpr (MASKED) {
    if (valid && valid[r] == 0.f) {
      for (int c = lane; c < C; c += 32) yr[c] = stf<TO>(0.f);
      return;
    }
  }
  const float* xr = x + r * (size_t)C;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) { const float d = xr[c] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  const float* sr = ss + (r % cRows) * (size_t)(2 * C);
  for (int c = lane; c < C; c += 32) {
    const float xn = (xr[c] - mu) * inv;
    yr[c] = stf<TO>(sigm(sr[c] + sb[c]) * xn + sr[C + c]);
  }
}
template <class TO, bool MASKED>
inline void lnAdaFinish(TO* y, const float* x, const float* valid, const float* ss, const float* sb,
                        size_t rows, int C, size_t cRows, float eps = 1e-5f) {
  if (!rows) return;
  const int bs = lnBlockThreads(rows);
  if (C == 128) { lnAdaFinishRegK<TO, MASKED, 4><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ss, sb, rows, cRows, eps); return; }
  if (C == 256) { lnAdaFinishRegK<TO, MASKED, 8><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ss, sb, rows, cRows, eps); return; }
  if (C == 384) { lnAdaFinishRegK<TO, MASKED, 12><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ss, sb, rows, cRows, eps); return; }
  if (C == 768) { lnAdaFinishRegK<TO, MASKED, 24><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ss, sb, rows, cRows, eps); return; }
  lnAdaFinishGenK<TO, MASKED><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ss, sb, rows, C, cRows, eps);
}
template <int K>
__global__ void lnAdaFinishDualRegK(float* __restrict__ yF, half* __restrict__ yH, const float* __restrict__ x,
                                    const float* __restrict__ ss, const float* __restrict__ sb,
                                    size_t rows, size_t cRows, float eps) {
  constexpr int C = K * 32;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const float* xr = x + r * (size_t)C;
  float xv[K];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { const float val = xr[lane + k * 32]; xv[k] = val; s += val; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float v = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { const float d = xv[k] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  const float* sr = ss + (r % cRows) * (size_t)(2 * C);
  float* yrF = yF + r * (size_t)C;
  half* yrH = yH + r * (size_t)C;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int c = lane + k * 32;
    const float out = sigm(sr[c] + sb[c]) * ((xv[k] - mu) * inv) + sr[C + c];
    yrF[c] = out;
    yrH[c] = __float2half_rn(out);
  }
}
__global__ void lnAdaFinishDualGenK(float* __restrict__ yF, half* __restrict__ yH, const float* __restrict__ x,
                                    const float* __restrict__ ss, const float* __restrict__ sb,
                                    size_t rows, int C, size_t cRows, float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const float* xr = x + r * (size_t)C;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) { const float d = xr[c] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  const float* sr = ss + (r % cRows) * (size_t)(2 * C);
  float* yrF = yF + r * (size_t)C;
  half* yrH = yH + r * (size_t)C;
  for (int c = lane; c < C; c += 32) {
    const float out = sigm(sr[c] + sb[c]) * ((xr[c] - mu) * inv) + sr[C + c];
    yrF[c] = out;
    yrH[c] = __float2half_rn(out);
  }
}
inline void lnAdaFinishDual(float* yF, half* yH, const float* x, const float* ss, const float* sb,
                            size_t rows, int C, size_t cRows, float eps = 1e-5f) {
  if (!rows) return;
  const int bs = lnBlockThreads(rows);
  if (C == 128) { lnAdaFinishDualRegK<4><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ss, sb, rows, cRows, eps); return; }
  if (C == 256) { lnAdaFinishDualRegK<8><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ss, sb, rows, cRows, eps); return; }
  if (C == 384) { lnAdaFinishDualRegK<12><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ss, sb, rows, cRows, eps); return; }
  if (C == 768) { lnAdaFinishDualRegK<24><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ss, sb, rows, cRows, eps); return; }
  lnAdaFinishDualGenK<<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ss, sb, rows, C, cRows, eps);
}
__global__ void prepCondVec4K(const float* __restrict__ c, const float* __restrict__ valid,
                              half* __restrict__ cH, float* __restrict__ cm, half* __restrict__ cmH,
                              size_t rows, int C4) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const size_t r = t / (size_t)C4;
  const float4 cv = reinterpret_cast<const float4*>(c)[t];
  const half2 h0 = __floats2half2_rn(cv.x, cv.y);
  const half2 h1 = __floats2half2_rn(cv.z, cv.w);
  uint2 hu;
  hu.x = *reinterpret_cast<const unsigned int*>(&h0);
  hu.y = *reinterpret_cast<const unsigned int*>(&h1);
  reinterpret_cast<uint2*>(cH)[t] = hu;
  if (!valid || valid[r] != 0.f) {
    reinterpret_cast<float4*>(cm)[t] = cv;
    reinterpret_cast<uint2*>(cmH)[t] = hu;
  } else {
    reinterpret_cast<float4*>(cm)[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<uint2*>(cmH)[t] = make_uint2(0u, 0u);
  }
}
__global__ void prepCondK(const float* __restrict__ c, const float* __restrict__ valid,
                          half* __restrict__ cH, float* __restrict__ cm, half* __restrict__ cmH,
                          size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  const size_t r = t / (size_t)C;
  const float v = c[t];
  const half h = __float2half_rn(v);
  cH[t] = h;
  if (!valid || valid[r] != 0.f) { cm[t] = v; cmH[t] = h; }
  else { cm[t] = 0.f; cmH[t] = __float2half_rn(0.f); }
}
inline void prepCond(const float* c, const float* valid, half* cH, float* cm, half* cmH, size_t rows, int C) {
  if (!rows || !C) return;
  if ((C & 3) == 0 && isAligned16(c) && isAligned8(cH) && isAligned16(cm) && isAligned8(cmH)) {
    const int C4 = C >> 2;
    prepCondVec4K<<<blocks(rows * (size_t)C4), 256, 0, STREAM>>>(c, valid, cH, cm, cmH, rows, C4);
  } else {
    prepCondK<<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(c, valid, cH, cm, cmH, rows, C);
  }
}
#endif
inline void mulSig(float* y, const float* g, size_t n) {
  if (!n) return;
#if LF_OFOLD_FUSE_ELEM
  if ((n & 3u) == 0 && isAligned16(y) && isAligned16(g)) {
    mulSigVec4K<<<blocks(n >> 2), 256, 0, STREAM>>>(y, g, n >> 2); return;
  }
#endif
  mulSigK<<<blocks(n), 256, 0, STREAM>>>(y, g, n);
}
// a strided copy: dst (contiguous over d0 x d1 x d2) [i0, i1, i2] = src[i0 s0 + i1 s1 + i2 s2]
template <class TD, class TS>
__global__ void permK(TD* dst, const TS* src, long long d1, long long d2, long long s0, long long s1, long long s2,
                      size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  long long i2 = t % d2, r = t / d2, i1 = r % d1, i0 = r / d1;
  dst[t] = stf<TD>(ldf(src[i0 * s0 + i1 * s1 + i2 * s2]));
}
#if LF_OFOLD_TRIMULT80
// Vectorized 16-byte row-copy perm for contiguous inner axis (s2 == 1, same element type, 1 warp per (i0, i1) row)
__global__ void __launch_bounds__(128) permVec16K(uint4* __restrict__ dst, const uint4* __restrict__ src,
                                                  long long d1, long long d2v, long long s0v, long long s1v,
                                                  size_t rows) {
  const size_t row = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const long long i0 = (long long)(row / (size_t)d1);
  const long long i1 = (long long)(row - (size_t)i0 * (size_t)d1);
  uint4* __restrict__ dr = dst + row * (size_t)d2v;
  const uint4* __restrict__ sr = src + (size_t)(i0 * s0v + i1 * s1v);
  for (long long v = lane; v < d2v; v += 32) dr[v] = sr[v];
}
#endif
template <class TD, class TS>
inline void perm(TD* dst, const TS* src, long long d0, long long d1, long long d2, long long s0, long long s1,
                 long long s2) {
  size_t n = (size_t)(d0 * d1 * d2);
  if (!n) return;
#if LF_OFOLD_TRIMULT80
  if constexpr (std::is_same_v<TD, TS> && (sizeof(TD) == 2 || sizeof(TD) == 4)) {
    constexpr long long V = 16 / (long long)sizeof(TD);
    if (s2 == 1 && d2 >= 16 * V && (d2 % V) == 0 && (s0 % V) == 0 && (s1 % V) == 0 &&
        (((uintptr_t)dst | (uintptr_t)src) & 15u) == 0) {
      const size_t rows = (size_t)d0 * (size_t)d1;
      permVec16K<<<blocks(rows * 32, 128), 128, 0, STREAM>>>(
          reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(src),
          d1, d2 / V, s0 / V, s1 / V, rows);
      return;
    }
  }
#endif
  permK<<<blocks(n), 256, 0, STREAM>>>(dst, src, d1, d2, s0, s1, s2, n);
}
// rows gathered: y[r] = x[idx[r]] (idx < 0: zeros); width C
__global__ void gatherRowsK(float* y, const float* x, const int* idx, size_t rows, int C, int ldx) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  size_t r = t / C; int c = (int)(t % C);
  int s = idx[r];
  y[t] = s < 0 ? 0.f : x[(size_t)s * ldx + c];
}
#if LF_OFOLD_FUSE_ELEM
__global__ void gatherRowsVec4K(float* __restrict__ y, const float* __restrict__ x, const int* __restrict__ idx,
                                size_t rows, int C4) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const size_t r = t / (size_t)C4;
  const int c4 = (int)(t - r * (size_t)C4);
  const int s = idx[r];
  reinterpret_cast<float4*>(y)[t] = s < 0 ? make_float4(0.f, 0.f, 0.f, 0.f)
                                          : reinterpret_cast<const float4*>(x)[(size_t)s * (size_t)C4 + (size_t)c4];
}
__global__ void gatherRowsHalfVec8K(half* __restrict__ y, const half* __restrict__ x, const int* __restrict__ idx,
                                    size_t rows, int C8) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C8) return;
  const size_t r = t / (size_t)C8;
  const int c8 = (int)(t - r * (size_t)C8);
  const int s = idx[r];
  reinterpret_cast<uint4*>(y)[t] = s < 0 ? make_uint4(0u, 0u, 0u, 0u)
                                         : reinterpret_cast<const uint4*>(x)[(size_t)s * (size_t)C8 + (size_t)c8];
}
__global__ void gatherRowsHalfK(half* __restrict__ y, const half* __restrict__ x, const int* __restrict__ idx,
                                size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  const size_t r = t / (size_t)C;
  const int c = (int)(t - r * (size_t)C);
  const int s = idx[r];
  y[t] = s < 0 ? __float2half_rn(0.f) : x[(size_t)s * (size_t)C + (size_t)c];
}
inline void gatherRowsHalf(half* y, const half* x, const int* idx, size_t rows, int C) {
  if (!rows || !C) return;
  if ((C & 7) == 0 && isAligned16(y) && isAligned16(x)) {
    const int C8 = C >> 3;
    gatherRowsHalfVec8K<<<blocks(rows * (size_t)C8), 256, 0, STREAM>>>(y, x, idx, rows, C8);
  } else {
    gatherRowsHalfK<<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(y, x, idx, rows, C);
  }
}
#endif
inline void gatherRows(float* y, const float* x, const int* idx, size_t rows, int C, int ldx = 0) {
  if (!rows) return;
  const int sx = ldx ? ldx : C;
#if LF_OFOLD_FUSE_ELEM
  if (sx == C && (C & 3) == 0 && isAligned16(y) && isAligned16(x)) {
    const int C4 = C >> 2;
    gatherRowsVec4K<<<blocks(rows * (size_t)C4), 256, 0, STREAM>>>(y, x, idx, rows, C4);
    return;
  }
#endif
  gatherRowsK<<<blocks(rows * C), 256, 0, STREAM>>>(y, x, idx, rows, C, sx);
}
// y[r] += x[idx[r]] (idx < 0: nothing)
__global__ void addGatherK(float* y, const float* x, const int* idx, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  int s = idx[t / C];
  if (s >= 0) y[t] += x[(size_t)s * C + t % C];
}
inline void addGather(float* y, const float* x, const int* idx, size_t rows, int C) {
  if (rows) addGatherK<<<blocks(rows * C), 256, 0, STREAM>>>(y, x, idx, rows, C);
}

// ---------------------------------------------------------------- attention
// o[b, i, h, :] = softmax_j(q[b,i,h,:].k[b,j,h,:] / sqrt(D) + bias[b % bP, h, i, j], key mask) v[b, j, h, :]
// masked keys are -inf; a row with no unmasked key gives zero (OFold's multihead_attention). A warp a (b, h, i).
}  // namespace ofo
#include "ofold_attnp.h"
namespace ofo {
__global__ void __launch_bounds__(128) attnK(AttnP p) {
  size_t w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (w >= (size_t)p.B * p.H * p.Lq) return;
  const int i = (int)(w % p.Lq); const size_t bh = w / p.Lq;
  const int h = (int)(bh % p.H), b = (int)(bh / p.H);
  const float scale = rsqrtf((float)p.D);
  const float* qr = p.q + ((size_t)b * p.Lq + i) * p.ldq + (size_t)h * p.D;
  float q0 = lane < p.D ? qr[lane] : 0.f, q1 = lane + 32 < p.D ? qr[lane + 32] : 0.f;
  const float* kb = p.k + (size_t)b * p.Lk * p.ldk + (size_t)h * p.D;
  const float* vb = p.v + (size_t)b * p.Lk * p.ldv + (size_t)h * p.D;
  const long long bo = (long long)(b % p.bP) * p.bB + h * p.bH + (long long)i * p.bQ;
  const float* biasRow = p.bias ? p.bias + bo : nullptr;
  const half* biasRowH = p.biasH ? p.biasH + bo : nullptr;
  const float* maskRow = p.mask ? p.mask + (long long)(b % p.mP) * p.mB + (long long)i * p.mQ : nullptr;
  float m = -1e30f, l = 0.f, o0 = 0.f, o1 = 0.f;
  for (int j0 = 0; j0 < p.Lk; j0 += 32) {
    const int j = j0 + lane;
    const int jj = min(j, p.Lk - 1);
    const bool valid = j < p.Lk && (!maskRow || maskRow[(long long)jj * p.mK] != 0.f);
    const float* kr = kb + (size_t)jj * p.ldk;
    float acc = 0.f;
    for (int d = 0; d < p.D; ++d) {
      float qd = __shfl_sync(0xffffffffu, d < 32 ? q0 : q1, d & 31);
      acc += qd * kr[d];
    }
    const float s = valid ? acc * scale + (biasRow ? biasRow[(long long)jj * p.bK] : biasRowH ? __half2float(biasRowH[(long long)jj * p.bK]) : 0.f) : -INFINITY;
    float mx = s;
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float mNew = fmaxf(m, mx);
    const float pj = s == -INFINITY ? 0.f : expf(s - mNew);
    const float alpha = expf(m - mNew);
    float ps = pj;
    for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
    l = l * alpha + ps; o0 *= alpha; o1 *= alpha; m = mNew;
    const int n = min(32, p.Lk - j0);
    for (int t = 0; t < n; ++t) {
      float pt = __shfl_sync(0xffffffffu, pj, t);
      if (pt != 0.f) {
        const float* vr = vb + (size_t)(j0 + t) * p.ldv;
        if (lane < p.D) o0 += pt * vr[lane];
        if (lane + 32 < p.D) o1 += pt * vr[lane + 32];
      }
    }
  }
  const float inv = l > 0.f ? 1.f / l : 0.f;
  float* orow = p.o + ((size_t)b * p.Lq + i) * p.ldo + (size_t)h * p.D;
  if (lane < p.D) orow[lane] = o0 * inv;
  if (lane + 32 < p.D) orow[lane + 32] = o1 * inv;
}
// the same attention a block of AQ query rows at a time (two a warp), each key tile staged once in shared memory for all
// of them: a lane scores one key of the tile against a query, the warp then accumulates the tile's values over the
// head's dimensions. DP: the head width rounded up to 32 (32 or 64)
constexpr int AQ = 16, AK = 32;
template <int DP>
__global__ void __launch_bounds__(256) attnTileK(AttnP p) {
  __shared__ float Qs[AQ][DP];
  __shared__ float Ks[AK][DP + 1];
  __shared__ float Vs[AK][DP + 1];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.y, b = blockIdx.z, i0 = blockIdx.x * AQ;
  const int D = p.D;
  const float scale = rsqrtf((float)D);
  for (int q = threadIdx.x; q < AQ * DP; q += 256) {
    const int r = q / DP, d = q % DP, i = min(i0 + r, p.Lq - 1);
    Qs[r][d] = d < D ? p.q[((size_t)b * p.Lq + i) * p.ldq + (size_t)h * D + d] * scale : 0.f;
  }
  const float* kb = p.k + (size_t)b * p.Lk * p.ldk + (size_t)h * D;
  const float* vb = p.v + (size_t)b * p.Lk * p.ldv + (size_t)h * D;
  float m[2], l[2], o[2][DP / 32];
  const float* biasRow[2]; const half* biasRowH[2]; const float* maskRow[2];
  for (int r = 0; r < 2; ++r) {
    const int i = min(i0 + warp * 2 + r, p.Lq - 1);
    m[r] = -1e30f; l[r] = 0.f;
    for (int c = 0; c < DP / 32; ++c) o[r][c] = 0.f;
    const long long bo = (long long)(b % p.bP) * p.bB + h * p.bH + (long long)i * p.bQ;
    biasRow[r] = p.bias ? p.bias + bo : nullptr;
    biasRowH[r] = p.biasH ? p.biasH + bo : nullptr;
    maskRow[r] = p.mask ? p.mask + (long long)(b % p.mP) * p.mB + (long long)i * p.mQ : nullptr;
  }
  for (int j0 = 0; j0 < p.Lk; j0 += AK) {
    __syncthreads();
    for (int q = threadIdx.x; q < AK * DP; q += 256) {
      const int r = q / DP, d = q % DP, j = min(j0 + r, p.Lk - 1);
      Ks[r][d] = d < D ? kb[(size_t)j * p.ldk + d] : 0.f;
      Vs[r][d] = d < D ? vb[(size_t)j * p.ldv + d] : 0.f;
    }
    __syncthreads();
    const int j = j0 + lane, jj = min(j, p.Lk - 1);
    const int n = min(AK, p.Lk - j0);
    for (int r = 0; r < 2; ++r) {
      const int qr = warp * 2 + r;
      float acc = 0.f;
#pragma unroll
      for (int d = 0; d < DP; ++d) acc += Qs[qr][d] * Ks[lane][d];
      const bool valid = j < p.Lk && (!maskRow[r] || maskRow[r][(long long)jj * p.mK] != 0.f);
      const float sc = valid ? acc + (biasRow[r] ? biasRow[r][(long long)jj * p.bK] : biasRowH[r] ? __half2float(biasRowH[r][(long long)jj * p.bK]) : 0.f) : -INFINITY;
      float mx = sc;
      for (int w = 16; w; w >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w));
      const float mNew = fmaxf(m[r], mx);
      const float pj = sc == -INFINITY ? 0.f : expf(sc - mNew);
      const float alpha = expf(m[r] - mNew);
      float ps = pj;
      for (int w = 16; w; w >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, w);
      l[r] = l[r] * alpha + ps; m[r] = mNew;
#pragma unroll
      for (int c = 0; c < DP / 32; ++c) o[r][c] *= alpha;
      for (int t = 0; t < n; ++t) {
        const float pt = __shfl_sync(0xffffffffu, pj, t);
#pragma unroll
        for (int c = 0; c < DP / 32; ++c) o[r][c] += pt * Vs[t][lane + 32 * c];
      }
    }
  }
  for (int r = 0; r < 2; ++r) {
    const int i = i0 + warp * 2 + r;
    if (i >= p.Lq) continue;
    const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
    float* orow = p.o + ((size_t)b * p.Lq + i) * p.ldo + (size_t)h * D;
#pragma unroll
    for (int c = 0; c < DP / 32; ++c) {
      if (lane + 32 * c < D) orow[lane + 32 * c] = o[r][c] * inv;
    }
  }
}

// Query the current active CUDA device's compute capability (major * 10 + minor), cached per device ID.
// Avoids stale process-static ccOf() across multi-GPU cudaSetDevice switches.
inline int currentDeviceCc() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return 0;
  }
  static std::atomic<int> s_cc[64] = {};
  const int cached = s_cc[dev].load(std::memory_order_acquire);
  if (cached > 0) return cached;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  const int cc = maj * 10 + min;
  if (cc > 0) s_cc[dev].store(cc, std::memory_order_release);
  return cc;
}

// OFold W6/W8 switches take 0 (off), 1 (all sm_80+ eligible devices) or 2 (Ampere sm_80/86/87 only).
// Check the current active physical device here. The kernel probes still check the loaded image.
inline bool useW6OnDevice(int mode) {
  if (mode == 0) return false;
  const int cc = currentDeviceCc();
  if (mode == 2) return cc == 80 || cc == 86 || cc == 87;  // Ampere only (validated default)
  return cc >= 80;  // mode 1 (or any non-zero != 2): all sm_80+, unvalidated outside Ampere
}
}  // namespace ofo
#include "ofold_flash80.cuh"
namespace ofo {
inline void attention(const AttnP& p) {
  if (p.D > 64) { fprintf(stderr, "ofold attention: head width %d > 64\n", p.D); lfExit(1); }
  if (!p.B || !p.Lq || !p.H) return;
  if (p.B > 65535 || p.H > 65535) {
    size_t warps = (size_t)p.B * p.H * p.Lq;
    attnK<<<blocks(warps * 32, 128), 128, 0, STREAM>>>(p);
    return;
  }
#if LF_OFOLD_FLASH80
  if (!EXACT && ofoldFlash80::tryLaunch(p)) return;
#endif
  dim3 grid((p.Lq + AQ - 1) / AQ, p.H, p.B);
  if (p.D <= 32) attnTileK<32><<<grid, 256, 0, STREAM>>>(p);
  else attnTileK<64><<<grid, 256, 0, STREAM>>>(p);
}

// softmax over the last axis, in place: rows x n; mask (rows broadcast by period, n) replaces a masked logit with `fill`
__global__ void softmaxRowsK(float* x, size_t rows, int n, const float* mask, size_t maskPeriod, float fill) {
  size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (r >= rows) return;
  float* xr = x + r * n;
  const float* mr = mask ? mask + (r % maskPeriod) * n : nullptr;
  float mx = -INFINITY;
  for (int c = lane; c < n; c += 32) { float v = mr && mr[c] == 0.f ? fill : xr[c]; xr[c] = v; mx = fmaxf(mx, v); }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float s = 0.f;
  for (int c = lane; c < n; c += 32) { float e = expf(xr[c] - mx); xr[c] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  for (int c = lane; c < n; c += 32) xr[c] /= s;
}
inline void softmaxRows(float* x, size_t rows, int n, const float* mask = nullptr, size_t maskPeriod = 1, float fill = 0.f) {
  if (rows) softmaxRowsK<<<blocks(rows * 32), 256, 0, STREAM>>>(x, rows, n, mask, maskPeriod, fill);
}

// ---------------------------------------------------------------- host helpers
inline std::vector<float> down(const float* d, size_t n) {
  std::vector<float> h(n); if (n) CK(cudaMemcpyAsync(h.data(), d, n * 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM)); return h;
}
template <class T> inline T* up(const std::vector<T>& h) {   // (synchronous: h may be a temporary)
  T* d = tmp<T>(h.size());
  if (!h.empty()) { CK(cudaStreamSynchronize(STREAM)); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
  return d;
}

}  // namespace ofo
