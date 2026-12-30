// Boltz-2's symmetry correction for its confidence losses (boltz/data/mol.py: get_chain_symmetries,
// get_amino_acids_symmetries, minimum_lddt_symmetry_coords), on the trainer's layout: the truth the confidence head is
// scored against, chosen against the rollout sample by lDDT.
//
//   chain swaps   every chain in the crop may take the atoms of any chain of its entity with as many atoms (itself
//                 included); the combinations are itertools.product over the crop's chains in order, the first 1000,
//                 those sending no two chains to one, and at most 100 of them (a random sample beyond) - each scored by
//                 lDDT over the crop's atoms (cutoff 15 for every pair, resolved in the swapped truth, l != m) against
//                 the sample, the first best kept where more than 3 atoms are resolved
//   atom swaps    then greedily, a residue or molecule at a time - the standard ones first (const.ref_symmetries: ASP
//                 OD1/OD2, GLU OE1/OE2, PHE and TYR CD1/CD2 with CE1/CE2, a nucleotide OP1/OP2; nothing else, so
//                 not ARG's NH1/NH2), then the ligands and modified residues (their components' automorphisms) - the
//                 alternative whose lDDT over the residue's columns improves most, if any does
//
// The ligand and modified-residue alternatives are perms.txt's (make_of3_example.py: RDKit's self-matches of the CCD
// component, as Boltz-2's are of its CCD molecule); a standard residue's perms.txt entry is not read. Boltz-2's sample
// of 100 is Python's unseeded random.sample, so beyond 100 combinations the sample here is the trainer's own.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#include <immintrin.h>
#define B2_HAVE_X86_SIMD_TARGET 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include "of3perm.h"

namespace b2 {

namespace detail {

constexpr double LDDT_CUTOFF = 15.0;
constexpr double LDDT_CUTOFF_SQ = LDDT_CUTOFF * LDDT_CUTOFF;
constexpr double FINE_CELL_SIZE = 7.505;
constexpr double COARSE_CELL_SIZE = 15.01;
constexpr double CUT_PAD_SQ = (LDDT_CUTOFF + 0.01) * (LDDT_CUTOFF + 0.01);
constexpr size_t STAGE1_FINE_MIN_ATOMS = 1500;
constexpr double COORD_GRID_LIMIT = 1e9;
constexpr int64_t MAX_DENSE_CELLS = 262144;
constexpr size_t STAGE2_OVERFLOW_REBUILD = 64;
constexpr size_t PAIR_TILE_CAP = 256;

struct LddtAcc {
  uint64_t q = 0;
  uint64_t c = 0;
};

struct Aabb3 {
  double minX = 0, maxX = 0, minY = 0, maxY = 0, minZ = 0, maxZ = 0;
  bool valid = false;
  bool hasExtreme = false;
};

struct TruthAtom {
  uint32_t inChain = 0;
  double x = 0, y = 0, z = 0;
};

// Exact IEEE-754 hardware sqrt for non-negative / NaN / +Inf arguments without libm errno overhead.
inline double fastSqrt(double x) {
#if defined(B2_HAVE_X86_SIMD_TARGET) || defined(__SSE2__)
  return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)));
#elif defined(__aarch64__) && defined(__ARM_NEON)
  return vgetq_lane_f64(vsqrtq_f64(vdupq_n_f64(x)), 0);
#else
  return std::sqrt(x);
#endif
}

#if defined(B2_HAVE_X86_SIMD_TARGET)
// 0 = scalar/SSE2, 1 = AVX2 (256-bit), 2 = AVX-512F (512-bit).
inline int cpuSimdLevel() {
  static const int level = []() {
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2")) return 1;
    return 0;
  }();
  return level;
}
#endif

inline uint64_t mix64(uint64_t v) {
  v ^= v >> 30;
  v *= 0xbf58476d1ce4e5b9ULL;
  v ^= v >> 27;
  v *= 0x94d049bb133111ebULL;
  v ^= v >> 31;
  return v;
}

inline uint64_t packPair(int a, int b) {
  return ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
}

inline uint64_t hashCellKey(int64_t x, int64_t y, int64_t z) {
  uint64_t h = mix64((uint64_t)x + 0x9e3779b97f4a7c15ULL);
  h ^= mix64((uint64_t)y + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2));
  h ^= mix64((uint64_t)z + 0x2545f4914f6cdd1dULL + (h << 6) + (h >> 2));
  return h;
}

inline size_t nextPow2(size_t n) {
  size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

// Flat open-addressing hash table for uint64_t -> non-negative int (vals[slot] == -1 marks empty).
struct FlatU64Map {
  std::vector<uint64_t> keys;
  std::vector<int> vals;
  size_t mask = 0;

  void init(size_t expected) {
    const size_t cap = nextPow2(std::max<size_t>(16, expected * 2 + 4));
    keys.resize(cap);
    vals.assign(cap, -1);
    mask = cap - 1;
  }

  inline std::pair<int, bool> emplace(uint64_t key, int val) {
    size_t s = (size_t)mix64(key) & mask;
    while (vals[s] >= 0) {
      if (keys[s] == key) return {vals[s], false};
      s = (s + 1) & mask;
    }
    keys[s] = key;
    vals[s] = val;
    return {val, true};
  }

  inline int exchange(uint64_t key, int val) {
    size_t s = (size_t)mix64(key) & mask;
    while (vals[s] >= 0) {
      if (keys[s] == key) {
        const int prev = vals[s];
        vals[s] = val;
        return prev;
      }
      s = (s + 1) & mask;
    }
    keys[s] = key;
    vals[s] = val;
    return -1;
  }
};

// Lazy persistent worker pool sized to the process's allowed CPU affinity (avoids per-call pthread_create thrashing).
inline int allowedThreads() {
  int hw = 0;
#if defined(__linux__)
  cpu_set_t cs;
  CPU_ZERO(&cs);
  if (sched_getaffinity(0, sizeof(cs), &cs) == 0) hw = CPU_COUNT(&cs);
#endif
  if (hw <= 0) hw = (int)std::thread::hardware_concurrency();
  if (hw <= 0) hw = 1;
  return std::min<int>(hw, of3::LOSS_THREADS);
}

struct WorkerPool {
  std::mutex callerMtx;
  std::mutex mtx;
  std::condition_variable cvStart;
  std::condition_variable cvDone;
  std::vector<std::thread> threads;
  const std::function<void(size_t)>* curFn = nullptr;
  std::fenv_t curEnv{};
  std::exception_ptr firstErr = nullptr;
  std::atomic<size_t> nextIdx{0};
  size_t nItems = 0;
  uint64_t gen = 0;
  int activeWorkers = 0;
  int numHelpers = 0;
  bool stop = false;
  bool initialized = false;

  void ensureInit() {
    if (initialized) return;
    initialized = true;
    const int target = allowedThreads() - 1;
    if (target <= 0) return;
    threads.reserve((size_t)target);
    for (int t = 0; t < target; ++t) {
      try {
        threads.emplace_back([this]() { workerLoop(); });
        ++numHelpers;
      } catch (...) {
        break;
      }
    }
  }

  void workerLoop() {
    uint64_t seenGen = 0;
    for (;;) {
      const std::function<void(size_t)>* fn = nullptr;
      std::fenv_t env{};
      size_t limit = 0;
      {
        std::unique_lock<std::mutex> lk(mtx);
        cvStart.wait(lk, [&]() { return stop || gen != seenGen; });
        if (stop) return;
        seenGen = gen;
        fn = curFn;
        env = curEnv;
        limit = nItems;
      }
      std::exception_ptr err = nullptr;
      try {
        if (std::fesetenv(&env) != 0)
          throw std::runtime_error("boltz2sym worker could not set floating-point environment");
        for (;;) {
          const size_t i = nextIdx.fetch_add(1, std::memory_order_relaxed);
          if (i >= limit) break;
          (*fn)(i);
        }
      } catch (...) {
        err = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(mtx);
        if (err && !firstErr) firstErr = err;
        if (--activeWorkers == 0) cvDone.notify_one();
      }
    }
  }

  void run(size_t count, const std::function<void(size_t)>& fn) {
    if (count == 0) return;
    if (count == 1) { fn(0); return; }
    std::unique_lock<std::mutex> callerLk(callerMtx, std::try_to_lock);
    if (!callerLk.owns_lock()) {
      for (size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    ensureInit();
    std::fenv_t env{};
    if (numHelpers <= 0 || std::fegetenv(&env) != 0) {
      for (size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    nextIdx.store(0, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(mtx);
      curFn = &fn;
      curEnv = env;
      firstErr = nullptr;
      nItems = count;
      activeWorkers = numHelpers;
      ++gen;
    }
    cvStart.notify_all();
    std::exception_ptr callerErr = nullptr;
    try {
      for (;;) {
        const size_t i = nextIdx.fetch_add(1, std::memory_order_relaxed);
        if (i >= count) break;
        fn(i);
      }
    } catch (...) {
      callerErr = std::current_exception();
    }
    std::exception_ptr rethrowErr = nullptr;
    {
      std::unique_lock<std::mutex> lk(mtx);
      cvDone.wait(lk, [&]() { return activeWorkers == 0; });
      curFn = nullptr;
      rethrowErr = callerErr ? callerErr : firstErr;
      firstErr = nullptr;
    }
    if (rethrowErr) std::rethrow_exception(rethrowErr);
  }

  ~WorkerPool() {
    {
      std::lock_guard<std::mutex> lk(mtx);
      stop = true;
    }
    cvStart.notify_all();
    for (auto& t : threads) {
      if (t.joinable()) t.join();
    }
  }
};

inline void parallelRun(size_t count, const std::function<void(size_t)>& fn) {
  static WorkerPool pool;
  pool.run(count, fn);
}

inline bool isFiniteCoord(double x, double y, double z) {
  return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
}

inline bool isGridCoord(double x, double y, double z) {
  return isFiniteCoord(x, y, z) && std::fabs(x) < COORD_GRID_LIMIT &&
         std::fabs(y) < COORD_GRID_LIMIT && std::fabs(z) < COORD_GRID_LIMIT;
}

inline double distSq3(double ax, double ay, double az, double bx, double by, double bz) {
  const double e0 = ax - bx;
  const double e1 = ay - by;
  const double e2 = az - bz;
  return ((0.0 + e0 * e0) + e1 * e1) + e2 * e2;
}

inline bool aabbWithinCutoff(const Aabb3& a, const Aabb3& b) {
  if (!a.valid || !b.valid) return false;
  if (a.hasExtreme || b.hasExtreme) return true;
  double dx = 0.0, dy = 0.0, dz = 0.0;
  if (a.maxX < b.minX) dx = b.minX - a.maxX;
  else if (b.maxX < a.minX) dx = a.minX - b.maxX;
  if (a.maxY < b.minY) dy = b.minY - a.maxY;
  else if (b.maxY < a.minY) dy = a.minY - b.maxY;
  if (a.maxZ < b.minZ) dz = b.minZ - a.maxZ;
  else if (b.maxZ < a.minZ) dz = a.minZ - b.maxZ;
  return dx * dx + dy * dy + dz * dz <= (LDDT_CUTOFF + 1e-4) * (LDDT_CUTOFF + 1e-4);
}

inline void lddtAddScalar(double ax, double ay, double az, double bx, double by, double bz,
                          double dt, double hi2, double lo2, LddtAcc& acc) {
  acc.c += 1;
  const double dp2 = distSq3(ax, ay, az, bx, by, bz);
  if (dp2 > hi2 || dp2 < lo2) return;
  const double dp = fastSqrt(dp2);
  const double d = std::fabs(dt - dp);
  acc.q += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
}

struct alignas(64) PairTile {
  double dt[PAIR_TILE_CAP];
  double hi2[PAIR_TILE_CAP];
  double lo2[PAIR_TILE_CAP];
  uint32_t i1[PAIR_TILE_CAP];
  uint32_t i2[PAIR_TILE_CAP];
  size_t n = 0;

  inline void pushRaw(uint32_t a, uint32_t b, double d) {
    const size_t k = n++;
    i1[k] = a;
    i2[k] = b;
    dt[k] = d;
  }

  inline void prepareBandsScalar(size_t from = 0) {
    for (size_t k = from; k < n; ++k) {
      const double d = dt[k];
      const double hi = d + 4.0001;
      hi2[k] = hi * hi;
      const double lo = d - 4.0001;
      lo2[k] = (lo > 0.0) ? (lo * lo) : 0.0;
    }
  }
};

#if defined(B2_HAVE_X86_SIMD_TARGET)
__attribute__((target("avx512f")))
inline void prepareTileBandsAvx512(PairTile& tile) {
  const size_t n = tile.n;
  size_t k = 0;
  const __m512d vBand = _mm512_set1_pd(4.0001);
  const __m512d vZero = _mm512_setzero_pd();
  for (; k + 8 <= n; k += 8) {
    const __m512d vd = _mm512_load_pd(&tile.dt[k]);
    const __m512d hi = _mm512_add_pd(vd, vBand);
    _mm512_store_pd(&tile.hi2[k], _mm512_mul_pd(hi, hi));
    const __m512d lo = _mm512_max_pd(vZero, _mm512_sub_pd(vd, vBand));
    _mm512_store_pd(&tile.lo2[k], _mm512_mul_pd(lo, lo));
  }
  tile.prepareBandsScalar(k);
}

__attribute__((target("avx2")))
inline void prepareTileBandsAvx2(PairTile& tile) {
  const size_t n = tile.n;
  size_t k = 0;
  const __m256d vBand = _mm256_set1_pd(4.0001);
  const __m256d vZero = _mm256_setzero_pd();
  for (; k + 4 <= n; k += 4) {
    const __m256d vd = _mm256_load_pd(&tile.dt[k]);
    const __m256d hi = _mm256_add_pd(vd, vBand);
    _mm256_store_pd(&tile.hi2[k], _mm256_mul_pd(hi, hi));
    const __m256d lo = _mm256_max_pd(vZero, _mm256_sub_pd(vd, vBand));
    _mm256_store_pd(&tile.lo2[k], _mm256_mul_pd(lo, lo));
  }
  tile.prepareBandsScalar(k);
}

#if defined(__FMA__)
__attribute__((target("avx512f,fma")))
#elif defined(__AVX512F__) || defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
inline void scoreTileFullAvx512(const PairTile& tile, const double* xp1X, const double* xp1Y, const double* xp1Z,
                                const double* xp2X, const double* xp2Y, const double* xp2Z, LddtAcc& acc) {
#if defined(__clang__) && !defined(__FMA__) && !defined(__AVX512F__)
#pragma clang fp contract(off)
#endif
  const size_t n = tile.n;
  acc.c += n;
  size_t k = 0;
  if (n >= 8) {
    const __m512d v05 = _mm512_set1_pd(0.5);
    const __m512d v10 = _mm512_set1_pd(1.0);
    const __m512d v20 = _mm512_set1_pd(2.0);
    const __m512d v40 = _mm512_set1_pd(4.0);
    const __m512i vOne = _mm512_set1_epi64(1);
    __m512i vqAcc = _mm512_setzero_si512();
    for (; k + 8 <= n; k += 8) {
      const uint32_t a0 = tile.i1[k], a1 = tile.i1[k + 1], a2 = tile.i1[k + 2], a3 = tile.i1[k + 3];
      const uint32_t a4 = tile.i1[k + 4], a5 = tile.i1[k + 5], a6 = tile.i1[k + 6], a7 = tile.i1[k + 7];
      __m512d ax, ay, az;
      if (((a0 ^ a1) | (a2 ^ a3) | (a4 ^ a5) | (a6 ^ a7) | (a0 ^ a2) | (a4 ^ a6) | (a0 ^ a4)) == 0) {
        ax = _mm512_set1_pd(xp1X[a0]);
        ay = _mm512_set1_pd(xp1Y[a0]);
        az = _mm512_set1_pd(xp1Z[a0]);
      } else {
        const __m256i va = _mm256_load_si256((const __m256i*)&tile.i1[k]);
        ax = _mm512_i32gather_pd(va, xp1X, 8);
        ay = _mm512_i32gather_pd(va, xp1Y, 8);
        az = _mm512_i32gather_pd(va, xp1Z, 8);
      }
      const __m256i vb = _mm256_load_si256((const __m256i*)&tile.i2[k]);
      const __m512d dx = _mm512_sub_pd(ax, _mm512_i32gather_pd(vb, xp2X, 8));
      const __m512d dy = _mm512_sub_pd(ay, _mm512_i32gather_pd(vb, xp2Y, 8));
      const __m512d dz = _mm512_sub_pd(az, _mm512_i32gather_pd(vb, xp2Z, 8));
      const __m512d dp2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                        _mm512_mul_pd(dz, dz));
      const __mmask8 inBand = _mm512_cmp_pd_mask(dp2, _mm512_load_pd(&tile.hi2[k]), _CMP_LE_OQ) &
                              _mm512_cmp_pd_mask(dp2, _mm512_load_pd(&tile.lo2[k]), _CMP_GE_OQ);
      if (inBand == 0) continue;
      const __m512d dp = _mm512_sqrt_pd(dp2);
      const __m512d vd = _mm512_abs_pd(_mm512_sub_pd(_mm512_load_pd(&tile.dt[k]), dp));
      vqAcc = _mm512_mask_add_epi64(vqAcc, inBand & _mm512_cmp_pd_mask(vd, v05, _CMP_LT_OQ), vqAcc, vOne);
      vqAcc = _mm512_mask_add_epi64(vqAcc, inBand & _mm512_cmp_pd_mask(vd, v10, _CMP_LT_OQ), vqAcc, vOne);
      vqAcc = _mm512_mask_add_epi64(vqAcc, inBand & _mm512_cmp_pd_mask(vd, v20, _CMP_LT_OQ), vqAcc, vOne);
      vqAcc = _mm512_mask_add_epi64(vqAcc, inBand & _mm512_cmp_pd_mask(vd, v40, _CMP_LT_OQ), vqAcc, vOne);
    }
    alignas(64) uint64_t lanes[8];
    _mm512_store_si512((__m512i*)lanes, vqAcc);
    acc.q += lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
  }
  for (; k < n; ++k) {
    const uint32_t a = tile.i1[k], b = tile.i2[k];
    const double dp2 = distSq3(xp1X[a], xp1Y[a], xp1Z[a], xp2X[b], xp2Y[b], xp2Z[b]);
    if (dp2 > tile.hi2[k] || dp2 < tile.lo2[k]) continue;
    const double dp = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(dp2)));
    const double d = std::fabs(tile.dt[k] - dp);
    acc.q += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
  }
}

__attribute__((target("avx2")))
inline void scoreTileFullAvx2(const PairTile& tile, const double* xp1X, const double* xp1Y, const double* xp1Z,
                              const double* xp2X, const double* xp2Y, const double* xp2Z, LddtAcc& acc) {
  const size_t n = tile.n;
  acc.c += n;
  size_t k = 0;
  if (n >= 4) {
    const __m256d vSign = _mm256_set1_pd(-0.0);
    const __m256d v05 = _mm256_set1_pd(0.5);
    const __m256d v10 = _mm256_set1_pd(1.0);
    const __m256d v20 = _mm256_set1_pd(2.0);
    const __m256d v40 = _mm256_set1_pd(4.0);
    __m256i vqAcc = _mm256_setzero_si256();
    for (; k + 4 <= n; k += 4) {
      const uint32_t a0 = tile.i1[k], a1 = tile.i1[k + 1], a2 = tile.i1[k + 2], a3 = tile.i1[k + 3];
      const uint32_t b0 = tile.i2[k], b1 = tile.i2[k + 1], b2 = tile.i2[k + 2], b3 = tile.i2[k + 3];
      __m256d ax, ay, az;
      if (((a0 ^ a1) | (a2 ^ a3) | (a0 ^ a2)) == 0) {
        ax = _mm256_set1_pd(xp1X[a0]);
        ay = _mm256_set1_pd(xp1Y[a0]);
        az = _mm256_set1_pd(xp1Z[a0]);
      } else {
        ax = _mm256_set_pd(xp1X[a3], xp1X[a2], xp1X[a1], xp1X[a0]);
        ay = _mm256_set_pd(xp1Y[a3], xp1Y[a2], xp1Y[a1], xp1Y[a0]);
        az = _mm256_set_pd(xp1Z[a3], xp1Z[a2], xp1Z[a1], xp1Z[a0]);
      }
      const __m256d dx = _mm256_sub_pd(ax, _mm256_set_pd(xp2X[b3], xp2X[b2], xp2X[b1], xp2X[b0]));
      const __m256d dy = _mm256_sub_pd(ay, _mm256_set_pd(xp2Y[b3], xp2Y[b2], xp2Y[b1], xp2Y[b0]));
      const __m256d dz = _mm256_sub_pd(az, _mm256_set_pd(xp2Z[b3], xp2Z[b2], xp2Z[b1], xp2Z[b0]));
      const __m256d dp2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                        _mm256_mul_pd(dz, dz));
      const __m256d inBand = _mm256_and_pd(_mm256_cmp_pd(dp2, _mm256_load_pd(&tile.hi2[k]), _CMP_LE_OQ),
                                           _mm256_cmp_pd(dp2, _mm256_load_pd(&tile.lo2[k]), _CMP_GE_OQ));
      if (_mm256_movemask_pd(inBand) == 0) continue;
      const __m256d dp = _mm256_sqrt_pd(dp2);
      const __m256d vd = _mm256_andnot_pd(vSign, _mm256_sub_pd(_mm256_load_pd(&tile.dt[k]), dp));
      vqAcc = _mm256_sub_epi64(vqAcc, _mm256_castpd_si256(_mm256_and_pd(inBand, _mm256_cmp_pd(vd, v05, _CMP_LT_OQ))));
      vqAcc = _mm256_sub_epi64(vqAcc, _mm256_castpd_si256(_mm256_and_pd(inBand, _mm256_cmp_pd(vd, v10, _CMP_LT_OQ))));
      vqAcc = _mm256_sub_epi64(vqAcc, _mm256_castpd_si256(_mm256_and_pd(inBand, _mm256_cmp_pd(vd, v20, _CMP_LT_OQ))));
      vqAcc = _mm256_sub_epi64(vqAcc, _mm256_castpd_si256(_mm256_and_pd(inBand, _mm256_cmp_pd(vd, v40, _CMP_LT_OQ))));
    }
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256((__m256i*)lanes, vqAcc);
    acc.q += lanes[0] + lanes[1] + lanes[2] + lanes[3];
  }
  for (; k < n; ++k) {
    const uint32_t a = tile.i1[k], b = tile.i2[k];
    const double dp2 = distSq3(xp1X[a], xp1Y[a], xp1Z[a], xp2X[b], xp2Y[b], xp2Z[b]);
    if (dp2 > tile.hi2[k] || dp2 < tile.lo2[k]) continue;
    const double dp = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(dp2)));
    const double d = std::fabs(tile.dt[k] - dp);
    acc.q += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
  }
}

#if defined(__FMA__)
__attribute__((target("avx512f,fma")))
#elif defined(__AVX512F__) || defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
inline void scorePointVsExtAvx512(double pqx, double pqy, double pqz, const double* rx, const double* ry,
                                  const double* rz, const double* dt, const double* hi2, const double* lo2,
                                  size_t b, size_t e, LddtAcc& acc) {
#if defined(__clang__) && !defined(__FMA__) && !defined(__AVX512F__)
#pragma clang fp contract(off)
#endif
  acc.c += (e - b);
  size_t k = b;
  if (e - b >= 8) {
    const __m512d vqx = _mm512_set1_pd(pqx);
    const __m512d vqy = _mm512_set1_pd(pqy);
    const __m512d vqz = _mm512_set1_pd(pqz);
    const __m512d v05 = _mm512_set1_pd(0.5);
    const __m512d v10 = _mm512_set1_pd(1.0);
    const __m512d v20 = _mm512_set1_pd(2.0);
    const __m512d v40 = _mm512_set1_pd(4.0);
    const __m512i vOne = _mm512_set1_epi64(1);
    __m512i vqAcc = _mm512_setzero_si512();
    for (; k + 8 <= e; k += 8) {
      const __m512d dx = _mm512_sub_pd(_mm512_loadu_pd(rx + k), vqx);
      const __m512d dy = _mm512_sub_pd(_mm512_loadu_pd(ry + k), vqy);
      const __m512d dz = _mm512_sub_pd(_mm512_loadu_pd(rz + k), vqz);
      const __m512d dp2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                        _mm512_mul_pd(dz, dz));
      const __mmask8 inBand = _mm512_cmp_pd_mask(dp2, _mm512_loadu_pd(hi2 + k), _CMP_LE_OQ) &
                              _mm512_cmp_pd_mask(dp2, _mm512_loadu_pd(lo2 + k), _CMP_GE_OQ);
      if (inBand == 0) continue;
      const __m512d dp = _mm512_sqrt_pd(dp2);
      const __m512d vd = _mm512_abs_pd(_mm512_sub_pd(_mm512_loadu_pd(dt + k), dp));
      vqAcc = _mm512_mask_add_epi64(vqAcc, inBand & _mm512_cmp_pd_mask(vd, v05, _CMP_LT_OQ), vqAcc, vOne);
      vqAcc = _mm512_mask_add_epi64(vqAcc, inBand & _mm512_cmp_pd_mask(vd, v10, _CMP_LT_OQ), vqAcc, vOne);
      vqAcc = _mm512_mask_add_epi64(vqAcc, inBand & _mm512_cmp_pd_mask(vd, v20, _CMP_LT_OQ), vqAcc, vOne);
      vqAcc = _mm512_mask_add_epi64(vqAcc, inBand & _mm512_cmp_pd_mask(vd, v40, _CMP_LT_OQ), vqAcc, vOne);
    }
    alignas(64) uint64_t lanes[8];
    _mm512_store_si512((__m512i*)lanes, vqAcc);
    acc.q += lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
  }
  for (; k < e; ++k) {
    const double dp2 = distSq3(rx[k], ry[k], rz[k], pqx, pqy, pqz);
    if (dp2 > hi2[k] || dp2 < lo2[k]) continue;
    const double dp = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(dp2)));
    const double d = std::fabs(dt[k] - dp);
    acc.q += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
  }
}

__attribute__((target("avx2")))
inline void scorePointVsExtAvx2(double pqx, double pqy, double pqz, const double* rx, const double* ry,
                                const double* rz, const double* dt, const double* hi2, const double* lo2,
                                size_t b, size_t e, LddtAcc& acc) {
  acc.c += (e - b);
  size_t k = b;
  if (e - b >= 4) {
    const __m256d vqx = _mm256_set1_pd(pqx);
    const __m256d vqy = _mm256_set1_pd(pqy);
    const __m256d vqz = _mm256_set1_pd(pqz);
    const __m256d vSign = _mm256_set1_pd(-0.0);
    const __m256d v05 = _mm256_set1_pd(0.5);
    const __m256d v10 = _mm256_set1_pd(1.0);
    const __m256d v20 = _mm256_set1_pd(2.0);
    const __m256d v40 = _mm256_set1_pd(4.0);
    __m256i vqAcc = _mm256_setzero_si256();
    for (; k + 4 <= e; k += 4) {
      const __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(rx + k), vqx);
      const __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(ry + k), vqy);
      const __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(rz + k), vqz);
      const __m256d dp2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                        _mm256_mul_pd(dz, dz));
      const __m256d inBand = _mm256_and_pd(_mm256_cmp_pd(dp2, _mm256_loadu_pd(hi2 + k), _CMP_LE_OQ),
                                           _mm256_cmp_pd(dp2, _mm256_loadu_pd(lo2 + k), _CMP_GE_OQ));
      if (_mm256_movemask_pd(inBand) == 0) continue;
      const __m256d dp = _mm256_sqrt_pd(dp2);
      const __m256d vd = _mm256_andnot_pd(vSign, _mm256_sub_pd(_mm256_loadu_pd(dt + k), dp));
      vqAcc = _mm256_sub_epi64(vqAcc, _mm256_castpd_si256(_mm256_and_pd(inBand, _mm256_cmp_pd(vd, v05, _CMP_LT_OQ))));
      vqAcc = _mm256_sub_epi64(vqAcc, _mm256_castpd_si256(_mm256_and_pd(inBand, _mm256_cmp_pd(vd, v10, _CMP_LT_OQ))));
      vqAcc = _mm256_sub_epi64(vqAcc, _mm256_castpd_si256(_mm256_and_pd(inBand, _mm256_cmp_pd(vd, v20, _CMP_LT_OQ))));
      vqAcc = _mm256_sub_epi64(vqAcc, _mm256_castpd_si256(_mm256_and_pd(inBand, _mm256_cmp_pd(vd, v40, _CMP_LT_OQ))));
    }
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256((__m256i*)lanes, vqAcc);
    acc.q += lanes[0] + lanes[1] + lanes[2] + lanes[3];
  }
  for (; k < e; ++k) {
    const double dp2 = distSq3(rx[k], ry[k], rz[k], pqx, pqy, pqz);
    if (dp2 > hi2[k] || dp2 < lo2[k]) continue;
    const double dp = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(dp2)));
    const double d = std::fabs(dt[k] - dp);
    acc.q += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
  }
}

template <class EmitFn>
#if defined(__FMA__)
__attribute__((target("avx512f,fma")))
#elif defined(__AVX512F__) || defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
inline void scanSoARangeAvx512(double ax, double ay, double az, const double* tx, const double* ty, const double* tz,
                               const uint32_t* tId, uint32_t b, uint32_t e, EmitFn&& emit) {
#if defined(__clang__) && !defined(__FMA__) && !defined(__AVX512F__)
#pragma clang fp contract(off)
#endif
  uint32_t j = b;
  if (e - b >= 8) {
    const __m512d vax = _mm512_set1_pd(ax);
    const __m512d vay = _mm512_set1_pd(ay);
    const __m512d vaz = _mm512_set1_pd(az);
    const __m512d vCutSq = _mm512_set1_pd(LDDT_CUTOFF_SQ);
    const __m512d vCut = _mm512_set1_pd(LDDT_CUTOFF);
    for (; j + 8 <= e; j += 8) {
      const __m512d dx = _mm512_sub_pd(vax, _mm512_loadu_pd(tx + j));
      const __m512d dy = _mm512_sub_pd(vay, _mm512_loadu_pd(ty + j));
      const __m512d dz = _mm512_sub_pd(vaz, _mm512_loadu_pd(tz + j));
      const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                       _mm512_mul_pd(dz, dz));
      unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, vCutSq, _CMP_LT_OQ);
      if (mask == 0) continue;
      const __m512d vdt = _mm512_sqrt_pd(d2);
      mask &= (unsigned)_mm512_cmp_pd_mask(vdt, vCut, _CMP_LT_OQ);
      if (mask == 0) continue;
      alignas(64) double dts[8];
      _mm512_store_pd(dts, vdt);
      while (mask) {
        const int lane = __builtin_ctz(mask);
        mask &= mask - 1;
        emit(tId[j + (uint32_t)lane], dts[lane]);
      }
    }
  }
  for (; j < e; ++j) {
    const double d2 = distSq3(ax, ay, az, tx[j], ty[j], tz[j]);
    if (!(d2 < LDDT_CUTOFF_SQ)) continue;
    const double dt = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d2)));
    if (!(dt < LDDT_CUTOFF)) continue;
    emit(tId[j], dt);
  }
}

template <class EmitFn>
__attribute__((target("avx2")))
inline void scanSoARangeAvx2(double ax, double ay, double az, const double* tx, const double* ty, const double* tz,
                             const uint32_t* tId, uint32_t b, uint32_t e, EmitFn&& emit) {
  uint32_t j = b;
  if (e - b >= 4) {
    const __m256d vax = _mm256_set1_pd(ax);
    const __m256d vay = _mm256_set1_pd(ay);
    const __m256d vaz = _mm256_set1_pd(az);
    const __m256d vCutSq = _mm256_set1_pd(LDDT_CUTOFF_SQ);
    const __m256d vCut = _mm256_set1_pd(LDDT_CUTOFF);
    for (; j + 4 <= e; j += 4) {
      const __m256d dx = _mm256_sub_pd(vax, _mm256_loadu_pd(tx + j));
      const __m256d dy = _mm256_sub_pd(vay, _mm256_loadu_pd(ty + j));
      const __m256d dz = _mm256_sub_pd(vaz, _mm256_loadu_pd(tz + j));
      const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                       _mm256_mul_pd(dz, dz));
      int mask = _mm256_movemask_pd(_mm256_cmp_pd(d2, vCutSq, _CMP_LT_OQ));
      if (mask == 0) continue;
      const __m256d vdt = _mm256_sqrt_pd(d2);
      mask &= _mm256_movemask_pd(_mm256_cmp_pd(vdt, vCut, _CMP_LT_OQ));
      if (mask == 0) continue;
      alignas(32) double dts[4];
      _mm256_store_pd(dts, vdt);
      while (mask) {
        const int lane = __builtin_ctz((unsigned)mask);
        mask &= mask - 1;
        emit(tId[j + (uint32_t)lane], dts[lane]);
      }
    }
  }
  for (; j < e; ++j) {
    const double d2 = distSq3(ax, ay, az, tx[j], ty[j], tz[j]);
    if (!(d2 < LDDT_CUTOFF_SQ)) continue;
    const double dt = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d2)));
    if (!(dt < LDDT_CUTOFF)) continue;
    emit(tId[j], dt);
  }
}
#endif

inline void prepareTileBands(PairTile& tile) {
#if defined(B2_HAVE_X86_SIMD_TARGET)
  const int lvl = cpuSimdLevel();
  if (lvl >= 2) { prepareTileBandsAvx512(tile); return; }
  if (lvl == 1) { prepareTileBandsAvx2(tile); return; }
#endif
  // The partial scorer copies both bands even when the full scalar path uses dt.
  tile.prepareBandsScalar(0);
}

inline void scoreTileFull(const PairTile& tile, const double* xp1X, const double* xp1Y, const double* xp1Z,
                          const double* xp2X, const double* xp2Y, const double* xp2Z, LddtAcc& acc) {
#if defined(B2_HAVE_X86_SIMD_TARGET)
  const int lvl = cpuSimdLevel();
  if (lvl >= 2) { scoreTileFullAvx512(tile, xp1X, xp1Y, xp1Z, xp2X, xp2Y, xp2Z, acc); return; }
  if (lvl == 1) { scoreTileFullAvx2(tile, xp1X, xp1Y, xp1Z, xp2X, xp2Y, xp2Z, acc); return; }
#endif
  const size_t n = tile.n;
  acc.c += n;
  uint64_t q = 0;
  for (size_t k = 0; k < n; ) {
    const uint32_t a = tile.i1[k];
    const double ax = xp1X[a], ay = xp1Y[a], az = xp1Z[a];
    size_t end = k + 1;
    while (end < n && tile.i1[end] == a) ++end;
    for (; k + 4 <= end; k += 4) {
      const uint32_t b0 = tile.i2[k], b1 = tile.i2[k + 1], b2 = tile.i2[k + 2], b3 = tile.i2[k + 3];
      const double d0 = std::fabs(tile.dt[k]     - fastSqrt(distSq3(ax, ay, az, xp2X[b0], xp2Y[b0], xp2Z[b0])));
      const double d1 = std::fabs(tile.dt[k + 1] - fastSqrt(distSq3(ax, ay, az, xp2X[b1], xp2Y[b1], xp2Z[b1])));
      const double d2 = std::fabs(tile.dt[k + 2] - fastSqrt(distSq3(ax, ay, az, xp2X[b2], xp2Y[b2], xp2Z[b2])));
      const double d3 = std::fabs(tile.dt[k + 3] - fastSqrt(distSq3(ax, ay, az, xp2X[b3], xp2Y[b3], xp2Z[b3])));
      q += (uint64_t)((d0 < 0.5) + (d0 < 1.0) + (d0 < 2.0) + (d0 < 4.0));
      q += (uint64_t)((d1 < 0.5) + (d1 < 1.0) + (d1 < 2.0) + (d1 < 4.0));
      q += (uint64_t)((d2 < 0.5) + (d2 < 1.0) + (d2 < 2.0) + (d2 < 4.0));
      q += (uint64_t)((d3 < 0.5) + (d3 < 1.0) + (d3 < 2.0) + (d3 < 4.0));
    }
    for (; k < end; ++k) {
      const uint32_t b = tile.i2[k];
      const double d = std::fabs(tile.dt[k] - fastSqrt(distSq3(ax, ay, az, xp2X[b], xp2Y[b], xp2Z[b])));
      q += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
    }
  }
  acc.q += q;
}

inline void scoreTilePartial(const PairTile& tile, const uint8_t* pres1, const uint8_t* pres2,
                             const double* xp1X, const double* xp1Y, const double* xp1Z,
                             const double* xp2X, const double* xp2Y, const double* xp2Z,
                             PairTile& subTile, LddtAcc& acc) {
  subTile.n = 0;
  for (size_t k = 0; k < tile.n; ++k) {
    const uint32_t a = tile.i1[k], b = tile.i2[k];
    if (!(pres1[a] & pres2[b])) continue;
    const size_t w = subTile.n++;
    subTile.i1[w] = a; subTile.i2[w] = b;
    subTile.dt[w] = tile.dt[k]; subTile.hi2[w] = tile.hi2[k]; subTile.lo2[w] = tile.lo2[k];
  }
  if (subTile.n > 0) scoreTileFull(subTile, xp1X, xp1Y, xp1Z, xp2X, xp2Y, xp2Z, acc);
}

inline void scorePointVsExt(double pqx, double pqy, double pqz, const double* rx, const double* ry,
                            const double* rz, const double* dt, const double* hi2, const double* lo2,
                            size_t b, size_t e, LddtAcc& acc) {
#if defined(B2_HAVE_X86_SIMD_TARGET)
  const int lvl = cpuSimdLevel();
  if (lvl >= 2) { scorePointVsExtAvx512(pqx, pqy, pqz, rx, ry, rz, dt, hi2, lo2, b, e, acc); return; }
  if (lvl == 1) { scorePointVsExtAvx2(pqx, pqy, pqz, rx, ry, rz, dt, hi2, lo2, b, e, acc); return; }
#endif
  (void)hi2; (void)lo2;
  acc.c += (e - b);
  uint64_t q = 0;
  size_t k = b;
  for (; k + 4 <= e; k += 4) {
    const double d0 = std::fabs(dt[k]     - fastSqrt(distSq3(rx[k],     ry[k],     rz[k],     pqx, pqy, pqz)));
    const double d1 = std::fabs(dt[k + 1] - fastSqrt(distSq3(rx[k + 1], ry[k + 1], rz[k + 1], pqx, pqy, pqz)));
    const double d2 = std::fabs(dt[k + 2] - fastSqrt(distSq3(rx[k + 2], ry[k + 2], rz[k + 2], pqx, pqy, pqz)));
    const double d3 = std::fabs(dt[k + 3] - fastSqrt(distSq3(rx[k + 3], ry[k + 3], rz[k + 3], pqx, pqy, pqz)));
    q += (uint64_t)((d0 < 0.5) + (d0 < 1.0) + (d0 < 2.0) + (d0 < 4.0));
    q += (uint64_t)((d1 < 0.5) + (d1 < 1.0) + (d1 < 2.0) + (d1 < 4.0));
    q += (uint64_t)((d2 < 0.5) + (d2 < 1.0) + (d2 < 2.0) + (d2 < 4.0));
    q += (uint64_t)((d3 < 0.5) + (d3 < 1.0) + (d3 < 2.0) + (d3 < 4.0));
  }
  for (; k < e; ++k) {
    const double d = std::fabs(dt[k] - fastSqrt(distSq3(rx[k], ry[k], rz[k], pqx, pqy, pqz)));
    q += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
  }
  acc.q += q;
}

template <class EmitFn>
inline void scanSoARange(double ax, double ay, double az, const double* tx, const double* ty, const double* tz,
                         const uint32_t* tId, uint32_t b, uint32_t e, EmitFn&& emit) {
  if (b >= e) return;
#if defined(B2_HAVE_X86_SIMD_TARGET)
  const int lvl = cpuSimdLevel();
  if (lvl >= 2) { scanSoARangeAvx512(ax, ay, az, tx, ty, tz, tId, b, e, std::forward<EmitFn>(emit)); return; }
  if (lvl == 1) { scanSoARangeAvx2(ax, ay, az, tx, ty, tz, tId, b, e, std::forward<EmitFn>(emit)); return; }
#endif
  for (uint32_t j = b; j < e; ++j) {
    const double d2 = distSq3(ax, ay, az, tx[j], ty[j], tz[j]);
    if (!(d2 < LDDT_CUTOFF_SQ)) continue;
    const double dt = fastSqrt(d2);
    if (!(dt < LDDT_CUTOFF)) continue;
    emit(tId[j], dt);
  }
}

enum class GridMode : uint8_t { Empty = 0, Dense3D = 1, HashCSR = 2 };

struct CellKey {
  int64_t x = 0, y = 0, z = 0;
};

struct ActiveDenseCell {
  uint32_t cid = 0;
  int32_t ix = 0, iy = 0, iz = 0;
};

struct SpatialGrid {
  GridMode mode = GridMode::Empty;
  int radius = 1;
  double cellSize = COARSE_CELL_SIZE;
  double invCellSize = 1.0 / COARSE_CELL_SIZE;
  double minX = 0, minY = 0, minZ = 0;
  int64_t nx = 0, ny = 0, nz = 0;
  std::vector<uint32_t> cellOffset;
  std::vector<ActiveDenseCell> activeDense;
  std::vector<double> cx, cy, cz;
  std::vector<uint32_t> cId;
  std::vector<double> ex, ey, ez;
  std::vector<uint32_t> eId;
  std::vector<CellKey> hashKeys;
  std::vector<uint32_t> hashCellId;
  std::vector<CellKey> cellCoords;
  size_t hashMask = 0;
  std::vector<int32_t> itemCell;
  std::vector<uint32_t> itemGridPos;

  void clear() {
    mode = GridMode::Empty;
    radius = 1;
    nx = ny = nz = 0;
    cellOffset.clear();
    activeDense.clear();
    cx.clear(); cy.clear(); cz.clear(); cId.clear();
    ex.clear(); ey.clear(); ez.clear(); eId.clear();
    hashKeys.clear();
    hashCellId.clear();
    cellCoords.clear();
    hashMask = 0;
    itemCell.clear();
    itemGridPos.clear();
  }

  static bool fitsDense(double loX, double hiX, double loY, double hiY, double loZ, double hiZ, double invH,
                        int64_t& dnx, int64_t& dny, int64_t& dnz) {
    const double spanX = (hiX - loX) * invH;
    const double spanY = (hiY - loY) * invH;
    const double spanZ = (hiZ - loZ) * invH;
    if (!(spanX < (double)MAX_DENSE_CELLS && spanY < (double)MAX_DENSE_CELLS && spanZ < (double)MAX_DENSE_CELLS)) {
      return false;
    }
    dnx = (int64_t)std::floor(spanX) + 1;
    dny = (int64_t)std::floor(spanY) + 1;
    dnz = (int64_t)std::floor(spanZ) + 1;
    return dnx > 0 && dny > 0 && dnz > 0 && dnx <= MAX_DENSE_CELLS && dny <= MAX_DENSE_CELLS &&
           dnz <= MAX_DENSE_CELLS && dnx * dny <= MAX_DENSE_CELLS && dnx * dny * dnz <= MAX_DENSE_CELLS;
  }

  void buildTruth(const std::vector<TruthAtom>& atoms) {
    clear();
    const size_t nItems = atoms.size();
    if (nItems == 0) return;

    double loX = 0, hiX = 0, loY = 0, hiY = 0, loZ = 0, hiZ = 0;
    size_t nGrid = 0;
    for (size_t i = 0; i < nItems; ++i) {
      const TruthAtom& a = atoms[i];
      if (std::fabs(a.x) >= COORD_GRID_LIMIT || std::fabs(a.y) >= COORD_GRID_LIMIT ||
          std::fabs(a.z) >= COORD_GRID_LIMIT) {
        ex.push_back(a.x); ey.push_back(a.y); ez.push_back(a.z); eId.push_back(a.inChain);
        continue;
      }
      if (nGrid == 0) {
        loX = hiX = a.x; loY = hiY = a.y; loZ = hiZ = a.z;
      } else {
        if (a.x < loX) loX = a.x; else if (a.x > hiX) hiX = a.x;
        if (a.y < loY) loY = a.y; else if (a.y > hiY) hiY = a.y;
        if (a.z < loZ) loZ = a.z; else if (a.z > hiZ) hiZ = a.z;
      }
      ++nGrid;
    }
    if (nGrid == 0) return;

    int64_t dnx = 0, dny = 0, dnz = 0;
    bool useDense = false;
    if (nGrid >= STAGE1_FINE_MIN_ATOMS &&
        fitsDense(loX, hiX, loY, hiY, loZ, hiZ, 1.0 / FINE_CELL_SIZE, dnx, dny, dnz)) {
      useDense = true;
      radius = 2;
      cellSize = FINE_CELL_SIZE;
      invCellSize = 1.0 / FINE_CELL_SIZE;
    } else if (fitsDense(loX, hiX, loY, hiY, loZ, hiZ, 1.0 / COARSE_CELL_SIZE, dnx, dny, dnz)) {
      useDense = true;
      radius = 1;
      cellSize = COARSE_CELL_SIZE;
      invCellSize = 1.0 / COARSE_CELL_SIZE;
    }

    std::vector<int32_t> tmpCell(nItems, -1);
    if (useDense) {
      mode = GridMode::Dense3D;
      minX = loX; minY = loY; minZ = loZ;
      nx = dnx; ny = dny; nz = dnz;
      const size_t nCells = (size_t)(nx * ny * nz);
      cellOffset.assign(nCells + 1, 0);
      for (size_t i = 0; i < nItems; ++i) {
        const TruthAtom& a = atoms[i];
        if (std::fabs(a.x) >= COORD_GRID_LIMIT || std::fabs(a.y) >= COORD_GRID_LIMIT ||
            std::fabs(a.z) >= COORD_GRID_LIMIT) continue;
        int64_t ix = (int64_t)std::floor((a.x - minX) * invCellSize);
        int64_t iy = (int64_t)std::floor((a.y - minY) * invCellSize);
        int64_t iz = (int64_t)std::floor((a.z - minZ) * invCellSize);
        if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
        if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
        if (iz < 0) iz = 0; else if (iz >= nz) iz = nz - 1;
        const uint32_t cid = (uint32_t)(((ix * ny) + iy) * nz + iz);
        tmpCell[i] = (int32_t)cid;
        ++cellOffset[cid + 1];
      }
      activeDense.reserve(std::min(nCells, nGrid));
      for (int64_t ix = 0; ix < nx; ++ix) {
        for (int64_t iy = 0; iy < ny; ++iy) {
          const int64_t xyBase = (ix * ny + iy) * nz;
          for (int64_t iz = 0; iz < nz; ++iz) {
            const uint32_t cid = (uint32_t)(xyBase + iz);
            const uint32_t cnt = cellOffset[cid + 1];
            cellOffset[cid + 1] += cellOffset[cid];
            if (cnt > 0) activeDense.push_back({cid, (int32_t)ix, (int32_t)iy, (int32_t)iz});
          }
        }
      }
      cx.resize(nGrid); cy.resize(nGrid); cz.resize(nGrid); cId.resize(nGrid);
      std::vector<uint32_t> cursor(cellOffset.begin(), cellOffset.begin() + (ptrdiff_t)nCells);
      for (size_t i = 0; i < nItems; ++i) {
        const int32_t cid = tmpCell[i];
        if (cid >= 0) {
          const uint32_t pos = cursor[(size_t)cid]++;
          cx[pos] = atoms[i].x; cy[pos] = atoms[i].y; cz[pos] = atoms[i].z; cId[pos] = atoms[i].inChain;
        }
      }
      return;
    }

    mode = GridMode::HashCSR;
    radius = 1;
    cellSize = COARSE_CELL_SIZE;
    invCellSize = 1.0 / COARSE_CELL_SIZE;
    const size_t cap = nextPow2(std::max<size_t>(16, nGrid * 2));
    hashMask = cap - 1;
    hashKeys.resize(cap);
    hashCellId.assign(cap, UINT32_MAX);
    std::vector<uint32_t> counts;
    counts.reserve(nGrid);
    cellCoords.reserve(nGrid);
    for (size_t i = 0; i < nItems; ++i) {
      const TruthAtom& a = atoms[i];
      if (std::fabs(a.x) >= COORD_GRID_LIMIT || std::fabs(a.y) >= COORD_GRID_LIMIT ||
          std::fabs(a.z) >= COORD_GRID_LIMIT) continue;
      const int64_t ix = (int64_t)std::floor(a.x * invCellSize);
      const int64_t iy = (int64_t)std::floor(a.y * invCellSize);
      const int64_t iz = (int64_t)std::floor(a.z * invCellSize);
      size_t slot = (size_t)hashCellKey(ix, iy, iz) & hashMask;
      uint32_t cid = UINT32_MAX;
      for (;;) {
        const uint32_t cur = hashCellId[slot];
        if (cur == UINT32_MAX) {
          cid = (uint32_t)counts.size();
          hashKeys[slot] = {ix, iy, iz};
          hashCellId[slot] = cid;
          counts.push_back(1);
          cellCoords.push_back({ix, iy, iz});
          break;
        }
        if (hashKeys[slot].x == ix && hashKeys[slot].y == iy && hashKeys[slot].z == iz) {
          cid = cur;
          ++counts[cid];
          break;
        }
        slot = (slot + 1) & hashMask;
      }
      tmpCell[i] = (int32_t)cid;
    }
    const size_t nCells = counts.size();
    cellOffset.assign(nCells + 1, 0);
    for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] = cellOffset[c] + counts[c];
    cx.resize(nGrid); cy.resize(nGrid); cz.resize(nGrid); cId.resize(nGrid);
    std::vector<uint32_t> cursor(cellOffset.begin(), cellOffset.begin() + (ptrdiff_t)nCells);
    for (size_t i = 0; i < nItems; ++i) {
      const int32_t cid = tmpCell[i];
      if (cid >= 0) {
        const uint32_t pos = cursor[(size_t)cid]++;
        cx[pos] = atoms[i].x; cy[pos] = atoms[i].y; cz[pos] = atoms[i].z; cId[pos] = atoms[i].inChain;
      }
    }
  }

  void buildStage2(size_t nItems, const double* xt, const double* gm) {
    clear();
    itemCell.assign(nItems, -1);
    itemGridPos.assign(nItems, UINT32_MAX);
    if (nItems == 0) return;

    double loX = 0, hiX = 0, loY = 0, hiY = 0, loZ = 0, hiZ = 0;
    size_t nGrid = 0;
    for (size_t i = 0; i < nItems; ++i) {
      if (!(gm[i] > 0)) continue;
      const double x = xt[i * 3 + 0], y = xt[i * 3 + 1], z = xt[i * 3 + 2];
      if (!isFiniteCoord(x, y, z)) continue;
      if (std::fabs(x) >= COORD_GRID_LIMIT || std::fabs(y) >= COORD_GRID_LIMIT || std::fabs(z) >= COORD_GRID_LIMIT) {
        eId.push_back((uint32_t)i);
        itemCell[i] = -3;
        continue;
      }
      if (nGrid == 0) {
        loX = hiX = x; loY = hiY = y; loZ = hiZ = z;
      } else {
        if (x < loX) loX = x; else if (x > hiX) hiX = x;
        if (y < loY) loY = y; else if (y > hiY) hiY = y;
        if (z < loZ) loZ = z; else if (z > hiZ) hiZ = z;
      }
      ++nGrid;
    }
    if (nGrid == 0) return;

    int64_t dnx = 0, dny = 0, dnz = 0;
    bool useDense = false;
    if (fitsDense(loX, hiX, loY, hiY, loZ, hiZ, 1.0 / FINE_CELL_SIZE, dnx, dny, dnz)) {
      useDense = true;
      radius = 2;
      cellSize = FINE_CELL_SIZE;
      invCellSize = 1.0 / FINE_CELL_SIZE;
    } else if (fitsDense(loX, hiX, loY, hiY, loZ, hiZ, 1.0 / COARSE_CELL_SIZE, dnx, dny, dnz)) {
      useDense = true;
      radius = 1;
      cellSize = COARSE_CELL_SIZE;
      invCellSize = 1.0 / COARSE_CELL_SIZE;
    }

    if (useDense) {
      mode = GridMode::Dense3D;
      minX = loX; minY = loY; minZ = loZ;
      nx = dnx; ny = dny; nz = dnz;
      const size_t nCells = (size_t)(nx * ny * nz);
      cellOffset.assign(nCells + 1, 0);
      for (size_t i = 0; i < nItems; ++i) {
        if (itemCell[i] == -3 || !(gm[i] > 0)) continue;
        const double x = xt[i * 3 + 0], y = xt[i * 3 + 1], z = xt[i * 3 + 2];
        if (!isGridCoord(x, y, z)) continue;
        int64_t ix = (int64_t)std::floor((x - minX) * invCellSize);
        int64_t iy = (int64_t)std::floor((y - minY) * invCellSize);
        int64_t iz = (int64_t)std::floor((z - minZ) * invCellSize);
        if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
        if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
        if (iz < 0) iz = 0; else if (iz >= nz) iz = nz - 1;
        const uint32_t cid = (uint32_t)(((ix * ny) + iy) * nz + iz);
        itemCell[i] = (int32_t)cid;
        ++cellOffset[cid + 1];
      }
      for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] += cellOffset[c];
      cx.resize(nGrid); cy.resize(nGrid); cz.resize(nGrid); cId.resize(nGrid);
      std::vector<uint32_t> cursor(cellOffset.begin(), cellOffset.begin() + (ptrdiff_t)nCells);
      for (size_t i = 0; i < nItems; ++i) {
        const int32_t cid = itemCell[i];
        if (cid >= 0) {
          const uint32_t pos = cursor[(size_t)cid]++;
          cx[pos] = xt[i * 3 + 0]; cy[pos] = xt[i * 3 + 1]; cz[pos] = xt[i * 3 + 2];
          cId[pos] = (uint32_t)i;
          itemGridPos[i] = pos;
        }
      }
      return;
    }

    mode = GridMode::HashCSR;
    radius = 1;
    cellSize = COARSE_CELL_SIZE;
    invCellSize = 1.0 / COARSE_CELL_SIZE;
    const size_t cap = nextPow2(std::max<size_t>(16, nGrid * 2));
    hashMask = cap - 1;
    hashKeys.resize(cap);
    hashCellId.assign(cap, UINT32_MAX);
    std::vector<uint32_t> counts;
    counts.reserve(nGrid);
    cellCoords.reserve(nGrid);
    for (size_t i = 0; i < nItems; ++i) {
      if (itemCell[i] == -3 || !(gm[i] > 0)) continue;
      const double x = xt[i * 3 + 0], y = xt[i * 3 + 1], z = xt[i * 3 + 2];
      if (!isGridCoord(x, y, z)) continue;
      const int64_t ix = (int64_t)std::floor(x * invCellSize);
      const int64_t iy = (int64_t)std::floor(y * invCellSize);
      const int64_t iz = (int64_t)std::floor(z * invCellSize);
      size_t slot = (size_t)hashCellKey(ix, iy, iz) & hashMask;
      uint32_t cid = UINT32_MAX;
      for (;;) {
        const uint32_t cur = hashCellId[slot];
        if (cur == UINT32_MAX) {
          cid = (uint32_t)counts.size();
          hashKeys[slot] = {ix, iy, iz};
          hashCellId[slot] = cid;
          counts.push_back(1);
          cellCoords.push_back({ix, iy, iz});
          break;
        }
        if (hashKeys[slot].x == ix && hashKeys[slot].y == iy && hashKeys[slot].z == iz) {
          cid = cur;
          ++counts[cid];
          break;
        }
        slot = (slot + 1) & hashMask;
      }
      itemCell[i] = (int32_t)cid;
    }
    const size_t nCells = counts.size();
    cellOffset.assign(nCells + 1, 0);
    for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] = cellOffset[c] + counts[c];
    cx.resize(nGrid); cy.resize(nGrid); cz.resize(nGrid); cId.resize(nGrid);
    std::vector<uint32_t> cursor(cellOffset.begin(), cellOffset.begin() + (ptrdiff_t)nCells);
    for (size_t i = 0; i < nItems; ++i) {
      const int32_t cid = itemCell[i];
      if (cid >= 0) {
        const uint32_t pos = cursor[(size_t)cid]++;
        cx[pos] = xt[i * 3 + 0]; cy[pos] = xt[i * 3 + 1]; cz[pos] = xt[i * 3 + 2];
        cId[pos] = (uint32_t)i;
        itemGridPos[i] = pos;
      }
    }
  }

  inline int32_t findCell(double x, double y, double z) const {
    if (mode == GridMode::Empty) return -1;
    if (mode == GridMode::Dense3D) {
      const int64_t ix = (int64_t)std::floor((x - minX) * invCellSize);
      const int64_t iy = (int64_t)std::floor((y - minY) * invCellSize);
      const int64_t iz = (int64_t)std::floor((z - minZ) * invCellSize);
      if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) return -1;
      return (int32_t)(((ix * ny) + iy) * nz + iz);
    }
    const int64_t ix = (int64_t)std::floor(x * invCellSize);
    const int64_t iy = (int64_t)std::floor(y * invCellSize);
    const int64_t iz = (int64_t)std::floor(z * invCellSize);
    return lookupHashCell(ix, iy, iz);
  }

  inline int32_t lookupHashCell(int64_t ix, int64_t iy, int64_t iz) const {
    size_t slot = (size_t)hashCellKey(ix, iy, iz) & hashMask;
    for (;;) {
      const uint32_t cur = hashCellId[slot];
      if (cur == UINT32_MAX) return -1;
      if (hashKeys[slot].x == ix && hashKeys[slot].y == iy && hashKeys[slot].z == iz) return (int32_t)cur;
      slot = (slot + 1) & hashMask;
    }
  }

  inline size_t activeCellCount() const {
    if (mode == GridMode::Dense3D) return activeDense.size();
    if (mode == GridMode::HashCSR) return cellCoords.size();
    return 0;
  }

  template <class Fn>
  inline void forEachNeighborSlice(double x, double y, double z, Fn&& fn) const {
    if (mode == GridMode::Empty) return;
    if (mode == GridMode::Dense3D) {
      const int64_t cx0 = (int64_t)std::floor((x - minX) * invCellSize);
      const int64_t cy0 = (int64_t)std::floor((y - minY) * invCellSize);
      const int64_t cz0 = (int64_t)std::floor((z - minZ) * invCellSize);
      const int64_t r = radius;
      const int64_t x0 = std::max<int64_t>(0, cx0 - r), x1 = std::min<int64_t>(nx - 1, cx0 + r);
      const int64_t y0 = std::max<int64_t>(0, cy0 - r), y1 = std::min<int64_t>(ny - 1, cy0 + r);
      const int64_t z0 = std::max<int64_t>(0, cz0 - r), z1 = std::min<int64_t>(nz - 1, cz0 + r);
      if (x0 > x1 || y0 > y1 || z0 > z1) return;
      const double h = cellSize;
      for (int64_t ix = x0; ix <= x1; ++ix) {
        const double xLo = minX + (double)ix * h, xHi = xLo + h;
        const double dx = (x < xLo) ? (xLo - x) : ((x > xHi) ? (x - xHi) : 0.0);
        const double dx2 = dx * dx;
        if (dx2 > CUT_PAD_SQ) continue;
        const int64_t xBase = ix * ny;
        for (int64_t iy = y0; iy <= y1; ++iy) {
          const double yLo = minY + (double)iy * h, yHi = yLo + h;
          const double dy = (y < yLo) ? (yLo - y) : ((y > yHi) ? (y - yHi) : 0.0);
          if (dx2 + dy * dy > CUT_PAD_SQ) continue;
          const int64_t xyBase = (xBase + iy) * nz;
          const uint32_t b = cellOffset[(size_t)(xyBase + z0)];
          const uint32_t e = cellOffset[(size_t)(xyBase + z1 + 1)];
          if (b < e) fn(b, e);
        }
      }
      return;
    }
    const int64_t cx0 = (int64_t)std::floor(x * invCellSize);
    const int64_t cy0 = (int64_t)std::floor(y * invCellSize);
    const int64_t cz0 = (int64_t)std::floor(z * invCellSize);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const int32_t cid = lookupHashCell(cx0 + dx, cy0 + dy, cz0 + dz);
          if (cid >= 0) {
            const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
            if (b < e) fn(b, e);
          }
        }
  }
};

// Enumerate unordered intra-chain pairs in active-cell subrange [ac0, ac1) (+ extreme atoms if includeExtreme).
template <class EmitFn>
inline void forEachIntraTruthRange(const SpatialGrid& grid, size_t ac0, size_t ac1, bool includeExtreme,
                                   EmitFn&& emit) {
  const double* tx = grid.cx.data();
  const double* ty = grid.cy.data();
  const double* tz = grid.cz.data();
  const uint32_t* tId = grid.cId.data();

  auto pairRange = [&](uint32_t b1, uint32_t e1, uint32_t b2, uint32_t e2) {
    if (b2 >= e2) return;
    for (uint32_t i = b1; i < e1; ++i) {
      const uint32_t idA = tId[i];
      scanSoARange(tx[i], ty[i], tz[i], tx, ty, tz, tId, b2, e2,
                   [&](uint32_t idB, double dt) { emit(idA, idB, dt); });
    }
  };

  if (grid.mode == GridMode::Dense3D) {
    const int64_t nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const int64_t r = grid.radius;
    for (size_t ai = ac0; ai < ac1; ++ai) {
      const ActiveDenseCell ac = grid.activeDense[ai];
      const uint32_t cid = ac.cid;
      const int64_t ix = ac.ix, iy = ac.iy, iz = ac.iz;
      const uint32_t b1 = grid.cellOffset[cid], e1 = grid.cellOffset[cid + 1];
      for (uint32_t i = b1; i < e1; ++i) {
        const uint32_t idA = tId[i];
        scanSoARange(tx[i], ty[i], tz[i], tx, ty, tz, tId, i + 1, e1,
                     [&](uint32_t idB, double dt) { emit(idA, idB, dt); });
      }
      const int64_t zFwd = std::min<int64_t>(nz - 1, iz + r);
      if (iz < zFwd) {
        pairRange(b1, e1, grid.cellOffset[cid + 1], grid.cellOffset[(size_t)(cid + (zFwd - iz) + 1)]);
      }
      const int64_t z0 = std::max<int64_t>(0, iz - r), z1 = zFwd;
      const int64_t yMax = std::min<int64_t>(ny - 1, iy + r);
      for (int64_t jy = iy + 1; jy <= yMax; ++jy) {
        const int64_t nb = (ix * ny + jy) * nz;
        pairRange(b1, e1, grid.cellOffset[(size_t)(nb + z0)], grid.cellOffset[(size_t)(nb + z1 + 1)]);
      }
      const int64_t y0 = std::max<int64_t>(0, iy - r), y1 = yMax;
      const int64_t xMax = std::min<int64_t>(nx - 1, ix + r);
      for (int64_t jx = ix + 1; jx <= xMax; ++jx) {
        for (int64_t jy = y0; jy <= y1; ++jy) {
          const int64_t nb = (jx * ny + jy) * nz;
          pairRange(b1, e1, grid.cellOffset[(size_t)(nb + z0)], grid.cellOffset[(size_t)(nb + z1 + 1)]);
        }
      }
    }
  } else if (grid.mode == GridMode::HashCSR) {
    static constexpr int64_t FWD[13][3] = {
        {0, 0, 1}, {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
        {1, -1, -1}, {1, -1, 0}, {1, -1, 1}, {1, 0, -1}, {1, 0, 0}, {1, 0, 1},
        {1, 1, -1}, {1, 1, 0}, {1, 1, 1}};
    for (size_t c = ac0; c < ac1; ++c) {
      const uint32_t b1 = grid.cellOffset[c], e1 = grid.cellOffset[c + 1];
      for (uint32_t i = b1; i < e1; ++i) {
        const uint32_t idA = tId[i];
        scanSoARange(tx[i], ty[i], tz[i], tx, ty, tz, tId, i + 1, e1,
                     [&](uint32_t idB, double dt) { emit(idA, idB, dt); });
      }
      const CellKey ck = grid.cellCoords[c];
      for (int o = 0; o < 13; ++o) {
        const int32_t ncId = grid.lookupHashCell(ck.x + FWD[o][0], ck.y + FWD[o][1], ck.z + FWD[o][2]);
        if (ncId >= 0) pairRange(b1, e1, grid.cellOffset[(size_t)ncId], grid.cellOffset[(size_t)ncId + 1]);
      }
    }
  }

  if (!includeExtreme || grid.eId.empty()) return;
  const size_t nExt = grid.eId.size();
  const uint32_t nNorm = (uint32_t)grid.cId.size();
  for (size_t ei = 0; ei < nExt; ++ei) {
    const uint32_t idA = grid.eId[ei];
    const double ax = grid.ex[ei], ay = grid.ey[ei], az = grid.ez[ei];
    scanSoARange(ax, ay, az, tx, ty, tz, tId, 0, nNorm,
                 [&](uint32_t idB, double dt) { emit(idA, idB, dt); });
    scanSoARange(ax, ay, az, grid.ex.data(), grid.ey.data(), grid.ez.data(), grid.eId.data(),
                 (uint32_t)(ei + 1), (uint32_t)nExt,
                 [&](uint32_t idB, double dt) { emit(idA, idB, dt); });
  }
}

// Enumerate inter-chain pairs (a in A, b in B) for pre-culled query indices qList[i0..i1) (+ extreme if includeExtreme).
template <class EmitFn>
inline void forEachInterTruthCulled(const SpatialGrid& gridA, const SpatialGrid& gridB, const uint32_t* qList,
                                    size_t i0, size_t i1, bool includeExtreme, EmitFn&& emit) {
  const size_t nA = gridA.cId.size() + gridA.eId.size();
  const size_t nB = gridB.cId.size() + gridB.eId.size();
  if (nA == 0 || nB == 0) return;
  const bool queryA = nA <= nB;
  const SpatialGrid& qGrid = queryA ? gridA : gridB;
  const SpatialGrid& tGrid = queryA ? gridB : gridA;

  const double* tx = tGrid.cx.data();
  const double* ty = tGrid.cy.data();
  const double* tz = tGrid.cz.data();
  const uint32_t* tId = tGrid.cId.data();
  const uint32_t nTExt = (uint32_t)tGrid.eId.size();

  for (size_t li = i0; li < i1; ++li) {
    const uint32_t qi = qList[li];
    const double qx = qGrid.cx[qi], qy = qGrid.cy[qi], qz = qGrid.cz[qi];
    const uint32_t qId = qGrid.cId[qi];
    tGrid.forEachNeighborSlice(qx, qy, qz, [&](uint32_t b, uint32_t e) {
      scanSoARange(qx, qy, qz, tx, ty, tz, tId, b, e, [&](uint32_t tid, double dt) {
        if (queryA) emit(qId, tid, dt);
        else emit(tid, qId, dt);
      });
    });
    if (nTExt > 0) {
      scanSoARange(qx, qy, qz, tGrid.ex.data(), tGrid.ey.data(), tGrid.ez.data(), tGrid.eId.data(), 0, nTExt,
                   [&](uint32_t tid, double dt) {
                     if (queryA) emit(qId, tid, dt);
                     else emit(tid, qId, dt);
                   });
    }
  }

  if (!includeExtreme || qGrid.eId.empty()) return;
  const size_t nQExt = qGrid.eId.size();
  const uint32_t nTNorm = (uint32_t)tGrid.cId.size();
  for (size_t qi = 0; qi < nQExt; ++qi) {
    const double qx = qGrid.ex[qi], qy = qGrid.ey[qi], qz = qGrid.ez[qi];
    const uint32_t qId = qGrid.eId[qi];
    scanSoARange(qx, qy, qz, tx, ty, tz, tId, 0, nTNorm, [&](uint32_t tid, double dt) {
      if (queryA) emit(qId, tid, dt);
      else emit(tid, qId, dt);
    });
    if (nTExt > 0) {
      scanSoARange(qx, qy, qz, tGrid.ex.data(), tGrid.ey.data(), tGrid.ez.data(), tGrid.eId.data(), 0, nTExt,
                   [&](uint32_t tid, double dt) {
                     if (queryA) emit(qId, tid, dt);
                     else emit(tid, qId, dt);
                   });
    }
  }
}

// Fast standard residue symmetry classifier (matches Boltz-2 const.ref_symmetries).
inline int classifyStandardSym(const std::string& s) {
  switch (s.size()) {
    case 1: {
      const char c = s[0];
      return (c == 'A' || c == 'G' || c == 'C' || c == 'U') ? 4 : 0;
    }
    case 2: {
      if (s[0] != 'D') return 0;
      const char c = s[1];
      return (c == 'A' || c == 'G' || c == 'C' || c == 'T') ? 4 : 0;
    }
    case 3: {
      if (s == "ASP") return 1;
      if (s == "GLU") return 2;
      if (s == "PHE" || s == "TYR") return 3;
      return 0;
    }
    default:
      return 0;
  }
}

}  // namespace detail

struct SymReport { int combos = 0, chosen = -1; double lddt = -1; int atomSwaps = 0; };

// two sums over rows [0, n) on fixed parts, each part's added in order (the same sums on any machine)
template <class F> inline std::pair<double, double> sums2(size_t n, const F& f) {
  const int T = (int)std::min<size_t>(of3::LOSS_THREADS, std::max<size_t>(n, 1));
  std::vector<std::pair<double, double>> part(T, {0, 0});
  std::vector<std::thread> th;
  for (int t = 1; t < T; ++t) th.emplace_back([&, t] { part[t] = f(n * t / T, n * (t + 1) / T); });
  part[0] = f(0, n / T);
  for (auto& h : th) h.join();
  std::pair<double, double> s{0, 0};
  for (auto& p : part) { s.first += p.first; s.second += p.second; }
  return s;
}
// one lDDT term (lddt_dist): counted where the true distance is under 15
inline void lddtTerm(double dp, double dt, double& s, double& c) {
  if (!(dt < 15)) return;
  const double d = std::fabs(dt - dp);
  s += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); c += 1;
}
inline double dist3(const std::vector<double>& x, size_t a, size_t b) {
  double d2 = 0; for (int k = 0; k < 3; ++k) { const double e = x[a * 3 + k] - x[b * 3 + k]; d2 += e * e; } return std::sqrt(d2);
}

// P: the chain-cropped entry (of3perm.h's); keep: the crop's tokens in P; xp: the sample in the crop's dense layout;
// standard[k]: crop token k's residue name for a standard residue (the twenty, UNK, A G C U N, DA DG DC DT DN), "" for a
// ligand or a modified residue - a standard one swaps only by the table (and most have nothing to swap), the others by
// their perms.txt alternatives. Writes the truth in the crop's dense layout.
inline SymReport symmetryTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                               const std::vector<std::string>& standard, std::mt19937_64& gen,
                               std::vector<double>& xtOut, std::vector<double>& gmOut) {
  SymReport rep;
  const int D = P.dense, m = (int)keep.size();
  const int nTok = P.n > 0 ? P.n : 0;

  // Flat CSR of chains in P's order and each chain's existing atom slots (matching Boltz-2's atom_idx + offset).
  std::vector<int> chainOf((size_t)nTok);
  std::vector<uint32_t> tokInChainBase((size_t)nTok, 0);
  std::vector<int> ent;
  std::vector<uint32_t> chainSlotOff;
  std::vector<size_t> flatChainSlots;
  ent.reserve(32);
  chainSlotOff.reserve(33);
  if (D > 0 && nTok > 0) flatChainSlots.reserve((size_t)nTok * (size_t)std::min(D, 8));

  for (int t = 0; t < nTok; ++t) {
    if (t == 0 || P.asym[t] != P.asym[t - 1]) {
      chainSlotOff.push_back((uint32_t)flatChainSlots.size());
      ent.push_back(P.ent[t]);
    }
    chainOf[t] = (int)ent.size() - 1;
    tokInChainBase[t] = (uint32_t)flatChainSlots.size() - chainSlotOff.back();
    const size_t base = (size_t)t * (size_t)D;
    for (int s = 0; s < D; ++s) {
      const size_t slot = base + (size_t)s;
      if (!P.name[slot].empty()) flatChainSlots.push_back(slot);
    }
  }
  chainSlotOff.push_back((uint32_t)flatChainSlots.size());
  const int nc = (int)ent.size();
  auto chainAtomCount = [&](int c) -> uint32_t { return chainSlotOff[(size_t)c + 1] - chainSlotOff[(size_t)c]; };
  auto chainSlotAt = [&](int c, size_t inChain) -> size_t {
    return flatChainSlots[(size_t)chainSlotOff[(size_t)c] + inChain];
  };

  // The crop's atoms in crop order: crop dense slot, chain index, flat index within chain, dense slot offset.
  struct At { size_t slot; int chain; uint32_t inChain; int s; };
  std::vector<At> atoms;
  if (D > 0 && m > 0) atoms.reserve((size_t)m * (size_t)std::min(D, 8));
  std::vector<char> inCrop((size_t)nc, 0);
  std::vector<size_t> tokenStart((size_t)m + 1, 0);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k], c = chainOf[t];
    inCrop[c] = 1;
    tokenStart[k] = atoms.size();
    uint32_t ic = tokInChainBase[t];
    const size_t tBase = (size_t)t * (size_t)D;
    const size_t kBase = (size_t)k * (size_t)D;
    for (int s = 0; s < D; ++s) {
      if (!P.name[tBase + (size_t)s].empty()) atoms.push_back({kBase + (size_t)s, c, ic++, s});
    }
  }
  tokenStart[m] = atoms.size();
  const size_t A = atoms.size();

  // Combinations: itertools.product over cropChains in order (first 1000 tuples, injective only, <= 100 sampled).
  std::vector<int> cropChains;
  cropChains.reserve((size_t)nc);
  for (int c = 0; c < nc; ++c) if (inCrop[c]) cropChains.push_back(c);
  const int C = (int)cropChains.size();

  std::vector<uint32_t> optOff((size_t)C + 1, 0);
  std::vector<int> flatOpts;
  flatOpts.reserve((size_t)C * 8);
  for (int u = 0; u < C; ++u) {
    const int c = cropChains[u];
    const uint32_t cntC = chainAtomCount(c);
    optOff[u] = (uint32_t)flatOpts.size();
    for (int j = 0; j < nc; ++j) {
      if (ent[j] == ent[c] && chainAtomCount(j) == cntC) flatOpts.push_back(j);
    }
  }
  optOff[C] = (uint32_t)flatOpts.size();

  std::vector<int> flatCombos;
  size_t rawCombos = 0;
  if (C == 0) {
    rawCombos = 1;
  } else {
    bool anyEmptyOpt = false;
    for (int u = 0; u < C; ++u) if (optOff[u] == optOff[u + 1]) anyEmptyOpt = true;
    if (!anyEmptyOpt) {
      flatCombos.reserve((size_t)C * 128);
      std::vector<uint32_t> at((size_t)C, 0);
      std::vector<uint32_t> usedStamp((size_t)nc, 0);
      uint32_t stamp = 0;
      for (int seen = 0; seen < 1000; ++seen) {
        ++stamp;
        bool injective = true;
        for (int u = 0; u < C; ++u) {
          const int pick = flatOpts[optOff[u] + at[u]];
          if (usedStamp[pick] == stamp) { injective = false; break; }
          usedStamp[pick] = stamp;
        }
        if (injective) {
          for (int u = 0; u < C; ++u) flatCombos.push_back(flatOpts[optOff[u] + at[u]]);
          ++rawCombos;
        }
        int i = C;
        while (i > 0 && ++at[(size_t)(i - 1)] == (optOff[i] - optOff[i - 1])) at[(size_t)(--i)] = 0;
        if (i == 0) break;
      }
    }
  }

  std::vector<int> comboIdx(rawCombos);
  std::iota(comboIdx.begin(), comboIdx.end(), 0);
  if (comboIdx.size() > 100) {
    std::shuffle(comboIdx.begin(), comboIdx.end(), gen);
    comboIdx.resize(100);
  }
  const size_t nCombos = comboIdx.size();
  rep.combos = (int)nCombos;
  auto comboAt = [&](size_t ci, int u) -> int {
    return flatCombos[(size_t)comboIdx[ci] * (size_t)C + (size_t)u];
  };

  // Compact SoA predicted coordinates indexed by crop atom [0, A).
  std::vector<double> xpCompX(A), xpCompY(A), xpCompZ(A);
  for (size_t i = 0; i < A; ++i) {
    const double* srcP = &xp[atoms[i].slot * 3];
    xpCompX[i] = srcP[0];
    xpCompY[i] = srcP[1];
    xpCompZ[i] = srcP[2];
  }

  // Group crop atoms by crop chain index u in [0, C) into flat CSR + L1-compact SoA xpChainX/Y/Z.
  std::vector<int> cropChainIdx((size_t)nc, -1);
  for (int u = 0; u < C; ++u) cropChainIdx[cropChains[u]] = u;

  std::vector<uint32_t> chainInOff((size_t)C + 1, 0);
  for (int u = 0; u < C; ++u) chainInOff[u + 1] = chainInOff[u] + chainAtomCount(cropChains[u]);
  const size_t totalInChainSlots = chainInOff[C];
  std::vector<uint8_t> inChainPresent(totalInChainSlots, 0);
  std::vector<double> xpChainX(totalInChainSlots, 0.0);
  std::vector<double> xpChainY(totalInChainSlots, 0.0);
  std::vector<double> xpChainZ(totalInChainSlots, 0.0);

  std::vector<uint32_t> cropChainAtomCnt((size_t)C, 0);
  bool hasDupInChain = false;
  for (size_t i = 0; i < A; ++i) {
    const int u = cropChainIdx[atoms[i].chain];
    ++cropChainAtomCnt[u];
    const size_t pos = (size_t)chainInOff[u] + atoms[i].inChain;
    if (inChainPresent[pos]) hasDupInChain = true;
    inChainPresent[pos] = 1;
    xpChainX[pos] = xpCompX[i];
    xpChainY[pos] = xpCompY[i];
    xpChainZ[pos] = xpCompZ[i];
  }

  std::vector<uint32_t> chainAtomsOff((size_t)C + 1, 0);
  for (int u = 0; u < C; ++u) chainAtomsOff[u + 1] = chainAtomsOff[u] + cropChainAtomCnt[u];
  std::vector<uint32_t> flatChainAtomsInChain(A);
  {
    std::vector<uint32_t> cur(chainAtomsOff.begin(), chainAtomsOff.begin() + C);
    for (size_t i = 0; i < A; ++i) {
      const int u = cropChainIdx[atoms[i].chain];
      flatChainAtomsInChain[cur[u]++] = atoms[i].inChain;
    }
  }

  std::vector<char> fullChainInCrop((size_t)C, 0);
  if (!hasDupInChain) {
    for (int u = 0; u < C; ++u) fullChainInCrop[u] = (cropChainAtomCnt[u] == chainAtomCount(cropChains[u]));
  }

  std::vector<double> xt(A * 3), gm(A);
  std::vector<int> bestToVec((size_t)nc, -1);
  for (int c : cropChains) bestToVec[c] = c;

  // Stage 1: Fused zero-allocation L1-tiled truth-source streaming + SoA spatial grids.
  if (nCombos > 0 && A > 0 && !hasDupInChain) {
    std::vector<char> truthUsed((size_t)nc, 0);
    std::vector<uint32_t> resolvedMap((size_t)C * (size_t)nc, UINT32_MAX);
    std::vector<size_t> comboResolved(nCombos, 0);
    bool anyValidCombo = false;
    for (size_t ci = 0; ci < nCombos; ++ci) {
      size_t res = 0;
      for (int u = 0; u < C; ++u) {
        const int T = comboAt(ci, u);
        truthUsed[T] = 1;
        uint32_t& cell = resolvedMap[(size_t)u * (size_t)nc + (size_t)T];
        if (cell == UINT32_MAX) {
          uint32_t cnt = 0;
          const size_t tSlotBase = chainSlotOff[T];
          const uint32_t b = chainAtomsOff[u], e = chainAtomsOff[u + 1];
          for (uint32_t p = b; p < e; ++p) {
            cnt += (uint32_t)(P.gm[flatChainSlots[tSlotBase + flatChainAtomsInChain[p]]] > 0);
          }
          cell = cnt;
        }
        res += cell;
      }
      comboResolved[ci] = res;
      if (res > 3) anyValidCombo = true;
    }

    if (anyValidCombo) {
      std::vector<std::vector<detail::TruthAtom>> truthAtoms((size_t)nc);
      std::vector<detail::Aabb3> truthAabb((size_t)nc);
      std::vector<detail::SpatialGrid> truthGrid((size_t)nc);
      for (int T = 0; T < nc; ++T) {
        if (!truthUsed[T]) continue;
        auto& ta = truthAtoms[T];
        auto& box = truthAabb[T];
        const uint32_t sBegin = chainSlotOff[T], sEnd = chainSlotOff[T + 1];
        const uint32_t nSlots = sEnd - sBegin;
        ta.reserve(nSlots);
        for (uint32_t idx = 0; idx < nSlots; ++idx) {
          const size_t slot = flatChainSlots[sBegin + idx];
          if (!(P.gm[slot] > 0)) continue;
          const double x = P.xt[slot * 3 + 0], y = P.xt[slot * 3 + 1], z = P.xt[slot * 3 + 2];
          if (!detail::isFiniteCoord(x, y, z)) continue;
          ta.push_back({idx, x, y, z});
          if (std::fabs(x) >= detail::COORD_GRID_LIMIT || std::fabs(y) >= detail::COORD_GRID_LIMIT ||
              std::fabs(z) >= detail::COORD_GRID_LIMIT) {
            box.hasExtreme = true;
          }
          if (!box.valid) {
            box.minX = box.maxX = x; box.minY = box.maxY = y; box.minZ = box.maxZ = z;
            box.valid = true;
          } else {
            if (x < box.minX) box.minX = x; else if (x > box.maxX) box.maxX = x;
            if (y < box.minY) box.minY = y; else if (y > box.maxY) box.maxY = y;
            if (z < box.minZ) box.minZ = z; else if (z > box.maxZ) box.maxZ = z;
          }
        }
        truthGrid[T].buildTruth(ta);
      }

      // Deduplicate intra-chain tasks (u, T) and inter-chain tasks (u, Tu, v, Tv) with flat hash tables.
      struct IntraTask { int u, T; };
      struct InterTask { int c1, c2, T1, T2; };
      std::vector<IntraTask> intraTasks;
      std::vector<int> intraId((size_t)C * (size_t)nc, -1);

      std::vector<InterTask> interTasks;
      const size_t nInterPerCombo = (size_t)C * (size_t)(C > 0 ? C - 1 : 0) / 2;
      const bool smallIds = (C < 65536 && nc < 65536);
      detail::FlatU64Map interIdMap;
      if (smallIds && nInterPerCombo > 0) interIdMap.init(nCombos * nInterPerCombo);
      std::map<std::array<int, 4>, int> interIdMapLarge;

      struct TruthPairGroup { int T1, T2; };
      std::vector<TruthPairGroup> interTruthGroups;
      detail::FlatU64Map interGroupMap;
      if (nInterPerCombo > 0) interGroupMap.init(std::min<size_t>(nCombos * nInterPerCombo, (size_t)nc * (size_t)nc));
      std::vector<int> interTaskGroup;

      std::vector<int> comboIntraIds(nCombos * (size_t)C, -1);
      std::vector<int> comboInterIds(nCombos * nInterPerCombo, -1);

      for (size_t ci = 0; ci < nCombos; ++ci) {
        if (comboResolved[ci] <= 3) continue;
        for (int u = 0; u < C; ++u) {
          const int T = comboAt(ci, u);
          int& id = intraId[(size_t)u * (size_t)nc + (size_t)T];
          if (id < 0) {
            id = (int)intraTasks.size();
            intraTasks.push_back({u, T});
          }
          comboIntraIds[ci * (size_t)C + (size_t)u] = id;
        }
        size_t pairPos = 0;
        for (int u = 0; u < C; ++u) {
          const int Tu = comboAt(ci, u);
          for (int v = u + 1; v < C; ++v, ++pairPos) {
            const int Tv = comboAt(ci, v);
            if (!detail::aabbWithinCutoff(truthAabb[Tu], truthAabb[Tv])) continue;
            int id = -1;
            bool ins = false;
            if (smallIds) {
              const uint64_t key = (((((uint64_t)(uint32_t)u << 16) | (uint64_t)(uint32_t)Tu) << 16) |
                                    (uint64_t)(uint32_t)v) << 16 | (uint64_t)(uint32_t)Tv;
              auto res = interIdMap.emplace(key, (int)interTasks.size());
              id = res.first;
              ins = res.second;
            } else {
              auto res = interIdMapLarge.emplace(std::array<int, 4>{u, Tu, v, Tv}, (int)interTasks.size());
              id = res.first->second;
              ins = res.second;
            }
            if (ins) {
              const bool sw = (Tu > Tv);
              const int T1 = sw ? Tv : Tu, T2 = sw ? Tu : Tv;
              const int c1 = sw ? v : u, c2 = sw ? u : v;
              interTasks.push_back({c1, c2, T1, T2});
              auto gRes = interGroupMap.emplace(detail::packPair(T1, T2), (int)interTruthGroups.size());
              if (gRes.second) interTruthGroups.push_back({T1, T2});
              interTaskGroup.push_back(gRes.first);
            }
            comboInterIds[ci * nInterPerCombo + pairPos] = id;
          }
        }
      }

      // Group tasks by unique truth source: intra truth chains T and inter truth pairs (T1 < T2).
      const size_t nIntra = intraTasks.size();
      const size_t nInter = interTasks.size();
      std::vector<uint32_t> intraUserOff((size_t)nc + 1, 0);
      for (const auto& t : intraTasks) ++intraUserOff[(size_t)t.T + 1];
      for (int T = 0; T < nc; ++T) intraUserOff[(size_t)T + 1] += intraUserOff[(size_t)T];
      struct IntraUser { uint32_t taskId; int u; };
      std::vector<IntraUser> intraUsers(nIntra);
      {
        std::vector<uint32_t> cur(intraUserOff.begin(), intraUserOff.begin() + nc);
        for (size_t ti = 0; ti < nIntra; ++ti) {
          intraUsers[cur[(size_t)intraTasks[ti].T]++] = {(uint32_t)ti, intraTasks[ti].u};
        }
      }

      const size_t nInterGroups = interTruthGroups.size();
      std::vector<uint32_t> interUserOff(nInterGroups + 1, 0);
      for (int gid : interTaskGroup) ++interUserOff[(size_t)gid + 1];
      for (size_t g = 0; g < nInterGroups; ++g) interUserOff[g + 1] += interUserOff[g];
      struct InterUser { uint32_t taskId; int c1, c2; };
      std::vector<InterUser> interUsers(nInter);
      {
        std::vector<uint32_t> cur(interUserOff.begin(), interUserOff.begin() + (ptrdiff_t)nInterGroups);
        for (size_t ti = 0; ti < nInter; ++ti) {
          const int gid = interTaskGroup[ti];
          interUsers[cur[(size_t)gid]++] = {(uint32_t)ti, interTasks[ti].c1, interTasks[ti].c2};
        }
      }

      // Pre-cull inter-chain query atoms against target AABB +/- 15.01 A once per truth pair.
      std::vector<uint32_t> interCulledOff(nInterGroups + 1, 0);
      std::vector<uint32_t> interCulledQ;
      interCulledQ.reserve(A);
      for (size_t g = 0; g < nInterGroups; ++g) {
        interCulledOff[g] = (uint32_t)interCulledQ.size();
        const int T1 = interTruthGroups[g].T1, T2 = interTruthGroups[g].T2;
        const size_t nA = truthGrid[T1].cId.size() + truthGrid[T1].eId.size();
        const size_t nB = truthGrid[T2].cId.size() + truthGrid[T2].eId.size();
        if (nA == 0 || nB == 0) continue;
        const bool queryA = (nA <= nB);
        const detail::SpatialGrid& qGrid = queryA ? truthGrid[T1] : truthGrid[T2];
        const detail::Aabb3& tBox = queryA ? truthAabb[T2] : truthAabb[T1];
        const size_t nQ = qGrid.cId.size();
        if (tBox.valid && !tBox.hasExtreme) {
          const double loX = tBox.minX - detail::COARSE_CELL_SIZE, hiX = tBox.maxX + detail::COARSE_CELL_SIZE;
          const double loY = tBox.minY - detail::COARSE_CELL_SIZE, hiY = tBox.maxY + detail::COARSE_CELL_SIZE;
          const double loZ = tBox.minZ - detail::COARSE_CELL_SIZE, hiZ = tBox.maxZ + detail::COARSE_CELL_SIZE;
          for (size_t qi = 0; qi < nQ; ++qi) {
            const double qx = qGrid.cx[qi], qy = qGrid.cy[qi], qz = qGrid.cz[qi];
            if (qx >= loX && qx <= hiX && qy >= loY && qy <= hiY && qz >= loZ && qz <= hiZ) {
              interCulledQ.push_back((uint32_t)qi);
            }
          }
        } else {
          for (size_t qi = 0; qi < nQ; ++qi) interCulledQ.push_back((uint32_t)qi);
        }
      }
      interCulledOff[nInterGroups] = (uint32_t)interCulledQ.size();

      struct WorkChunk {
        bool isIntra = true;
        int srcId = 0;
        size_t begin = 0, end = 0;
        bool includeExtreme = false;
      };
      std::vector<WorkChunk> chunks;
      chunks.reserve(32);
      const int nTh = (A >= 256) ? detail::allowedThreads() : 1;

      for (int T = 0; T < nc; ++T) {
        if (intraUserOff[T] == intraUserOff[T + 1] || truthAtoms[T].size() < 2) continue;
        const size_t nAc = truthGrid[T].activeCellCount();
        const bool hasExt = !truthGrid[T].eId.empty();
        if (nAc == 0) {
          if (hasExt) chunks.push_back({true, T, 0, 0, true});
          continue;
        }
        const size_t targetParts = (nTh > 1) ? std::max<size_t>(1, (size_t)nTh * 2) : 1;
        const size_t step = std::max<size_t>(8, (nAc + targetParts - 1) / targetParts);
        for (size_t b = 0; b < nAc; b += step) {
          const size_t e = std::min(nAc, b + step);
          chunks.push_back({true, T, b, e, (e == nAc) && hasExt});
        }
      }
      for (size_t g = 0; g < nInterGroups; ++g) {
        const int T1 = interTruthGroups[g].T1, T2 = interTruthGroups[g].T2;
        const size_t nA = truthGrid[T1].cId.size() + truthGrid[T1].eId.size();
        const size_t nB = truthGrid[T2].cId.size() + truthGrid[T2].eId.size();
        if (nA == 0 || nB == 0) continue;
        const detail::SpatialGrid& qGrid = (nA <= nB) ? truthGrid[T1] : truthGrid[T2];
        const size_t cBegin = interCulledOff[g], cEnd = interCulledOff[g + 1];
        const size_t nCulled = cEnd - cBegin;
        const bool hasExt = !qGrid.eId.empty();
        if (nCulled == 0) {
          if (hasExt) chunks.push_back({false, (int)g, cBegin, cBegin, true});
          continue;
        }
        const size_t step = (nTh > 1) ? std::max<size_t>(128, (nCulled + (size_t)nTh - 1) / (size_t)nTh) : nCulled;
        for (size_t b = cBegin; b < cEnd; b += step) {
          const size_t e = std::min(cEnd, b + step);
          chunks.push_back({false, (int)g, b, e, (e == cEnd) && hasExt});
        }
      }

      std::vector<std::atomic<uint64_t>> intraQ(nIntra), intraC(nIntra);
      std::vector<std::atomic<uint64_t>> interQ(nInter), interC(nInter);
      for (size_t i = 0; i < nIntra; ++i) {
        intraQ[i].store(0, std::memory_order_relaxed);
        intraC[i].store(0, std::memory_order_relaxed);
      }
      for (size_t i = 0; i < nInter; ++i) {
        interQ[i].store(0, std::memory_order_relaxed);
        interC[i].store(0, std::memory_order_relaxed);
      }

      auto runChunk = [&](size_t ci) {
        const WorkChunk& wc = chunks[ci];
        detail::PairTile tile;
        detail::PairTile subTile;
        detail::LddtAcc stackAcc[32]{};
        std::vector<detail::LddtAcc> heapAcc;
        if (wc.isIntra) {
          const int T = wc.srcId;
          const uint32_t uBegin = intraUserOff[T], uEnd = intraUserOff[T + 1];
          const uint32_t nU = uEnd - uBegin;
          detail::LddtAcc* localAcc = stackAcc;
          if (nU > 32) { heapAcc.assign(nU, {0, 0}); localAcc = heapAcc.data(); }
          auto flushTile = [&]() {
            detail::prepareTileBands(tile);
            for (uint32_t ui = 0; ui < nU; ++ui) {
              const int u = intraUsers[uBegin + ui].u;
              const size_t base = chainInOff[u];
              const double* xX = xpChainX.data() + base;
              const double* xY = xpChainY.data() + base;
              const double* xZ = xpChainZ.data() + base;
              if (fullChainInCrop[u]) {
                detail::scoreTileFull(tile, xX, xY, xZ, xX, xY, xZ, localAcc[ui]);
              } else {
                const uint8_t* pres = inChainPresent.data() + base;
                detail::scoreTilePartial(tile, pres, pres, xX, xY, xZ, xX, xY, xZ, subTile, localAcc[ui]);
              }
            }
            tile.n = 0;
          };
          detail::forEachIntraTruthRange(truthGrid[T], wc.begin, wc.end, wc.includeExtreme,
                                         [&](uint32_t i1, uint32_t i2, double dt) {
                                           tile.pushRaw(i1, i2, dt);
                                           if (tile.n == detail::PAIR_TILE_CAP) flushTile();
                                         });
          if (tile.n > 0) flushTile();
          for (uint32_t ui = 0; ui < nU; ++ui) {
            if (localAcc[ui].c == 0) continue;
            const uint32_t tid = intraUsers[uBegin + ui].taskId;
            intraQ[tid].fetch_add(localAcc[ui].q * 2, std::memory_order_relaxed);
            intraC[tid].fetch_add(localAcc[ui].c * 2, std::memory_order_relaxed);
          }
        } else {
          const int g = wc.srcId;
          const int T1 = interTruthGroups[g].T1, T2 = interTruthGroups[g].T2;
          const uint32_t uBegin = interUserOff[g], uEnd = interUserOff[g + 1];
          const uint32_t nU = uEnd - uBegin;
          detail::LddtAcc* localAcc = stackAcc;
          if (nU > 32) { heapAcc.assign(nU, {0, 0}); localAcc = heapAcc.data(); }
          auto flushTile = [&]() {
            detail::prepareTileBands(tile);
            for (uint32_t ui = 0; ui < nU; ++ui) {
              const int c1 = interUsers[uBegin + ui].c1, c2 = interUsers[uBegin + ui].c2;
              const size_t base1 = chainInOff[c1], base2 = chainInOff[c2];
              const double* x1X = xpChainX.data() + base1;
              const double* x1Y = xpChainY.data() + base1;
              const double* x1Z = xpChainZ.data() + base1;
              const double* x2X = xpChainX.data() + base2;
              const double* x2Y = xpChainY.data() + base2;
              const double* x2Z = xpChainZ.data() + base2;
              if (fullChainInCrop[c1] && fullChainInCrop[c2]) {
                detail::scoreTileFull(tile, x1X, x1Y, x1Z, x2X, x2Y, x2Z, localAcc[ui]);
              } else {
                const uint8_t* pres1 = inChainPresent.data() + base1;
                const uint8_t* pres2 = inChainPresent.data() + base2;
                detail::scoreTilePartial(tile, pres1, pres2, x1X, x1Y, x1Z, x2X, x2Y, x2Z, subTile, localAcc[ui]);
              }
            }
            tile.n = 0;
          };
          detail::forEachInterTruthCulled(truthGrid[T1], truthGrid[T2], interCulledQ.data(),
                                          wc.begin, wc.end, wc.includeExtreme,
                                          [&](uint32_t i1, uint32_t i2, double dt) {
                                            tile.pushRaw(i1, i2, dt);
                                            if (tile.n == detail::PAIR_TILE_CAP) flushTile();
                                          });
          if (tile.n > 0) flushTile();
          for (uint32_t ui = 0; ui < nU; ++ui) {
            if (localAcc[ui].c == 0) continue;
            const uint32_t tid = interUsers[uBegin + ui].taskId;
            interQ[tid].fetch_add(localAcc[ui].q * 2, std::memory_order_relaxed);
            interC[tid].fetch_add(localAcc[ui].c * 2, std::memory_order_relaxed);
          }
        }
      };

      if (chunks.size() > 1 && nTh > 1 && A >= 256) {
        detail::parallelRun(chunks.size(), runChunk);
      } else {
        for (size_t ci = 0; ci < chunks.size(); ++ci) runChunk(ci);
      }

      // Exact combo reduction in ci = 0 .. nCombos-1 order with strict tie-breaking.
      int bestComboIdx = -1;
      for (size_t ci = 0; ci < nCombos; ++ci) {
        if (comboResolved[ci] <= 3) continue;
        uint64_t qSum = 0, cSum = 0;
        const size_t intraBase = ci * (size_t)C;
        for (int u = 0; u < C; ++u) {
          const int id = comboIntraIds[intraBase + (size_t)u];
          qSum += intraQ[(size_t)id].load(std::memory_order_relaxed);
          cSum += intraC[(size_t)id].load(std::memory_order_relaxed);
        }
        const size_t interBase = ci * nInterPerCombo;
        for (size_t p = 0; p < nInterPerCombo; ++p) {
          const int id = comboInterIds[interBase + p];
          if (id >= 0) {
            qSum += interQ[(size_t)id].load(std::memory_order_relaxed);
            cSum += interC[(size_t)id].load(std::memory_order_relaxed);
          }
        }
        const double l = (1e-10 + 0.25 * (double)qSum) / (1e-10 + (double)cSum);
        if (l > rep.lddt && comboResolved[ci] > 3) {
          rep.lddt = l;
          rep.chosen = (int)ci;
          bestComboIdx = (int)ci;
        }
      }
      if (bestComboIdx >= 0) {
        for (int u = 0; u < C; ++u) bestToVec[cropChains[u]] = comboAt((size_t)bestComboIdx, u);
      }
    }
  } else if (nCombos > 0 && A > 0 && hasDupInChain) {
    // Fallback for degenerate crops with duplicate token entries in `keep`.
    std::vector<double> xc(A * 3), gc(A);
    for (size_t ci = 0; ci < nCombos; ++ci) {
      std::vector<int> toVec((size_t)nc, -1);
      for (int u = 0; u < C; ++u) toVec[cropChains[u]] = comboAt(ci, u);
      size_t resolved = 0;
      for (size_t i = 0; i < A; ++i) {
        const size_t sa = chainSlotAt(toVec[atoms[i].chain], atoms[i].inChain);
        for (int k = 0; k < 3; ++k) xc[i * 3 + k] = P.xt[sa * 3 + k];
        gc[i] = P.gm[sa];
        resolved += gc[i] > 0;
      }
      if (resolved <= 3) continue;
      detail::LddtAcc acc;
      for (size_t i = 0; i < A; ++i) {
        if (!(gc[i] > 0)) continue;
        for (size_t q = i + 1; q < A; ++q) {
          if (!(gc[q] > 0)) continue;
          const double d2 = detail::distSq3(xc[i * 3], xc[i * 3 + 1], xc[i * 3 + 2],
                                            xc[q * 3], xc[q * 3 + 1], xc[q * 3 + 2]);
          if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
          const double dt = detail::fastSqrt(d2);
          if (!(dt < detail::LDDT_CUTOFF)) continue;
          const double hi = dt + 4.0001, lo = dt - 4.0001;
          detail::lddtAddScalar(xpCompX[i], xpCompY[i], xpCompZ[i], xpCompX[q], xpCompY[q], xpCompZ[q],
                                dt, hi * hi, (lo > 0.0) ? (lo * lo) : 0.0, acc);
        }
      }
      const double l = (1e-10 + 0.25 * (double)(acc.q * 2)) / (1e-10 + (double)(acc.c * 2));
      if (l > rep.lddt && resolved > 3) {
        rep.lddt = l;
        rep.chosen = (int)ci;
        bestToVec = std::move(toVec);
      }
    }
  }

  // Materialize post-Stage-1 truth directly from P.xt/P.gm via bestToVec (preserves non-finite coords bit-for-bit).
  for (size_t i = 0; i < A; ++i) {
    const size_t sa = chainSlotAt(bestToVec[atoms[i].chain], atoms[i].inChain);
    xt[i * 3 + 0] = P.xt[sa * 3 + 0];
    xt[i * 3 + 1] = P.xt[sa * 3 + 1];
    xt[i * 3 + 2] = P.xt[sa * 3 + 2];
    gm[i] = P.gm[sa];
  }

  // Flat CSR of Stage-2 atom-swap groups: standard residues first, then ligands and modified residues.
  struct SwapPair { uint32_t dst, src; };
  std::vector<uint32_t> groupAltOff{0};
  std::vector<uint32_t> altPairOff{0};
  std::vector<SwapPair> altPairs;
  groupAltOff.reserve((size_t)m / 3 + 8);
  altPairOff.reserve((size_t)m / 3 + 16);
  altPairs.reserve((size_t)m + 32);

  for (int k = 0; k < m; ++k) {
    const int kind = detail::classifyStandardSym(standard[k]);
    if (kind == 0) continue;
    const size_t a0 = tokenStart[k], a1 = tokenStart[k + 1];
    const size_t tBase = (size_t)keep[k] * (size_t)D;
    if (kind == 3) {
      long cd1 = -1, cd2 = -1, ce1 = -1, ce2 = -1;
      for (size_t i = a0; i < a1; ++i) {
        const std::string& nm = P.name[tBase + (size_t)atoms[i].s];
        if (cd1 < 0 && nm == "CD1") cd1 = (long)i;
        else if (cd2 < 0 && nm == "CD2") cd2 = (long)i;
        else if (ce1 < 0 && nm == "CE1") ce1 = (long)i;
        else if (ce2 < 0 && nm == "CE2") ce2 = (long)i;
      }
      if (cd1 >= 0 && cd2 >= 0 && ce1 >= 0 && ce2 >= 0) {
        altPairs.push_back({(uint32_t)cd1, (uint32_t)cd2});
        altPairs.push_back({(uint32_t)cd2, (uint32_t)cd1});
        altPairs.push_back({(uint32_t)ce1, (uint32_t)ce2});
        altPairs.push_back({(uint32_t)ce2, (uint32_t)ce1});
        altPairOff.push_back((uint32_t)altPairs.size());
        groupAltOff.push_back((uint32_t)altPairOff.size() - 1);
      }
    } else {
      const char* n1 = (kind == 1) ? "OD1" : (kind == 2 ? "OE1" : "OP1");
      const char* n2 = (kind == 1) ? "OD2" : (kind == 2 ? "OE2" : "OP2");
      long i1 = -1, i2 = -1;
      for (size_t i = a0; i < a1; ++i) {
        const std::string& nm = P.name[tBase + (size_t)atoms[i].s];
        if (i1 < 0 && nm == n1) i1 = (long)i;
        else if (i2 < 0 && nm == n2) i2 = (long)i;
      }
      if (i1 >= 0 && i2 >= 0) {
        altPairs.push_back({(uint32_t)i1, (uint32_t)i2});
        altPairs.push_back({(uint32_t)i2, (uint32_t)i1});
        altPairOff.push_back((uint32_t)altPairs.size());
        groupAltOff.push_back((uint32_t)altPairOff.size() - 1);
      }
    }
  }

  // Ligands and modified residues: O(m) linked-list component grouping + string_view automorphism filtering.
  if (!P.perms.empty() && m > 0) {
    const auto& chainKey = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
    detail::FlatU64Map compHead;
    compHead.init((size_t)m);
    std::vector<int> nextSameComp((size_t)m, -1);
    for (int k = m - 1; k >= 0; --k) {
      const int t = keep[k];
      nextSameComp[k] = compHead.exchange(detail::packPair(chainKey[t], P.ri[t]), k);
    }

    detail::FlatU64Map compDone;
    compDone.init((size_t)m);
    struct SvIdx { std::string_view sv; uint32_t idx; };
    std::vector<SvIdx> byNameVec;
    struct RefHashSlot { std::string_view sv; uint32_t col; uint32_t stamp; };
    std::vector<RefHashSlot> refHash;
    uint32_t refHashStamp = 0;
    std::vector<uint32_t> seenColStamp;
    uint32_t rowStamp = 0;
    std::vector<int64_t> refAtomIdx;
    std::vector<uint32_t> validRows;
    std::vector<uint32_t> validRowCols;
    std::vector<uint8_t> isRetainedCol;
    std::vector<size_t> cols;
    std::vector<uint32_t> colRefIdx;

    auto svHash64 = [](std::string_view sv) noexcept -> uint64_t {
      uint64_t h = 14695981039346656037ULL;
      for (unsigned char ch : sv) { h ^= ch; h *= 1099511628211ULL; }
      return h;
    };

    auto findByName = [&](std::string_view sv) -> int64_t {
      auto it = std::lower_bound(byNameVec.begin(), byNameVec.end(), sv,
                                 [](const SvIdx& a, std::string_view b) { return a.sv < b; });
      if (it != byNameVec.end() && it->sv == sv) return (int64_t)it->idx;
      return -1;
    };

    for (int k = 0; k < m; ++k) {
      if (!standard[k].empty()) continue;
      const int t = keep[k];
      const uint64_t molKey = detail::packPair(chainKey[t], P.ri[t]);
      if (!compDone.emplace(molKey, 1).second) continue;

      int gtTok = -1;
      for (int k2 = k; k2 >= 0; k2 = nextSameComp[k2]) {
        if (tokenStart[k2] < tokenStart[k2 + 1]) {
          const At& a0 = atoms[tokenStart[k2]];
          gtTok = (int)(chainSlotAt(bestToVec[a0.chain], a0.inChain) / (size_t)D);
          break;
        }
      }
      if (gtTok < 0) continue;
      auto pit = P.perms.find({chainKey[gtTok], P.ri[gtTok]});
      if (pit == P.perms.end()) continue;
      const auto& namings = pit->second;
      if (namings.empty() || namings[0].empty()) continue;

      const auto& ref = namings[0];
      const size_t width = ref.size();
      size_t hCap = 16;
      while (hCap < width * 2 + 4) hCap <<= 1;
      if (refHash.size() < hCap) { refHash.assign(hCap, {{}, 0, 0}); refHashStamp = 1; }
      else if (++refHashStamp == 0) {
        for (auto& sl : refHash) sl.stamp = 0;
        refHashStamp = 1;
      }
      const size_t hMask = hCap - 1;
      bool dupRef = false;
      for (size_t q = 0; q < width; ++q) {
        const std::string_view sv = ref[q];
        size_t pos = (size_t)svHash64(sv) & hMask;
        while (refHash[pos].stamp == refHashStamp) {
          if (refHash[pos].sv == sv) { dupRef = true; break; }
          pos = (pos + 1) & hMask;
        }
        if (dupRef) break;
        refHash[pos] = {sv, (uint32_t)q, refHashStamp};
      }
      if (dupRef) continue;

      byNameVec.clear();
      for (int k2 = k; k2 >= 0; k2 = nextSameComp[k2]) {
        for (size_t i = tokenStart[k2]; i < tokenStart[k2 + 1]; ++i) {
          const size_t sa = chainSlotAt(bestToVec[atoms[i].chain], atoms[i].inChain);
          byNameVec.push_back({P.name[sa], (uint32_t)i});
        }
      }
      std::stable_sort(byNameVec.begin(), byNameVec.end(),
                       [](const SvIdx& a, const SvIdx& b) { return a.sv < b.sv; });
      size_t uOut = 0;
      for (size_t u = 0; u < byNameVec.size(); ++u) {
        if (u + 1 < byNameVec.size() && byNameVec[u + 1].sv == byNameVec[u].sv) continue;
        byNameVec[uOut++] = byNameVec[u];
      }
      byNameVec.resize(uOut);

      refAtomIdx.resize(width);
      for (size_t q = 0; q < width; ++q) refAtomIdx[q] = findByName(ref[q]);

      if (seenColStamp.size() < width) seenColStamp.assign(width, 0);
      validRows.clear();
      validRowCols.clear();
      validRows.push_back(0);
      validRowCols.reserve(namings.size() * width);
      for (size_t q = 0; q < width; ++q) validRowCols.push_back((uint32_t)q);

      for (size_t r = 1; r < namings.size(); ++r) {
        if (namings[r].size() != width) continue;
        if (++rowStamp == 0) { std::fill(seenColStamp.begin(), seenColStamp.end(), 0); rowStamp = 1; }
        const size_t baseOff = validRowCols.size();
        validRowCols.resize(baseOff + width);
        bool okRow = true;
        for (size_t q = 0; q < width; ++q) {
          const std::string_view sv = namings[r][q];
          size_t pos = (size_t)svHash64(sv) & hMask;
          uint32_t col = UINT32_MAX;
          while (refHash[pos].stamp == refHashStamp) {
            if (refHash[pos].sv == sv) { col = refHash[pos].col; break; }
            pos = (pos + 1) & hMask;
          }
          if (col == UINT32_MAX || seenColStamp[col] == rowStamp) { okRow = false; break; }
          seenColStamp[col] = rowStamp;
          validRowCols[baseOff + q] = col;
        }
        if (okRow) validRows.push_back((uint32_t)r);
        else validRowCols.resize(baseOff);
      }

      cols.clear();
      colRefIdx.clear();
      isRetainedCol.assign(width, 0);
      const size_t nValid = validRows.size();
      for (size_t q = 0; q < width; ++q) {
        const int64_t refI = refAtomIdx[q];
        if (refI < 0) continue;
        bool all = true;
        for (size_t vi = 1; vi < nValid; ++vi) {
          if (refAtomIdx[validRowCols[vi * width + q]] < 0) { all = false; break; }
        }
        if (all) {
          cols.push_back(q);
          colRefIdx.push_back((uint32_t)refI);
          isRetainedCol[q] = 1;
        }
      }
      if (cols.empty()) continue;

      const uint32_t altsBefore = (uint32_t)altPairOff.size() - 1;
      for (size_t vi = 0; vi < nValid; ++vi) {
        const uint32_t* rowMap = validRowCols.data() + vi * width;
        bool closed = true;
        for (size_t q : cols) {
          if (!isRetainedCol[rowMap[q]]) { closed = false; break; }
        }
        if (!closed) continue;
        for (size_t ci = 0; ci < cols.size(); ++ci) {
          const size_t q = cols[ci];
          altPairs.push_back({colRefIdx[ci], (uint32_t)refAtomIdx[rowMap[q]]});
        }
        altPairOff.push_back((uint32_t)altPairs.size());
      }
      const uint32_t altsAfter = (uint32_t)altPairOff.size() - 1;
      if (altsAfter > altsBefore) groupAltOff.push_back(altsAfter);
    }
  }

  const size_t nGroups = groupAltOff.size() - 1;
  if (nGroups > 0 && A > 0) {
    // Stage 2: Co-located SoA spatial grid + once-per-group pre-gathered external & intra-group tables.
    detail::SpatialGrid s2Grid;
    auto rebuildS2Grid = [&]() { s2Grid.buildStage2(A, xt.data(), gm.data()); };
    rebuildS2Grid();

    std::vector<uint32_t> overflowItems;
    std::vector<uint8_t> inOverflow(A, 0);
    std::vector<uint32_t> inIdxStamp(A, 0);
    std::vector<uint32_t> idxPos(A, 0);
    uint32_t stamp = 0;

    std::vector<uint32_t> idx;
    std::vector<uint32_t> srcPos, bestSrcPos;
    std::vector<double> origX, origG;
    std::vector<uint8_t> origValid;
    std::vector<double> origDt, predDp;
    std::vector<uint8_t> origIntraHit;
    std::vector<detail::LddtAcc> curExtAcc, extMemo;
    std::vector<uint32_t> extMemoStamp;
    uint32_t memoStamp = 0;
    std::vector<uint32_t> movedPos, movedStamp;
    uint32_t mStamp = 0;
    std::vector<size_t> extOff;
    std::vector<double> extXpX, extXpY, extXpZ, extDt, extHi2, extLo2;

    const double qnan = std::numeric_limits<double>::quiet_NaN();

    for (size_t gi = 0; gi < nGroups; ++gi) {
      const uint32_t aBegin = groupAltOff[gi], aEnd = groupAltOff[gi + 1];
      if (aBegin >= aEnd) continue;

      bool anyNonIdentity = false;
      idx.clear();
      for (uint32_t ai = aBegin; ai < aEnd; ++ai) {
        const uint32_t pBegin = altPairOff[ai], pEnd = altPairOff[ai + 1];
        for (uint32_t pi = pBegin; pi < pEnd; ++pi) {
          const SwapPair sp = altPairs[pi];
          idx.push_back(sp.dst);
          if (sp.dst != sp.src) anyNonIdentity = true;
        }
      }
      if (!anyNonIdentity || idx.empty()) continue;
      std::sort(idx.begin(), idx.end());
      idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
      const size_t K = idx.size();

      if (++stamp == 0) { std::fill(inIdxStamp.begin(), inIdxStamp.end(), 0); stamp = 1; }
      origX.resize(K * 3);
      origG.resize(K);
      origValid.resize(K);
      for (size_t p = 0; p < K; ++p) {
        const uint32_t i = idx[p];
        inIdxStamp[i] = stamp;
        idxPos[i] = (uint32_t)p;
        const double x = xt[(size_t)i * 3 + 0], y = xt[(size_t)i * 3 + 1], z = xt[(size_t)i * 3 + 2];
        const double g = gm[i];
        origX[p * 3 + 0] = x; origX[p * 3 + 1] = y; origX[p * 3 + 2] = z;
        origG[p] = g;
        origValid[p] = (uint8_t)((g > 0) && detail::isFiniteCoord(x, y, z));
      }

      // Precompute symmetric intra-group truth dt (< 15.0, else -1.0) and predicted dp once across all alternatives.
      const bool useMemo = (aEnd - aBegin) > 1 && K * K <= 65536;
      origDt.assign(K * K, -1.0);
      predDp.assign(K * K, 0.0);
      if (useMemo) origIntraHit.assign(K * K, (uint8_t)0xFF);
      detail::LddtAcc curAcc;
      for (size_t p1 = 0; p1 < K; ++p1) {
        if (origValid[p1]) origDt[p1 * K + p1] = 0.0;
        const uint32_t a1 = idx[p1];
        for (size_t p2 = p1 + 1; p2 < K; ++p2) {
          const uint32_t a2 = idx[p2];
          const double dp = detail::fastSqrt(detail::distSq3(xpCompX[a1], xpCompY[a1], xpCompZ[a1],
                                                             xpCompX[a2], xpCompY[a2], xpCompZ[a2]));
          predDp[p1 * K + p2] = dp;
          if (useMemo) predDp[p2 * K + p1] = dp;
          if (!origValid[p1] || !origValid[p2]) continue;
          const double d2 = detail::distSq3(origX[p1 * 3 + 0], origX[p1 * 3 + 1], origX[p1 * 3 + 2],
                                            origX[p2 * 3 + 0], origX[p2 * 3 + 1], origX[p2 * 3 + 2]);
          if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
          const double dt = detail::fastSqrt(d2);
          if (!(dt < detail::LDDT_CUTOFF)) continue;
          origDt[p1 * K + p2] = dt;
          origDt[p2 * K + p1] = dt;
          curAcc.c += 2;
          const double d = std::fabs(dt - dp);
          const uint8_t hit = (uint8_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
          curAcc.q += 2 * (uint64_t)hit;
          if (useMemo) {
            origIntraHit[p1 * K + p2] = hit;
            origIntraHit[p2 * K + p1] = hit;
          }
        }
      }
      const detail::LddtAcc curIntraAcc = curAcc;

      // Gather `< 15 A` external neighbors ONCE per source slot s in [0, K) and accumulate `curExtAcc[s]`.
      curExtAcc.assign(K, {0, 0});
      extOff.assign(K + 1, 0);
      extXpX.clear(); extXpY.clear(); extXpZ.clear();
      extDt.clear(); extHi2.clear(); extLo2.clear();

      for (size_t s = 0; s < K; ++s) {
        extOff[s] = extDt.size();
        if (!origValid[s]) continue;
        const uint32_t q = idx[s];
        const double qx = origX[s * 3 + 0], qy = origX[s * 3 + 1], qz = origX[s * 3 + 2];

        auto recordExt = [&](uint32_t r, double dt) {
          extXpX.push_back(xpCompX[r]); extXpY.push_back(xpCompY[r]); extXpZ.push_back(xpCompZ[r]);
          extDt.push_back(dt);
#if defined(B2_HAVE_X86_SIMD_TARGET)
          const double hi = dt + 4.0001, lo = dt - 4.0001;
          extHi2.push_back(hi * hi); extLo2.push_back((lo > 0.0) ? (lo * lo) : 0.0);
#endif
        };

        if (std::fabs(qx) < detail::COORD_GRID_LIMIT && std::fabs(qy) < detail::COORD_GRID_LIMIT &&
            std::fabs(qz) < detail::COORD_GRID_LIMIT) {
          const double* gcx = s2Grid.cx.data();
          const double* gcy = s2Grid.cy.data();
          const double* gcz = s2Grid.cz.data();
          const uint32_t* gId = s2Grid.cId.data();
          s2Grid.forEachNeighborSlice(qx, qy, qz, [&](uint32_t b, uint32_t e) {
            detail::scanSoARange(qx, qy, qz, gcx, gcy, gcz, gId, b, e, [&](uint32_t r, double dt) {
              if (inIdxStamp[r] != stamp) recordExt(r, dt);
            });
          });
          for (uint32_t r : s2Grid.eId) {
            if (s2Grid.itemCell[r] != -3 || inIdxStamp[r] == stamp) continue;
            const double d2 = detail::distSq3(xt[(size_t)r * 3 + 0], xt[(size_t)r * 3 + 1], xt[(size_t)r * 3 + 2],
                                              qx, qy, qz);
            if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
            const double dt = detail::fastSqrt(d2);
            if (!(dt < detail::LDDT_CUTOFF)) continue;
            recordExt(r, dt);
          }
          for (uint32_t r : overflowItems) {
            if (s2Grid.itemCell[r] != -2 || inIdxStamp[r] == stamp) continue;
            const double d2 = detail::distSq3(xt[(size_t)r * 3 + 0], xt[(size_t)r * 3 + 1], xt[(size_t)r * 3 + 2],
                                              qx, qy, qz);
            if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
            const double dt = detail::fastSqrt(d2);
            if (!(dt < detail::LDDT_CUTOFF)) continue;
            recordExt(r, dt);
          }
        } else {
          for (size_t r = 0; r < A; ++r) {
            if (inIdxStamp[r] == stamp || !(gm[r] > 0)) continue;
            const double d2 = detail::distSq3(xt[r * 3 + 0], xt[r * 3 + 1], xt[r * 3 + 2], qx, qy, qz);
            if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
            const double dt = detail::fastSqrt(d2);
            if (!(dt < detail::LDDT_CUTOFF)) continue;
            recordExt((uint32_t)r, dt);
          }
        }

        const size_t eb = extOff[s], ee = extDt.size();
        if (eb < ee) {
          detail::scorePointVsExt(xpCompX[q], xpCompY[q], xpCompZ[q], extXpX.data(), extXpY.data(), extXpZ.data(),
                                  extDt.data(), extHi2.data(), extLo2.data(), eb, ee, curExtAcc[s]);
          curAcc.q += curExtAcc[s].q;
          curAcc.c += curExtAcc[s].c;
        }
      }
      extOff[K] = extDt.size();

      const double cur = (1e-10 + 0.25 * (double)curAcc.q) / (1e-10 + (double)curAcc.c);
      double bestGain = 0.0;
      bool haveBest = false;
      srcPos.resize(K);
      if (useMemo) {
        if (extMemo.size() < K * K) {
          extMemo.resize(K * K);
          extMemoStamp.assign(K * K, 0);
          memoStamp = 1;
        } else if (++memoStamp == 0) {
          std::fill(extMemoStamp.begin(), extMemoStamp.end(), 0);
          memoStamp = 1;
        }
        if (movedStamp.size() < K) movedStamp.assign(K, 0);
      }

      for (uint32_t ai = aBegin; ai < aEnd; ++ai) {
        const uint32_t pBegin = altPairOff[ai], pEnd = altPairOff[ai + 1];
        for (size_t p = 0; p < K; ++p) srcPos[p] = (uint32_t)p;
        bool movedAny = false;
        movedPos.clear();
        if (useMemo) {
          if (++mStamp == 0) { std::fill(movedStamp.begin(), movedStamp.end(), 0); mStamp = 1; }
        }
        for (uint32_t pi = pBegin; pi < pEnd; ++pi) {
          const SwapPair sp = altPairs[pi];
          if (sp.dst != sp.src) {
            const uint32_t dp = idxPos[sp.dst];
            srcPos[dp] = idxPos[sp.src];
            movedAny = true;
            if (useMemo && movedStamp[dp] != mStamp) {
              movedStamp[dp] = mStamp;
              movedPos.push_back(dp);
            }
          }
        }
        if (!movedAny) continue;

        detail::LddtAcc altAcc;
        if (useMemo && movedPos.size() * 2 < K) {
          // Incremental exact intra-group delta over pairs touching moved positions + O(1) memoized external terms.
          int64_t dq = 0, dc = 0;
          for (uint32_t p1 : movedPos) {
            const uint32_t s1 = srcPos[p1];
            const bool v1 = origValid[s1] != 0;
            const size_t s1Row = (size_t)s1 * K;
            const size_t p1Row = (size_t)p1 * K;
            for (size_t p2 = 0; p2 < K; ++p2) {
              if (p2 == (size_t)p1) continue;
              if (movedStamp[p2] == mStamp && p2 < (size_t)p1) continue;
              const uint8_t oldH = origIntraHit[p1Row + p2];
              if (oldH != 0xFF) { dc -= 2; dq -= 2 * (int64_t)oldH; }
              if (v1) {
                const double dt = origDt[s1Row + srcPos[p2]];
                if (dt >= 0.0) {
                  dc += 2;
                  const double d = std::fabs(dt - predDp[p1Row + p2]);
                  dq += 2 * (int64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
                }
              }
            }
          }
          altAcc.q = (uint64_t)((int64_t)curIntraAcc.q + dq);
          altAcc.c = (uint64_t)((int64_t)curIntraAcc.c + dc);
          for (size_t p1 = 0; p1 < K; ++p1) {
            const uint32_t s1 = srcPos[p1];
            if (!origValid[s1]) continue;
            if (s1 == (uint32_t)p1) {
              altAcc.q += curExtAcc[p1].q;
              altAcc.c += curExtAcc[p1].c;
            } else {
              const size_t mIdx = p1 * K + (size_t)s1;
              if (extMemoStamp[mIdx] != memoStamp) {
                detail::LddtAcc acc{0, 0};
                const size_t eb = extOff[s1], ee = extOff[(size_t)s1 + 1];
                if (eb < ee) {
                  const uint32_t q = idx[p1];
                  detail::scorePointVsExt(xpCompX[q], xpCompY[q], xpCompZ[q], extXpX.data(), extXpY.data(), extXpZ.data(),
                                          extDt.data(), extHi2.data(), extLo2.data(), eb, ee, acc);
                }
                extMemo[mIdx] = acc;
                extMemoStamp[mIdx] = memoStamp;
              }
              altAcc.q += extMemo[mIdx].q;
              altAcc.c += extMemo[mIdx].c;
            }
          }
        } else {
          for (size_t p1 = 0; p1 < K; ++p1) {
            const uint32_t s1 = srcPos[p1];
            if (!origValid[s1]) continue;
            const size_t rowBase = (size_t)s1 * K;
            const size_t dpBase = p1 * K;
            for (size_t p2 = p1 + 1; p2 < K; ++p2) {
              const double dt = origDt[rowBase + srcPos[p2]];
              if (dt < 0.0) continue;
              altAcc.c += 2;
              const double d = std::fabs(dt - predDp[dpBase + p2]);
              altAcc.q += 2 * (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
            }
            if (s1 == (uint32_t)p1) {
              altAcc.q += curExtAcc[p1].q;
              altAcc.c += curExtAcc[p1].c;
            } else if (useMemo) {
              const size_t mIdx = p1 * K + (size_t)s1;
              if (extMemoStamp[mIdx] != memoStamp) {
                detail::LddtAcc acc{0, 0};
                const size_t eb = extOff[s1], ee = extOff[(size_t)s1 + 1];
                if (eb < ee) {
                  const uint32_t q = idx[p1];
                  detail::scorePointVsExt(xpCompX[q], xpCompY[q], xpCompZ[q], extXpX.data(), extXpY.data(), extXpZ.data(),
                                          extDt.data(), extHi2.data(), extLo2.data(), eb, ee, acc);
                }
                extMemo[mIdx] = acc;
                extMemoStamp[mIdx] = memoStamp;
              }
              altAcc.q += extMemo[mIdx].q;
              altAcc.c += extMemo[mIdx].c;
            } else {
              const size_t eb = extOff[s1], ee = extOff[(size_t)s1 + 1];
              if (eb < ee) {
                const uint32_t q = idx[p1];
                detail::scorePointVsExt(xpCompX[q], xpCompY[q], xpCompZ[q], extXpX.data(), extXpY.data(), extXpZ.data(),
                                        extDt.data(), extHi2.data(), extLo2.data(), eb, ee, altAcc);
              }
            }
          }
        }

        const double gain = ((1e-10 + 0.25 * (double)altAcc.q) / (1e-10 + (double)altAcc.c)) - cur;
        if (gain > bestGain) {
          bestGain = gain;
          haveBest = true;
          bestSrcPos = srcPos;
        }
      }

      if (haveBest) {
        for (size_t p = 0; p < K; ++p) {
          const uint32_t i = idx[p];
          const uint32_t s = bestSrcPos[p];
          const double nx = origX[(size_t)s * 3 + 0], ny = origX[(size_t)s * 3 + 1], nz = origX[(size_t)s * 3 + 2];
          const double ng = origG[s];
          xt[(size_t)i * 3 + 0] = nx; xt[(size_t)i * 3 + 1] = ny; xt[(size_t)i * 3 + 2] = nz;
          gm[i] = ng;

          const int32_t oldCell = s2Grid.itemCell[i];
          const uint32_t gPos = s2Grid.itemGridPos[i];
          if (!(ng > 0) || !detail::isFiniteCoord(nx, ny, nz)) {
            if (gPos != UINT32_MAX) {
              s2Grid.cx[gPos] = qnan;
              s2Grid.itemGridPos[i] = UINT32_MAX;
            }
            s2Grid.itemCell[i] = -1;
          } else if (std::fabs(nx) < detail::COORD_GRID_LIMIT && std::fabs(ny) < detail::COORD_GRID_LIMIT &&
                     std::fabs(nz) < detail::COORD_GRID_LIMIT) {
            const int32_t newCell = s2Grid.findCell(nx, ny, nz);
            if (newCell >= 0 && newCell == oldCell && gPos != UINT32_MAX) {
              s2Grid.cx[gPos] = nx; s2Grid.cy[gPos] = ny; s2Grid.cz[gPos] = nz;
              continue;
            }
            if (gPos != UINT32_MAX) {
              s2Grid.cx[gPos] = qnan;
              s2Grid.itemGridPos[i] = UINT32_MAX;
            }
            if (!inOverflow[i]) {
              overflowItems.push_back(i);
              inOverflow[i] = 1;
            }
            s2Grid.itemCell[i] = -2;
          } else {
            if (gPos != UINT32_MAX) {
              s2Grid.cx[gPos] = qnan;
              s2Grid.itemGridPos[i] = UINT32_MAX;
            }
            if (oldCell != -3) {
              if (!inOverflow[i]) {
                overflowItems.push_back(i);
                inOverflow[i] = 1;
              }
              s2Grid.itemCell[i] = -2;
            }
          }
        }
        if (overflowItems.size() > detail::STAGE2_OVERFLOW_REBUILD) {
          rebuildS2Grid();
          for (uint32_t r : overflowItems) inOverflow[r] = 0;
          overflowItems.clear();
        }
        ++rep.atomSwaps;
      }
    }
  }

  const size_t outSlots = (m > 0 && D > 0) ? (size_t)m * (size_t)D : 0;
  xtOut.assign(outSlots * 3, 0);
  gmOut.assign(outSlots, 0);
  for (size_t i = 0; i < A; ++i) {
    const size_t dst = atoms[i].slot * 3;
    xtOut[dst + 0] = xt[i * 3 + 0];
    xtOut[dst + 1] = xt[i * 3 + 1];
    xtOut[dst + 2] = xt[i * 3 + 2];
    gmOut[atoms[i].slot] = gm[i];
  }
  return rep;
}

}  // namespace b2

namespace b2 {
// a crop token's standard residue name (symmetryTruth's `standard`), from AF3's aatype and the token's kind
inline std::string standardName(int aatype, bool dna, bool ligand, bool modified) {
  static const char* NAMES[] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
                                "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "-", "A", "G", "C", "U", "DA", "DG",
                                "DC", "DT", "N"};
  if (ligand || modified || aatype < 0 || aatype > 30 || aatype == 21) return "";
  if (aatype == 30) return dna ? "DN" : "N";
  return NAMES[aatype];
}
}  // namespace b2
