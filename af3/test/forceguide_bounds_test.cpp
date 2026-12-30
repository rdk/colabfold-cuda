// Regression tests for float-to-slot validation, non-finite radius rejection,
// and steric grid bounds/termination in af3/src/forceguide.cuh.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#define LF_BOLTZ2_FORCE 1
#define LF_PHYS_GUIDE 1
#define LF_TLS

struct JobFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

static void lfFailJob(const std::string& msg) { throw JobFailure(msg); }

struct MockSeg {
  long id = 0;
};

struct MockRef {
  size_t seg = 0;
};

struct MockModel {
  std::vector<MockSeg> segs{{1}};
  std::map<std::string, double> metas;
  std::map<std::string, std::vector<float>> floats;
  std::map<std::string, std::vector<int>> ints;

  void nextJob() {
    segs[0].id += 1;
    metas.clear();
    floats.clear();
    ints.clear();
  }

  bool has(const std::string& k) const {
    return floats.count(k) || ints.count(k);
  }
  size_t len(const std::string& k) const {
    auto fi = floats.find(k);
    if (fi != floats.end()) return fi->second.size();
    auto ii = ints.find(k);
    if (ii != ints.end()) return ii->second.size();
    return 0;
  }
  double meta(const std::string& k) const {
    auto it = metas.find(k);
    return it == metas.end() ? 0.0 : it->second;
  }
  const float* f(const std::string& k) const { return floats.at(k).data(); }
  const int* i(const std::string& k) const { return ints.at(k).data(); }
  MockRef at(const std::string&) const { return MockRef{0}; }
};

static MockModel M;
#ifndef __CUDACC__
static int STREAM = 0;
enum MockMemcpyKind { cudaMemcpyDeviceToHost = 0, cudaMemcpyHostToDevice = 1 };
static int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, MockMemcpyKind, int) {
  if (bytes) std::memcpy(dst, src, bytes);
  return 0;
}
static int cudaStreamSynchronize(int) { return 0; }
#else
#include <cuda_runtime.h>
static cudaStream_t STREAM = nullptr;
#endif
#define CK(x) do { (void)(x); } while (0)
template <class T>
static T* scratch(const char*, size_t n) {
  static std::vector<T> buf;
  buf.assign(n, T{});
  return buf.data();
}

#include "../src/forceguide.cuh"

static int fail(const char* what) {
  std::fprintf(stderr, "forceguide_bounds_test: FAIL: %s\n", what);
  return 1;
}

template <class Fn>
static bool throwsJobFailure(Fn&& fn) {
  try {
    fn();
  } catch (const JobFailure&) {
    return true;
  }
  return false;
}

template <class Fn>
static bool throwsJobFailureContaining(Fn&& fn, const char* needle) {
  try {
    fn();
  } catch (const JobFailure& e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
  return false;
}

static void setupBaseBatch(double tokens = 2.0, double dense = 4.0) {
  M.nextJob();
  M.metas["batch.tokens"] = tokens;
  M.metas["batch.dense"] = dense;
  M.ints["batch.asymId"] = {0, 1};
}

int main() {
  const float nanf_v = std::numeric_limits<float>::quiet_NaN();
  const float inff_v = std::numeric_limits<float>::infinity();

  // 1. pairs(): fractional, NaN, +inf, and huge float slots/groups and NaN thresholds must be rejected.
  {
    setupBaseBatch(2.0, 4.0);  // 8 slots
    M.floats["batch.forcePairs"] = {0.5f, 1.0f};
    M.floats["batch.forcePairThreshold"] = {6.0f};
    M.floats["batch.forcePairGroup"] = {0.0f};
    M.floats["batch.forcePairNegation"] = {1.0f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted fractional atom slot 0.5f");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {nanf_v, 1.0f};
    M.floats["batch.forcePairThreshold"] = {6.0f};
    M.floats["batch.forcePairGroup"] = {0.0f};
    M.floats["batch.forcePairNegation"] = {1.0f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted NaN atom slot");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {1e30f, 1.0f};
    M.floats["batch.forcePairThreshold"] = {6.0f};
    M.floats["batch.forcePairGroup"] = {0.0f};
    M.floats["batch.forcePairNegation"] = {1.0f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted 1e30f atom slot");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {0.0f, 1.0f};
    M.floats["batch.forcePairThreshold"] = {nanf_v};
    M.floats["batch.forcePairGroup"] = {0.0f};
    M.floats["batch.forcePairNegation"] = {1.0f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted NaN threshold");

    // Valid pair still works.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {0.0f, 5.0f};
    M.floats["batch.forcePairThreshold"] = {6.0f};
    M.floats["batch.forcePairGroup"] = {0.0f};
    M.floats["batch.forcePairNegation"] = {1.0f};
    const auto& p = lf::force::pairs();
    if (!p.any || p.a.size() != 1 || p.a[0] != 0 || p.b[0] != 5 || p.groups != 1)
      return fail("pairs() failed on valid input");
  }

  // 2. planars(): out-of-range slot (>= slots) and +inf (where +inf == floor(+inf)) must be rejected.
  {
    setupBaseBatch(2.0, 4.0);  // 8 slots
    M.floats["batch.planarIndex"] = {0.f, 1.f, 2.f, 3.f, 4.f, 99.f};
    if (!throwsJobFailure([] { (void)lf::force::planars(); }))
      return fail("planars() accepted out-of-range slot 99");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.planarIndex"] = {0.f, 1.f, 2.f, 3.f, 4.f, inff_v};
    if (!throwsJobFailure([] { (void)lf::force::planars(); }))
      return fail("planars() accepted +inf slot");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.planarIndex"] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f};
    const auto& pl = lf::force::planars();
    if (!pl.any || pl.six.size() != 6 || pl.six[5] != 5)
      return fail("planars() failed on valid input");
  }

  // 3. stereos(), chirals(), conns(): fractional/huge/odd-length inputs must be rejected cleanly.
  {
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.stereoIndex"] = {0.f, 1.f, 2.f, 1e30f};
    M.floats["batch.stereoOrient"] = {1.f};
    if (!throwsJobFailure([] { (void)lf::force::stereos(); }))
      return fail("stereos() accepted 1e30f slot");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.chiralIndex"] = {0.f, 1.f, 2.5f, 3.f};
    M.floats["batch.chiralOrient"] = {1.f};
    if (!throwsJobFailure([] { (void)lf::force::chirals(); }))
      return fail("chirals() accepted fractional slot 2.5f");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.connectedPairs"] = {0.f, 1.f, 2.f};
    if (!throwsJobFailure([] { (void)lf::force::conns(); }))
      return fail("conns() accepted odd-length connectedPairs");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.connectedPairs"] = {0.f, inff_v};
    if (!throwsJobFailure([] { (void)lf::force::conns(); }))
      return fail("conns() accepted +inf connectedPairs slot");
  }

  // 4. vdw(): +inf and negative radii must be rejected.
  {
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.vdwRadius"] = {1.7f, inff_v, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    if (!throwsJobFailure([] { (void)lf::force::vdw(); }))
      return fail("vdw() accepted +inf atom radius");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.vdwRadius"] = {1.7f, -1.0f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    if (!throwsJobFailure([] { (void)lf::force::vdw(); }))
      return fail("vdw() accepted negative atom radius");
  }

  // 5. buildStericList(): non-finite and extreme finite coordinates must terminate safely without UB.
  {
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    const auto& vd = lf::force::vdw();
    if (!vd.any || vd.live.size() != 4) return fail("vdw() failed on valid 2-chain input");

    // Non-finite coordinate: must mark list invalid and return immediately (base hung in infinite loop).
    {
      std::vector<float> x(8 * 3, 0.f);
      std::vector<double> upd(8 * 3, 0.0);
      x[0] = inff_v;
      lf::force::StericList L;
      L.valid = true;
      lf::force::buildStericList(L, vd, lf::force::BOLTZ2_GUIDANCE, x.data(), upd.data(), 1.15);
      if (L.valid) return fail("buildStericList marked non-finite coordinates valid");
    }

    // Extreme finite coordinates where hi - lo overflows double to +inf: must fall back to 1x1x1 grid cleanly.
    {
      std::vector<float> x(8 * 3, 0.f);
      std::vector<double> upd(8 * 3, 0.0);
      upd[0 * 3 + 0] = -1e308;
      upd[1 * 3 + 0] = 1e308;
      upd[4 * 3 + 0] = 0.0;
      upd[5 * 3 + 0] = 1.0;
      lf::force::StericList L;
      lf::force::buildStericList(L, vd, lf::force::BOLTZ2_GUIDANCE, x.data(), upd.data(), 1.15);
      if (!L.valid) return fail("buildStericList failed on extreme finite coordinates");
    }

    // Normal close cross-chain pair is detected as expected.
    {
      std::vector<float> x(8 * 3, 0.f);
      std::vector<double> upd(8 * 3, 0.0);
      x[0 * 3 + 0] = 0.0f;
      x[1 * 3 + 0] = 1.5f;
      x[4 * 3 + 0] = 0.5f;
      x[5 * 3 + 0] = 20.0f;
      lf::force::StericList L;
      lf::force::buildStericList(L, vd, lf::force::BOLTZ2_GUIDANCE, x.data(), upd.data(), 1.15);
      if (!L.valid || L.a.empty()) return fail("buildStericList missed normal close cross-chain pair");
    }
  }

  // 6. vdw() + symChains(): compact local chain IDs prevent O(maxChainId^2) blowup while keeping
  //    dense, one-based, and sparse relabelings identical (including linked pair + singleton),
  //    and still rejecting negative and INT_MAX chain IDs.
  {
    // Negative and INT_MAX chain IDs remain rejected.
    for (int badId : {-1, std::numeric_limits<int>::max()}) {
      setupBaseBatch(2.0, 4.0);
      M.ints["batch.asymId"] = {0, badId};
      M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
      if (!throwsJobFailure([] { (void)lf::force::vdw(); }))
        return fail("vdw() accepted invalid chain ID");
    }

    // 4 tokens (dense=4, 16 slots):
    //   token 0 (slots 0,1): occupied chain A
    //   token 1 (slots 4,5): occupied chain B (covalently linked to A via slots 0-4)
    //   token 2 (slots 8,9): occupied chain C (unlinked: clashes with both A and B)
    //   token 3 (slot 12):   singleton chain D (1 atom -> dropped by chainBig)
    const int labelSets[4][4] = {
        {0, 1, 2, 3},                       // dense 0-based
        {1, 2, 3, 4},                       // dense 1-based
        {1, 100000, 500000, 999999},        // sparse ascending (would be ~9.3 GiB+ uncompacted)
        {999999, 100000, 1, 500000},        // sparse permuted
    };
    std::vector<int> refA, refB;
    std::vector<float> coords(16 * 3, 0.f);
    std::vector<double> upd(16 * 3, 0.0);
    coords[0 * 3 + 0] = 0.0f; coords[1 * 3 + 0] = 0.5f;   // chain A
    coords[4 * 3 + 0] = 0.2f; coords[5 * 3 + 0] = 0.7f;   // chain B (linked to A)
    coords[8 * 3 + 0] = 0.4f; coords[9 * 3 + 0] = 0.9f;   // chain C (unlinked)
    coords[12 * 3 + 0] = 0.3f;                            // chain D (singleton)

    std::vector<double> refGrad;
    for (int s = 0; s < 4; ++s) {
      setupBaseBatch(4.0, 4.0);
      M.ints["batch.asymId"] = {labelSets[s][0], labelSets[s][1], labelSets[s][2], labelSets[s][3]};
      M.floats["batch.vdwRadius"] = {
          1.7f, 1.5f, 0.f, 0.f,
          1.7f, 1.5f, 0.f, 0.f,
          1.7f, 1.5f, 0.f, 0.f,
          1.7f, 0.f,  0.f, 0.f,
      };
      M.floats["batch.connectedPairs"] = {0.f, 4.f};  // joins chain A and chain B
      // symmetricChains uses external chain IDs (A, C) and (A, D-singleton)
      M.floats["batch.symmetricChains"] = {
          (float)labelSets[s][0], (float)labelSets[s][0],
          (float)labelSets[s][2], (float)labelSets[s][3],
      };

      const auto& vd = lf::force::vdw();
      if (!vd.any || vd.chains != 4 || vd.chainBig.size() != 4 || vd.joined.size() != 1)
        return fail("vdw() did not compact live chain tables and sparse joined pairs");

      lf::force::StericList L;
      lf::force::buildStericList(L, vd, lf::force::BOLTZ2_GUIDANCE, coords.data(), upd.data(), 1.15);
      if (!L.valid) return fail("buildStericList failed on relabeled chains");
      // Expected eligible pairs: A(0,1) x C(8,9) and B(4,5) x C(8,9) -> 8 pairs; A x B linked, D singleton excluded.
      if (L.a.size() != 8) return fail("unexpected eligible pair count for relabeled chains");
      if (s == 0) {
        refA = L.a;
        refB = L.b;
      } else if (L.a != refA || L.b != refB) {
        return fail("relabeled chains produced different eligible steric pairs");
      }

      const auto& sy = lf::force::symChains();
      if (!sy.any || sy.a.size() != 1 || sy.b.size() != 1)
        return fail("symChains() failed on sparse external chain IDs");
      if (sy.a[0] != vd.chain[0] || sy.b[0] != vd.chain[8])
        return fail("symChains() mapped sparse external IDs to wrong local chains");

      // COM centroids + gradient + scatter must match across all chain relabelings bit-for-bit.
      std::vector<double> com, gcom, grad(16 * 3, 0.0);
      std::vector<int> comCount;
      lf::symcom::centroids(vd.live, vd.chain, coords.data(), upd.data(), vd.chains, com, comCount);
      if (!lf::symcom::gradient(sy.a, sy.b, com, vd.chains, 5.0, 0.5, gcom))
        return fail("symcom::gradient failed on relabeled chains");
      lf::symcom::scatter(vd.live, vd.chain, gcom, vd.chains, grad.data());
      if (s == 0) {
        refGrad = grad;
        double norm = 0.0;
        for (double v : grad) norm += v * v;
        if (!(norm > 0.0)) return fail("expected non-zero COM gradient on close symmetric chains");
      } else if (grad != refGrad) {
        return fail("relabeled chains produced different COM gradients");
      }
    }

    // Two occupied chains numbered 1 and 100000 directly (exact PLUMB scaling case).
    {
      setupBaseBatch(2.0, 4.0);
      M.ints["batch.asymId"] = {1, 100000};
      M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
      const auto& vd = lf::force::vdw();
      if (!vd.any || vd.chains != 2 || vd.chainBig.size() != 2 || !vd.joined.empty())
        return fail("vdw() failed compact sizing on chains {1, 100000}");
    }

    // Many excluded singleton chains (e.g. 2000 ions) alongside 2 occupied chains must not allocate O(chains^2).
    {
      const int nTok = 2002;
      setupBaseBatch((double)nTok, 2.0);
      M.ints["batch.asymId"].resize(nTok);
      M.floats["batch.vdwRadius"].assign((size_t)nTok * 2, 0.f);
      for (int t = 0; t < nTok; ++t) {
        M.ints["batch.asymId"][(size_t)t] = t + 1;
        M.floats["batch.vdwRadius"][(size_t)t * 2] = 1.7f;
        if (t < 2) M.floats["batch.vdwRadius"][(size_t)t * 2 + 1] = 1.5f;
      }
      const auto& vd = lf::force::vdw();
      if (!vd.any || vd.chains != nTok || !vd.joined.empty())
        return fail("vdw() failed sparse joined sizing with 2000 singleton chains");
    }

    // Direct buildStericList() call on inactive Vdw (single chain -> empty chainBig) must return safely.
    {
      setupBaseBatch(1.0, 4.0);
      M.ints["batch.asymId"] = {0};
      M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f};
      const auto& vd = lf::force::vdw();
      if (vd.any || !vd.chainBig.empty()) return fail("expected inactive single-chain Vdw");
      std::vector<float> x(4 * 3, 0.f);
      std::vector<double> u(4 * 3, 0.0);
      lf::force::StericList L;
      lf::force::buildStericList(L, vd, lf::force::BOLTZ2_GUIDANCE, x.data(), u.data(), 1.15);
      if (!L.valid || !L.a.empty() || !L.b.empty())
        return fail("buildStericList failed on inactive Vdw");
    }

    // symChains(): zero-live chain present in batch.asymId is skipped label-invariantly,
    // missing chain IDs are rejected regardless of ordering, and float32-ambiguous IDs (> 2^24) are rejected.
    {
      for (int zeroId : {0, 50, 999999}) {
        setupBaseBatch(3.0, 4.0);
        M.ints["batch.asymId"] = {10, 20, zeroId};
        M.floats["batch.vdwRadius"] = {
            1.7f, 1.5f, 0.f, 0.f,
            1.7f, 1.5f, 0.f, 0.f,
            0.f,  0.f,  0.f, 0.f,
        };
        M.floats["batch.symmetricChains"] = {10.f, (float)zeroId};
        const auto& sy = lf::force::symChains();
        if (sy.any || !sy.a.empty()) return fail("symChains() did not skip zero-live batch chain");
      }
      for (int missingId : {5, 15, 999999}) {
        setupBaseBatch(2.0, 4.0);
        M.ints["batch.asymId"] = {10, 20};
        M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
        M.floats["batch.symmetricChains"] = {10.f, (float)missingId};
        if (!throwsJobFailure([] { (void)lf::force::symChains(); }))
          return fail("symChains() accepted chain ID absent from batch.asymId");
      }
      // Exact float32 chain IDs > 2^24 resolve uniquely against knownChain.
      setupBaseBatch(2.0, 4.0);
      M.ints["batch.asymId"] = {10, 16777218};
      M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
      M.floats["batch.symmetricChains"] = {10.f, 16777218.f};
      {
        const auto& sy = lf::force::symChains();
        const auto& vd = lf::force::vdw();
        if (!sy.any || sy.a.size() != 1 || sy.a[0] != vd.chain[0] || sy.b[0] != vd.chain[4])
          return fail("symChains() failed to resolve exact float32 chain ID 16777218");
      }
      // Ambiguous float32 collision ({16777216, 16777217} both encode to 16777216.f) must be rejected.
      setupBaseBatch(3.0, 4.0);
      M.ints["batch.asymId"] = {10, 16777216, 16777217};
      M.floats["batch.vdwRadius"] = {
          1.7f, 1.5f, 0.f, 0.f,
          1.7f, 1.5f, 0.f, 0.f,
          1.7f, 1.5f, 0.f, 0.f,
      };
      M.floats["batch.symmetricChains"] = {10.f, 16777216.f};
      if (!throwsJobFailure([] { (void)lf::force::symChains(); }))
        return fail("symChains() accepted colliding float32 chain ID {16777216, 16777217}");
    }
  }

  // 7. Short malformed tables (len < stride), missing companions, non-finite orientations/negations,
  //    and FLT_MAX pairwise radii.
  {
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {0.f};
    M.floats["batch.forcePairThreshold"] = {6.f};
    M.floats["batch.forcePairGroup"] = {0.f};
    M.floats["batch.forcePairNegation"] = {0.f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() silently ignored 1-element forcePairs");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {0.f, 1.f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted missing companion tables");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {0.f, 1.f};
    M.floats["batch.forcePairThreshold"] = {6.f};
    M.floats["batch.forcePairGroup"] = {0.f};
    M.floats["batch.forcePairNegation"] = {nanf_v};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted NaN forcePairNegation");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.stereoIndex"] = {0.f, 1.f};
    M.floats["batch.stereoOrient"] = {1.f};
    if (!throwsJobFailure([] { (void)lf::force::stereos(); }))
      return fail("stereos() silently ignored short stereoIndex");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.stereoIndex"] = {0.f, 1.f, 2.f, 3.f};
    M.floats["batch.stereoOrient"] = {nanf_v};
    if (!throwsJobFailure([] { (void)lf::force::stereos(); }))
      return fail("stereos() accepted NaN stereoOrient");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.chiralIndex"] = {0.f, 1.f};
    M.floats["batch.chiralOrient"] = {1.f};
    if (!throwsJobFailure([] { (void)lf::force::chirals(); }))
      return fail("chirals() silently ignored short chiralIndex");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.chiralIndex"] = {0.f, 1.f, 2.f, 3.f};
    M.floats["batch.chiralOrient"] = {inff_v};
    if (!throwsJobFailure([] { (void)lf::force::chirals(); }))
      return fail("chirals() accepted +inf chiralOrient");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.connectedPairs"] = {0.f};
    if (!throwsJobFailure([] { (void)lf::force::conns(); }))
      return fail("conns() silently ignored 1-element connectedPairs");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.planarIndex"] = {0.f, 1.f, 2.f};
    if (!throwsJobFailure([] { (void)lf::force::planars(); }))
      return fail("planars() silently ignored short planarIndex");

    // readPairwise() must match the fp32 cutoff 0.35f + 0.5f * (r_i + r_j) bit-for-bit on normal radii
    // and stay finite at FLT_MAX without overflowing r_i + r_j.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.vdwRadius"] = {1.4f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    M.floats["batch.pairwiseIndex"] = {0.f, 1.f};
    M.floats["batch.pairwiseLower"] = {1.0f};
    M.floats["batch.pairwiseUpper"] = {2.0f};
    M.floats["batch.pairwiseIsBond"] = {0.f};
    M.floats["batch.pairwiseIsAngle"] = {1.f};
    auto pwNormal = lf::force::readPairwise(8);
    const float expectedLimit = 0.35f + 0.5f * (1.4f + 1.5f);
    const auto expectedBound = lf::pxproject::pairBound(
        0, 1, 1.0f, 2.0f, false, true, expectedLimit,
        lf::force::BOLTZ2_GUIDANCE.pairBondBuffer,
        lf::force::BOLTZ2_GUIDANCE.pairAngleBuffer,
        lf::force::BOLTZ2_GUIDANCE.pairClashBuffer);
    if (!pwNormal || pwNormal->bounds.size() != 1 ||
        pwNormal->bounds[0].lower != expectedBound.lower ||
        pwNormal->bounds[0].upper != expectedBound.upper)
      return fail("readPairwise() cutoff did not match fp32 0.35f + 0.5f*(r_i + r_j) bit-for-bit");

    setupBaseBatch(2.0, 4.0);
    const float maxf = std::numeric_limits<float>::max();
    M.floats["batch.vdwRadius"] = {maxf, maxf, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    M.floats["batch.pairwiseIndex"] = {0.f, 1.f};
    M.floats["batch.pairwiseLower"] = {1.0f};
    M.floats["batch.pairwiseUpper"] = {2.0f};
    M.floats["batch.pairwiseIsBond"] = {0.f};
    M.floats["batch.pairwiseIsAngle"] = {1.f};
    auto pw = lf::force::readPairwise(8);
    if (!pw || pw->bounds.size() != 1 || !std::isfinite(pw->bounds[0].lower))
      return fail("readPairwise() overflowed FLT_MAX radius sum to +inf");
  }

  // 8. Partial companion tables, out-of-domain finite values, guidanceModel validation,
  //    and atom liveness mask enforcement.
  {
    // Orphan non-empty companion tables must activate and fail cleanly.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairThreshold"] = {6.f};
    if (!lf::force::active() || !throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() ignored orphan batch.forcePairThreshold");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.stereoOrient"] = {1.f};
    if (!lf::force::stereoActive() || !throwsJobFailure([] { (void)lf::force::stereos(); }))
      return fail("stereos() ignored orphan batch.stereoOrient");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.chiralOrient"] = {1.f};
    if (!lf::force::chiralActive() || !throwsJobFailure([] { (void)lf::force::chirals(); }))
      return fail("chirals() ignored orphan batch.chiralOrient");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.pairwiseLower"] = {1.f};
    if (!lf::force::pairwiseActive() || !throwsJobFailure([] { (void)lf::force::readPairwise(8); }))
      return fail("readPairwise() ignored orphan batch.pairwiseLower");

    // Out-of-domain finite values: non-binary negation/stereoOrient, non-positive threshold, zero chiralOrient,
    // negative pairwise bounds, and invalid guidanceModel.
    for (float badNeg : {-1.f, 0.5f, 2.f}) {
      setupBaseBatch(2.0, 4.0);
      M.floats["batch.forcePairs"] = {0.f, 1.f};
      M.floats["batch.forcePairThreshold"] = {6.f};
      M.floats["batch.forcePairGroup"] = {0.f};
      M.floats["batch.forcePairNegation"] = {badNeg};
      if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
        return fail("pairs() accepted non-binary forcePairNegation");
    }
    for (float badThr : {0.f, -2.f}) {
      setupBaseBatch(2.0, 4.0);
      M.floats["batch.forcePairs"] = {0.f, 1.f};
      M.floats["batch.forcePairThreshold"] = {badThr};
      M.floats["batch.forcePairGroup"] = {0.f};
      M.floats["batch.forcePairNegation"] = {1.f};
      if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
        return fail("pairs() accepted non-positive forcePairThreshold");
    }
    for (float badStereo : {-1.f, 0.5f, 2.f}) {
      setupBaseBatch(2.0, 4.0);
      M.floats["batch.stereoIndex"] = {0.f, 1.f, 2.f, 3.f};
      M.floats["batch.stereoOrient"] = {badStereo};
      if (!throwsJobFailure([] { (void)lf::force::stereos(); }))
        return fail("stereos() accepted non-binary stereoOrient");
    }
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.chiralIndex"] = {0.f, 1.f, 2.f, 3.f};
    M.floats["batch.chiralOrient"] = {0.f};
    if (!throwsJobFailure([] { (void)lf::force::chirals(); }))
      return fail("chirals() accepted zero chiralOrient");

    for (float badModel : {nanf_v, -1.f, 0.5f, 2.f}) {
      setupBaseBatch(2.0, 4.0);
      M.floats["batch.guidanceModel"] = {badModel};
      if (!throwsJobFailure([] { (void)lf::force::guide(); }))
        return fail("guide() accepted invalid batch.guidanceModel");
    }
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.guidanceModel"] = {0.f, 1.f};
    if (!throwsJobFailure([] { (void)lf::force::guide(); }))
      return fail("guide() accepted multi-element batch.guidanceModel");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.guidanceModel"] = {};
    if (!throwsJobFailure([] { (void)lf::force::guide(); }))
      return fail("guide() accepted empty batch.guidanceModel");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    M.floats["batch.pairwiseIndex"] = {0.f, 1.f};
    M.floats["batch.pairwiseLower"] = {-0.5f};
    M.floats["batch.pairwiseUpper"] = {2.0f};
    M.floats["batch.pairwiseIsBond"] = {1.f};
    M.floats["batch.pairwiseIsAngle"] = {0.f};
    if (!throwsJobFailure([] { (void)lf::force::readPairwise(8); }))
      return fail("readPairwise() accepted negative pairwiseLower");

    // Dead/padding atom slots (via predDenseAtomMask) and self-bonds in conns() must be rejected.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
    M.floats["batch.connectedPairs"] = {0.f, 2.f};
    if (!throwsJobFailure([] { (void)lf::force::conns(); }))
      return fail("conns() accepted dead atom slot 2");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
    M.floats["batch.connectedPairs"] = {0.f, 0.f};
    if (!throwsJobFailure([] { (void)lf::force::conns(); }))
      return fail("conns() accepted self-bond slot");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
    M.floats["batch.forcePairs"] = {0.f, 3.f};
    M.floats["batch.forcePairThreshold"] = {6.f};
    M.floats["batch.forcePairGroup"] = {0.f};
    M.floats["batch.forcePairNegation"] = {1.f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted dead atom slot 3");
  }

  // 8b. Pure table-validation tests (run under both g++ and nvcc):
  //     truncated masks, dead-slot exclusion, self-pairs, Protenix projection asymId compaction/rejection,
  //     and cache-seen rollback when guide() fails.
  {
    setupBaseBatch(2.0, 4.0);
    M.ints["batch.asymId"] = {0, 1};
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f};  // truncated != 8
    M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    if (!throwsJobFailureContaining([] { (void)lf::force::vdw(); }, "liveness mask"))
      return fail("vdw() accepted truncated batch.predDenseAtomMask");

    // Chain 0 has only 1 live atom (slot 0) plus a dead padding atom (slot 1) with positive vdwRadius.
    setupBaseBatch(2.0, 4.0);
    M.ints["batch.asymId"] = {0, 1};
    M.floats["batch.predDenseAtomMask"] = {1.f, 0.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
    M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    const auto& vd = lf::force::vdw();
    if (vd.live.size() != 3 || vd.live[0] != 0 || vd.live[1] != 4 || vd.live[2] != 5)
      return fail("vdw() included dead padding slot in vd.live");
    if (vd.chainBig[0] != 0 || vd.chainBig[1] != 1)
      return fail("vdw() counted dead padding slot toward chainBig");

    // pairs() rejects self-pair.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
    M.floats["batch.forcePairs"] = {0.f, 0.f};
    M.floats["batch.forcePairThreshold"] = {5.f};
    M.floats["batch.forcePairGroup"] = {0.f};
    M.floats["batch.forcePairNegation"] = {0.f};
    if (!throwsJobFailureContaining([] { (void)lf::force::pairs(); }, "invalid atom slots"))
      return fail("pairs() accepted self-pair ia == ib");

    // chirals() with Protenix projection rejects mismatched batch.asymId length.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.guidanceModel"] = {1.f};  // Protenix: chiralProject = true
    M.ints["batch.asymId"] = {0};             // length 1 != tokens 2
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f};
    M.floats["batch.chiralIndex"] = {0.f, 1.f, 2.f, 3.f};
    M.floats["batch.chiralOrient"] = {1.f};
    if (!throwsJobFailureContaining([] { (void)lf::force::chirals(); }, "missing chain assignment"))
      return fail("chirals() accepted mismatched batch.asymId length");

    // chirals() with Protenix projection rejects INT_MAX chain assignment on projected atom.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.guidanceModel"] = {1.f};
    M.ints["batch.asymId"] = {0, std::numeric_limits<int>::max()};
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    M.floats["batch.chiralIndex"] = {4.f, 5.f, 6.f, 7.f};
    M.floats["batch.chiralOrient"] = {1.f};
    if (!throwsJobFailureContaining([] { (void)lf::force::chirals(); }, "missing chain assignment"))
      return fail("chirals() accepted INT_MAX batch.asymId in Protenix projection");

    // chirals() compacts sparse batch.asymId before Layout::init.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.guidanceModel"] = {1.f};
    M.ints["batch.asymId"] = {10, 1000000000};
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    M.floats["batch.chiralIndex"] = {4.f, 5.f, 6.f, 7.f};
    M.floats["batch.chiralOrient"] = {1.f};
    const auto& sparseCh = lf::force::chirals();
    if (!sparseCh.any || sparseCh.projection.chain.size() != 4)
      return fail("chirals() failed to initialize sparse Protenix projection");
    for (int c : sparseCh.projection.chain)
      if (c < 0 || c >= 2)
        return fail("chirals() did not compact sparse batch.asymId for projection");

    // Direct unit check of compactProjectionAsym() (isolated from vdw()).
    {
      std::vector<int> out;
      const int mixed[] = {10, std::numeric_limits<int>::max(), -3, 1000000000, 10};
      if (!lf::force::compactProjectionAsym(mixed, 5, out) || out.size() != 5 ||
          out[0] != 0 || out[1] != -1 || out[2] != -1 || out[3] != 1 || out[4] != 0)
        return fail("compactProjectionAsym() produced unexpected compact chain IDs");
      if (lf::force::compactProjectionAsym(nullptr, 1, out))
        return fail("compactProjectionAsym() accepted null pointer with non-zero length");
    }

    // readPairwise() with Protenix projection allows INT_MAX on an unreferenced dead token,
    // rejects INT_MAX on a live projected token, and compacts sparse asymId.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.guidanceModel"] = {1.f};
    M.ints["batch.asymId"] = {0, std::numeric_limits<int>::max()};
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f};
    M.floats["batch.vdwRadius"] = {1.5f, 1.5f, 1.5f, 1.5f, 0.f, 0.f, 0.f, 0.f};
    M.floats["batch.pairwiseIndex"] = {0.f, 1.f};
    M.floats["batch.pairwiseLower"] = {1.2f};
    M.floats["batch.pairwiseUpper"] = {1.6f};
    M.floats["batch.pairwiseIsBond"] = {1.f};
    M.floats["batch.pairwiseIsAngle"] = {0.f};
    {
      auto unrefPw = lf::force::readPairwise(8);
      if (!unrefPw || unrefPw->projection.chain.empty())
        return fail("readPairwise() rejected unreferenced INT_MAX dead token");
      for (int c : unrefPw->projection.chain)
        if (c != 0)
          return fail("readPairwise() produced wrong compact chain for unreferenced INT_MAX case");
    }
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.guidanceModel"] = {1.f};
    M.ints["batch.asymId"] = {0, std::numeric_limits<int>::max()};
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    M.floats["batch.vdwRadius"] = {1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 0.f, 0.f};
    M.floats["batch.pairwiseIndex"] = {4.f, 5.f};
    M.floats["batch.pairwiseLower"] = {1.2f};
    M.floats["batch.pairwiseUpper"] = {1.6f};
    M.floats["batch.pairwiseIsBond"] = {1.f};
    M.floats["batch.pairwiseIsAngle"] = {0.f};
    if (!throwsJobFailure([] { (void)lf::force::readPairwise(8); }))
      return fail("readPairwise() accepted INT_MAX batch.asymId");

    // liveAtomMask() rejects NaN, Inf, negative, and fractional values in predDenseAtomMask / refMask.
    const float badMasks[] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -1.f,
        0.5f,
    };
    for (float badVal : badMasks) {
      for (const char* key : {"batch.predDenseAtomMask", "batch.refMask"}) {
        setupBaseBatch(2.0, 4.0);
        M.ints["batch.asymId"] = {0, 1};
        M.floats[key] = {1.f, badVal, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
        M.floats["batch.vdwRadius"] = {1.5f, 1.5f, 0.f, 0.f, 1.5f, 1.5f, 0.f, 0.f};
        if (!throwsJobFailureContaining([] { (void)lf::force::vdw(); }, "liveness mask"))
          return fail((std::string("liveAtomMask() accepted invalid value in ") + key).c_str());
      }
    }
    // Fallback to batch.vdwRadius in liveAtomMask() also rejects negative / NaN values.
    for (float badR : {std::numeric_limits<float>::quiet_NaN(), -0.5f}) {
      setupBaseBatch(2.0, 4.0);
      M.floats["batch.vdwRadius"] = {1.5f, badR, 0.f, 0.f, 1.5f, 1.5f, 0.f, 0.f};
      M.floats["batch.connectedPairs"] = {0.f, 4.f};
      if (!throwsJobFailureContaining([] { (void)lf::force::conns(); }, "liveness mask"))
        return fail("liveAtomMask() accepted invalid fallback batch.vdwRadius value");
    }

    // resolveFloatChain() rejects > INT_MAX (2147483648.0f), inexact odd IDs above 2^24, and collisions.
    {
      setupBaseBatch(2.0, 4.0);
      M.ints["batch.asymId"] = {0, 2147483646};
      M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
      M.floats["batch.vdwRadius"] = {1.5f, 1.5f, 0.f, 0.f, 1.5f, 1.5f, 0.f, 0.f};
      M.floats["batch.symmetricChains"] = {0.f, 2147483648.0f};
      if (!throwsJobFailure([] { (void)lf::force::symChains(); }))
        return fail("symChains() accepted 2147483648.0f (> INT_MAX)");

      setupBaseBatch(2.0, 4.0);
      M.ints["batch.asymId"] = {0, 16777217};
      M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
      M.floats["batch.vdwRadius"] = {1.5f, 1.5f, 0.f, 0.f, 1.5f, 1.5f, 0.f, 0.f};
      M.floats["batch.symmetricChains"] = {0.f, 16777216.0f};
      if (!throwsJobFailure([] { (void)lf::force::symChains(); }))
        return fail("symChains() resolved absent 16777216.0f onto unrepresentable chain 16777217");

      setupBaseBatch(2.0, 4.0);
      M.ints["batch.asymId"] = {16777216, 16777217};
      M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
      M.floats["batch.vdwRadius"] = {1.5f, 1.5f, 0.f, 0.f, 1.5f, 1.5f, 0.f, 0.f};
      M.floats["batch.symmetricChains"] = {16777216.0f, 16777216.0f};
      if (!throwsJobFailure([] { (void)lf::force::symChains(); }))
        return fail("symChains() accepted ambiguous float32 chain collision");
    }

    // vdw() validates guide() before taking early return on single-chain input (must not cache seen = id).
    setupBaseBatch(1.0, 4.0);
    M.floats["batch.guidanceModel"] = {99.f};
    M.ints["batch.asymId"] = {0};
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f};
    M.floats["batch.vdwRadius"] = {1.5f, 1.5f, 0.f, 0.f};
    if (!throwsJobFailureContaining([] { (void)lf::force::vdw(); }, "guidanceModel"))
      return fail("vdw() accepted invalid guidanceModel on single-chain early return");
    if (!throwsJobFailureContaining([] { (void)lf::force::vdw(); }, "guidanceModel"))
      return fail("vdw() cached seen = id before guide() threw on single-chain early return");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.guidanceModel"] = {1.f};
    M.ints["batch.asymId"] = {10, 1000000000};
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    M.floats["batch.vdwRadius"] = {1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f};
    M.floats["batch.chiralIndex"] = {4.f, 5.f, 6.f, 7.f};
    M.floats["batch.chiralOrient"] = {1.f};
    M.floats["batch.pairwiseIndex"] = {4.f, 5.f};
    M.floats["batch.pairwiseLower"] = {1.2f};
    M.floats["batch.pairwiseUpper"] = {1.6f};
    M.floats["batch.pairwiseIsBond"] = {1.f};
    M.floats["batch.pairwiseIsAngle"] = {0.f};
    auto sparsePw = lf::force::readPairwise(8);
    if (!sparsePw || sparsePw->projection.chain.empty())
      return fail("readPairwise() failed to initialize sparse Protenix projection");
    for (int c : sparsePw->projection.chain)
      if (c < 0 || c >= 2)
        return fail("readPairwise() did not compact sparse batch.asymId for projection");

    // stereos() and conns() must NOT publish seen = id before guide() succeeds.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.guidanceModel"] = {99.f};  // invalid guidance model -> guide() throws
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    M.floats["batch.stereoIndex"] = {0.f, 1.f, 2.f, 3.f};
    M.floats["batch.stereoOrient"] = {1.f};
    if (!throwsJobFailureContaining([] { (void)lf::force::stereos(); }, "guidanceModel"))
      return fail("stereos() accepted invalid guidanceModel");
    if (!throwsJobFailureContaining([] { (void)lf::force::stereos(); }, "guidanceModel"))
      return fail("stereos() cached seen = id before guide() threw");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.guidanceModel"] = {99.f};
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    M.floats["batch.connectedPairs"] = {0.f, 4.f};
    if (!throwsJobFailureContaining([] { (void)lf::force::conns(); }, "guidanceModel"))
      return fail("conns() accepted invalid guidanceModel");
    if (!throwsJobFailureContaining([] { (void)lf::force::conns(); }, "guidanceModel"))
      return fail("conns() cached seen = id before guide() threw");
  }

#ifndef __CUDACC__
  // 9. Analytical COM gradient & guideContacts() runtime verification across dense and sparse chain IDs.
  //    Uses the host-memory mock for cudaMemcpyAsync when compiled with g++.
  {
    // Two symmetric chains along x: chain A at x={0, 1} (COM=0.5), chain B at x={1.5, 2.5} (COM=2.0).
    // Distance d=1.5 < comBuffer(t=1.0)=5.0. With weight=0.5 and Boltz's unit-vector derivative:
    // dE/dx_A = -w * (x_A - x_B)/d = -0.5 * (-1) = +0.5 -> upd_A -= 0.5 -> moves toward -x;
    // dE/dx_B = -0.5 -> upd_B += 0.5 -> moves toward +x.
    // Over 20 GD steps with comInterval=4 (5 active iterations):
    //   it=0:  d=1.5 -> A -= 0.5, B += 0.5 -> d=2.5
    //   it=4:  d=2.5 -> A -= 0.5, B += 0.5 -> d=3.5
    //   it=8:  d=3.5 -> A -= 0.5, B += 0.5 -> d=4.5
    //   it=12: d=4.5 -> A -= 0.5, B += 0.5 -> d=5.5 >= 5.0
    //   it=16: d=5.5 >= 5.0 -> 0
    // Total analytical shift: A shifts by -2.0, B shifts by +2.0 (step=1, steps=10 -> t=1.0, wVdw=0 since t>0.4).
    const int labelPairs[2][2] = {{0, 1}, {10, 16777218}};
    std::vector<float> denseOut;
    for (int s = 0; s < 2; ++s) {
      setupBaseBatch(2.0, 4.0);
      M.ints["batch.asymId"] = {labelPairs[s][0], labelPairs[s][1]};
      M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
      M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
      M.floats["batch.symmetricChains"] = {(float)labelPairs[s][0], (float)labelPairs[s][1]};
      M.floats["batch.guidanceModel"] = {0.f};

      std::vector<float> coords(8 * 3, 0.f);
      coords[0 * 3 + 0] = 0.0f;
      coords[1 * 3 + 0] = 1.0f;
      coords[4 * 3 + 0] = 1.5f;
      coords[5 * 3 + 0] = 2.5f;
      const float* out = lf::force::guideContacts(coords.data(), 8, 1, 10, 1, nullptr);
      if (!out || out == coords.data())
        return fail("guideContacts() did not run COM guidance");
      for (int idx : {0, 1, 4, 5})
        if (!std::isfinite(out[idx * 3 + 0]))
          return fail("guideContacts() COM output was non-finite");
      if (std::fabs(out[0 * 3 + 0] - (-2.0f)) > 1e-5f ||
          std::fabs(out[1 * 3 + 0] - (-1.0f)) > 1e-5f ||
          std::fabs(out[4 * 3 + 0] - 3.5f) > 1e-5f ||
          std::fabs(out[5 * 3 + 0] - 4.5f) > 1e-5f)
        return fail("guideContacts() COM displacement did not match analytical value");
      if (s == 0) {
        denseOut.assign(out, out + 8 * 3);
      } else {
        for (size_t i = 0; i < 8 * 3; ++i)
          if (out[i] != denseOut[i])
            return fail("guideContacts() COM output differed between dense and sparse chain IDs");
      }
    }

    // guideContacts() at step=8/10 (t=0.3 <= 0.4, wVdw=0.125) pushes apart overlapping unlinked chains.
    setupBaseBatch(2.0, 4.0);
    M.ints["batch.asymId"] = {1, 100000};
    M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
    M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    std::vector<float> clashCoords(8 * 3, 0.f);
    clashCoords[0 * 3 + 0] = 0.0f; clashCoords[1 * 3 + 0] = -10.0f;
    clashCoords[4 * 3 + 0] = 1.0f; clashCoords[5 * 3 + 0] = 10.0f;
    const float* clashOut = lf::force::guideContacts(clashCoords.data(), 8, 8, 10, 1, nullptr);
    if (!clashOut || !std::isfinite(clashOut[0 * 3 + 0]) || !std::isfinite(clashOut[4 * 3 + 0]) ||
        !(clashOut[0 * 3 + 0] < 0.0f) || !(clashOut[4 * 3 + 0] > 1.0f))
      return fail("guideContacts() did not separate overlapping steric pair");

    // Dead slot 1 overlapping live slot 5 must not move slot 1 or slot 5 via steric overlap,
    // while live slot 0 clashing with live slot 4 in the same batch must still separate (positive control).
    {
      setupBaseBatch(2.0, 4.0);
      M.ints["batch.asymId"] = {0, 1};
      M.floats["batch.predDenseAtomMask"] = {1.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f, 0.f};
      M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 1.5f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
      std::vector<float> deadClash(8 * 3, 0.f);
      deadClash[0 * 3 + 0] = 0.0f;    // live clash with slot 4 (chain 0 vs chain 1)
      deadClash[1 * 3 + 0] = 20.0f;   // dead slot overlaps live slot 5 at x=20.5
      deadClash[2 * 3 + 0] = -20.0f;  // live non-clashing spectator in chain 0
      deadClash[4 * 3 + 0] = 1.0f;
      deadClash[5 * 3 + 0] = 20.5f;
      const float* deadOut = lf::force::guideContacts(deadClash.data(), 8, 8, 10, 1, nullptr);
      if (!deadOut || deadOut == deadClash.data())
        return fail("guideContacts() did not run steric overlap on dead-slot regression fixture");
      if (!std::isfinite(deadOut[0 * 3 + 0]) || !std::isfinite(deadOut[4 * 3 + 0]) ||
          !(deadOut[0 * 3 + 0] < 0.0f) || !(deadOut[4 * 3 + 0] > 1.0f))
        return fail("guideContacts() did not separate live steric pair in dead-slot fixture");
      if (deadOut[1 * 3 + 0] != 20.0f || deadOut[5 * 3 + 0] != 20.5f)
        return fail("guideContacts() applied steric overlap to dead padding slot");

      // COM guidance must exclude dead slot 2 (positive radius, mask=0) from chain 0 centroid and gradient.
      setupBaseBatch(2.0, 4.0);
      M.ints["batch.asymId"] = {0, 1};
      M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
      M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 1.5f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
      M.floats["batch.symmetricChains"] = {0.f, 1.f};
      std::vector<float> deadCom(8 * 3, 0.f);
      deadCom[0 * 3 + 0] = 0.0f; deadCom[1 * 3 + 0] = 1.0f;
      deadCom[2 * 3 + 0] = 100.0f;  // dead padding slot must not shift chain 0 centroid (0.5)
      deadCom[4 * 3 + 0] = 1.5f; deadCom[5 * 3 + 0] = 2.5f;
      const float* deadComOut = lf::force::guideContacts(deadCom.data(), 8, 1, 10, 1, nullptr);
      if (!deadComOut)
        return fail("guideContacts() did not run COM guidance with dead padding slot");
      for (int idx : {0, 1, 2, 4, 5})
        if (!std::isfinite(deadComOut[idx * 3 + 0]))
          return fail("guideContacts() COM guidance output was non-finite");
      if (std::fabs(deadComOut[0 * 3 + 0] - (-2.0f)) > 1e-5f ||
          std::fabs(deadComOut[1 * 3 + 0] - (-1.0f)) > 1e-5f ||
          deadComOut[2 * 3 + 0] != 100.0f ||
          std::fabs(deadComOut[4 * 3 + 0] - 3.5f) > 1e-5f ||
          std::fabs(deadComOut[5 * 3 + 0] - 4.5f) > 1e-5f)
        return fail("guideContacts() COM guidance was corrupted by dead padding slot");
    }

    // Protenix projection via chirals() and readPairwise() must apply non-zero coordinate
    // corrections and match bit-identically across dense vs sparse asymId (both single- and two-chain).
    {
      auto maxCoordDiff = [](const float* a, const float* b, size_t n) {
        float best = 0.f;
        for (size_t i = 0; i < n; ++i) best = std::max(best, std::fabs(a[i] - b[i]));
        return best;
      };
      // Single-chain fixture (tokens=1, dense=4): inverted chiral tetrahedron + compressed bond (1.0 < 1.4).
      const int singleLabels[2] = {0, 1000000000};
      std::vector<float> singleChiralDense, singlePwDense;
      for (int s = 0; s < 2; ++s) {
        setupBaseBatch(1.0, 4.0);
        M.floats["batch.guidanceModel"] = {1.f};
        M.ints["batch.asymId"] = {singleLabels[s]};
        M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f};
        M.floats["batch.chiralIndex"] = {0.f, 1.f, 2.f, 3.f};
        M.floats["batch.chiralOrient"] = {1.f};
        std::vector<float> coords = {
            0.f, 0.f, 0.f,  1.f, 0.f, 0.f,  0.f, 1.f, 0.f,  0.f, 0.f, -1.f,
        };
        const float* out = lf::force::guideContacts(coords.data(), 4, 1, 10, 1, nullptr);
        if (!out || out == coords.data() || maxCoordDiff(out, coords.data(), 4 * 3) <= 1e-3f)
          return fail("guideContacts() did not apply single-chain Protenix chiral projection");
        if (s == 0) {
          singleChiralDense.assign(out, out + 4 * 3);
        } else {
          for (size_t i = 0; i < 4 * 3; ++i)
            if (out[i] != singleChiralDense[i])
              return fail("guideContacts() single-chain Protenix chiral projection differed for sparse asymId");
        }

        setupBaseBatch(1.0, 4.0);
        M.floats["batch.guidanceModel"] = {1.f};
        M.ints["batch.asymId"] = {singleLabels[s]};
        M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f};
        M.floats["batch.vdwRadius"] = {1.5f, 1.5f, 1.5f, 1.5f};
        M.floats["batch.chiralIndex"] = {0.f, 1.f, 2.f, 3.f};
        M.floats["batch.chiralOrient"] = {1.f};
        M.floats["batch.pairwiseIndex"] = {0.f, 1.f};
        M.floats["batch.pairwiseLower"] = {1.4f};
        M.floats["batch.pairwiseUpper"] = {1.6f};
        M.floats["batch.pairwiseIsBond"] = {1.f};
        M.floats["batch.pairwiseIsAngle"] = {0.f};
        auto pw = lf::force::readPairwise(4);
        const float* pwOut = lf::force::guideContacts(coords.data(), 4, 1, 10, 1, pw.get());
        if (!pwOut || pwOut == coords.data() || maxCoordDiff(pwOut, coords.data(), 4 * 3) <= 1e-3f)
          return fail("guideContacts() did not apply single-chain Protenix pairwise projection");
        if (maxCoordDiff(pwOut, singleChiralDense.data(), 4 * 3) <= 1e-3f)
          return fail("guideContacts() single-chain pairwise projection did not differ from chirality-only projection");
        if (s == 0) {
          singlePwDense.assign(pwOut, pwOut + 4 * 3);
        } else {
          for (size_t i = 0; i < 4 * 3; ++i)
            if (pwOut[i] != singlePwDense[i])
              return fail("guideContacts() single-chain Protenix pairwise projection differed for sparse asymId");
        }
      }

      // Two-chain fixture (tokens=2, dense=4): both chains carry active chiral/bond restraints.
      const int projLabels[2][2] = {{0, 1}, {10, 1000000000}};
      std::vector<float> denseChiralOut, densePairwiseOut;
      for (int s = 0; s < 2; ++s) {
        setupBaseBatch(2.0, 4.0);
        M.floats["batch.guidanceModel"] = {1.f};
        M.ints["batch.asymId"] = {projLabels[s][0], projLabels[s][1]};
        M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
        M.floats["batch.chiralIndex"] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f};
        M.floats["batch.chiralOrient"] = {1.f, 1.f};
        std::vector<float> coords = {
            -10.f, 0.f, 0.f,  -9.f, 0.f, 0.f,  -10.f, 1.f, 0.f,  -10.f, 0.f, -1.f,
            0.f, 0.f, 0.f,     1.f, 0.f, 0.f,    0.f, 1.f, 0.f,    0.f, 0.f, -1.f,
        };
        const float* out = lf::force::guideContacts(coords.data(), 8, 1, 10, 1, nullptr);
        if (!out || out == coords.data() || maxCoordDiff(out, coords.data(), 8 * 3) <= 1e-3f)
          return fail("guideContacts() did not apply two-chain Protenix chiral projection");
        if (s == 0) {
          denseChiralOut.assign(out, out + 8 * 3);
        } else {
          for (size_t i = 0; i < 8 * 3; ++i)
            if (out[i] != denseChiralOut[i])
              return fail("guideContacts() Protenix chiral projection differed between dense and sparse asymId");
        }

        setupBaseBatch(2.0, 4.0);
        M.floats["batch.guidanceModel"] = {1.f};
        M.ints["batch.asymId"] = {projLabels[s][0], projLabels[s][1]};
        M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
        M.floats["batch.vdwRadius"] = {1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f};
        M.floats["batch.chiralIndex"] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f};
        M.floats["batch.chiralOrient"] = {1.f, 1.f};
        M.floats["batch.pairwiseIndex"] = {0.f, 4.f, 1.f, 5.f};
        M.floats["batch.pairwiseLower"] = {1.4f, 1.4f};
        M.floats["batch.pairwiseUpper"] = {1.6f, 1.6f};
        M.floats["batch.pairwiseIsBond"] = {1.f, 1.f};
        M.floats["batch.pairwiseIsAngle"] = {0.f, 0.f};
        auto pw = lf::force::readPairwise(8);
        const float* pwOut = lf::force::guideContacts(coords.data(), 8, 1, 10, 1, pw.get());
        if (!pwOut || pwOut == coords.data() || maxCoordDiff(pwOut, coords.data(), 8 * 3) <= 1e-3f)
          return fail("guideContacts() did not apply two-chain Protenix pairwise projection");
        if (maxCoordDiff(pwOut, denseChiralOut.data(), 8 * 3) <= 1e-3f)
          return fail("guideContacts() two-chain pairwise projection did not differ from chirality-only projection");
        if (s == 0) {
          densePairwiseOut.assign(pwOut, pwOut + 8 * 3);
        } else {
          for (size_t i = 0; i < 8 * 3; ++i)
            if (pwOut[i] != densePairwiseOut[i])
              return fail("guideContacts() Protenix pairwise projection differed between dense and sparse asymId");
        }
      }

      // Bit-exact fp32 cutoff parity on standard VDW radii (1.4f, 1.5f) + overflow-safe FLT_MAX radii.
      {
        setupBaseBatch(1.0, 4.0);
        M.floats["batch.guidanceModel"] = {1.f};
        M.ints["batch.asymId"] = {0};
        M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f};
        M.floats["batch.vdwRadius"] = {1.4f, 1.5f, std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
        M.floats["batch.pairwiseIndex"] = {0.f, 2.f, 1.f, 3.f};
        M.floats["batch.pairwiseLower"] = {1.0f, 1.0f};
        M.floats["batch.pairwiseUpper"] = {10.0f, 10.0f};
        M.floats["batch.pairwiseIsBond"] = {1.f, 1.f};
        M.floats["batch.pairwiseIsAngle"] = {0.f, 0.f};
        auto pw = lf::force::readPairwise(4);
        const float expectedFp32Limit = 0.35f + 0.5f * (1.4f + 1.5f);
        if (!pw || pw->bounds.size() != 2 || pw->bounds[0].upper != expectedFp32Limit ||
            !std::isfinite(pw->bounds[1].upper) || pw->bounds[1].upper != 10.0f)
          return fail("readPairwise() did not preserve bit-exact fp32 cutoff parity and FLT_MAX finiteness");

        // Direct guideContacts() call with smaller atoms rejects out-of-range Pairwise bounds and negative ns.
        std::vector<float> dummy(4 * 3, 0.f);
        if (!throwsJobFailure([&] { (void)lf::force::guideContacts(dummy.data(), 2, 1, 10, 1, pw.get()); }))
          return fail("guideContacts() accepted Pairwise bounds outside atoms");
        if (!throwsJobFailure([&] { (void)lf::force::guideContacts(dummy.data(), 4, 1, 10, -1, pw.get()); }))
          return fail("guideContacts() accepted negative sample count");
        if (!throwsJobFailure([&] {
              (void)lf::force::guideContacts(dummy.data(), std::numeric_limits<size_t>::max() / 2, 1, 10, 1, pw.get());
            }))
          return fail("guideContacts() accepted overflowing atoms * 3 size");
      }

      // Empty batch.guidanceModel must be rejected rather than silently falling back.
      setupBaseBatch(1.0, 4.0);
      M.floats["batch.guidanceModel"] = {};
      if (!throwsJobFailure([&] { (void)lf::force::guide(); }))
        return fail("guide() accepted empty batch.guidanceModel");

      // Empty Pairwise passed directly to guideContacts() must behave as inactive (no crash, returns input),
      // and must NOT suppress active Protenix chiral projection.
      setupBaseBatch(1.0, 4.0);
      M.floats["batch.guidanceModel"] = {0.f};
      lf::force::Pairwise emptyPw;
      std::vector<float> idle(4 * 3, 1.f);
      if (lf::force::guideContacts(idle.data(), 4, 1, 10, 1, &emptyPw) != idle.data())
        return fail("guideContacts() did not ignore empty Pairwise");

      setupBaseBatch(1.0, 4.0);
      M.floats["batch.guidanceModel"] = {1.f};
      M.ints["batch.asymId"] = {0};
      M.floats["batch.predDenseAtomMask"] = {1.f, 1.f, 1.f, 1.f};
      M.floats["batch.chiralIndex"] = {0.f, 1.f, 2.f, 3.f};
      M.floats["batch.chiralOrient"] = {1.f};
      std::vector<float> invTet = {0.f, 0.f, 0.f,  1.f, 0.f, 0.f,  0.f, 1.f, 0.f,  0.f, 0.f, -1.f};
      const float* refChiral = lf::force::guideContacts(invTet.data(), 4, 1, 10, 1, nullptr);
      if (!refChiral || refChiral == invTet.data() || maxCoordDiff(refChiral, invTet.data(), 4 * 3) <= 1e-3f)
        return fail("guideContacts() did not apply Protenix chiral projection with null Pairwise");
      std::vector<float> refCopy(refChiral, refChiral + 4 * 3);
      const float* emptyPwChiral = lf::force::guideContacts(invTet.data(), 4, 1, 10, 1, &emptyPw);
      if (!emptyPwChiral || emptyPwChiral == invTet.data() || maxCoordDiff(emptyPwChiral, invTet.data(), 4 * 3) <= 1e-3f)
        return fail("guideContacts() dropped Protenix chiral projection when given empty Pairwise");
      for (size_t i = 0; i < 4 * 3; ++i)
        if (emptyPwChiral[i] != refCopy[i])
          return fail("guideContacts() Protenix chiral projection differed between null and empty Pairwise");
    }
  }
#endif

  std::printf("forceguide_bounds_test: ok\n");
  return 0;
}
